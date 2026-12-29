"""Shared utilities for Proposal 2 Version 2 (Gemma-2-2B-IT native bfloat16).

Provides:
- Model & canonical 16k Gemma-Scope MLP SAE loaders
- Softcapping-aware logit helpers
- Gradient-Masked NeFT (SparseMaskedLinearDelta) & matched LoRA (LoRALinear) adapters
  with zero-VRAM `bypass_adapters` context manager
- Fixed Phase 2C sparsity metrics (per-layer mean+CI, layer-wise z-scored pooling,
  dimension-matched subsampling, and bootstrap CIs)
- Exact punctuation token classification & formatting utilities
"""
from __future__ import annotations

import gc
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]
elif os.environ.get("HUGGING_FACE_HUB_TOKEN") and not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]


def get_hf_token() -> Optional[str]:
    """Return Hugging Face token from environment if set, else None (uses cached login)."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.stats import kurtosis as scipy_kurtosis
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data_v2"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results_v2"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "figures_v2"

GEMMA_MODEL_ID = "google/gemma-2-2b-it"
GEMMA_SCOPE_REPO = "google/gemma-scope-2b-pt-mlp"

# Exact 9 layers from O'Brien et al. (2026) "A Few Bad Neurons" for Gemma-2-2B
GEMMA_OBRIEN_LAYERS = [5, 6, 7, 8, 11, 13, 15, 19, 24]

# Canonical width-16k Gemma-Scope MLP SAE paths & nominal average L0 (from Gemma-Scope release)
GEMMA_SCOPE_CANONICAL_PATHS: Dict[int, str] = {
    5: "layer_5/width_16k/average_l0_114/params.npz",
    6: "layer_6/width_16k/average_l0_133/params.npz",
    7: "layer_7/width_16k/average_l0_60/params.npz",
    8: "layer_8/width_16k/average_l0_136/params.npz",
    11: "layer_11/width_16k/average_l0_98/params.npz",
    13: "layer_13/width_16k/average_l0_112/params.npz",
    15: "layer_15/width_16k/average_l0_80/params.npz",
    19: "layer_19/width_16k/average_l0_109/params.npz",
    24: "layer_24/width_16k/average_l0_73/params.npz",
}

GEMMA_SCOPE_NOMINAL_L0: Dict[int, int] = {
    5: 114,
    6: 133,
    7: 60,
    8: 136,
    11: 98,
    13: 112,
    15: 80,
    19: 109,
    24: 73,
}

# Clause-boundary / sentence-ending punctuation pattern (Goodfire "Summary Motif")
PUNCT_RE = re.compile(r"[,.;:?!\n]")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_punctuation_token(token_str: str) -> bool:
    """Return True if decoded token contains clause-separation or ending punctuation / newline."""
    if not token_str:
        return False
    stripped = token_str.strip(" \t\u2581\u0120")
    if "\n" in token_str or "\u010a" in token_str or "<0x0A>" in token_str:
        return True
    if not stripped:
        return False
    return bool(PUNCT_RE.search(stripped)) and len(stripped) <= 3


def load_gemma_scope_sae(layer: int, device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Load a canonical JumpReLU Gemma-Scope 16k MLP SAE directly from params.npz."""
    rel_path = GEMMA_SCOPE_CANONICAL_PATHS[layer]
    local_path = hf_hub_download(GEMMA_SCOPE_REPO, rel_path, token=get_hf_token())
    arr = np.load(local_path)
    return {
        "W_enc": torch.from_numpy(arr["W_enc"]).to(device=device, dtype=torch.float32),
        "b_enc": torch.from_numpy(arr["b_enc"]).to(device=device, dtype=torch.float32),
        "threshold": torch.from_numpy(arr["threshold"]).to(device=device, dtype=torch.float32),
        "W_dec": torch.from_numpy(arr["W_dec"]).to(device=device, dtype=torch.float32),
        "b_dec": torch.from_numpy(arr["b_dec"]).to(device=device, dtype=torch.float32),
        "path": rel_path,
        "nominal_l0": GEMMA_SCOPE_NOMINAL_L0[layer],
    }


def sae_encode(x: torch.Tensor, sae: Dict[str, torch.Tensor]) -> torch.Tensor:
    """JumpReLU SAE encode: x [..., d_model] -> acts [..., 16384]."""
    pre = x.float() @ sae["W_enc"] + sae["b_enc"]
    return pre * (pre > sae["threshold"]).float()


def sae_decode(acts: torch.Tensor, sae: Dict[str, torch.Tensor]) -> torch.Tensor:
    """JumpReLU SAE decode: acts [..., 16384] -> x_hat [..., d_model]."""
    return acts @ sae["W_dec"] + sae["b_dec"]


def load_gemma(device: str = "cuda") -> Tuple[AutoTokenizer, nn.Module]:
    """Load google/gemma-2-2b-it in native bfloat16 with eager attention (soft-capping safe)."""
    hf_tok = get_hf_token()
    tok = AutoTokenizer.from_pretrained(GEMMA_MODEL_ID, token=hf_tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        GEMMA_MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": 0} if device == "cuda" and torch.cuda.is_available() else device,
        attn_implementation="eager",
        token=hf_tok,
    )
    model.eval()
    return tok, model


def format_gemma_prompt(tok: AutoTokenizer, user_text: str) -> str:
    """Apply Gemma-2-IT chat template cleanly for single-turn user prompts."""
    msgs = [{"role": "user", "content": user_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_layers(model: nn.Module) -> nn.ModuleList:
    return model.model.layers


def apply_softcapping(logits: torch.Tensor, model: nn.Module) -> torch.Tensor:
    """Apply Gemma-2 final_logit_softcapping if configured on the model."""
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap is not None:
        cap_f = float(cap)
        return torch.tanh(logits / cap_f) * cap_f
    return logits


def compute_last_token_logits(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Run backbone + lm_head on the last token ONLY (saves ~1 GB VRAM on 256k vocab) with softcapping."""
    h_last = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    ).last_hidden_state[:, -1, :]
    logits = model.lm_head(h_last).float()
    return apply_softcapping(logits, model)


def cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Sparse NeFT & LoRA Adapters (Zero-VRAM Base Model Bypass)
# ---------------------------------------------------------------------------

class SparseMaskedLinearDelta(nn.Module):
    """Exact Gradient-Masked NeFT wrapper for a frozen Linear.

    - dim == 'out': updates rows `indices` of W [out_features, in_features] (native MLP gate/up, residual down).
    - dim == 'in':  updates cols `indices` of W [out_features, in_features] (native MLP down, residual gate/up).
    """

    def __init__(self, base_linear: nn.Module, indices: Sequence[int], dim: str):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.dim = dim
        self.bypass = False
        idx_t = torch.as_tensor(sorted(set(int(i) for i in indices)), dtype=torch.long)
        self.register_buffer("indices", idx_t)
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        k = len(idx_t)
        if dim == "out":
            self.delta = nn.Parameter(torch.zeros((k, in_f), dtype=torch.float32))
        elif dim == "in":
            self.delta = nn.Parameter(torch.zeros((out_f, k), dtype=torch.float32))
        else:
            raise ValueError(f"dim must be 'in' or 'out', got {dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.bypass:
            return out
        dtype = out.dtype
        if self.dim == "out":
            upd = F.linear(x.to(self.delta.dtype), self.delta).to(dtype)
            out = out.clone()
            out.index_add_(-1, self.indices, upd)
            return out
        else:
            x_sub = x.index_select(-1, self.indices).to(self.delta.dtype)
            upd = F.linear(x_sub, self.delta).to(dtype)
            return out + upd


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper over a frozen Linear with zero-VRAM bypass support."""

    def __init__(self, base_linear: nn.Module, rank: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.bypass = False
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.bypass:
            return out
        x_f = x.to(self.lora_A.dtype)
        upd = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
        return out + upd.to(out.dtype)


class bypass_adapters:
    """Context manager to evaluate the exact unmodified frozen base model with zero extra VRAM."""

    def __init__(self, model: nn.Module):
        self.mods = [
            m for m in model.modules() if isinstance(m, (SparseMaskedLinearDelta, LoRALinear))
        ]

    def __enter__(self):
        for m in self.mods:
            m.bypass = True

    def __exit__(self, *args):
        for m in self.mods:
            m.bypass = False


def attach_neft_masks(
    model: nn.Module,
    layer_indices_map: Dict[int, List[int]],
    space: str,
) -> List[nn.Parameter]:
    """Attach exact Gradient-Masked NeFT sparse deltas to selected MLP layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_layers(model)
    trainable: List[nn.Parameter] = []
    dev = next(model.parameters()).device

    for l_idx, idxs in layer_indices_map.items():
        if not idxs:
            continue
        mlp = layers[l_idx].mlp
        if space == "native_mlp":
            mlp.gate_proj = SparseMaskedLinearDelta(mlp.gate_proj, idxs, dim="out").to(dev)
            mlp.up_proj = SparseMaskedLinearDelta(mlp.up_proj, idxs, dim="out").to(dev)
            mlp.down_proj = SparseMaskedLinearDelta(mlp.down_proj, idxs, dim="in").to(dev)
        elif space == "residual_io":
            mlp.gate_proj = SparseMaskedLinearDelta(mlp.gate_proj, idxs, dim="in").to(dev)
            mlp.up_proj = SparseMaskedLinearDelta(mlp.up_proj, idxs, dim="in").to(dev)
            mlp.down_proj = SparseMaskedLinearDelta(mlp.down_proj, idxs, dim="out").to(dev)
        else:
            raise ValueError(f"Unknown space: {space}")
        trainable.extend([mlp.gate_proj.delta, mlp.up_proj.delta, mlp.down_proj.delta])
    return trainable


def attach_lora_mlp(
    model: nn.Module,
    layers_9: Sequence[int],
    rank: int = 58,
    alpha: float = 116.0,
) -> List[nn.Parameter]:
    """Attach parameter-matched LoRA adapters to gate_proj, up_proj, down_proj across the 9 layers.

    For Gemma-2-2B (d_model=2304, d_mlp=9216):
      - 3.2% NeFT across 9 layers = 9 * 3 * (295 * 2304) ~= 18.35M params.
      - LoRA on gate/up/down across 9 layers = 9 * 3 * rank * (2304 + 9216) = 311,040 * rank.
      - rank=59 gives 18.35M params (exact param-count match to 3.2% NeFT!).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_layers(model)
    trainable: List[nn.Parameter] = []
    dev = next(model.parameters()).device
    for l_idx in layers_9:
        mlp = layers[l_idx].mlp
        mlp.gate_proj = LoRALinear(mlp.gate_proj, rank=rank, alpha=alpha).to(dev)
        mlp.up_proj = LoRALinear(mlp.up_proj, rank=rank, alpha=alpha).to(dev)
        mlp.down_proj = LoRALinear(mlp.down_proj, rank=rank, alpha=alpha).to(dev)
        trainable.extend([
            mlp.gate_proj.lora_A, mlp.gate_proj.lora_B,
            mlp.up_proj.lora_A, mlp.up_proj.lora_B,
            mlp.down_proj.lora_A, mlp.down_proj.lora_B,
        ])
    return trainable


def detach_adapters(model: nn.Module) -> None:
    """Restore original frozen linear layers (unwrapping SparseMaskedLinearDelta & LoRALinear)."""
    for layer in get_layers(model):
        mlp = layer.mlp
        for attr in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, attr)
            if isinstance(mod, (SparseMaskedLinearDelta, LoRALinear)):
                setattr(mlp, attr, mod.base)


# ---------------------------------------------------------------------------
# Statistical & Fixed Phase 2C Sparsity Metrics
# ---------------------------------------------------------------------------

def bootstrap_ci(vals, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    est = float(arr.mean())
    if len(arr) == 1:
        return est, est, est
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return est, float(lo), float(hi)


def compute_sparsity_metrics_1d(scores: np.ndarray) -> Dict[str, float]:
    """Compute outlier-sparsity metrics for a single 1D score vector."""
    a = np.abs(np.asarray(scores, dtype=np.float64)).ravel()
    a = a[np.isfinite(a)]
    if len(a) == 0 or a.sum() == 0:
        return {
            "n_dims": int(len(a)),
            "kurtosis": 0.0,
            "gini": 0.0,
            "top1_energy": 0.0,
            "top32_energy": 0.0,
            "p99_p50": 0.0,
            "max_p50": 0.0,
        }
    kurt = float(scipy_kurtosis(a, fisher=True))
    s = np.sort(a)
    n = len(s)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1.0) / n)
    e = np.sort(a ** 2)[::-1]
    tot_e = float(e.sum())
    k1 = max(1, int(round(0.01 * n)))
    k32 = max(1, int(round(0.032 * n)))
    top1_e = float(e[:k1].sum() / tot_e)
    top32_e = float(e[:k32].sum() / tot_e)
    med = max(float(np.median(a)), 1e-12)
    p99 = float(np.percentile(a, 99))
    return {
        "n_dims": int(n),
        "kurtosis": kurt,
        "gini": gini,
        "top1_energy": top1_e,
        "top32_energy": top32_e,
        "p99_p50": float(p99 / med),
        "max_p50": float(a.max() / med),
    }


def compute_fixed_sparsity_audit(
    score_mat: np.ndarray,
    layers: Sequence[int],
    d_match: int = 2304,
    n_dim_draws: int = 50,
    seed: int = 42,
) -> Dict:
    """Fixed Phase 2C sparsity audit resolving Critique 4:
    1. Per-layer metrics + mean & bootstrap 95% CI across layers (no cross-layer variance pooling artifact).
    2. Layer-wise z-scored pooling (each layer standardized to zero mean, unit std before pooling).
    3. Dimension-matched subsampling (subsampling each layer down to d_match across n_dim_draws).
    4. Legacy raw pooled metrics (reported transparently for comparison to v1 only).
    """
    mat = np.asarray(score_mat, dtype=np.float64)
    assert mat.ndim == 2 and mat.shape[0] == len(layers), f"Expected [L, D], got {mat.shape}"
    L, D = mat.shape
    metric_keys = ("kurtosis", "gini", "top1_energy", "top32_energy", "p99_p50", "max_p50")

    # 1. Per-layer metrics + mean/CI across layers
    per_layer = {}
    for li, l_idx in enumerate(layers):
        per_layer[str(l_idx)] = compute_sparsity_metrics_1d(mat[li])

    layer_mean_ci = {}
    for mk in metric_keys:
        vals = [per_layer[str(l_idx)][mk] for l_idx in layers]
        est, lo, hi = bootstrap_ci(vals, n_boot=2000, seed=seed)
        layer_mean_ci[mk] = {"mean": round(est, 4), "ci95": [round(lo, 4), round(hi, 4)]}

    # 2. Layer-wise z-scored pooling
    mu = mat.mean(axis=1, keepdims=True)
    sd = mat.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    mat_z = (mat - mu) / sd
    zscored_pooled = compute_sparsity_metrics_1d(mat_z.ravel())

    # 3. Dimension-matched subsampling (per-layer mean after subsampling to d_match)
    rng = np.random.default_rng(seed)
    effective_d = min(d_match, D)
    dim_draws: Dict[str, List[float]] = {mk: [] for mk in metric_keys}
    if D <= effective_d:
        for mk in metric_keys:
            dim_draws[mk] = [layer_mean_ci[mk]["mean"]]
    else:
        for _ in range(n_dim_draws):
            draw_vals = {mk: [] for mk in metric_keys}
            for li in range(L):
                sub_idx = rng.choice(D, size=effective_d, replace=False)
                m = compute_sparsity_metrics_1d(mat[li, sub_idx])
                for mk in metric_keys:
                    draw_vals[mk].append(m[mk])
            for mk in metric_keys:
                dim_draws[mk].append(float(np.mean(draw_vals[mk])))

    dim_matched = {"d_match": int(effective_d), "n_draws": int(n_dim_draws if D > effective_d else 1)}
    for mk in metric_keys:
        arr = np.asarray(dim_draws[mk], dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) > 1 else (arr[0], arr[0])
        dim_matched[mk] = {"mean": round(float(arr.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}

    # 4. Legacy raw pooled (for v1 transparency only)
    raw_pooled_legacy = compute_sparsity_metrics_1d(mat.ravel())

    return {
        "shape": [int(L), int(D)],
        "per_layer": per_layer,
        "layer_mean_ci": layer_mean_ci,
        "zscored_pooled": {k: round(v, 4) if isinstance(v, float) else v for k, v in zscored_pooled.items()},
        "dim_matched": dim_matched,
        "raw_pooled_legacy": {k: round(v, 4) if isinstance(v, float) else v for k, v in raw_pooled_legacy.items()},
    }

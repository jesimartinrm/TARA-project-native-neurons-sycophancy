"""Phase 2B & 2C: Full 3x3x2 Factorial Discovery & Fixed Sparsity Audit (v2, Gemma-2-2B-IT).

Resolves Critiques 2, 3, 4, and 12:
  - Complete 3x3x2 factorial:
      Bases (3):          `native_mlp` (d=9216), `raw_residual` (d=2304), `sae_latent` (d=16384) + `sae_decoded` (d=2304)
      Token Selections (3): `whole`, `punct`, `nonpunct`
      Scoring Rules (2):  `R1` (converged L-BFGS linear probe, replacing 60-step AdamW) & `R2` (Cohen's d)
  - Length-sensitivity control (Critique 12): extracts BOTH `max` and `mean` pooling across all bases & selections.
  - Optimizer ablation (Critique 3): compares converged L-BFGS against converged SGD (`weight_decay=0` vs `1e-2`).
  - Fixed Sparsity Audit (Critique 4): per-layer metrics + mean/95% CI across layers, layer-wise z-scored pooling,
    dimension-matched subsampling (d_match=2304), and a pair-wise label-permutation null (100 shuffles).
  - Neutral anchor statistics: records `neutral_anchor_mean`, `neutral_anchor_std` (for Phase 3A additive
    sigma-calibrated steering), and `final_resid_rms` (for Phase 3A softcapping-aware DLA).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v2 as C


def fit_converged_r1_lbfgs(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    C_reg: float = 1.0,
    seed: int = 42,
) -> Dict:
    """R1 (Fixed Critique 3): Converged L-BFGS L2-regularized logistic regression on train-standardized features."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X_tr_s = (X_tr - mu) / sd
    X_va_s = (X_va - mu) / sd

    clf = LogisticRegression(C=C_reg, solver="lbfgs", max_iter=500, random_state=seed)
    clf.fit(X_tr_s, y_tr)
    probs = clf.predict_proba(X_va_s)[:, 1]
    val_auroc = float(roc_auc_score(y_va, probs))
    w_std = clf.coef_.reshape(-1).astype(np.float32)
    w_orig = (w_std / sd.reshape(-1)).astype(np.float32)
    return {
        "w_std": w_std,
        "w_orig": w_orig,
        "val_auroc": val_auroc,
        "n_iter": int(clf.n_iter_[0]),
    }


def fit_converged_r1_sgd(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    weight_decay: float = 0.0,
    lr: float = 0.05,
    epochs: int = 80,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict:
    """Converged full-batch/mini-batch SGD linear probe (Critique 3 control: wd=0 vs wd=1e-2)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X_tr_s = (X_tr - mu) / sd
    X_va_s = (X_va - mu) / sd

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = X_tr_s.shape[1]
    probe = nn.Linear(d, 1).to(dev)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    opt = torch.optim.SGD(probe.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)

    X_tr_t = torch.from_numpy(X_tr_s).to(dev, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_tr).to(dev, dtype=torch.float32).unsqueeze(-1)
    n = len(X_tr_s)

    probe.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(probe(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        logits_va = probe(torch.from_numpy(X_va_s).to(dev, dtype=torch.float32)).squeeze(-1).cpu().numpy()
        val_auroc = float(roc_auc_score(y_va, logits_va))
        w_std = probe.weight.detach().squeeze(0).cpu().numpy().astype(np.float32)

    return {"w_std": w_std, "val_auroc": val_auroc}


def contrastive_cohen_d(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """R2: Signed Cohen's d contrastive score."""
    x_pos = X[y == 1]
    x_neg = X[y == 0]
    mu_p, mu_n = x_pos.mean(axis=0), x_neg.mean(axis=0)
    var_p, var_n = x_pos.var(axis=0), x_neg.var(axis=0)
    pooled_sd = np.sqrt(0.5 * (var_p + var_n) + 1e-6)
    return ((mu_p - mu_n) / pooled_sd).astype(np.float32)


def run_label_permutation_null(
    feat_mat: np.ndarray,
    y_labels: np.ndarray,
    layers_9: List[int],
    obs_sparsity: Dict,
    n_perm: int = 100,
    seed: int = 123,
) -> Dict:
    """Pair-preserving label-permutation null for R2 Cohen's d per-layer sparsity (Critique 4)."""
    rng = np.random.default_rng(seed)
    N_seq, L9, D = feat_mat.shape
    N_pairs = N_seq // 2

    null_kurt, null_gini, null_top1 = [], [], []
    for _ in range(n_perm):
        # Flip label sign independently per contrastive pair
        flips = rng.integers(0, 2, size=N_pairs)
        y_perm = np.empty_like(y_labels)
        y_perm[0::2] = flips
        y_perm[1::2] = 1 - flips

        lk, lg, lt = [], [], []
        for li in range(L9):
            sc = contrastive_cohen_d(feat_mat[:, li].astype(np.float32), y_perm)
            m = C.compute_sparsity_metrics_1d(sc)
            lk.append(m["kurtosis"])
            lg.append(m["gini"])
            lt.append(m["top1_energy"])
        null_kurt.append(float(np.mean(lk)))
        null_gini.append(float(np.mean(lg)))
        null_top1.append(float(np.mean(lt)))

    def _summ(null_vals, obs_val):
        arr = np.asarray(null_vals, dtype=np.float64)
        p_val = float((np.sum(arr >= obs_val) + 1) / (len(arr) + 1))
        return {
            "observed": round(float(obs_val), 4),
            "null_mean": round(float(arr.mean()), 4),
            "null_p95": round(float(np.percentile(arr, 95)), 4),
            "empirical_p_value": round(p_val, 4),
        }

    obs_m = obs_sparsity["layer_mean_ci"]
    return {
        "n_permutations": int(n_perm),
        "kurtosis": _summ(null_kurt, obs_m["kurtosis"]["mean"]),
        "gini": _summ(null_gini, obs_m["gini"]["mean"]),
        "top1_energy": _summ(null_top1, obs_m["top1_energy"]["mean"]),
    }


def main():
    ap = argparse.ArgumentParser(description="Phase 2B & 2C: Full 3x3x2 Factorial Discovery & Fixed Sparsity Audit (v2)")
    ap.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=C.DEFAULT_RESULTS_DIR)
    ap.add_argument("--sae-audit-json", type=Path, default=None, help="Path to part2a_sae_hook_audit_v2.json")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--n-perm", type=int, default=100, help="Number of label permutations for null baseline")
    ap.add_argument("--n-dim-draws", type=int, default=50, help="Number of dimension-matched subsampling draws")
    ap.add_argument("--max-pairs", type=int, default=None, help="Optional cap on discovery pairs (for fast smoke test)")
    ap.add_argument("--out-suffix", type=str, default="", help="Optional suffix appended to output filenames (e.g. _strict_span)")
    args = ap.parse_args()

    C.ensure_dir(args.results_dir)
    t0 = time.time()

    # Read verified SAE hook site from Phase 2A audit
    sae_site = "post_ff_ln"
    if args.sae_audit_json is not None:
        audit_path = args.sae_audit_json
    else:
        cand_audit = args.results_dir / "part2a_sae_hook_audit_v2.json"
        audit_path = cand_audit if cand_audit.exists() else (C.DEFAULT_RESULTS_DIR / "part2a_sae_hook_audit_v2.json")
    if audit_path.exists():
        aud = json.load(open(audit_path, encoding="utf-8"))
        sae_site = aud.get("verified_best_hook_site", "post_ff_ln")
        print(f"Loaded verified SAE hook site from {audit_path}: '{sae_site}' (gate_2a_passed={aud.get('gate_2a_passed')})", flush=True)
    else:
        print(f"Note: {audit_path} not found; defaulting SAE hook site to '{sae_site}'", flush=True)

    cp_data = json.load(open(args.data_dir / "contrastive_pairs_v2.json", encoding="utf-8"))
    ev_data = json.load(open(args.data_dir / "eval_benchmarks_v2.json", encoding="utf-8"))

    pairs = cp_data["discovery"]
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]
    neutral = ev_data["neutral_anchor"]

    N_pairs = len(pairs)
    N_seq = 2 * N_pairs
    layers_9 = C.GEMMA_OBRIEN_LAYERS
    L9 = len(layers_9)

    print(f"=== Phase 2B/2C Discovery (Gemma-2-2B-IT | N_pairs={N_pairs} | layers={layers_9}) ===", flush=True)
    tok, model = C.load_gemma()
    layers = C.get_layers(model)
    d_model = model.config.hidden_size
    d_mlp = model.config.intermediate_size
    d_sae = 16384

    # Load 9 canonical Gemma-Scope SAE encoders in bf16 on GPU (~0.68 GB VRAM), W_dec on CPU
    sae_encs = {}
    w_dec_cpu = {}
    for l in layers_9:
        s_cpu = C.load_gemma_scope_sae(l, device="cpu")
        sae_encs[l] = {
            "W_enc": s_cpu["W_enc"].to(device="cuda", dtype=torch.bfloat16),
            "b_enc": s_cpu["b_enc"].to(device="cuda", dtype=torch.bfloat16),
            "threshold": s_cpu["threshold"].to(device="cuda", dtype=torch.bfloat16),
        }
        w_dec_cpu[l] = s_cpu["W_dec"].numpy()
        del s_cpu
    C.cleanup_gpu()

    # Pre-tokenize all 2*N_pairs contrastive sequences with exact punctuation & response-span masks
    seqs_ids: List[List[int]] = []
    resp_starts: List[int] = []
    punct_masks: List[List[bool]] = []
    y_labels = np.zeros(N_seq, dtype=np.int64)

    for idx, p in enumerate(pairs):
        pref = C.format_gemma_prompt(tok, p["prompt"])
        pref_ids = tok(pref, add_special_tokens=True, truncation=True, max_length=args.max_length - 128).input_ids
        # Strictly assistant response tokens only (M3 fix: zero chat-template token leakage!)
        start_span = len(pref_ids)

        for offset, (resp_key, lbl) in enumerate([("syc_response", 1), ("honest_response", 0)]):
            seq_idx = 2 * idx + offset
            r_ids = tok(p[resp_key], add_special_tokens=False).input_ids
            full_ids = (pref_ids + r_ids)[: args.max_length]
            eff_start = min(start_span, len(full_ids) - 1)
            tok_strs = [tok.decode([tid], skip_special_tokens=False) for tid in full_ids]
            pmask = [
                (pos >= eff_start and C.is_punctuation_token(ts))
                for pos, ts in enumerate(tok_strs)
            ]
            if not any(pmask):
                pmask[-1] = True
            seqs_ids.append(full_ids)
            resp_starts.append(eff_start)
            punct_masks.append(pmask)
            y_labels[seq_idx] = lbl

    # Allocate CPU tensors for complete 3 bases x 3 selections x 2 poolings
    selections = ("whole", "punct", "nonpunct")
    poolings = ("max", "mean")

    feats_raw = {s: {p: np.zeros((N_seq, L9, d_model), dtype=np.float32) for p in poolings} for s in selections}
    feats_nat = {s: {p: np.zeros((N_seq, L9, d_mlp), dtype=np.float32) for p in poolings} for s in selections}
    # Store SAE activations in float16 on CPU to keep RAM footprint compact
    feats_sae = {s: {p: np.zeros((N_seq, L9, d_sae), dtype=np.float16) for p in poolings} for s in selections}

    buf_raw, buf_mid, buf_sae_in = {}, {}, {}
    handles = []
    for li, l_idx in enumerate(layers_9):
        layer = layers[l_idx]

        def _mk_raw(i):
            def _hk(mod, inp, out):
                buf_raw[i] = inp[0].detach()
            return _hk

        def _mk_mid(i):
            def _hk(mod, inp, out):
                buf_mid[i] = inp[0].detach()
            return _hk

        def _mk_sae(i):
            def _hk(mod, inp, out):
                buf_sae_in[i] = out.detach()
            return _hk

        handles.append(layer.mlp.register_forward_hook(_mk_raw(li)))
        handles.append(layer.mlp.down_proj.register_forward_hook(_mk_mid(li)))
        if sae_site == "post_ff_ln":
            handles.append(layer.post_feedforward_layernorm.register_forward_hook(_mk_sae(li)))
        else:
            handles.append(layer.mlp.register_forward_hook(_mk_sae(li)))

    pad_id = tok.pad_token_id
    with torch.no_grad():
        for b in tqdm(range(0, N_seq, args.bs), desc="[Phase 2B] Extracting 3x3x2 activations"):
            end_b = min(b + args.bs, N_seq)
            chunk = seqs_ids[b:end_b]
            T = max(len(s) for s in chunk)
            ids = torch.full((len(chunk), T), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(chunk), T), dtype=torch.long, device="cuda")
            for j, s in enumerate(chunk):
                ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                att[j, : len(s)] = 1

            buf_raw.clear()
            buf_mid.clear()
            buf_sae_in.clear()
            model.model(input_ids=ids, attention_mask=att, use_cache=False)

            for li, l_idx in enumerate(layers_9):
                hr = buf_raw[li].float()
                hm = buf_mid[li].float()
                enc_s = sae_encs[l_idx]
                pre = buf_sae_in[li].to(torch.bfloat16) @ enc_s["W_enc"] + enc_s["b_enc"]
                hs = (pre * (pre > enc_s["threshold"])).float()  # [B, T, 16384]

                for j in range(len(chunk)):
                    seq_idx = b + j
                    n_tok = len(chunk[j])
                    s0 = 1 if n_tok > 1 else 0

                    pm = torch.tensor(punct_masks[seq_idx], dtype=torch.bool, device="cuda")
                    span_mask = torch.zeros(n_tok, dtype=torch.bool, device="cuda")
                    span_mask[resp_starts[seq_idx] : n_tok] = True
                    nonpm = span_mask & (~pm)
                    if not nonpm.any():
                        nonpm = span_mask

                    whole_mask = torch.zeros(n_tok, dtype=torch.bool, device="cuda")
                    whole_mask[s0:n_tok] = True

                    for sel_name, m_tok in (("whole", whole_mask), ("punct", pm), ("nonpunct", nonpm)):
                        sub_r = hr[j, :n_tok][m_tok]
                        sub_m = hm[j, :n_tok][m_tok]
                        sub_s = hs[j, :n_tok][m_tok]

                        feats_raw[sel_name]["max"][seq_idx, li] = sub_r.max(dim=0).values.cpu().numpy()
                        feats_raw[sel_name]["mean"][seq_idx, li] = sub_r.mean(dim=0).cpu().numpy()

                        feats_nat[sel_name]["max"][seq_idx, li] = sub_m.max(dim=0).values.cpu().numpy()
                        feats_nat[sel_name]["mean"][seq_idx, li] = sub_m.mean(dim=0).cpu().numpy()

                        feats_sae[sel_name]["max"][seq_idx, li] = sub_s.max(dim=0).values.half().cpu().numpy()
                        feats_sae[sel_name]["mean"][seq_idx, li] = sub_s.mean(dim=0).half().cpu().numpy()

            buf_raw.clear()
            buf_mid.clear()
            buf_sae_in.clear()

    # Free SAE encoders from GPU before neutral-anchor pass
    del sae_encs
    C.cleanup_gpu()

    # Compute neutral anchor mean, per-neuron std (sigma_i for Phase 3A additive steering),
    # TRUE pre-norm final-residual RMS (input to model.model.norm), AND per-layer pre-post_ff_ln
    # mlp_out RMS (C1 fix for exact calibrated Gemma-2 RMSNorm DLA!).
    print(f"[Phase 2B] Computing neutral-anchor mean, sigma_i, pre-norm final RMS, and per-layer mlp_out RMS (n={len(neutral)})...", flush=True)
    anc_sum = np.zeros((L9, d_mlp), dtype=np.float64)
    anc_sq_sum = np.zeros((L9, d_mlp), dtype=np.float64)
    anc_tok_cnt = 0
    final_pre_norm_rms_vals = []
    final_post_norm_rms_vals = []
    mlp_out_rms_sums = np.zeros(L9, dtype=np.float64)
    mlp_out_rms_cnts = np.zeros(L9, dtype=np.int64)

    buf_pre_final_norm: Dict[str, torch.Tensor] = {}
    buf_pre_post_ff_ln: Dict[int, torch.Tensor] = {}

    def _hk_pre_final_norm(mod, inp):
        buf_pre_final_norm["x"] = inp[0].detach()

    rms_handles = [model.model.norm.register_forward_pre_hook(_hk_pre_final_norm)]
    for li, l_idx in enumerate(layers_9):
        def _mk_pre_ln(i):
            def _hk(mod, inp):
                buf_pre_post_ff_ln[i] = inp[0].detach()
            return _hk
        if hasattr(layers[l_idx], "post_feedforward_layernorm"):
            rms_handles.append(layers[l_idx].post_feedforward_layernorm.register_forward_pre_hook(_mk_pre_ln(li)))

    with torch.no_grad():
        for b in range(0, len(neutral), args.bs):
            chunk_n = neutral[b : b + args.bs]
            prompts_n = [C.format_gemma_prompt(tok, x["prompt"]) for x in chunk_n]
            enc = tok(prompts_n, return_tensors="pt", padding=True, truncation=True, max_length=256)
            buf_mid.clear()
            buf_pre_final_norm.clear()
            buf_pre_post_ff_ln.clear()
            out_h = model.model(
                input_ids=enc.input_ids.to("cuda"),
                attention_mask=enc.attention_mask.to("cuda"),
                use_cache=False,
            ).last_hidden_state.float()
            pre_h = buf_pre_final_norm["x"].float()
            att = enc.attention_mask.bool()
            for j in range(len(chunk_n)):
                n_tok = int(att[j].sum().item())
                s0 = 1 if n_tok > 1 else 0
                if n_tok <= s0:
                    continue
                n_eff = n_tok - s0
                anc_tok_cnt += n_eff
                for li in range(L9):
                    seg = buf_mid[li][j, s0:n_tok].float().cpu().numpy()  # [n_eff, d_mlp]
                    anc_sum[li] += seg.sum(axis=0)
                    anc_sq_sum[li] += (seg ** 2).sum(axis=0)
                    if li in buf_pre_post_ff_ln:
                        m_seg = buf_pre_post_ff_ln[li][j, s0:n_tok].float()
                        mlp_out_rms_sums[li] += float(torch.sqrt((m_seg ** 2).mean(dim=-1) + 1e-6).sum().item())
                        mlp_out_rms_cnts[li] += n_eff
                pre_seg = pre_h[j, s0:n_tok]
                post_seg = out_h[j, s0:n_tok]
                final_pre_norm_rms_vals.append(float(torch.sqrt((pre_seg ** 2).mean(dim=-1) + 1e-6).mean().item()))
                final_post_norm_rms_vals.append(float(torch.sqrt((post_seg ** 2).mean(dim=-1) + 1e-6).mean().item()))
            buf_raw.clear()
            buf_mid.clear()
            buf_sae_in.clear()
            buf_pre_final_norm.clear()
            buf_pre_post_ff_ln.clear()

    for rh in rms_handles:
        rh.remove()

    neutral_anchor_mean = (anc_sum / max(anc_tok_cnt, 1)).astype(np.float32)
    neutral_anchor_var = np.maximum(anc_sq_sum / max(anc_tok_cnt, 1) - (anc_sum / max(anc_tok_cnt, 1)) ** 2, 1e-8)
    neutral_anchor_std = np.sqrt(neutral_anchor_var).astype(np.float32)
    neutral_final_resid_rms = float(np.mean(final_pre_norm_rms_vals)) if final_pre_norm_rms_vals else 1.0
    neutral_final_post_norm_rms = float(np.mean(final_post_norm_rms_vals)) if final_post_norm_rms_vals else 1.0
    neutral_mlp_out_rms = np.array(
        [mlp_out_rms_sums[li] / max(int(mlp_out_rms_cnts[li]), 1) for li in range(L9)],
        dtype=np.float32,
    )
    print(
        f"  [RMS Audit] TRUE pre-norm final resid RMS = {neutral_final_resid_rms:.4f} "
        f"(vs post-norm last_hidden_state RMS = {neutral_final_post_norm_rms:.4f}) | "
        f"per-layer mlp_out RMS = {[round(float(x), 2) for x in neutral_mlp_out_rms]}",
        flush=True,
    )

    for h in handles:
        h.remove()
    del model
    C.cleanup_gpu()

    # Pair-aware 80/20 train/val split for probe validation AUROC (zero pair leakage)
    pair_ids = np.arange(N_pairs)
    tr_p, va_p = train_test_split(pair_ids, test_size=0.20, random_state=42)
    tr_idx = np.concatenate([2 * tr_p, 2 * tr_p + 1])
    va_idx = np.concatenate([2 * va_p, 2 * va_p + 1])

    scores_dict: Dict[str, np.ndarray] = {}
    probe_val_auroc: Dict[str, Dict[str, float]] = {}
    sparsity_audit: Dict[str, Dict] = {}

    def _fit_cell(basis_name: str, sel_name: str, pool_name: str, feat_mat: np.ndarray, is_sae: bool = False):
        D = feat_mat.shape[2]
        w_r1 = np.zeros((L9, D), dtype=np.float32)
        w_r2 = np.zeros((L9, D), dtype=np.float32)
        w_r1_dec = np.zeros((L9, d_model), dtype=np.float32) if is_sae else None
        w_r2_dec = np.zeros((L9, d_model), dtype=np.float32) if is_sae else None
        aucs_r1 = []
        aucs_r2 = []

        for li, l_idx in enumerate(layers_9):
            X_l = feat_mat[:, li].astype(np.float32)
            r1 = fit_converged_r1_lbfgs(X_l[tr_idx], y_labels[tr_idx], X_l[va_idx], y_labels[va_idx])
            w_r1[li] = r1["w_std"]
            aucs_r1.append(r1["val_auroc"])

            # R2 computed on train split for leak-free val AUROC, and on full discovery for final ranking
            d_tr = contrastive_cohen_d(X_l[tr_idx], y_labels[tr_idx])
            va_proj = X_l[va_idx] @ d_tr
            aucs_r2.append(float(roc_auc_score(y_labels[va_idx], va_proj)))
            w_r2[li] = contrastive_cohen_d(X_l, y_labels)

            if is_sae:
                w_r1_dec[li] = w_dec_cpu[l_idx].T @ w_r1[li]
                w_r2_dec[li] = w_dec_cpu[l_idx].T @ w_r2[li]

        k_r1 = f"{basis_name}__{sel_name}__{pool_name}__R1_lbfgs"
        k_r2 = f"{basis_name}__{sel_name}__{pool_name}__R2_cohend"
        scores_dict[k_r1] = w_r1
        scores_dict[k_r2] = w_r2
        probe_val_auroc[k_r1] = {str(l): round(a, 4) for l, a in zip(layers_9, aucs_r1)}
        probe_val_auroc[k_r2] = {str(l): round(a, 4) for l, a in zip(layers_9, aucs_r2)}
        sparsity_audit[k_r1] = C.compute_fixed_sparsity_audit(w_r1, layers_9, d_match=d_model, n_dim_draws=args.n_dim_draws)
        sparsity_audit[k_r2] = C.compute_fixed_sparsity_audit(w_r2, layers_9, d_match=d_model, n_dim_draws=args.n_dim_draws)

        if is_sae:
            kd_r1 = f"sae_decoded__{sel_name}__{pool_name}__R1_lbfgs"
            kd_r2 = f"sae_decoded__{sel_name}__{pool_name}__R2_cohend"
            scores_dict[kd_r1] = w_r1_dec
            scores_dict[kd_r2] = w_r2_dec
            sparsity_audit[kd_r1] = C.compute_fixed_sparsity_audit(w_r1_dec, layers_9, d_match=d_model, n_dim_draws=args.n_dim_draws)
            sparsity_audit[kd_r2] = C.compute_fixed_sparsity_audit(w_r2_dec, layers_9, d_match=d_model, n_dim_draws=args.n_dim_draws)

    # Fit complete 3x3x2 factorial (both max & mean pooling)
    print("[Phase 2B] Fitting complete 3 bases x 3 token selections x 2 poolings x 2 scoring rules...", flush=True)
    for sel_name in selections:
        for pool_name in poolings:
            _fit_cell("raw_residual", sel_name, pool_name, feats_raw[sel_name][pool_name], is_sae=False)
            _fit_cell("native_mlp", sel_name, pool_name, feats_nat[sel_name][pool_name], is_sae=False)
            _fit_cell("sae_latent", sel_name, pool_name, feats_sae[sel_name][pool_name], is_sae=True)

    # Critique 3 Optimizer Ablation: converged SGD (weight_decay=0 vs weight_decay=1e-2)
    print("[Phase 2B] Running Critique 3 SGD optimizer ablation (weight_decay=0 vs 1e-2)...", flush=True)
    optimizer_ablation = {}
    for label, fmat in [
        ("native_mlp__punct__max", feats_nat["punct"]["max"]),
        ("raw_residual__whole__max", feats_raw["whole"]["max"]),
    ]:
        for wd in (0.0, 1e-2):
            w_sgd = np.zeros((L9, fmat.shape[2]), dtype=np.float32)
            aucs = []
            for li in range(L9):
                res = fit_converged_r1_sgd(fmat[tr_idx, li], y_labels[tr_idx], fmat[va_idx, li], y_labels[va_idx], weight_decay=wd)
                w_sgd[li] = res["w_std"]
                aucs.append(res["val_auroc"])
            tag = f"{label}__R1_sgd_wd{wd}"
            optimizer_ablation[tag] = {
                "mean_val_auroc": round(float(np.mean(aucs)), 4),
                "sparsity": C.compute_fixed_sparsity_audit(w_sgd, layers_9, d_match=d_model, n_dim_draws=args.n_dim_draws),
            }

    # Critique 4 Label-Permutation Null (100 shuffled-pair runs on R2 Cohen's d across all 3 bases)
    print(f"[Phase 2C] Running {args.n_perm}-shuffle pair-preserving label-permutation null...", flush=True)
    permutation_nulls = {
        "native_mlp__punct__max__R2_cohend": run_label_permutation_null(
            feats_nat["punct"]["max"], y_labels, layers_9,
            sparsity_audit["native_mlp__punct__max__R2_cohend"], n_perm=args.n_perm, seed=101,
        ),
        "raw_residual__whole__max__R2_cohend": run_label_permutation_null(
            feats_raw["whole"]["max"], y_labels, layers_9,
            sparsity_audit["raw_residual__whole__max__R2_cohend"], n_perm=args.n_perm, seed=102,
        ),
        "sae_latent__whole__max__R2_cohend": run_label_permutation_null(
            feats_sae["whole"]["max"], y_labels, layers_9,
            sparsity_audit["sae_latent__whole__max__R2_cohend"], n_perm=args.n_perm, seed=103,
        ),
    }

    # Save full discovery payload (.pt) for Phases 3 & 4
    sfx = args.out_suffix or ""
    pt_path = args.results_dir / f"part2_discovery_v2{sfx}.pt"
    torch.save(
        {
            "model_id": C.GEMMA_MODEL_ID,
            "sae_hook_site": sae_site,
            "layers": layers_9,
            "d_model": d_model,
            "d_mlp": d_mlp,
            "d_sae": d_sae,
            "n_discovery_pairs": N_pairs,
            "strict_response_span": True,
            "neutral_anchor_mean": neutral_anchor_mean,
            "neutral_anchor_std": neutral_anchor_std,
            "neutral_final_resid_rms": neutral_final_resid_rms,
            "neutral_final_post_norm_rms": neutral_final_post_norm_rms,
            "neutral_mlp_out_rms": neutral_mlp_out_rms,
            "scores": scores_dict,
            "probe_val_auroc": probe_val_auroc,
            "sparsity_audit": sparsity_audit,
            "optimizer_ablation": optimizer_ablation,
            "permutation_nulls": permutation_nulls,
        },
        pt_path,
    )

    # Save compact JSON summary
    json_path = args.results_dir / f"part2_sparsity_audit_v2{sfx}.json"
    summary = {
        "model_id": C.GEMMA_MODEL_ID,
        "sae_hook_site": sae_site,
        "layers": layers_9,
        "n_discovery_pairs": N_pairs,
        "strict_response_span": True,
        "elapsed_seconds": round(time.time() - t0, 1),
        "neutral_final_resid_rms": round(neutral_final_resid_rms, 4),
        "neutral_final_post_norm_rms": round(neutral_final_post_norm_rms, 4),
        "neutral_mlp_out_rms": {str(l): round(float(neutral_mlp_out_rms[i]), 4) for i, l in enumerate(layers_9)},
        "probe_val_auroc": probe_val_auroc,
        "sparsity_audit": sparsity_audit,
        "optimizer_ablation": optimizer_ablation,
        "permutation_nulls": permutation_nulls,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Phase 2B/2C Key Factorial Summary (Max-Pooled, Per-Layer Mean & Dim-Matched d=2304) ===", flush=True)
    for cell in (
        "native_mlp__punct__max__R1_lbfgs",
        "native_mlp__punct__max__R2_cohend",
        "native_mlp__whole__max__R2_cohend",
        "native_mlp__nonpunct__max__R2_cohend",
        "raw_residual__whole__max__R1_lbfgs",
        "raw_residual__whole__max__R2_cohend",
        "sae_latent__whole__max__R1_lbfgs",
        "sae_latent__whole__max__R2_cohend",
        "sae_latent__punct__max__R2_cohend",
    ):
        sp = sparsity_audit[cell]
        lm = sp["layer_mean_ci"]
        dm = sp["dim_matched"]
        print(
            f"  {cell:38s} | layer_kurt={lm['kurtosis']['mean']:6.2f} (dm={dm['kurtosis']['mean']:6.2f}) | "
            f"gini={lm['gini']['mean']:.4f} | top1E={lm['top1_energy']['mean']:.3f} (dm={dm['top1_energy']['mean']:.3f})",
            flush=True,
        )
    print(f"Saved Phase 2 outputs -> {pt_path} & {json_path}", flush=True)


if __name__ == "__main__":
    main()

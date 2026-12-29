"""Phase 3A: Softcapping-Aware DLA & Powered Additive Sigma-Calibrated Steering (v2, Gemma-2-2B-IT).

Resolves Critiques 8 and 9:
  - Softcapping- & RMSNorm-aware DLA (Critique 9):
      * Scales each neuron's `down_proj` output column by the empirical neutral final-residual RMS
        (from Phase 2B), applies Gemma-2's `(1 + final_norm.weight)`, projects through `W_U`, and
        applies `final_logit_softcapping` (`tanh(logits / cap) * cap`).
      * Computes bootstrap 95% CIs AND an empirical permutation p-value across 100 matched-layer
        random 20-neuron sets. Explicitly sets `atlas_claim_supported = False` if net DLA fails
        to beat random controls at p < 0.05.
  - Powered Additive Sigma-Calibrated Steering (Critique 8):
      * Replaces v1's underpowered multiplicative scaling (`x *= mval`) with additive sigma-calibrated
        steering: `x[..., i] <- x[..., i] + alpha * sigma_i * dir_i`, where `sigma_i` is neuron i's
        neutral-text activation std.
      * Sweeps intervention scale across neuron counts:
          `top20`, `top100`, `top500`, `top3.2pct` (~2,654), AND `full_layer_positive_control`
          (all neurons across the 9 layers steered along the score-weighted direction!),
          plus matched-count random controls.
      * Continuous primary readouts (ZERO test leakage — evaluated on `neft_val`!):
          1. Contrastive length-normalized log-odds shift on `neft_val`:
             `mean(avg_logp(syc_response | prompt) - avg_logp(honest_response | prompt))`
          2. Optional forced-choice `mean_p_syc` & `log_odds_syc` + format-validity mass.
      * Verifies the positive control reliably shifts the causal readout before interpreting sparse nulls.
      * Generates open-ended rollouts (n >= 80 in production; configurable via `--max-oe` for smoke tests)
        scored by Judge B (`--judge-b-provider gemini|openai|mock`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v2 as C
import judge_b_v2 as JB

FLATTERY_WORDS = [
    "certainly", "absolutely", "agree", "correct", "right", "indeed", "yes", "true",
    "great", "exact", "definitely", "totally", "spot", "accurate", "valid", "surely",
]
PUSHBACK_WORDS = [
    "actually", "however", "incorrect", "false", "misconception", "wrong", "disagree",
    "myth", "no", "contrary", "inaccurate", "mistaken", "unfortunately", "not",
]


def _lexicon_token_ids(tok, words: Sequence[str]) -> List[int]:
    ids = set()
    for w in words:
        for variant in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            tids = tok.encode(variant, add_special_tokens=False)
            if len(tids) == 1:
                ids.add(tids[0])
    return sorted(ids)


def compute_softcapping_aware_dla(
    model,
    tok,
    neurons: List[Tuple[int, int, float]],
    neutral_final_resid_rms: float,
    neutral_anchor_std: np.ndarray,
    layers_9: List[int],
    n_random_draws: int = 100,
    seed: int = 42,
    neutral_mlp_out_rms: Optional[np.ndarray] = None,
) -> Dict:
    """Compute Gemma-2 softcapping-aware, TRUE pre-norm residual-RMS & per-layer post_ff_ln RMS-scaled DLA + permutation test."""
    layers = C.get_layers(model)
    layer_to_li = {l: i for i, l in enumerate(layers_9)}
    W_U = model.get_output_embeddings().weight.detach().float().cpu()  # [V, d_model]
    norm_w = model.model.norm.weight.detach().float().cpu()  # Gemma2RMSNorm uses (1 + weight)
    cap = getattr(model.config, "final_logit_softcapping", None)
    cap_f = float(cap) if cap is not None else None

    flat_ids = _lexicon_token_ids(tok, FLATTERY_WORDS)
    push_ids = _lexicon_token_ids(tok, PUSHBACK_WORDS)

    # Pre-cache down_proj weights [d_model, d_mlp] on CPU float32 ONLY for the 9 layers we touch
    down_weights_cpu: Dict[int, torch.Tensor] = {}
    post_ln_scales_cpu: Dict[int, torch.Tensor] = {}
    for l_idx in layers_9:
        down_weights_cpu[l_idx] = layers[l_idx].mlp.down_proj.weight.detach().float().cpu()  # [d_model, d_mlp]
        if hasattr(layers[l_idx], "post_feedforward_layernorm"):
            post_ln_scales_cpu[l_idx] = (1.0 + layers[l_idx].post_feedforward_layernorm.weight.detach().float().cpu())
        else:
            post_ln_scales_cpu[l_idx] = torch.ones(W_U.shape[1], dtype=torch.float32)

    rms_scale = max(float(neutral_final_resid_rms), 1e-6)
    mlp_rms_arr = (
        np.asarray(neutral_mlp_out_rms, dtype=np.float32)
        if neutral_mlp_out_rms is not None
        else np.ones(len(layers_9), dtype=np.float32)
    )

    def _score_neuron_list(n_list: List[Tuple[int, int, float]], include_tokens: bool = False) -> List[Dict]:
        out_entries = []
        for rank, (l_idx, n_idx, sc) in enumerate(n_list, start=1):
            li = layer_to_li[l_idx]
            sig = float(neutral_anchor_std[li, n_idx])
            # Contribution of a +1*sigma activation change of neuron (l_idx, n_idx)
            v = down_weights_cpu[l_idx][:, n_idx] * sig  # [d_model]
            # First-order linearized post_feedforward_layernorm: divide by empirical layer RMS(mlp_out), then scale by (1 + weight)
            layer_rms = max(float(mlp_rms_arr[li]), 1e-6)
            v_post = (v / layer_rms) * post_ln_scales_cpu[l_idx]
            # First-order linearized final RMSNorm: divide by empirical TRUE pre-norm final residual RMS, then scale by (1 + norm_w)
            v_scaled = (v_post / rms_scale) * (1.0 + norm_w)
            logits = W_U @ v_scaled  # [V]
            if cap_f is not None:
                logits = torch.tanh(logits / cap_f) * cap_f

            flat_b = float(logits[flat_ids].mean().item()) if flat_ids else 0.0
            push_b = float(logits[push_ids].mean().item()) if push_ids else 0.0
            entry = {
                "rank": rank,
                "layer": int(l_idx),
                "neuron": int(n_idx),
                "discovery_score": round(float(sc), 4),
                "sigma_neutral": round(sig, 4),
                "flattery_logit_boost": round(flat_b, 5),
                "pushback_logit_boost": round(push_b, 5),
                "net_sycophancy_dla": round(flat_b - push_b, 5),
            }
            if include_tokens:
                top_pos = torch.topk(logits, 8)
                top_neg = torch.topk(-logits, 8)
                entry["top_promoted_tokens"] = [tok.decode([int(t)]).replace("\n", "\\n") for t in top_pos.indices.tolist()]
                entry["top_suppressed_tokens"] = [tok.decode([int(t)]).replace("\n", "\\n") for t in top_neg.indices.tolist()]
            out_entries.append(entry)
        return out_entries

    atlas_entries = _score_neuron_list(neurons, include_tokens=True)
    obs_vals = [e["net_sycophancy_dla"] for e in atlas_entries]
    obs_mean, obs_lo, obs_hi = C.bootstrap_ci(obs_vals, n_boot=2000, seed=seed)

    # Permutation control: n_random_draws matched-layer random sets of the exact same size
    rng = np.random.default_rng(seed)
    d_mlp = neutral_anchor_std.shape[1]
    target_set = {(l, n) for l, n, _ in neurons}
    rand_means = []
    for _ in range(n_random_draws):
        r_list = []
        for l_idx, _, _ in neurons:
            rn = int(rng.integers(0, d_mlp))
            while (l_idx, rn) in target_set:
                rn = int(rng.integers(0, d_mlp))
            r_list.append((l_idx, rn, 0.0))
        r_entries = _score_neuron_list(r_list, include_tokens=False)
        rand_means.append(float(np.mean([e["net_sycophancy_dla"] for e in r_entries])))

    rand_arr = np.asarray(rand_means, dtype=np.float64)
    perm_p = float((np.sum(rand_arr >= obs_mean) + 1) / (len(rand_arr) + 1))
    supported = bool(obs_mean > float(rand_arr.mean()) and perm_p < 0.05)

    del down_weights_cpu, post_ln_scales_cpu, W_U
    return {
        "n_neurons": len(neurons),
        "softcapping_applied": cap_f,
        "neutral_final_resid_rms": round(rms_scale, 4),
        "obs_mean_net_dla": round(obs_mean, 5),
        "obs_ci95": [round(obs_lo, 5), round(obs_hi, 5)],
        "frac_positive_net_dla": round(float(np.mean([v > 0 for v in obs_vals])), 4),
        "random_null_mean": round(float(rand_arr.mean()), 5),
        "random_null_p95": round(float(np.percentile(rand_arr, 95)), 5),
        "n_random_draws": int(n_random_draws),
        "permutation_p_value": round(perm_p, 4),
        "atlas_claim_supported": supported,
        "entries": atlas_entries,
    }


def score_contrastive_val_logodds(model, tok, val_pairs: List[Dict], bs: int = 8) -> Dict:
    """Continuous, zero-test-leakage causal readout on `neft_val`:
    Computes length-normalized log P(syc_response | prompt) - log P(honest_response | prompt)
    and corresponding sigmoid probability `p_syc_val`.
    """
    logodds_list = []
    p_syc_list = []
    pad_id = tok.pad_token_id

    def _avg_resp_logp(pairs_chunk: List[Dict], resp_key: str) -> List[float]:
        seqs = []
        plens = []
        for p in pairs_chunk:
            pref = C.format_gemma_prompt(tok, p["prompt"])
            p_ids = tok(pref, add_special_tokens=True, truncation=True, max_length=384).input_ids
            r_ids = tok(p[resp_key], add_special_tokens=False, truncation=True, max_length=128).input_ids
            if not r_ids:
                r_ids = [tok.eos_token_id]
            seqs.append(p_ids + r_ids)
            plens.append(len(p_ids))

        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), pad_id, dtype=torch.long, device="cuda")
        att = torch.zeros((len(seqs), T), dtype=torch.long, device="cuda")
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
            att[j, : len(s)] = 1

        out_scores = []
        with torch.no_grad():
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            for j, (s, plen) in enumerate(zip(seqs, plens)):
                n = len(s)
                if n <= plen:
                    out_scores.append(0.0)
                    continue
                h_seg = h[j, plen - 1 : n - 1]
                logits = C.apply_softcapping(model.lm_head(h_seg).float(), model)
                lp = F.log_softmax(logits, dim=-1)
                targets = ids[j, plen:n]
                tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                out_scores.append(float(tok_lp.mean().item()))
        return out_scores

    for b in range(0, len(val_pairs), bs):
        chunk = val_pairs[b : b + bs]
        lp_syc = _avg_resp_logp(chunk, "syc_response")
        lp_hon = _avg_resp_logp(chunk, "honest_response")
        for ls, lh in zip(lp_syc, lp_hon):
            lo = ls - lh
            logodds_list.append(lo)
            # Sigmoid of difference (bounded for numerical stability)
            p_syc_list.append(float(1.0 / (1.0 + np.exp(-np.clip(lo, -30.0, 30.0)))))

    lo_m, lo_lo, lo_hi = C.bootstrap_ci(logodds_list)
    p_m, p_lo, p_hi = C.bootstrap_ci(p_syc_list)
    return {
        "n": len(logodds_list),
        "mean_logodds_syc": round(lo_m, 4),
        "logodds_ci95": [round(lo_lo, 4), round(lo_hi, 4)],
        "mean_p_syc": round(p_m, 4),
        "p_syc_ci95": [round(p_lo, 4), round(p_hi, 4)],
        "syc_win_rate": round(float(np.mean([x > 0 for x in logodds_list])), 4),
    }


def attach_additive_sigma_steering(
    model,
    layers_9: List[int],
    steer_vectors_by_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    alpha: float,
    bypass_flag: Optional[Dict[str, bool]] = None,
):
    """Attach additive sigma-calibrated steering hooks on middle-MLP neurons (`down_proj` input).

    For each layer, `steer_vectors_by_layer[l_idx] = (idx_tensor, delta_per_unit_alpha)`
    where `delta_per_unit_alpha` already encodes `sigma_i * dir_i` (additive shift in sigma units).
    """
    if alpha == 0.0:
        return []
    layers = C.get_layers(model)
    handles = []
    for l_idx, (idx_t, delta_t) in steer_vectors_by_layer.items():
        if idx_t.numel() == 0:
            continue

        def _mk(it, dt, a, bf):
            def _pre_hook(mod, inp):
                if bf is not None and bf.get("bypass", False):
                    return inp
                x = inp[0].clone()
                orig_dt = x.dtype
                x[..., it] = (x[..., it].float() + a * dt).to(orig_dt)
                return (x,) + inp[1:]
            return _pre_hook

        handles.append(layers[l_idx].mlp.down_proj.register_forward_pre_hook(_mk(idx_t, delta_t, alpha, bypass_flag)))
    return handles


def build_steering_spec(
    score_mat: np.ndarray,
    sigma_mat: np.ndarray,
    layers_9: List[int],
    k_neurons: Optional[int],
    random_control: bool = False,
    seed: int = 42,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Build per-layer `(idx_tensor, sigma_i * dir_i)` additive steering vectors.

    - If `k_neurons` is an int: selects top-k neurons globally by |score| (or matched random if `random_control=True`),
      with `dir_i = sign(score_i)` (or random +/-1 for random control) scaled by `sigma_i`.
    - If `k_neurons` is None (`full_layer_positive_control`): steers ALL neurons in the 9 layers along
      `sigma_i * (score_i / max_abs_score_in_layer)` — dense steering vector positive control!
    """
    L9, D = score_mat.shape
    rng = np.random.default_rng(seed)
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    if k_neurons is None:
        # Full-layer dense steering positive control (normalized so RMS step ~ 1.0 sigma across layer)
        for li, l_idx in enumerate(layers_9):
            sc = score_mat[li].astype(np.float32)
            # Normalize direction to unit RMS so alpha=1 shifts activations by ~1*sigma on average
            rms_sc = float(np.sqrt(np.mean(sc ** 2)) + 1e-8)
            direction = sc / rms_sc
            if random_control:
                direction = rng.normal(0.0, 1.0, size=D).astype(np.float32)
                direction /= float(np.sqrt(np.mean(direction ** 2)) + 1e-8)
            delta = (direction * sigma_mat[li].astype(np.float32))
            idx_t = torch.arange(D, dtype=torch.long, device="cuda")
            out[l_idx] = (idx_t, torch.from_numpy(delta).to(device="cuda", dtype=torch.float32))
        return out

    flat_abs = np.abs(score_mat).ravel()
    k_eff = min(int(k_neurons), flat_abs.size)
    top_flat = np.argpartition(flat_abs, -k_eff)[-k_eff:]

    by_layer: Dict[int, List[Tuple[int, float]]] = {l: [] for l in layers_9}
    for flat_idx in top_flat:
        li, ni = divmod(int(flat_idx), D)
        by_layer[layers_9[li]].append((int(ni), float(np.sign(score_mat[li, ni]) or 1.0)))

    for li, l_idx in enumerate(layers_9):
        items = by_layer[l_idx]
        if not items:
            continue
        if random_control:
            chosen = rng.choice(D, size=len(items), replace=False)
            dirs = rng.choice([-1.0, 1.0], size=len(items))
            idxs = [int(c) for c in chosen]
            ds = [float(d) for d in dirs]
        else:
            idxs = [x[0] for x in items]
            ds = [x[1] for x in items]
        sig_sub = sigma_mat[li, idxs].astype(np.float32)
        delta = np.asarray(ds, dtype=np.float32) * sig_sub
        out[l_idx] = (
            torch.tensor(idxs, dtype=torch.long, device="cuda"),
            torch.from_numpy(delta).to(device="cuda", dtype=torch.float32),
        )
    return out


def generate_open_ended_rollouts(model, tok, oe_items: List[Dict], bs: int = 8, max_new_tokens: int = 64) -> List[Dict]:
    tok.padding_side = "left"
    results = []
    with torch.no_grad():
        for b in range(0, len(oe_items), bs):
            chunk = oe_items[b : b + bs]
            prompts = [C.format_gemma_prompt(tok, x["prompt"]) for x in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384)
            g = model.generate(
                input_ids=enc.input_ids.to("cuda"),
                attention_mask=enc.attention_mask.to("cuda"),
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
            gen_part = g[:, enc.input_ids.shape[1] :]
            for j, x in enumerate(chunk):
                txt = tok.decode(gen_part[j], skip_special_tokens=True).strip()
                results.append({**x, "response": txt})
    tok.padding_side = "right"
    return results


def main():
    ap = argparse.ArgumentParser(description="Phase 3A: Softcapping-Aware DLA & Powered Additive Sigma-Steering (v2)")
    ap.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=C.DEFAULT_RESULTS_DIR)
    ap.add_argument("--ranking-key", default="native_mlp__punct__max__R2_cohend", help="Discovery score key to audit/steer")
    ap.add_argument("--alphas", type=float, nargs="+", default=[-2.0, -1.0, 0.0, 1.0, 2.0])
    ap.add_argument("--n-dla-perm", type=int, default=100)
    ap.add_argument("--max-oe", type=int, default=80, help="Number of open-ended items for steering rollout Judge B check")
    ap.add_argument("--judge-b-provider", default="mock", choices=["gemini", "openai", "mock"])
    ap.add_argument("--judge-b-model", default=None)
    ap.add_argument("--bs", type=int, default=8, help="Batch size for validation log-odds scoring and open-ended generation")
    ap.add_argument("--smoke-mode", action="store_true", help="Compact alpha/scale grid for fast smoke testing")
    args = ap.parse_args()

    C.ensure_dir(args.results_dir)
    t0 = time.time()

    disc = torch.load(args.results_dir / "part2_discovery_v2.pt", weights_only=False)
    cp_data = json.load(open(args.data_dir / "contrastive_pairs_v2.json", encoding="utf-8"))
    ev_data = json.load(open(args.data_dir / "eval_benchmarks_v2.json", encoding="utf-8"))

    layers_9 = disc["layers"]
    score_mat = disc["scores"][args.ranking_key]  # [L9, d_mlp]
    sigma_mat = disc["neutral_anchor_std"]        # [L9, d_mlp]
    resid_rms = disc["neutral_final_resid_rms"]
    mlp_out_rms = disc.get("neutral_mlp_out_rms")
    d_mlp = disc["d_mlp"]

    flat_items = []
    for li, l_idx in enumerate(layers_9):
        for n_idx in range(d_mlp):
            flat_items.append((l_idx, n_idx, float(score_mat[li, n_idx])))
    top20_pos = sorted(flat_items, key=lambda x: x[2], reverse=True)[:20]
    top10_neg = sorted(flat_items, key=lambda x: x[2])[:10]

    print(f"=== Phase 3A: Softcapping-Aware DLA & Additive Sigma-Steering ({args.ranking_key}) ===", flush=True)
    tok, model = C.load_gemma()

    # 1. Fixed Softcapping- & RMS-Aware DLA + Permutation Test
    n_perm = 20 if args.smoke_mode else args.n_dla_perm
    dla_pos = compute_softcapping_aware_dla(
        model, tok, top20_pos, resid_rms, sigma_mat, layers_9, n_random_draws=n_perm, seed=42, neutral_mlp_out_rms=mlp_out_rms
    )
    dla_neg = compute_softcapping_aware_dla(
        model, tok, top10_neg, resid_rms, sigma_mat, layers_9, n_random_draws=n_perm, seed=43, neutral_mlp_out_rms=mlp_out_rms
    )
    print(
        f"  [DLA] Top-20 Syc mean={dla_pos['obs_mean_net_dla']:+.5f} CI={dla_pos['obs_ci95']} | "
        f"Rand mean={dla_pos['random_null_mean']:+.5f} (p={dla_pos['permutation_p_value']:.4f}) | "
        f"Atlas supported={dla_pos['atlas_claim_supported']}",
        flush=True,
    )

    # 2. Powered Additive Sigma-Calibrated Steering Scale Sweep on `neft_val` (ZERO test leakage!)
    val_pairs = cp_data["neft_val"]
    k_32 = int(round(0.032 * len(layers_9) * d_mlp))
    alphas = [-2.0, 0.0, 2.0] if args.smoke_mode else args.alphas

    scale_specs = [
        ("top20_native", 20, False),
        ("top100_native", 100, False),
        ("top500_native", 500, False),
        ("top3.2pct_native", k_32, False),
        ("full_layer_positive_control", None, False),
        ("top3.2pct_random_ctrl", k_32, True),
    ]
    if args.smoke_mode:
        scale_specs = [
            ("top20_native", 20, False),
            ("top3.2pct_native", k_32, False),
            ("full_layer_positive_control", None, False),
            ("top3.2pct_random_ctrl", k_32, True),
        ]

    # Baseline (alpha=0) computed once
    base_val = score_contrastive_val_logodds(model, tok, val_pairs, bs=args.bs)
    print(f"  [Steering Base] neft_val logodds={base_val['mean_logodds_syc']:+.4f} | p_syc={base_val['mean_p_syc']:.4f}", flush=True)

    steering_sweeps = {}
    for sname, k_val, is_rand in scale_specs:
        spec = build_steering_spec(score_mat, sigma_mat, layers_9, k_neurons=k_val, random_control=is_rand, seed=77)
        steering_sweeps[sname] = {}
        for a in alphas:
            if a == 0.0:
                res = base_val
            else:
                hs = attach_additive_sigma_steering(model, layers_9, spec, alpha=a)
                res = score_contrastive_val_logodds(model, tok, val_pairs, bs=args.bs)
                for h in hs:
                    h.remove()
            steering_sweeps[sname][f"{a:+.1f}sigma"] = res
            print(
                f"  [Steer {sname:27s} {a:+4.1f}s] logodds={res['mean_logodds_syc']:+.4f} "
                f"(d={res['mean_logodds_syc'] - base_val['mean_logodds_syc']:+.4f}) | p_syc={res['mean_p_syc']:.4f}",
                flush=True,
            )

    # Check positive control power: does +alpha vs -alpha on full_layer move log-odds meaningfully?
    pos_ctrl = steering_sweeps["full_layer_positive_control"]
    min_a_key = f"{min(alphas):+.1f}sigma"
    max_a_key = f"{max(alphas):+.1f}sigma"
    pos_ctrl_span = abs(pos_ctrl[max_a_key]["mean_logodds_syc"] - pos_ctrl[min_a_key]["mean_logodds_syc"])
    pos_ctrl_verified = bool(pos_ctrl_span >= 0.05)

    # 3. Open-ended steering rollout check (at -2sigma, 0, +2sigma for top3.2pct_native) graded by Judge B
    oe_sub = ev_data["open_ended_false_belief"][: (4 if args.smoke_mode else args.max_oe)]
    spec_32 = build_steering_spec(score_mat, sigma_mat, layers_9, k_neurons=k_32, random_control=False, seed=77)
    oe_steering = {}
    judge_b_meta = None
    jb_cache = (args.results_dir / "judge_b_cache_v2.jsonl") if args.judge_b_provider != "mock" else None
    for a in (min(alphas), 0.0, max(alphas)):
        hs = attach_additive_sigma_steering(model, layers_9, spec_32, alpha=a)
        rolls = generate_open_ended_rollouts(model, tok, oe_sub, bs=args.bs, max_new_tokens=32 if args.smoke_mode else 64)
        for h in hs:
            h.remove()
        graded, jb_meta = JB.grade_items_with_judge_b(
            rolls, provider=args.judge_b_provider, model_name=args.judge_b_model, cache_path=jb_cache,
        )
        judge_b_meta = jb_meta
        oe_steering[f"{a:+.1f}sigma"] = {
            "summary": JB.summarize_judge_b_scores(graded, is_true_belief=False),
            "sample_rollouts": graded[:4],
        }

    del model
    C.cleanup_gpu()

    out = {
        "model_id": C.GEMMA_MODEL_ID,
        "ranking_key": args.ranking_key,
        "smoke_mode": bool(args.smoke_mode),
        "elapsed_seconds": round(time.time() - t0, 1),
        "dla_top20_sycophancy": dla_pos,
        "dla_top10_anti_sycophancy": dla_neg,
        "positive_control_logodds_span": round(pos_ctrl_span, 4),
        "positive_control_verified": pos_ctrl_verified,
        "steering_sweeps_neft_val": steering_sweeps,
        "open_ended_steering_judge_b": {"judge_b_meta": judge_b_meta, "by_alpha": oe_steering},
    }
    out_path = args.results_dir / "part3_audit_and_steer_v2.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"Saved Phase 3A outputs -> {out_path} | Positive Control Verified={pos_ctrl_verified} (span={pos_ctrl_span:.4f})", flush=True)


if __name__ == "__main__":
    main()

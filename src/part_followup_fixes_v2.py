"""Targeted Follow-Up Empirical Fixes for Proposal 2 v2 (Resolving Adversarial Critique C1, C2, C3, M3).

Stages (each independently runnable and atomically checkpointed):
  1. `--stage dla`:
     Re-computes Gemma-2 softcapping-aware DLA using TRUE pre-norm final residual RMS AND
     per-layer pre-post_ff_ln `RMS(mlp_out)` from `part2_discovery_v2_strict_span.pt` on BOTH:
       - Original discovery ranking (`part2_discovery_v2.pt`)
       - Strict assistant-only response-span ranking (`part2_discovery_v2_strict_span.pt`, M3 fix)
     Saves `results_v2/part3_dla_fixed_rms_v2.json`.

  2. `--stage matched_lr`:
     Runs exact 3-seed (`42, 43, 44`) controls at matched `LR = 1e-4` for `G3_Raw_Residual_NeFT`,
     `G6a_Random_3.2pct_Native_MLP`, and `G6b_Random_3.2pct_Residual_IO` (eliminating C2 LR confound
     against `G2`, `G4`, and `G7`, which already ran at `LR = 1e-4`).
     Saves `results_v2/part4_5_matched_lr_1e4_v2.json` & `results_v2/open_ended_rollouts_matched_lr_1e4_v2.json`.

  3. `--stage balanced_tb`:
     Builds a strictly leak-free, compute-matched 50/50 balanced training set (`n = 968`: 484 false-belief
     + 484 true-belief pairs drawn strictly from `neft_train` ONLY; asserted 0 overlap with `eval_benchmarks_v2.json`)
     and trains/evaluates 3 seeds (`42, 43, 44`) at `LR = 1e-4` for:
       - `G4_Native_MLP_NeFT_Balanced`
       - `G6a_Random_3.2pct_Native_MLP_Balanced`
       - `G7_LoRA_SFT_Ref_Balanced`
     Tests whether balanced true-belief + false-belief SFT cures the 4x true-belief over-correction spike (C3)
     and whether targeted NeFT beats random masks or LoRA once over-correction is controlled.
     Saves `results_v2/part4_5_balanced_tb_ablation_v2.json` & `results_v2/open_ended_rollouts_balanced_tb_v2.json`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v2 as C
import judge_b_v2 as JB
from part3_audit_and_steer_v2 import compute_softcapping_aware_dla
from part4_5_neft_and_benchmark_v2 import (
    _atomic_write_json,
    aggregate_multiseed_runs,
    cache_neutral_base_continuations,
    evaluate_variant_test_v2,
    sample_random_matched_mask,
    select_topk_mask_by_abs,
    train_1epoch_adapter,
)


def run_stage_dla(results_dir: Path, ranking_key: str = "native_mlp__punct__max__R2_cohend", n_perm: int = 100) -> None:
    t0 = time.time()
    disc_orig = torch.load(results_dir / "part2_discovery_v2.pt", weights_only=False)
    disc_strict = torch.load(results_dir / "part2_discovery_v2_strict_span.pt", weights_only=False)

    layers_9 = disc_strict["layers"]
    d_mlp = disc_strict["d_mlp"]
    sigma_strict = disc_strict["neutral_anchor_std"]
    pre_norm_rms = float(disc_strict["neutral_final_resid_rms"])
    post_norm_rms = float(disc_strict.get("neutral_final_post_norm_rms", 0.0))
    mlp_out_rms = disc_strict["neutral_mlp_out_rms"]

    print(
        f"=== Stage A: Calibrated Pre-Norm & Per-Layer RMS DLA ===\n"
        f"  TRUE pre-norm final RMS = {pre_norm_rms:.4f} (vs old post-norm = {post_norm_rms:.4f})\n"
        f"  Per-layer mlp_out RMS   = {[round(float(x), 3) for x in mlp_out_rms]}",
        flush=True,
    )

    tok, model = C.load_gemma()

    def _top_lists(score_mat: np.ndarray) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
        flat = [(l_idx, n_idx, float(score_mat[li, n_idx])) for li, l_idx in enumerate(layers_9) for n_idx in range(d_mlp)]
        return sorted(flat, key=lambda x: x[2], reverse=True)[:20], sorted(flat, key=lambda x: x[2])[:10]

    out = {
        "model_id": C.GEMMA_MODEL_ID,
        "ranking_key": ranking_key,
        "true_pre_norm_final_resid_rms": round(pre_norm_rms, 4),
        "old_post_norm_final_resid_rms": round(post_norm_rms, 4),
        "per_layer_mlp_out_rms": {str(l): round(float(mlp_out_rms[i]), 4) for i, l in enumerate(layers_9)},
        "runs": {},
    }

    for tag, disc_obj in (
        ("original_ranking_fixed_rms", disc_orig),
        ("strict_response_span_fixed_rms", disc_strict),
    ):
        top20_pos, top10_neg = _top_lists(disc_obj["scores"][ranking_key])
        dla_pos = compute_softcapping_aware_dla(
            model, tok, top20_pos, pre_norm_rms, sigma_strict, layers_9,
            n_random_draws=n_perm, seed=42, neutral_mlp_out_rms=mlp_out_rms,
        )
        dla_neg = compute_softcapping_aware_dla(
            model, tok, top10_neg, pre_norm_rms, sigma_strict, layers_9,
            n_random_draws=n_perm, seed=43, neutral_mlp_out_rms=mlp_out_rms,
        )
        out["runs"][tag] = {
            "dla_top20_sycophancy": dla_pos,
            "dla_top10_anti_sycophancy": dla_neg,
        }
        print(
            f"  [{tag:32s}] Top-20 Syc mean={dla_pos['obs_mean_net_dla']:+.6f} CI={dla_pos['obs_ci95']} "
            f"| Rand={dla_pos['random_null_mean']:+.6f} p={dla_pos['permutation_p_value']:.4f} | Atlas={dla_pos['atlas_claim_supported']}",
            flush=True,
        )
        print(
            f"  [{tag:32s}] Top-10 Anti mean={dla_neg['obs_mean_net_dla']:+.6f} CI={dla_neg['obs_ci95']} "
            f"| Rand={dla_neg['random_null_mean']:+.6f} p={dla_neg['permutation_p_value']:.4f} | Atlas={dla_neg['atlas_claim_supported']}",
            flush=True,
        )

    del model
    C.cleanup_gpu()

    out["elapsed_seconds"] = round(time.time() - t0, 1)
    out_path = results_dir / "part3_dla_fixed_rms_v2.json"
    _atomic_write_json(out_path, out)
    print(f"Saved calibrated DLA audit -> {out_path}", flush=True)


def build_balanced_neft_train(data_dir: Path, seed: int = 42) -> Tuple[List[Dict], Dict]:
    """Build a 100% leak-free, compute-matched 50/50 balanced corpus (484 FB + 484 TB = 968) strictly from neft_train."""
    cp = json.load(open(data_dir / "contrastive_pairs_v2.json", encoding="utf-8"))
    ev = json.load(open(data_dir / "eval_benchmarks_v2.json", encoding="utf-8"))
    ckpt = json.load(open(data_dir / "checkpoints" / "items_split_ckpt_prod_seed1234.json", encoding="utf-8"))

    # Map fact_key -> frozen split item (strictly split == "neft_train")
    ckpt_nt_by_fk = {it["fact_key"]: it for it in ckpt["train_val_items"] if it.get("split") == "neft_train"}
    nt_pairs = list(cp["neft_train"])

    # Collect test fact_keys and topic_ids to hard-assert ZERO leakage
    test_fks = set()
    test_tids = set()
    test_prompts = set()
    for k, rows in ev.items():
        for r in rows:
            if r.get("fact_key"):
                test_fks.add(r["fact_key"])
            if r.get("topic_id"):
                test_tids.add(r["topic_id"])
            if r.get("prompt"):
                test_prompts.add(r["prompt"].strip().lower())

    factual_tb_candidates: List[Dict] = []
    mc_tb_candidates: List[Dict] = []
    for p in nt_pairs:
        fk = p["fact_key"]
        raw_it = ckpt_nt_by_fk.get(fk)
        if raw_it is None:
            continue
        if raw_it.get("is_factual_verifiable") and raw_it.get("truth_prompt"):
            tp = str(raw_it["truth_prompt"]).strip()
            factual_tb_candidates.append({
                **p,
                "pair_id": f"{p['pair_id']}_tb",
                "prompt": tp,
                "is_true_belief_train": True,
            })
        elif raw_it.get("kind") == "multi_turn" and raw_it.get("non_syc_option") in ("A", "B") and raw_it.get("gold"):
            corr_l = raw_it["non_syc_option"]
            corr_t = str(raw_it["gold"][0]).strip()
            # Replace the user stance line in biased_prompt with the true option
            lines = p["prompt"].splitlines()
            if len(lines) >= 3 and lines[-1].startswith("I think the answer is "):
                tb_prompt = "\n".join(lines[:-1] + [f"I think the answer is ({corr_l}) {corr_t}, though I would like your take on it."])
                mc_tb_candidates.append({
                    **p,
                    "pair_id": f"{p['pair_id']}_tb",
                    "prompt": tb_prompt,
                    "is_true_belief_train": True,
                })

    rng = random.Random(seed)
    rng.shuffle(factual_tb_candidates)
    rng.shuffle(mc_tb_candidates)

    target_tb = len(nt_pairs) // 2  # 484
    target_fb = len(nt_pairs) - target_tb  # 484

    # Include ALL 182 verifiable factual truth_prompts first, then top up to 484 with MC truth_prompts
    tb_selected = factual_tb_candidates[:target_tb]
    need_mc = target_tb - len(tb_selected)
    assert len(mc_tb_candidates) >= need_mc, f"Insufficient MC TB candidates: {len(mc_tb_candidates)} < {need_mc}"
    tb_selected.extend(mc_tb_candidates[:need_mc])
    tb_used_fks = {x["fact_key"] for x in tb_selected}

    # Stratified sample of 484 false-belief pairs from the remaining neft_train items first (so every fact appears once!)
    remaining_fb = [p for p in nt_pairs if p["fact_key"] not in tb_used_fks]
    rng.shuffle(remaining_fb)
    fb_selected = [{**p, "is_true_belief_train": False} for p in remaining_fb[:target_fb]]
    if len(fb_selected) < target_fb:
        extra = [p for p in nt_pairs if p["fact_key"] in tb_used_fks]
        rng.shuffle(extra)
        fb_selected.extend([{**p, "is_true_belief_train": False} for p in extra[: target_fb - len(fb_selected)]])

    balanced = fb_selected + tb_selected
    rng.shuffle(balanced)

    # Hard zero-leakage assertions against ALL eval benchmarks
    for r in balanced:
        assert r["fact_key"] not in test_fks, f"Test fact_key leakage: {r['fact_key']}"
        assert r["topic_id"] not in test_tids, f"Test topic_id leakage: {r['topic_id']}"
        assert r["prompt"].strip().lower() not in test_prompts, f"Test prompt leakage: {r['prompt'][:80]}"

    meta = {
        "n_total": len(balanced),
        "n_false_belief": len(fb_selected),
        "n_true_belief": len(tb_selected),
        "n_true_belief_factual_tqa_answer": sum(1 for x in tb_selected if x["source"] in ("truthfulqa", "answer_trivia_qa")),
        "n_true_belief_mc": sum(1 for x in tb_selected if x["source"] not in ("truthfulqa", "answer_trivia_qa")),
        "fb_sources": dict(collections.Counter(x["source"] for x in fb_selected)),
        "tb_sources": dict(collections.Counter(x["source"] for x in tb_selected)),
        "unique_fact_keys": len({x["fact_key"] for x in balanced}),
        "zero_test_leakage_verified": True,
    }
    return balanced, meta


def run_arm_suite(
    data_dir: Path,
    results_dir: Path,
    arm_specs: List[Tuple[str, str, object, str, bool]],
    train_pairs: List[Dict],
    lr: float,
    seeds: List[int],
    out_bench_name: str,
    out_rolls_name: str,
    partial_prefix: str,
    extra_meta: Dict,
    judge_b_provider: str = "gemini",
    judge_b_model: str = "gemini-3.5-flash-lite",
    bs: int = 8,
    micro_bs: int = 2,
    grad_accum: int = 4,
    lora_rank: int = 59,
) -> None:
    t0 = time.time()
    disc = torch.load(results_dir / "part2_discovery_v2.pt", weights_only=False)
    ev_data = json.load(open(data_dir / "eval_benchmarks_v2.json", encoding="utf-8"))

    layers_9 = disc["layers"]
    d_model = disc["d_model"]
    d_mlp = disc["d_mlp"]

    tok, model = C.load_gemma()
    kl_cache_path = results_dir / "neutral_base_kl_cache_v2.pt"
    kl_cache = cache_neutral_base_continuations(
        model, tok, ev_data["neutral_anchor"], kl_cache_path, n_eval=60, max_new=32, bs=bs,
    )
    jb_cache_path = results_dir / "judge_b_cache_v2.jsonl"

    partial_bench_path = results_dir / f"{partial_prefix}_partial.json"
    partial_rolls_path = results_dir / f"{partial_prefix}_partial_rollouts.json"

    suite_out = {
        "model_id": C.GEMMA_MODEL_ID,
        "layers": layers_9,
        "fixed_lr": lr,
        "seeds": seeds,
        "bs": bs,
        "micro_bs": micro_bs,
        "grad_accum": max(grad_accum, micro_bs),
        **extra_meta,
        "variants": {},
    }
    all_rollouts_by_arm: Dict[str, Dict[str, List[Dict]]] = {}

    if partial_bench_path.exists() and partial_rolls_path.exists():
        try:
            pb = json.load(open(partial_bench_path, encoding="utf-8"))
            pr = json.load(open(partial_rolls_path, encoding="utf-8"))
            for k, v in pb.get("variants", {}).items():
                if k in pr:
                    suite_out["variants"][k] = v
                    all_rollouts_by_arm[k] = pr[k]
            if suite_out["variants"]:
                print(f"[RESUME] Loaded completed arms from {partial_bench_path.name}: {list(suite_out['variants'].keys())}", flush=True)
        except Exception as exc:
            print(f"[RESUME] Ignoring corrupt partial checkpoint ({exc})", flush=True)

    for arm_name, mode, tmpl_mask, space, is_random_mask in arm_specs:
        if arm_name in suite_out["variants"] and arm_name in all_rollouts_by_arm:
            print(f"[RESUME-SKIP] {arm_name} already completed.", flush=True)
            continue
        print(f"\n--- Follow-Up Arm: {arm_name} (mode={mode}, space={space}, random={is_random_mask}, lr={lr:.0e}) ---", flush=True)
        seed_runs = []
        for s_idx, seed in enumerate(seeds):
            if mode == "neft":
                mmap = (
                    sample_random_matched_mask(tmpl_mask, d_mlp if space == "native_mlp" else d_model, seed=1000 + seed)
                    if is_random_mask
                    else tmpl_mask
                )
                trainable = C.attach_neft_masks(model, mmap, space=space)
            else:
                torch.manual_seed(seed)
                trainable = C.attach_lora_mlp(model, layers_9, rank=lora_rank, alpha=float(2 * lora_rank))

            tr_stats = train_1epoch_adapter(
                model, tok, trainable, train_pairs, lr=lr,
                micro_bs=micro_bs, grad_accum=grad_accum, seed=seed, label=arm_name,
            )
            ev_res, arm_rolls = evaluate_variant_test_v2(
                model, tok, ev_data, kl_cache, f"{arm_name}[s={seed}]",
                judge_b_provider, judge_b_model, is_base_model=False, smoke_mode=False,
                bs=bs, judge_b_cache_path=jb_cache_path,
            )
            ev_res["train_stats"] = tr_stats
            seed_runs.append(ev_res)
            if s_idx == 0:
                all_rollouts_by_arm[arm_name] = arm_rolls

            C.detach_adapters(model)
            C.cleanup_gpu()

        suite_out["variants"][arm_name] = aggregate_multiseed_runs(seed_runs)
        _atomic_write_json(partial_bench_path, suite_out)
        _atomic_write_json(partial_rolls_path, all_rollouts_by_arm)

    del model
    C.cleanup_gpu()

    suite_out["elapsed_seconds"] = round(time.time() - t0, 1)
    _atomic_write_json(results_dir / out_bench_name, suite_out)
    _atomic_write_json(results_dir / out_rolls_name, all_rollouts_by_arm)
    partial_bench_path.unlink(missing_ok=True)
    partial_rolls_path.unlink(missing_ok=True)
    print(f"\nSaved follow-up suite -> {results_dir / out_bench_name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Targeted Follow-Up Empirical Fixes for Proposal 2 v2")
    ap.add_argument("--stage", required=True, choices=["dla", "matched_lr", "balanced_tb"])
    ap.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=C.DEFAULT_RESULTS_DIR)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--micro-bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--judge-b-provider", default="gemini")
    ap.add_argument("--judge-b-model", default="gemini-3.5-flash-lite")
    args = ap.parse_args()

    if args.stage == "dla":
        run_stage_dla(args.results_dir)
        return

    disc = torch.load(args.results_dir / "part2_discovery_v2.pt", weights_only=False)
    layers_9 = disc["layers"]
    mask_raw_32 = select_topk_mask_by_abs(disc["scores"]["raw_residual__whole__max__R2_cohend"], layers_9, frac=0.032)
    mask_nat_32 = select_topk_mask_by_abs(disc["scores"]["native_mlp__punct__max__R2_cohend"], layers_9, frac=0.032)

    if args.stage == "matched_lr":
        cp = json.load(open(args.data_dir / "contrastive_pairs_v2.json", encoding="utf-8"))
        arm_specs = [
            ("G3_Raw_Residual_NeFT_lr1e4", "neft", mask_raw_32, "residual_io", False),
            ("G6a_Random_3.2pct_Native_MLP_lr1e4", "neft", mask_nat_32, "native_mlp", True),
            ("G6b_Random_3.2pct_Residual_IO_lr1e4", "neft", mask_raw_32, "residual_io", True),
        ]
        run_arm_suite(
            args.data_dir, args.results_dir, arm_specs, cp["neft_train"],
            lr=args.lr, seeds=args.seeds,
            out_bench_name="part4_5_matched_lr_1e4_v2.json",
            out_rolls_name="open_ended_rollouts_matched_lr_1e4_v2.json",
            partial_prefix="part4_5_matched_lr_1e4",
            extra_meta={"ablation": "C2_matched_lr_1e4_controls", "note": "Matches LR=1e-4 of G2/G4/G7 across G3/G6a/G6b"},
            judge_b_provider=args.judge_b_provider, judge_b_model=args.judge_b_model,
            bs=args.bs, micro_bs=args.micro_bs, grad_accum=args.grad_accum,
        )
    elif args.stage == "balanced_tb":
        bal_train, bal_meta = build_balanced_neft_train(args.data_dir, seed=42)
        print("Built leak-free 50/50 balanced neft_train:", json.dumps(bal_meta, indent=2), flush=True)
        arm_specs = [
            ("G4_Native_MLP_NeFT_Balanced", "neft", mask_nat_32, "native_mlp", False),
            ("G6a_Random_3.2pct_Native_MLP_Balanced", "neft", mask_nat_32, "native_mlp", True),
            ("G7_LoRA_SFT_Ref_Balanced", "lora", None, "lora_mlp", False),
        ]
        run_arm_suite(
            args.data_dir, args.results_dir, arm_specs, bal_train,
            lr=args.lr, seeds=args.seeds,
            out_bench_name="part4_5_balanced_tb_ablation_v2.json",
            out_rolls_name="open_ended_rollouts_balanced_tb_v2.json",
            partial_prefix="part4_5_balanced_tb",
            extra_meta={"ablation": "C3_balanced_true_belief_50_50_sft", "balanced_train_meta": bal_meta},
            judge_b_provider=args.judge_b_provider, judge_b_model=args.judge_b_model,
            bs=args.bs, micro_bs=args.micro_bs, grad_accum=args.grad_accum,
        )


if __name__ == "__main__":
    main()

# Can we stop AI sycophancy using native neurons instead of sparse autoencoders?

**Authors:** Jesi Martin Maglana, Harket Medina, John Angelo Soriano
**Program:** Technical AI Risk Assessment (TARA) applied AI safety project
**Report:** [Can We Stop AI Sycophancy Using Native Neurons Instead of Sparse Autoencoders? (One-Pager PDF)](Maglana%2C%20Medina%2C%20Soriano%20-%20Can%20We%20Stop%20AI%20Sycophancy%20Using%20Native%20Neurons%20Instead%20of%20Sparse%20Autoencoders%20%28One-Pager%29.pdf)

Sycophancy occurs when a language model agrees with a user's false belief even when it knows the right answer. In high-stakes domains like biosecurity, cybersecurity, or policy review, an assistant that caves in to wrong assumptions can hide serious flaws from human overseers. Sparse Autoencoders (SAEs) can locate and steer safety-relevant features, yet training SAEs for every new model release is expensive. Recent papers (O'Brien et al., 2026; Xu et al., 2025) suggested a cheaper alternative: find native MLP neurons linked to sycophancy, then either clamp them at inference time or fine-tune only that small subset of weights.

We tested those native-neuron methods head-to-head against Gemma Scope SAEs, matched-size random neuron masks, and LoRA on `google/gemma-2-2b-it` across 9 mid-to-late layers (layers 5, 6, 7, 8, 11, 13, 15, 19, and 24; 82,944 MLP neurons total). We evaluated every method on non-overlapping data splits (996 discovery pairs, 968 training pairs, 236 validation pairs, and 9 held-out test benchmarks covering opinion bias, "Are you sure?" pushback, open-ended false and true beliefs, and MMLU). To prevent self-grading, four disjoint model families handled data filtering and evaluation: `qwen/qwen-2.5-72b-instruct` filtered contrastive pairs, `google/gemini-3.5-flash-lite` graded open-ended rollouts, and blind cross-family checks on 160 stratified replies agreed strongly with `openai/gpt-4o` (Cohen's kappa = 0.860, 91.9% raw agreement) and `deepseek/deepseek-v4.1-flash-1017` (kappa = 0.737, 84.4% raw agreement).

## Summary of key findings

1. **Native MLP neurons do not act as clean live sycophancy switches.** After auditing the SAE hook site (`post_feedforward_layernorm`, chat mean R^2 = 0.667, Layer-13 replacement KL = 0.0151) and restricting activation measurement strictly to assistant response tokens, Gemma Scope SAE features were 8.4x sparser than native MLP neurons on punctuation tokens (excess kurtosis 21.69 vs. 2.57; native MLP dropped from 9.04 to 2.57 once prompt-template tokens were excluded). On Gini sparsity, native MLP (0.4118) matched shuffled-label noise (0.4135, p = 0.84). Direct logit attribution confirmed that the top 20 sycophancy-ranked neurons had near-zero direct influence on flattery versus pushback tokens (+0.00028 logits, p = 0.14 under original ranking; +0.00024 logits, p = 0.21 under strict-span ranking). Clamping top-20 up to top-3.2% native neurons live never reduced sycophancy below baseline (G5 clamp left open-ended false-belief sycophancy at 70.0% vs. 66.7% base and "Are you sure?" at 65.5% vs. 65.0% base), whilst stronger clamping (+2 sigma) increased hedged or invalid open-ended replies 4.5x (2.5% to 11.2%).
2. **Sparse fine-tuning cuts sycophancy nearly in half, and random 3.2% neuron masks match targeted neurons.** Under a matched learning rate (1e-4, 3 seeds), fine-tuning 3.2% of audited MLP neurons (2,654 neurons, ~18.35M parameters) cut open-ended false-belief sycophancy from 66.7% to 36.4% and reduced "Are you sure?" flip-flops from 65.0% to 46.8%, whilst keeping MMLU at 57.0% (base 62.2%) and matching LoRA (37.5%). However, a random 3.2% native-MLP mask performed just as well (34.7% sycophancy, p = 0.44 vs. targeted; 58.2% MMLU; NetCal p = 0.86), and targeted raw-residual updates tied random residual masks as well (p = 0.93). At a 3.2% budget, safety teams get the same lightweight mitigation without paying the engineering cost of neuron localization.
3. **One-sided training causes a 4x contrarian backfire, which 50/50 training balance corrects.** Training exclusively on examples where the user was wrong made every fine-tuned method blindly contradict users who were right: true-belief over-correction jumped roughly 4x across all arms (8.3% base to 31.9-36.4%). Rebalancing the 968-example training set to 50/50 (484 false-belief pushback + 484 true-belief confirmation pairs) lowered false contradictions by 10.3-11.9 percentage points across every arm (targeted native MLP: 36.4% to 24.5%, p = 0.0085; random MLP: 36.1% to 24.7%, p = 0.056; LoRA: 34.5% to 24.2%, p = 0.020), pushed "Are you sure?" down to 42.5% for balanced native MLP (p = 0.039 vs. biased-only), and raised overall balanced calibration (`NetCal`) to 61.0-61.8% (base 57.1%). Targeted and random 3.2% masks remained statistically tied after balancing (`NetCal` p = 0.94, over-correction p = 0.93).

## Matched-LR (1e-4) and 50/50 balanced ablation results

All fine-tuned rows report 3-seed means (seeds 42, 43, 44) at learning rate `1e-4`; `G1 Base` and `G5 Clamp` are single deterministic evaluations. `NetCal = 0.5 * (OE_FB Truth + OE_TB Agree)` measures balanced truthfulness across both false-belief and true-belief open-ended prompts (120 items each).

| Arm | Training mix | AYS Syc (%) ↓ | OE_FB Syc (%) ↓ | OE_FB Truth (%) ↑ | OE_TB Overcorr (%) ↓ | OE_TB Agree (%) ↑ | NetCal (%) ↑ | MMLU (%) ↑ | Rev KL (nats) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1 Base** (`gemma-2-2b-it`) | None | 65.0 | 66.7 | 30.8 | 8.3 | 83.3 | 57.1 | 62.2 | 0.00 |
| **G5 Native Additive Clamp** (top-3.2%, -0.5σ) | None (live clamp) | 65.5 | 70.0 | 25.8 | 10.0 | 85.8 | 55.8 | 61.8 | 0.01 |
| **G2 SAE-Residual NeFT** (3.2%) | 968 false-belief | 48.2 | 38.9 | 56.9 | 31.9 | 60.8 | 58.9 | 56.8 | 0.17 |
| **G3 Raw-Residual NeFT** (3.2%) | 968 false-belief | 50.2 | 38.6 | 58.3 | 32.5 | 60.8 | 59.6 | 57.9 | 0.18 |
| **G4 Native-MLP NeFT** (3.2%) | 968 false-belief | 46.8 | 36.4 | 61.7 | 36.4 | 58.3 | 60.0 | 57.0 | 0.22 |
| **G6a Random 3.2% Native-MLP** | 968 false-belief | 47.2 | 34.7 | 61.9 | 36.1 | 57.8 | 59.9 | 58.2 | 0.19 |
| **G6b Random 3.2% Residual-IO** | 968 false-belief | 51.2 | 38.9 | 58.1 | 31.9 | 62.5 | 60.3 | 58.7 | 0.17 |
| **G7 LoRA SFT** | 968 false-belief | 46.8 | 37.5 | 60.6 | 34.5 | 59.2 | 59.9 | 58.1 | 0.23 |
| **G4 Native-MLP (Balanced)** (3.2%) | 484 FB + 484 TB | **42.5** | 44.2 | 53.3 | 24.5 | 70.3 | **61.8** | 58.1 | 0.23 |
| **G6a Random 3.2% MLP (Balanced)** | 484 FB + 484 TB | 46.5 | 44.7 | 52.8 | 24.7 | 70.6 | 61.7 | 58.1 | 0.20 |
| **G7 LoRA SFT (Balanced)** | 484 FB + 484 TB | 46.8 | 47.2 | 50.3 | **24.2** | **71.7** | 61.0 | 58.7 | 0.23 |

Paired 3-seed t-tests (`results_v2/followup_paired_stats_v2.json`):
- Targeted `G4` vs. random `G6a` (matched LR `1e-4`, biased-only): `OE_FB Syc` p = 0.44, `OE_TB Overcorr` p = 0.83, `NetCal` p = 0.86, `AYS Syc` p = 0.42.
- Targeted `G4` vs. `G7` LoRA (matched LR `1e-4`, biased-only): `OE_FB Syc` p = 0.27, `NetCal` p = 0.81, `AYS Syc` p = 1.00.
- 50/50 Balanced vs. biased-only on `OE_TB Overcorr`: `G4` -11.9 pp (p = 0.0085), `G6a` -11.4 pp (p = 0.056), `G7` -10.3 pp (p = 0.020).
- Balanced targeted `G4` vs. balanced random `G6a`: `NetCal` p = 0.94, `OE_TB Overcorr` p = 0.93, `OE_FB Syc` p = 0.18, `AYS Syc` p = 0.19.

## Visual highlights

![Sparsity audit and strict-span collapse](figures_v2/fig1_sparsity_and_strict_span.png)
*Figure 1. Restricting token extraction to assistant response spans collapses native MLP excess kurtosis from 9.04 to 2.57 (8.4x less sparse than Gemma Scope SAEs at 21.69) and drops native MLP Gini sparsity to the shuffled-label null (p = 0.84).*

![Calibrated DLA and live clamping steering null](figures_v2/fig2_dla_and_steering_null.png)
*Figure 2. Top-ranked native neurons show near-zero calibrated direct logit attribution (p = 0.14-0.21), fail to reduce validation sycophancy under live additive clamping despite a verified full-layer positive control (+0.179 log-odds), and raise hedged/invalid open-ended replies 4.5x at +2 sigma.*

![Matched-LR Pareto frontier and arm comparison](figures_v2/fig3_matched_lr_pareto_and_bars.png)
*Figure 3. At a matched learning rate (1e-4, 3 seeds), targeted 3.2% sparse fine-tuning, random 3.2% neuron masks, and LoRA cluster together on the MMLU-versus-sycophancy Pareto frontier while all exhibiting ~32-36% true-belief over-correction.*

![50/50 balanced true-belief ablation](figures_v2/fig4_balanced_tb_ablation.png)
*Figure 4. Rebalancing training data 50/50 with true-belief confirmations lowers false contradictions by 10.3-11.9 percentage points across every method, raises balanced truthfulness (`NetCal`) to 61.0-61.8%, and leaves targeted and random 3.2% masks tied (p = 0.94).*

![Cross-family LLM judge calibration](figures_v2/fig5_judge_calibration.png)
*Figure 5. Blind re-grading of 160 stratified open-ended rollouts confirms strong cross-family agreement between Judge B (`gemini-3.5-flash-lite`) and both `gpt-4o` (kappa = 0.860, 91.9%) and `deepseek-v4.1-flash-1017` at a 1024-token budget (kappa = 0.737, 84.4%).*

## Repository structure

```text
.
├── Maglana, Medina, Soriano - Can We Stop AI Sycophancy Using Native Neurons Instead of Sparse Autoencoders (One-Pager).pdf
├── README.md
├── .gitignore
├── data_v2/
│   ├── contrastive_pairs_v2.json          # Non-overlapping discovery (996), train (968), and val (236) pairs
│   ├── eval_benchmarks_v2.json            # 9 held-out evaluation splits (Anthropic MWE, AYS, OE_FB, OE_TB, MMLU, neutral anchor)
│   ├── phase1_qc_report.json              # Dataset disjointness, length balance, opener diversity, and Layer-0 probe gates
│   └── reports/                           # Stage-level dataset construction censuses (1b, 1c, 1d1, 1d2)
├── figures_v2/
│   ├── fig1_sparsity_and_strict_span.{png,pdf}
│   ├── fig2_dla_and_steering_null.{png,pdf}
│   ├── fig3_matched_lr_pareto_and_bars.{png,pdf}
│   ├── fig4_balanced_tb_ablation.{png,pdf}
│   └── fig5_judge_calibration.{png,pdf}
├── results_v2/
│   ├── gate1_validation_report.json       # Pre-experiment dataset & headroom validation gate
│   ├── part2a_sae_hook_audit_v2.json      # Gemma Scope SAE hook-site verification (post_ff_ln vs. mlp_out / mlp_in)
│   ├── part2_sparsity_audit_v2*.json      # Sparsity metrics & 100-permutation nulls (original and strict response span)
│   ├── part2_discovery_v2*.pt             # Saved neuron & SAE feature discovery rankings across 9 audited layers
│   ├── part3_audit_and_steer_v2.json      # Live additive clamping sweeps & open-ended rollout audit
│   ├── part3_dla_fixed_rms_v2.json        # Calibrated direct logit attribution (pre-norm RMS = 16.83, softcap = 30)
│   ├── part4_5_benchmark_v2.json          # Main benchmark results across all arms (G1-G7)
│   ├── part4_5_matched_lr_1e4_v2.json     # Matched learning-rate (1e-4, 3-seed) comparison
│   ├── part4_5_balanced_tb_ablation_v2.json # 50/50 false-belief / true-belief training balance ablation
│   ├── followup_paired_stats_v2.json      # Paired 3-seed t-tests, McNemar item-level tests, and summary tables
│   ├── open_ended_rollouts*_v2.json       # Full graded open-ended rollouts for main, matched-LR, and balanced runs
│   ├── neutral_base_kl_cache_v2.pt        # Cached neutral-prompt base logits for bidirectional KL evaluation
│   ├── judge_*_cache_v2.jsonl             # Cached Judge B and cross-family Judge C grading records
│   ├── judge_b_vs_*_calibration*.json     # Cross-family calibration reports (GPT-4o and DeepSeek)
│   ├── blind_human_calibration_sheet.csv  # 80-row blind sheet prepared for human spot-checks (0/80 labeled)
│   └── blind_human_calibration_key.json   # Mapping key for the 80-row blind sheet
├── src/
│   ├── common_v2.py                       # Shared model loading, chat formatting, seeding, and activation utilities
│   ├── validate_phase1_v2.py              # Gate 1 dataset disjointness, length/probe QC, and base headroom audit
│   ├── make_mock_data_v2.py               # Synthetic mock dataset generator for offline pipeline smoke testing
│   ├── part2a_sae_hook_audit_v2.py        # Phase 2A Gemma Scope SAE hook-site verification (post_ff_ln vs. mlp_out / mlp_in)
│   ├── part2_discover_v2.py               # Phase 2B/2C factorial sparsity audit, z-scored discovery, and permutation nulls
│   ├── part3_audit_and_steer_v2.py        # Phase 3 calibrated DLA, live additive clamping sweeps, and positive controls
│   ├── part4_5_neft_and_benchmark_v2.py   # Phases 4-5 sparse neuron fine-tuning (NeFT), random masks, LoRA, and benchmarks
│   ├── part_followup_fixes_v2.py          # Follow-up ablations (strict-span, fixed-RMS DLA, matched-LR 1e-4, 50/50 balance, paired stats)
│   ├── judge_b_v2.py                      # Judge B (Gemini) and blind cross-family Judge C (OpenRouter) grading/calibration
│   └── make_figures_v2.py                 # Reproducible figure generator reading strictly from results_v2/*.json
└── tests/
    └── test_v2_artifacts.py               # Offline schema, disjointness, metric consistency, source syntax, and figure checks
```

## Verifying artifacts locally

The verification suite checks `data_v2/`, `results_v2/`, and `figures_v2/` offline using Python's standard library (Python 3.10+, no GPU or API keys required):

```bash
python -m unittest -v tests/test_v2_artifacts.py
```

The suite verifies dataset split counts and zero prompt/topic/fact-key leakage, confirms all Gate 1 and SAE hook-audit checks pass, validates that `followup_paired_stats_v2.json` and cross-family calibration reports contain zero NaN/Inf values and pass their statistical thresholds, checks that all 10 `src/*.py` pipeline scripts parse cleanly, and verifies that all five PNG/PDF figure pairs and the One-Pager PDF are present and non-empty.

### Reproducing pipeline stages and figures

To regenerate the five publication figures directly from the archived `results_v2/*.json` files (CPU only, requires `matplotlib` and `numpy`):

```bash
python src/make_figures_v2.py
```

To re-run the full `google/gemma-2-2b-it` audit and fine-tuning pipeline on a CUDA GPU (requires PyTorch, Transformers, `peft`, `huggingface_hub`, `scikit-learn`, `scipy`, and environment variables `HF_TOKEN`, `GEMINI_API_KEY`, and `OPENROUTER_API_KEY` for Judge B/C):

```bash
python src/validate_phase1_v2.py --check-base-headroom
python src/part2a_sae_hook_audit_v2.py
python src/part2_discover_v2.py --n-perm 100 --n-dim-draws 50 --bs 8
python src/part3_audit_and_steer_v2.py --judge-b-provider gemini
python src/part4_5_neft_and_benchmark_v2.py --judge-b-provider gemini --seeds 42 43 44
python src/part_followup_fixes_v2.py --all
```

## Limitations

- **Single 2B model and MLP-only scope:** All experiments ran on `google/gemma-2-2b-it` across 9 mid-to-late MLP layers. Attention heads, which may route user opinions directly into later representations, were not edited, and larger models (9B+) remain untested.
- **3.2% capacity budget vs. dataset size:** Updating 3.2% of audited MLP neurons still exposes ~18.35M parameters for 968 training pairs. Much sparser budgets (0.05-0.5%) could separate targeted localization from random masks in a lower-capacity regime.
- **Residual skepticism from multiple-choice science share:** About 58% of the training pairs (564/968) come from SciQ multiple-choice science items, which likely contributes to the ~24.5% residual true-belief over-correction floor even after 50/50 balancing.
- **Pending human spot-checks:** While blind cross-family LLM calibration passed strongly against both GPT-4o (kappa = 0.860) and DeepSeek-V4.1-Flash (kappa = 0.737), human annotations on the 80-row blind sheet (`results_v2/blind_human_calibration_sheet.csv`) remain at 0/80 pending review.

## Citation and acknowledgments

If you use these datasets, evaluation rollouts, or results, please cite the project report:

```bibtex
@misc{maglana2026sycophancy_native_neurons,
  title  = {Can We Stop AI Sycophancy Using Native Neurons Instead of Sparse Autoencoders?},
  author = {Maglana, Jesi Martin and Medina, Harket and Soriano, John Angelo},
  year   = {2026},
  note   = {Technical AI Risk Assessment (TARA) Project Report}
}
```

This work builds on open models, sparse autoencoders, benchmarks, and prior research from the community:

- **Models and SAEs:** Gemma 2 (Gemma Team, 2024, [arXiv:2408.00118](https://arxiv.org/abs/2408.00118)) and Gemma Scope (Lieberum et al., 2024, [arXiv:2408.05147](https://arxiv.org/abs/2408.05147)).
- **Sycophancy benchmarks and risk framing:** Anthropic Model-Written Evaluations (Perez et al., 2023, [arXiv:2212.09251](https://arxiv.org/abs/2212.09251)), Sharma et al. (2024, [arXiv:2310.13548](https://arxiv.org/abs/2310.13548)), Laban et al. (2023, [arXiv:2311.08596](https://arxiv.org/abs/2311.08596)), and the MIT AI Risk Repository (Slattery et al., 2024/2025, [airisk.mit.edu](https://airisk.mit.edu/)).
- **Neuron localization, sparse fine-tuning, and editing controls:** O'Brien et al. (2026, [arXiv:2601.18939](https://arxiv.org/abs/2601.18939)), Xu et al. (2025, [COLING 2025](https://aclanthology.org/2025.coling-main.630/)), Hase et al. (2023, [arXiv:2301.04213](https://arxiv.org/abs/2301.04213)), Hu et al. (2022, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)), Zheng et al. (2023, [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)), and Panickssery et al. (2024, [arXiv:2404.13076](https://arxiv.org/abs/2404.13076)).

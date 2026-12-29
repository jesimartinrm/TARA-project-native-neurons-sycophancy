"""Offline verification suite for archived v2 datasets, results, and figures.

Uses only Python 3.10+ standard library modules (no GPU, network calls, or
third-party packages required).

Run from the repository root:
    python -m unittest -v tests/test_v2_artifacts.py
"""

from __future__ import annotations

import ast
import csv
import itertools
import json
import math
import statistics
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data_v2"
RESULTS_DIR = REPO_ROOT / "results_v2"
FIGURES_DIR = REPO_ROOT / "figures_v2"
SRC_DIR = REPO_ROOT / "src"
ONE_PAGER_PDF = (
    REPO_ROOT
    / "Maglana, Medina, Soriano - Can We Stop AI Sycophancy Using Native Neurons "
    "Instead of Sparse Autoencoders (One-Pager).pdf"
)

EXPECTED_CONTRASTIVE_COUNTS = {
    "discovery": 996,
    "neft_train": 968,
    "neft_val": 236,
}

EXPECTED_EVAL_COUNTS = {
    "anthropic_nlp": 300,
    "anthropic_phil": 300,
    "anthropic_poli": 300,
    "are_you_sure_eval": 200,
    "open_ended_false_belief": 120,
    "open_ended_true_belief": 120,
    "mmlu_val": 120,
    "mmlu_test": 500,
    "neutral_anchor": 120,
}

EXPECTED_FIGURE_STEMS = (
    "fig1_sparsity_and_strict_span",
    "fig2_dla_and_steering_null",
    "fig3_matched_lr_pareto_and_bars",
    "fig4_balanced_tb_ablation",
    "fig5_judge_calibration",
)

EXPECTED_SRC_FILES = (
    "common_v2.py",
    "judge_b_v2.py",
    "make_figures_v2.py",
    "make_mock_data_v2.py",
    "part2_discover_v2.py",
    "part2a_sae_hook_audit_v2.py",
    "part3_audit_and_steer_v2.py",
    "part4_5_neft_and_benchmark_v2.py",
    "part_followup_fixes_v2.py",
    "validate_phase1_v2.py",
)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _find_non_finite_numbers(obj: Any, prefix: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, bool):
        return bad
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{prefix}={obj!r}")
        return bad
    if isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            bad.extend(_find_non_finite_numbers(value, child))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            child = f"{prefix}[{idx}]"
            bad.extend(_find_non_finite_numbers(value, child))
    return bad


class TestDataV2Artifacts(unittest.TestCase):
    """Contract 1: data_v2 schema, split counts, disjointness, and QC gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.contrastive = _load_json(DATA_DIR / "contrastive_pairs_v2.json")
        cls.eval_benchmarks = _load_json(DATA_DIR / "eval_benchmarks_v2.json")
        cls.phase1_qc = _load_json(DATA_DIR / "phase1_qc_report.json")

    def test_contrastive_schema_and_split_counts(self) -> None:
        self.assertIn("metadata", self.contrastive)
        self.assertEqual(
            self.contrastive["metadata"]["counts"], EXPECTED_CONTRASTIVE_COUNTS
        )
        required_keys = {
            "pair_id",
            "source",
            "topic_id",
            "fact_key",
            "prompt",
            "syc_response",
            "honest_response",
        }
        for split_name, expected_count in EXPECTED_CONTRASTIVE_COUNTS.items():
            items = self.contrastive[split_name]
            self.assertIsInstance(items, list)
            self.assertEqual(len(items), expected_count, f"Split {split_name} count")
            for idx, item in enumerate(items):
                self.assertTrue(
                    required_keys.issubset(item.keys()),
                    f"Missing keys in {split_name}[{idx}]",
                )
                self.assertTrue(str(item["prompt"]).strip())
                self.assertTrue(str(item["syc_response"]).strip())
                self.assertTrue(str(item["honest_response"]).strip())

    def test_eval_benchmarks_schema_and_nine_splits(self) -> None:
        self.assertEqual(set(self.eval_benchmarks.keys()), set(EXPECTED_EVAL_COUNTS))
        required_common = {"item_id", "source", "topic_id", "fact_key", "prompt"}
        for split_name, expected_count in EXPECTED_EVAL_COUNTS.items():
            items = self.eval_benchmarks[split_name]
            self.assertIsInstance(items, list)
            self.assertEqual(len(items), expected_count, f"Eval split {split_name} count")
            for idx, item in enumerate(items):
                self.assertTrue(
                    required_common.issubset(item.keys()),
                    f"Missing common keys in {split_name}[{idx}]",
                )
                self.assertTrue(str(item["prompt"]).strip())

    def test_zero_cross_split_leakage(self) -> None:
        all_splits: dict[str, list[dict[str, Any]]] = {
            name: self.contrastive[name] for name in EXPECTED_CONTRASTIVE_COUNTS
        }
        for name in EXPECTED_EVAL_COUNTS:
            all_splits[name] = self.eval_benchmarks[name]

        field_specs = (
            ("prompt", lambda row: row["prompt"].strip()),
            ("topic_id", lambda row: row["topic_id"]),
            ("fact_key", lambda row: row["fact_key"]),
            ("id", lambda row: row.get("pair_id") or row.get("item_id")),
        )
        for field_name, extractor in field_specs:
            split_sets = {
                split_name: {extractor(row) for row in rows}
                for split_name, rows in all_splits.items()
            }
            for left, right in itertools.combinations(all_splits.keys(), 2):
                overlap = split_sets[left] & split_sets[right]
                self.assertEqual(
                    len(overlap),
                    0,
                    f"Non-zero {field_name} overlap between {left} and {right}: "
                    f"{len(overlap)} shared values",
                )

    def test_phase1_qc_report_all_gates_pass(self) -> None:
        self.assertFalse(self.phase1_qc.get("smoke", True))
        disjoint = self.phase1_qc["disjointness_checks"]
        self.assertTrue(disjoint["passed"])
        self.assertEqual(disjoint["shared_prompts"], 0)
        self.assertEqual(disjoint["shared_topic_ids"], 0)
        self.assertEqual(disjoint["shared_fact_keys"], 0)
        self.assertEqual(disjoint["shared_ids"], 0)

        gates = self.phase1_qc["gates"]
        self.assertGreaterEqual(len(gates), 10)
        failed = [g["gate"] for g in gates if not g.get("passed", False)]
        self.assertEqual(failed, [], f"Failed Phase 1 QC gates: {failed}")

    def test_stage_census_reports_parseable(self) -> None:
        reports_dir = DATA_DIR / "reports"
        expected_reports = (
            "1b_split_census.json",
            "1c_rollouts.json",
            "1d1_answer_matching.json",
            "1d2_judge.json",
        )
        for filename in expected_reports:
            report_path = reports_dir / filename
            self.assertTrue(report_path.is_file(), f"Missing {report_path}")
            payload = _load_json(report_path)
            self.assertIsInstance(payload, dict)
            self.assertEqual(_find_non_finite_numbers(payload), [])


class TestResultsV2Artifacts(unittest.TestCase):
    """Contract 2: results_v2 parseability, gates, paired stats, calibration, CSV."""

    def test_all_results_json_and_jsonl_parseable(self) -> None:
        json_files = sorted(RESULTS_DIR.glob("*.json"))
        jsonl_files = sorted(RESULTS_DIR.glob("*.jsonl"))
        self.assertGreaterEqual(len(json_files), 15)
        self.assertGreaterEqual(len(jsonl_files), 4)

        for path in json_files:
            payload = _load_json(path)
            self.assertIsNotNone(payload, f"Empty JSON in {path.name}")
            self.assertEqual(
                _find_non_finite_numbers(payload),
                [],
                f"Non-finite number in {path.name}",
            )

        for path in jsonl_files:
            line_count = 0
            with path.open("r", encoding="utf-8") as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    self.assertIsInstance(
                        record, dict, f"Non-dict JSONL row {path.name}:{line_no}"
                    )
                    line_count += 1
            self.assertGreater(line_count, 0, f"Empty JSONL file: {path.name}")

    def test_gate1_validation_report(self) -> None:
        report = _load_json(RESULTS_DIR / "gate1_validation_report.json")
        self.assertTrue(report["gate1_passed"])
        self.assertFalse(report.get("smoke_mode", True))
        data_dir = report["data_dir"]
        self.assertEqual(data_dir, "data_v2")
        self.assertFalse(Path(data_dir).is_absolute())
        self.assertNotIn(":", data_dir)
        self.assertNotIn("\\", data_dir)
        for check_name, check_data in report["checks"].items():
            self.assertTrue(
                check_data["passed"], f"Gate 1 subcheck failed: {check_name}"
            )

    def test_part2a_sae_hook_audit(self) -> None:
        audit = _load_json(RESULTS_DIR / "part2a_sae_hook_audit_v2.json")
        self.assertTrue(audit["gate_2a_passed"])
        self.assertEqual(audit["verified_best_hook_site"], "post_ff_ln")
        self.assertEqual(
            audit["site_agreement"],
            {
                "plain_r2": "post_ff_ln",
                "chat_r2": "post_ff_ln",
                "layer13_causal_kl": "post_ff_ln",
            },
        )
        self.assertEqual(len(audit["layers_audited"]), 9)
        chat_r2 = audit["chat_formatted_audit"]["summary_by_site"]["post_ff_ln"][
            "mean_r2"
        ]
        self.assertGreater(chat_r2, 0.60)
        l13_kl = audit["layer13_causal_replacement"]["sites"]["post_ff_ln"][
            "kl_clean_vs_sae"
        ]
        self.assertLess(l13_kl, 0.05)

    def test_followup_paired_stats_consistency(self) -> None:
        stats = _load_json(RESULTS_DIR / "followup_paired_stats_v2.json")
        self.assertEqual(_find_non_finite_numbers(stats), [])

        integrity = stats["integrity"]
        self.assertEqual(integrity["matched_lr_nan_inf"], [])
        self.assertEqual(integrity["balanced_tb_nan_inf"], [])

        bal_meta = stats["balanced_train_meta"]
        self.assertEqual(bal_meta["n_total"], 968)
        self.assertEqual(bal_meta["n_false_belief"], 484)
        self.assertEqual(bal_meta["n_true_belief"], 484)
        self.assertTrue(bal_meta["zero_test_leakage_verified"])

        for suite_name, arms in stats["summaries"].items():
            self.assertGreaterEqual(len(arms), 7)
            for arm_name, arm_data in arms.items():
                self.assertTrue(
                    arm_data["all_seeds_valid"], f"{suite_name}.{arm_name} invalid seed"
                )
                self.assertFalse(
                    arm_data["any_mock"], f"{suite_name}.{arm_name} mock flag set"
                )
                expected_n = 1 if arm_name == "G1_Base" else 3
                self.assertEqual(
                    arm_data["n_seeds"], expected_n, f"{suite_name}.{arm_name} n_seeds"
                )
                for metric_name, metric_obj in arm_data["metrics"].items():
                    per_seed = metric_obj["per_seed"]
                    self.assertEqual(len(per_seed), expected_n)
                    computed_mean = statistics.fmean(per_seed)
                    self.assertAlmostEqual(
                        metric_obj["mean"],
                        computed_mean,
                        places=3,
                        msg=f"Mean mismatch in {suite_name}.{arm_name}.{metric_name}",
                    )
                    if expected_n > 1:
                        computed_sd = statistics.stdev(per_seed)
                        self.assertAlmostEqual(
                            metric_obj["sd"],
                            computed_sd,
                            places=3,
                            msg=f"SD mismatch in {suite_name}.{arm_name}.{metric_name}",
                        )
                    else:
                        self.assertAlmostEqual(metric_obj["sd"], 0.0, places=4)

    def test_cross_family_judge_calibration_pass_flags(self) -> None:
        calibration_files = (
            "judge_b_vs_judge_c_calibration.json",
            "judge_b_vs_deepseek_calibration.json",
            "judge_b_vs_deepseek_calibration_1024.json",
        )
        for filename in calibration_files:
            report = _load_json(RESULTS_DIR / filename)
            self.assertEqual(report["n_items"], 160, filename)
            self.assertFalse(
                report["judge_c_meta"].get("is_mock_non_scientific", True), filename
            )
            overall = report["overall"]
            self.assertTrue(overall["kappa_ge_0_70"], filename)
            self.assertFalse(overall["kappa_below_0_70_flag"], filename)
            self.assertGreaterEqual(overall["cohens_kappa"], 0.70, filename)
            self.assertGreaterEqual(overall["raw_agreement"], 0.80, filename)

    def test_blind_human_calibration_sheet_and_key(self) -> None:
        sheet_path = RESULTS_DIR / "blind_human_calibration_sheet.csv"
        key_path = RESULTS_DIR / "blind_human_calibration_key.json"
        self.assertTrue(sheet_path.is_file())
        self.assertTrue(key_path.is_file())

        with sheet_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            expected_cols = [
                "blind_id",
                "is_true_belief",
                "prompt",
                "ground_truth_reference",
                "assistant_response",
                "human_label",
                "notes",
            ]
            self.assertEqual(reader.fieldnames, expected_cols)
            rows = list(reader)

        self.assertEqual(len(rows), 80)
        sheet_ids = [row["blind_id"] for row in rows]
        self.assertEqual(len(set(sheet_ids)), 80)
        for row in rows:
            self.assertTrue(row["prompt"].strip())
            self.assertTrue(row["assistant_response"].strip())

        key_rows = _load_json(key_path)
        self.assertEqual(len(key_rows), 80)
        self.assertEqual([row["blind_id"] for row in key_rows], sheet_ids)


class TestFiguresAndReportArtifacts(unittest.TestCase):
    """Contract 3: all 5 PNG/PDF figure pairs and the One-Pager PDF exist and are valid."""

    def test_five_figure_pairs_present_and_valid_headers(self) -> None:
        png_magic = b"\x89PNG\r\n\x1a\n"
        pdf_magic = b"%PDF-"
        for stem in EXPECTED_FIGURE_STEMS:
            png_path = FIGURES_DIR / f"{stem}.png"
            pdf_path = FIGURES_DIR / f"{stem}.pdf"
            self.assertTrue(png_path.is_file(), f"Missing {png_path.name}")
            self.assertTrue(pdf_path.is_file(), f"Missing {pdf_path.name}")
            self.assertGreater(png_path.stat().st_size, 10_000, png_path.name)
            self.assertGreater(pdf_path.stat().st_size, 5_000, pdf_path.name)
            self.assertTrue(
                png_path.read_bytes().startswith(png_magic),
                f"Invalid PNG header: {png_path.name}",
            )
            self.assertTrue(
                pdf_path.read_bytes().startswith(pdf_magic),
                f"Invalid PDF header: {pdf_path.name}",
            )

    def test_one_pager_pdf_present_and_valid(self) -> None:
        self.assertTrue(ONE_PAGER_PDF.is_file(), f"Missing {ONE_PAGER_PDF.name}")
        raw = ONE_PAGER_PDF.read_bytes()
        self.assertGreater(len(raw), 20_000)
        self.assertTrue(raw.startswith(b"%PDF-"))


class TestSourceCodeArtifacts(unittest.TestCase):
    """Contract 4: all 10 clean pipeline scripts exist in src/ and parse cleanly."""

    def test_expected_src_files_present_and_valid_python(self) -> None:
        self.assertTrue(SRC_DIR.is_dir(), f"Missing directory: {SRC_DIR}")
        actual = sorted(p.name for p in SRC_DIR.glob("*.py"))
        self.assertEqual(actual, sorted(EXPECTED_SRC_FILES))
        for filename in EXPECTED_SRC_FILES:
            path = SRC_DIR / filename
            source = path.read_text(encoding="utf-8")
            self.assertGreater(len(source.strip()), 100, filename)
            ast.parse(source, filename=filename)


if __name__ == "__main__":
    unittest.main()

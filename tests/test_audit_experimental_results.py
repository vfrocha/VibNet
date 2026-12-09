#!/usr/bin/env python3
"""
Validation and unit tests for scripts/audit_experimental_results.py.
Uses exclusively synthetic fixtures inside tempfile.TemporaryDirectory so tests
never depend on local results/ or reports/ directories.
Compatible with pure Python standard library.
"""
import csv
import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = PROJECT_ROOT / "scripts" / "audit_experimental_results.py"


def load_csv_dicts(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class TestAuditExperimentalResultsValidation(unittest.TestCase):
    def _run_audit(self, res_dir: Path, out_dir: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(AUDIT_SCRIPT),
                "--results-dir",
                str(res_dir),
                "--output-dir",
                str(out_dir),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )

    def test_inventory_completeness_and_zero_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res_dir = tmp_path / "results"
            out_dir = tmp_path / "audit_out"

            (res_dir / "tl_cross_dataset_mlp_tabnet" / "run_synth").mkdir(parents=True)
            (res_dir / "dataset_validation_tl").mkdir(parents=True)

            (res_dir / "tl_cross_dataset_mlp_tabnet" / "run_synth" / "results.csv").write_text(
                "Target,Model,Source_Combo,Test Condition,Seed,Macro F1,Fold_Status\n"
                "CWRU_48k,MLP,UORED,Load_0HP,42,0.92,OK\n",
                encoding="utf-8",
            )
            (res_dir / "tl_cross_dataset_mlp_tabnet" / "run_synth" / "summary.csv").write_text(
                "Target,Model,Source_Combo,Macro_F1_Mean,Macro_F1_Std\n"
                "CWRU_48k,MLP,UORED,0.92,0.0\n",
                encoding="utf-8",
            )
            (res_dir / "dataset_validation_tl" / "validation_summary.csv").write_text(
                "Dataset,Check,Expected,Actual,Status\n"
                "CWRU_48k,rms_ref,1.0,1.0,OK\n",
                encoding="utf-8",
            )
            (res_dir / "tl_cross_dataset_mlp_tabnet" / "run_synth" / "config.json").write_text(
                json.dumps({"seed": 42}),
                encoding="utf-8",
            )

            self._run_audit(res_dir, out_dir)
            inventory = load_csv_dicts(out_dir / "results_inventory.csv")
            self.assertEqual(len(inventory), 4)

            csv_items = [r for r in inventory if r["type"] == ".csv"]
            self.assertEqual(len(csv_items), 3)
            errors = [r for r in inventory if r["status"] == "error"]
            self.assertEqual(errors, [])

            granularities = {r["granularity"] for r in csv_items}
            self.assertEqual(granularities, {"fold_level", "summary", "dataset_audit"})
            self.assertTrue((out_dir / "EXPERIMENTAL_RESULTS_REPORT.md").is_file())

    def test_summary_statistics_from_synthetic_multiseed_fold_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res_dir = tmp_path / "results"
            out_dir = tmp_path / "audit_out"
            run_dir = res_dir / "tl_cross_dataset_mlp_tabnet" / "run_synth"
            run_dir.mkdir(parents=True)

            rows = [
                ("CWRU_48k", "MLP", "UORED|HUST", "Fold_1", "42", "0.90", "OK"),
                ("CWRU_48k", "MLP", "UORED|HUST", "Fold_2", "42", "0.94", "OK"),
                ("CWRU_48k", "MLP", "UORED|HUST", "Fold_1", "123", "0.91", "OK"),
                ("CWRU_48k", "MLP", "UORED|HUST", "Fold_2", "123", "0.95", "OK"),
            ]
            lines = ["Target,Model,Source_Combo,Test Condition,Seed,Macro F1,Fold_Status"]
            lines.extend(",".join(r) for r in rows)
            (run_dir / "results.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

            self._run_audit(res_dir, out_dir)
            summary = load_csv_dicts(out_dir / "metrics_summary.csv")
            vals = [float(r[5]) for r in rows]

            matched = [
                r
                for r in summary
                if r["relative_path"] == "tl_cross_dataset_mlp_tabnet/run_synth/results.csv"
                and r["dataset"] == "CWRU_48k"
                and r["model"] == "MLP"
                and r["sources"] == "UORED|HUST"
                and r["metric"] == "macro_f1"
            ]
            self.assertEqual(len(matched), 1)
            self.assertEqual(int(matched[0]["count"]), 4)
            self.assertEqual(int(matched[0]["n_seeds"]), 2)
            self.assertEqual(int(matched[0]["n_folds"]), 2)
            self.assertAlmostEqual(float(matched[0]["mean"]), statistics.mean(vals), places=7)
            self.assertAlmostEqual(float(matched[0]["std"]), statistics.stdev(vals), places=7)

    def test_anomaly_detection_shifted_columns_and_non_ok_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res_dir = tmp_path / "results"
            out_dir = tmp_path / "audit_out"
            res_dir.mkdir(parents=True)

            # Synthetic shifted-column corruption (4-tuple unpacked into 5 columns)
            (res_dir / "baseline_loco_results_synth.csv").write_text(
                "Dataset,Model,Test Condition,Seed,Accuracy,Bal Acc,Macro F1,ROC-AUC,Status\n"
                "CWRU_12k,MLP (Scratch),Load_0HP,42,0.85,0.84,0.86,PureMLPBaseline(64),OK\n"
                "CWRU_12k,RandomForest,Load_0HP,42,0.92,0.91,0.91,0.98,OK\n",
                encoding="utf-8",
            )

            # Synthetic non-OK fold execution error
            tl_dir = res_dir / "tl_cross_dataset_mlp_tabnet" / "run_synth"
            tl_dir.mkdir(parents=True)
            (tl_dir / "results.csv").write_text(
                "Target,Model,Source_Combo,Test Condition,Seed,Macro F1,Fold_Status,Error_Message\n"
                "PU,TabNet,UORED,C4_1500rpm_0.7Nm_400N,42,0.0,ERROR_MODEL_EXECUTION,BatchNorm1d 1-sample\n"
                "PU,TabNet,UORED,C1_1500rpm_0.7Nm_1000N,42,0.55,OK,\n",
                encoding="utf-8",
            )

            self._run_audit(res_dir, out_dir)
            anomalies = load_csv_dicts(out_dir / "anomalies_and_warnings.csv")
            summary = load_csv_dicts(out_dir / "metrics_summary.csv")

            shifted = [a for a in anomalies if a["anomaly_type"] == "SHIFTED_COLUMN_CORRUPTION"]
            self.assertEqual(len(shifted), 1)
            self.assertEqual(shifted[0]["model"], "MLP (Scratch)")

            non_ok = [a for a in anomalies if a["anomaly_type"] == "NON_OK_STATUS"]
            self.assertEqual(len(non_ok), 1)
            self.assertEqual(non_ok[0]["dataset"], "PU")
            self.assertEqual(non_ok[0]["model"], "TabNet")
            self.assertEqual(non_ok[0]["fold"], "C4_1500rpm_0.7Nm_400N")

            corrupted_mlp = [
                r
                for r in summary
                if r["relative_path"] == "baseline_loco_results_synth.csv"
                and r["model"] == "MLP (Scratch)"
                and r["metric"] == "macro_f1"
            ]
            self.assertEqual(len(corrupted_mlp), 1)
            self.assertEqual(int(corrupted_mlp[0]["count"]), 0)
            self.assertGreater(int(corrupted_mlp[0]["invalid_count"]), 0)

            tabnet_pu = [
                r
                for r in summary
                if r["relative_path"] == "tl_cross_dataset_mlp_tabnet/run_synth/results.csv"
                and r["model"] == "TabNet"
                and r["metric"] == "macro_f1"
            ]
            self.assertEqual(len(tabnet_pu), 1)
            self.assertEqual(int(tabnet_pu[0]["count"]), 1)
            self.assertEqual(int(tabnet_pu[0]["invalid_count"]), 1)
            self.assertAlmostEqual(float(tabnet_pu[0]["mean"]), 0.55, places=6)

    def test_synthetic_edge_cases_in_tempdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res_dir = tmp_path / "results"
            out_dir = tmp_path / "out"
            res_dir.mkdir()
            sample_csv = res_dir / "custom_exp.csv"
            sample_csv.write_text(
                "Dataset,Model,Test Condition,Seed,Custom_Unknown_Col,Macro F1,ROC-AUC,Status\n"
                "CWRU_48k,MLP,Fold_1,42,foo,0.95,NaN,OK\n"
                "CWRU_48k,MLP,Fold_2,42,bar,0.85,0.90,ERROR_FIT\n",
                encoding="utf-8",
            )
            self._run_audit(res_dir, out_dir)
            inv = load_csv_dicts(out_dir / "results_inventory.csv")
            self.assertEqual(len(inv), 1)
            self.assertEqual(inv[0]["unrecognized_columns"], "Custom_Unknown_Col")

            anomalies = load_csv_dicts(out_dir / "anomalies_and_warnings.csv")
            types = {a["anomaly_type"] for a in anomalies}
            self.assertIn("ROC_AUC_NAN_MISSING_CLASS", types)
            self.assertIn("NON_OK_STATUS", types)

            summ = load_csv_dicts(out_dir / "metrics_summary.csv")
            f1_summ = [r for r in summ if r["metric"] == "macro_f1"]
            self.assertEqual(len(f1_summ), 1)
            self.assertEqual(int(f1_summ[0]["count"]), 1)
            self.assertEqual(int(f1_summ[0]["invalid_count"]), 1)
            self.assertAlmostEqual(float(f1_summ[0]["mean"]), 0.95, places=6)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""
Unit & Integration Tests for `paper_v2_baselines_nested_cv`
(`tests/test_paper_v2_baselines_nested_cv.py`).

Validates:
  1. Zero group leakage across inner `GroupKFold` splits & strict inner-fold `StandardScaler`
     isolation (never fitted before the inner split or contaminated by validation/test data).
  2. Exact `y_pred` parity of `SVC(probability=False)` in inner search vs `SVC(probability=True)`
     at final refit, with valid `Macro ROC-AUC`.
  3. Robustness of `LightGBM_Tuned` in small ~200-sample inner folds (`CWRU_48k`-like, `k_inner=2`,
     `min_child_samples=20`).
  4. `TabNet_Scratch_Tuned` inner `GroupKFold` search + outer refit with positive loss and
     deterministic ranking/traceability.
  5. Incremental per-model resume (`--models`), summary CSV consolidation, and generation of both
     Excel reports including non-empty `Out_of_Target_Rate` on `DG_8Classes` & `DA_SSDA_10_90`
     and `Best_Params_Nested_CV`.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from scripts.export_paper_v2_baselines_nested_cv_report import (
    export_paper_v2_baselines_nested_cv_report,
)
from src.experiments.run_paper_v2_baselines_nested_cv import (
    build_baselines_nested_cv_plan,
    consolidate_baselines_nested_cv_summary,
)
from src.vibnet.data.registry import load_yaml_config
from src.vibnet.evaluation.paper_v2_protocol import (
    PaperV2Context,
    _run_inner_group_cv_sklearn,
    _run_inner_group_cv_tabnet,
    run_stage_tl_baselines_nested_cv,
)
from tests.test_paper_v2_all6_smote import (
    _make_fake_141_features,
    _write_synthetic_npy_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPaperV2BaselinesNestedCV(unittest.TestCase):
    def test_01_inner_group_cv_zero_leakage_and_scaler_isolation(self) -> None:
        rng = np.random.default_rng(42)
        n_groups = 3
        per_group = 60
        X_parts = []
        y_parts = []
        g_parts = []
        for g_idx in range(n_groups):
            xg = rng.normal(loc=0.0, scale=1.0, size=(per_group, 16)).astype(np.float32)
            yg = np.tile(np.arange(3, dtype=np.int64), per_group // 3)
            # Inject an extreme feature shift strictly into group 2 to test scaler isolation
            if g_idx == 2:
                xg = xg + 1000.0
            X_parts.append(xg)
            y_parts.append(yg)
            g_parts.extend([f"G{g_idx}"] * per_group)

        X_tr_raw = np.vstack(X_parts)
        y_tr = np.concatenate(y_parts)
        groups_tr = np.asarray(g_parts, dtype=object)

        X_te_raw = rng.normal(loc=5000.0, scale=1.0, size=(45, 16)).astype(np.float32)
        y_te = np.tile(np.arange(3, dtype=np.int64), 15)

        observed_scaler_means = []
        orig_fit = StandardScaler.fit

        def _spy_fit(self_scaler: StandardScaler, X, y=None, sample_weight=None):
            res = orig_fit(self_scaler, X, y=y, sample_weight=sample_weight)
            observed_scaler_means.append((len(X), float(np.mean(self_scaler.mean_))))
            return res

        from joblib import parallel_backend

        with patch.object(StandardScaler, "fit", _spy_fit), parallel_backend("threading"):
            fm = _run_inner_group_cv_sklearn(
                model_name="RandomForest_Tuned",
                X_tr_raw=X_tr_raw,
                y_tr=y_tr,
                groups_tr=groups_tr,
                X_te_raw=X_te_raw,
                y_te=y_te,
                n_classes=3,
                native_classes=["C0", "C1", "C2"],
                seed=42,
                param_grid={"clf__n_estimators": [10], "clf__max_depth": [3]},
            )

        self.assertEqual(fm["k_inner"], 3)
        # Expect inner fits (size 120) plus final outer fit (size 180)
        inner_fits = [(n, m) for (n, m) in observed_scaler_means if n == 120]
        outer_fits = [(n, m) for (n, m) in observed_scaler_means if n == 180]
        self.assertGreaterEqual(len(inner_fits), 3)
        self.assertEqual(len(outer_fits), 1)
        # In the inner fold where group 2 (+1000) is validation, inner scaler mean must stay near 0
        self.assertTrue(any(abs(m) < 5.0 for (_, m) in inner_fits))
        # Outer fit must NEVER absorb the +5000 test shift
        self.assertLess(abs(outer_fits[0][1]), 500.0)

    def test_02_svc_inner_prob_false_refit_prob_true_prediction_parity(self) -> None:
        rng = np.random.default_rng(7)
        X_tr = rng.normal(size=(180, 20)).astype(np.float32)
        y_tr = np.tile(np.arange(3, dtype=np.int64), 60)
        groups_tr = np.asarray(["G0"] * 60 + ["G1"] * 60 + ["G2"] * 60, dtype=object)
        X_te = rng.normal(size=(60, 20)).astype(np.float32)
        y_te = np.tile(np.arange(3, dtype=np.int64), 20)

        fm = _run_inner_group_cv_sklearn(
            model_name="SVM_Tuned",
            X_tr_raw=X_tr,
            y_tr=y_tr,
            groups_tr=groups_tr,
            X_te_raw=X_te,
            y_te=y_te,
            n_classes=3,
            native_classes=["C0", "C1", "C2"],
            seed=42,
            param_grid={"clf__kernel": ["rbf"], "clf__C": [1.0, 10.0], "clf__gamma": ["scale"]},
        )
        self.assertTrue(fm["roc_auc_valid"])
        self.assertIn("C", fm["best_params"])

        scaler = StandardScaler().fit(X_tr)
        m_false = SVC(**fm["best_params"], probability=False, random_state=42).fit(
            scaler.transform(X_tr), y_tr
        )
        m_true = SVC(**fm["best_params"], probability=True, random_state=42).fit(
            scaler.transform(X_tr), y_tr
        )
        np.testing.assert_array_equal(
            m_false.predict(scaler.transform(X_te)),
            m_true.predict(scaler.transform(X_te)),
        )

    def test_03_lightgbm_small_inner_fold_200_samples_cwru48k_like(self) -> None:
        rng = np.random.default_rng(99)
        # Mimic CWRU_48k external train (400 samples across 2 severity groups -> 200 per inner train fold)
        X_tr = rng.normal(size=(400, 141)).astype(np.float32)
        y_tr = np.tile(np.arange(3, dtype=np.int64), 134)[:400]
        groups_tr = np.asarray(["Sev_0.007"] * 200 + ["Sev_0.014"] * 200, dtype=object)
        X_te = rng.normal(size=(198, 141)).astype(np.float32)
        y_te = np.tile(np.arange(3, dtype=np.int64), 66)

        fm = _run_inner_group_cv_sklearn(
            model_name="LightGBM_Tuned",
            X_tr_raw=X_tr,
            y_tr=y_tr,
            groups_tr=groups_tr,
            X_te_raw=X_te,
            y_te=y_te,
            n_classes=3,
            native_classes=["Class_1", "Class_2", "Class_3"],
            seed=42,
            param_grid={
                "clf__n_estimators": [50],
                "clf__learning_rate": [0.05],
                "clf__num_leaves": [15, 31],
                "clf__class_weight": [None, "balanced"],
            },
        )
        self.assertEqual(fm["k_inner"], 2)
        self.assertTrue(np.isfinite(fm["macro_f1"]))
        self.assertTrue(fm["roc_auc_valid"])
        self.assertTrue(np.isfinite(fm["roc_auc_ovr"]))
        self.assertEqual(len(fm["inner_cv_results"]), 4)

    def test_04_tabnet_scratch_tuned_inner_cv_and_refit(self) -> None:
        rng = np.random.default_rng(17)
        X_tr = rng.normal(size=(180, 16)).astype(np.float32)
        y_tr = np.tile(np.arange(3, dtype=np.int64), 60)
        groups_tr = np.asarray(["G0"] * 60 + ["G1"] * 60 + ["G2"] * 60, dtype=object)
        X_te = rng.normal(size=(60, 16)).astype(np.float32)
        y_te = np.tile(np.arange(3, dtype=np.int64), 20)

        cands = [
            {"n_d": 8, "n_a": 8, "n_steps": 3, "lr": 0.01},
            {"n_d": 16, "n_a": 16, "n_steps": 3, "lr": 0.02},
        ]
        fm = _run_inner_group_cv_tabnet(
            X_tr_raw=X_tr,
            y_tr=y_tr,
            groups_tr=groups_tr,
            X_te_raw=X_te,
            y_te=y_te,
            n_classes=3,
            native_classes=["C0", "C1", "C2"],
            seed=42,
            max_epochs=2,
            param_candidates=cands,
        )
        self.assertEqual(fm["k_inner"], 3)
        self.assertEqual(fm["n_candidates"], 2)
        self.assertIn("n_d", fm["best_params"])
        self.assertGreater(fm["refit_audit"]["last_train_loss"], 0.0)
        self.assertTrue(np.isfinite(fm["best_inner_macro_f1"]))
        self.assertTrue(np.isfinite(fm["outer_macro_f1"]))

    def test_05_incremental_model_resume_and_full_report_export(self) -> None:
        cfg_real = load_yaml_config(PROJECT_ROOT / "configs" / "paper_v2_all6_smote.yaml")
        rng = np.random.default_rng(2026)

        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            proc_root = tmp_root / "data" / "processed"
            _write_synthetic_npy_dataset(
                proc_root / "CWRU_12k",
                {
                    "Class_0": [("Load_0HP", 3, 15.0), ("Load_1HP", 3, 15.0), ("Load_2HP", 3, 15.0), ("Load_3HP", 3, 15.0)],
                    "Class_1": [("Load_0HP", 3, 30.0), ("Load_1HP", 3, 30.0), ("Load_2HP", 3, 30.0), ("Load_3HP", 3, 30.0)],
                    "Class_2": [("Load_0HP", 3, 45.0), ("Load_1HP", 3, 45.0), ("Load_2HP", 3, 45.0), ("Load_3HP", 3, 45.0)],
                    "Class_3": [("Load_0HP", 3, 60.0), ("Load_1HP", 3, 60.0), ("Load_2HP", 3, 60.0), ("Load_3HP", 3, 60.0)],
                },
                rng,
            )

            nested_dir = tmp_root / "run_nested"
            small_grids = {
                "RandomForest_Tuned": {"clf__n_estimators": [10], "clf__max_depth": [None, 5]},
                "SVM_Tuned": {"clf__kernel": ["rbf"], "clf__C": [1.0, 10.0]},
                "LightGBM_Tuned": {"clf__n_estimators": [20], "clf__num_leaves": [15]},
                "TabNet_Scratch_Tuned": [{"n_d": 8, "n_a": 8, "n_steps": 3, "lr": 0.02}],
            }

            with patch.dict(
                "src.vibnet.evaluation.paper_v2_protocol.NESTED_CV_GRIDS",
                small_grids,
                clear=True,
            ), patch(
                "src.vibnet.evaluation.paper_v2_protocol._extract_141_features_checked",
                side_effect=_make_fake_141_features,
            ):
                ctx = PaperV2Context(run_dir=nested_dir, config=cfg_real, project_root=tmp_root)
                # Pass 1: classical models
                out1 = run_stage_tl_baselines_nested_cv(
                    ctx=ctx,
                    targets=["CWRU_12k"],
                    models=["RandomForest_Tuned", "SVM_Tuned"],
                    max_loco_folds=1,
                    tabnet_max_epochs=2,
                )
                self.assertEqual(
                    out1[0]["completed_models"],
                    ["RandomForest_Tuned", "SVM_Tuned"],
                )
                self.assertFalse(out1[0]["all_4_models_completed"])

                plan_mid = build_baselines_nested_cv_plan(
                    config=cfg_real,
                    targets=["CWRU_12k"],
                    models=None,
                    run_dir=nested_dir,
                )
                self.assertEqual(
                    plan_mid["jobs"][0]["pending_models"],
                    ["LightGBM_Tuned", "TabNet_Scratch_Tuned"],
                )

                # Pass 2: resume remaining 2 models into same metrics.json
                out2 = run_stage_tl_baselines_nested_cv(
                    ctx=ctx,
                    targets=["CWRU_12k"],
                    models=["LightGBM_Tuned", "TabNet_Scratch_Tuned"],
                    max_loco_folds=1,
                    tabnet_max_epochs=2,
                )
                self.assertEqual(
                    out2[0]["completed_models"],
                    [
                        "RandomForest_Tuned",
                        "SVM_Tuned",
                        "LightGBM_Tuned",
                        "TabNet_Scratch_Tuned",
                    ],
                )
                self.assertTrue(out2[0]["all_4_models_completed"])

            summary = consolidate_baselines_nested_cv_summary(nested_dir)
            self.assertEqual(summary["n_rows"], 4)

            # Minimal official & default dirs to validate full exporter
            official_dir = tmp_root / "official"
            (official_dir / "pretrain").mkdir(parents=True)
            (official_dir / "dg" / "jobs" / "DG_8Classes__CWRU_12k__seed42").mkdir(parents=True)
            (official_dir / "da" / "jobs" / "DA_SSDA10__CWRU_12k__seed42").mkdir(parents=True)
            (official_dir / "tl" / "jobs" / "TL_TabNet_FT__CWRU_12k__seed42").mkdir(parents=True)
            (official_dir / "pretrain" / "COMPLETED.json").write_text(
                json.dumps({"total_pretrain_windows": 6000, "input_dim": 141, "smote_audit": {}, "rms_refs": {}}),
                encoding="utf-8",
            )
            (official_dir / "dg" / "jobs" / "DG_8Classes__CWRU_12k__seed42" / "metrics.json").write_text(
                json.dumps(
                    {
                        "job_id": "DG_8Classes__CWRU_12k__seed42",
                        "target": "CWRU_12k",
                        "loco_grouping_mode": "native_condition",
                        "seed": 42,
                        "rms_ref_arithmetic_mean": 2.4,
                        "summary": {
                            "n_folds": 1,
                            "macro_f1_mean": 0.01,
                            "macro_f1_std": 0.0,
                            "accuracy_mean": 0.02,
                            "accuracy_std": 0.0,
                            "balanced_accuracy_mean": 0.02,
                            "balanced_accuracy_std": 0.0,
                            "roc_auc_ovr_mean": 0.63,
                            "roc_auc_ovr_std": 0.0,
                            "out_of_target_prediction_rate": 0.4016,
                        },
                        "per_fold": [
                            {
                                "test_condition": "Load_0HP",
                                "macro_f1": 0.01,
                                "accuracy": 0.02,
                                "balanced_accuracy": 0.02,
                                "roc_auc_ovr": 0.63,
                                "out_of_target_prediction_rate": 0.4016,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (official_dir / "da" / "jobs" / "DA_SSDA10__CWRU_12k__seed42" / "metrics.json").write_text(
                json.dumps(
                    {
                        "job_id": "DA_SSDA10__CWRU_12k__seed42",
                        "target": "CWRU_12k",
                        "loco_grouping_mode": "native_condition",
                        "seed": 42,
                        "pseudo_label_audit": {"accuracy_mean": 0.42, "accuracy_std": 0.0, "macro_f1_mean": 0.45, "macro_f1_std": 0.0},
                        "summary": {
                            "n_folds": 1,
                            "macro_f1_mean": 0.49,
                            "macro_f1_std": 0.0,
                            "accuracy_mean": 0.45,
                            "accuracy_std": 0.0,
                            "balanced_accuracy_mean": 0.54,
                            "balanced_accuracy_std": 0.0,
                            "roc_auc_ovr_mean": 0.73,
                            "roc_auc_ovr_std": 0.0,
                            "out_of_target_prediction_rate": 0.0,
                        },
                        "per_fold": [
                            {
                                "test_condition": "Load_0HP",
                                "macro_f1": 0.49,
                                "accuracy": 0.45,
                                "balanced_accuracy": 0.54,
                                "roc_auc_ovr": 0.73,
                                "out_of_target_prediction_rate": 0.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (official_dir / "tl" / "jobs" / "TL_TabNet_FT__CWRU_12k__seed42" / "metrics.json").write_text(
                json.dumps(
                    {
                        "job_id": "TL_TabNet_FT__CWRU_12k__seed42",
                        "protocol": "TL",
                        "model_name": "TabNet_TL_FullFineTuning",
                        "target": "CWRU_12k",
                        "seed": 42,
                        "summary": {"n_folds": 1, "macro_f1_mean": 0.85, "macro_f1_std": 0.0, "accuracy_mean": 0.86, "accuracy_std": 0.0, "balanced_accuracy_mean": 0.85, "balanced_accuracy_std": 0.0, "roc_auc_ovr_mean": 0.95, "roc_auc_ovr_std": 0.0},
                        "per_fold": [{"test_condition": "Load_0HP", "macro_f1": 0.85, "accuracy": 0.86, "balanced_accuracy": 0.85, "roc_auc_ovr": 0.95}],
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "job_id": "TL_Baselines_VibData__CWRU_12k__seed42__RandomForest_VibData",
                        "protocol": "TL_LOCO_BASELINE_VIBDATA",
                        "model": "RandomForest_VibData",
                        "target": "CWRU_12k",
                        "seed": 42,
                        "n_folds": 1,
                        "macro_f1_mean": 0.91,
                        "macro_f1_std": 0.0,
                        "accuracy_mean": 0.90,
                        "accuracy_std": 0.0,
                        "balanced_accuracy_mean": 0.91,
                        "balanced_accuracy_std": 0.0,
                        "roc_auc_ovr_mean": 0.98,
                        "roc_auc_ovr_std": 0.0,
                    },
                    {
                        "job_id": "TL_TabNet_FT__CWRU_12k__seed42",
                        "protocol": "TL_LOCO",
                        "model": "TabNet_TL_FullFineTuning",
                        "target": "CWRU_12k",
                        "seed": 42,
                        "n_folds": 1,
                        "macro_f1_mean": 0.85,
                        "macro_f1_std": 0.0,
                        "accuracy_mean": 0.86,
                        "accuracy_std": 0.0,
                        "balanced_accuracy_mean": 0.85,
                        "balanced_accuracy_std": 0.0,
                        "roc_auc_ovr_mean": 0.95,
                        "roc_auc_ovr_std": 0.0,
                    },
                ]
            ).to_csv(official_dir / "paper_v2_summary.csv", index=False)

            csv_cmp, xlsx_cmp, full_xlsx = export_paper_v2_baselines_nested_cv_report(
                official_dir=official_dir,
                default_dir=None,
                nested_dir=nested_dir,
                output_dir=nested_dir,
            )
            self.assertTrue(csv_cmp.is_file())
            self.assertTrue(xlsx_cmp.is_file())
            self.assertTrue(full_xlsx.is_file())

            wb_full = openpyxl.load_workbook(full_xlsx)
            self.assertEqual(
                wb_full.sheetnames,
                [
                    "Resumo_Executivo",
                    "TL_LOCO",
                    "DA_SSDA_10_90",
                    "DG_8Classes",
                    "Todas_Metricas",
                    "Dados_Brutos",
                    "Best_Params_Nested_CV",
                ],
            )
            # Confirm Out_of_Target_Rate populated on both DG_8Classes and DA_SSDA_10_90 without N/A/NaN
            dg_ws = wb_full["DG_8Classes"]
            da_ws = wb_full["DA_SSDA_10_90"]
            dg_oot = str(dg_ws["H4"].value)
            da_oot = str(da_ws["H4"].value)
            self.assertIn("0.4016", dg_oot)
            self.assertIn("0.0000", da_oot)
            self.assertNotIn("N/A", dg_oot)
            self.assertNotIn("N/A", da_oot)

            bp_headers = [c.value for c in wb_full["Best_Params_Nested_CV"][3]]
            self.assertIn("best_inner_macro_f1", bp_headers)
            self.assertIn("outer_macro_f1", bp_headers)
            self.assertIn("best_params", bp_headers)


if __name__ == "__main__":
    unittest.main()

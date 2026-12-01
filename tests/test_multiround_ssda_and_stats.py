from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import studentized_range

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_da_dg_tl_report import export_report
from scripts.run_statistical_tests import (
    compute_exact_nemenyi_cd,
    compute_friedman_and_nemenyi,
    compute_paired_wilcoxon_stats,
    holm_bonferroni_adjust,
    run_statistical_analysis,
)
from src.experiments.run_da_dg_tl_matrix import (
    build_execution_plan,
    consolidate_matrix_summary,
    execute_matrix_plan,
)
from src.vibnet.data.registry import load_yaml_config
from src.vibnet.evaluation.da_dg_tl_protocol import (
    WindowRecord,
    create_loco_ssda_fold_splits,
    evaluate_dg_predictions_by_fold_specs,
    generate_multiround_fold_plans,
    resolve_round_schedule,
)
from src.vibnet.evaluation.da_dg_tl_runner import (
    NativeTLRecord,
    load_native_tl_dataset_records,
    resolve_tl_condition_group,
)


def _make_synthetic_tl_records(
    dataset_name: str,
    n_classes: int,
    n_conditions: int,
    recs_per_cell: int = 4,
    wins_per_rec: int = 2,
) -> Tuple[List[NativeTLRecord], List[np.ndarray]]:
    rng = np.random.default_rng(12345)
    records: List[NativeTLRecord] = []
    waves: List[np.ndarray] = []
    rec_counter = 0
    for cond_idx in range(n_conditions):
        cond_name = f"Cond_{cond_idx}"
        for cls_idx in range(n_classes):
            raw_cls = "Class_0" if cls_idx == 0 else f"Class_{cls_idx}"
            if dataset_name == "CWRU_48k":
                raw_cls = f"Class_{cls_idx + 1}"
            for r_i in range(recs_per_cell):
                rec_prefix = f"s{rec_counter:05d}"
                rec_counter += 1
                rec_key = f"{dataset_name}::{cond_name}::{raw_cls}::{rec_prefix}"
                rec_sha = f"sha_{rec_counter:08d}"
                for w_i in range(wins_per_rec):
                    sample_id = f"{dataset_name}/{cond_name}/{raw_cls}/{rec_prefix}_w{w_i:02d}.npy"
                    records.append(
                        NativeTLRecord(
                            sample_id=sample_id,
                            dataset=dataset_name,
                            condition=cond_name,
                            raw_class=raw_cls,
                            recording_prefix=rec_prefix,
                            recording_key=rec_key,
                            window_index=w_i,
                            recording_sha256=rec_sha,
                        )
                    )
                    amp = 0.5 if cls_idx == 0 else (1.0 + 0.3 * cls_idx)
                    waves.append((rng.normal(0.0, amp, size=256)).astype(np.float64))
    return records, waves


class TestMultiRoundSSDAAndStatisticalSuite(unittest.TestCase):
    def test_resolve_round_schedule_all_modes(self) -> None:
        expected_min30 = {
            "CWRU_12k": (4, 8, 32),
            "CWRU_48k": (3, 10, 30),
            "PU": (4, 8, 32),
            "HUST_Gearbox": (6, 5, 30),
            "UOEMD": (16, 2, 32),
        }
        for tgt, (f_exp, r_exp, eval_exp) in expected_min30.items():
            s1 = resolve_round_schedule(tgt, round_mode="single")
            self.assertEqual(s1["n_folds"], f_exp)
            self.assertEqual(s1["n_rounds"], 1)
            self.assertEqual(s1["total_evals"], f_exp)

            s30 = resolve_round_schedule(tgt, round_mode="min_30", target_min_evals=30)
            self.assertEqual(s30["n_folds"], f_exp)
            self.assertEqual(s30["n_rounds"], r_exp)
            self.assertEqual(s30["total_evals"], eval_exp)
            self.assertGreaterEqual(s30["total_evals"], 30)
            self.assertEqual(len(s30["round_seeds"]), r_exp)

        sexp = resolve_round_schedule("CWRU_48k", round_mode="explicit", explicit_seeds=[101, 202, 303])
        self.assertEqual(sexp["n_rounds"], 3)
        self.assertEqual(sexp["total_evals"], 9)
        self.assertEqual(sexp["round_seeds"], (101, 202, 303))

    def test_cwru_48k_exact_backtracking_10_rounds_disjoint_27_of_27(self) -> None:
        recs, _ = _make_synthetic_tl_records("CWRU_48k", n_classes=3, n_conditions=3, recs_per_cell=3)
        for sched_seed in range(20):
            sched = generate_multiround_fold_plans(
                records=recs,
                n_rounds=10,
                strategy="per_class_permuted",
                round_seeds=list(range(42, 52)),
                schedule_seed=sched_seed,
                dataset_name="CWRU_48k",
            )
            self.assertEqual(sched.n_rounds, 10)
            self.assertEqual(sched.n_folds_per_round, 3)
            self.assertEqual(sched.total_evaluations, 30)
            self.assertEqual(sched.unique_folds, 27)
            self.assertEqual(sched.unique_complete_rounds, 10)
            self.assertLessEqual(sched.max_fold_pair_overlap_after_disjoint, 1)

            # Round 0 MUST equal canonical coupled LOCO
            for fspec in sched.rounds[0]:
                self.assertEqual(len(set(fspec.class_test_conditions.values())), 1)

            # Rounds 0..8 MUST form 27/27 unique per-class test tuples
            first_9_folds = set()
            for r_i in range(9):
                for fspec in sched.rounds[r_i]:
                    tuple_key = tuple(sorted(fspec.class_test_conditions.items()))
                    self.assertNotIn(tuple_key, first_9_folds)
                    first_9_folds.add(tuple_key)
            self.assertEqual(len(first_9_folds), 27)

    def test_per_class_permuted_and_coupled_loco_all_5_geometries(self) -> None:
        geoms = [
            ("CWRU_12k", 4, 4, 8),
            ("CWRU_48k", 3, 3, 10),
            ("PU", 3, 4, 8),
            ("HUST_Gearbox", 3, 6, 5),
            ("UOEMD", 8, 16, 2),
        ]
        for ds_name, n_cls, n_cond, n_r in geoms:
            recs, _ = _make_synthetic_tl_records(ds_name, n_cls, n_cond, recs_per_cell=2, wins_per_rec=1)
            sched_perm = generate_multiround_fold_plans(
                records=recs,
                n_rounds=n_r,
                strategy="per_class_permuted",
                dataset_name=ds_name,
                schedule_seed=42,
            )
            expected_unique = 27 if ds_name == "CWRU_48k" else n_r * n_cond
            self.assertEqual(sched_perm.unique_folds, expected_unique)
            self.assertEqual(sched_perm.unique_complete_rounds, n_r)

            for round_specs in sched_perm.rounds:
                for sp in round_specs:
                    self.assertTrue(set(sp.train_indices).isdisjoint(set(sp.test_indices)))
                    for cls_name, held_grp in sp.class_test_conditions.items():
                        tr_grps = {
                            recs[i].condition for i in sp.train_indices if recs[i].raw_class == cls_name
                        }
                        self.assertNotIn(held_grp, tr_grps)

            sched_cpl = generate_multiround_fold_plans(
                records=recs,
                n_rounds=n_r,
                strategy="coupled_loco",
                dataset_name=ds_name,
            )
            self.assertEqual(sched_cpl.unique_folds, n_cond)
            self.assertEqual(sched_cpl.unique_complete_rounds, 1)

    def test_ssda_precomputed_permuted_folds_and_hust_gearbox_real_sha256_dedup(self) -> None:
        # 1. Synthetic precomputed permuted SSDA split check
        recs, _ = _make_synthetic_tl_records("CWRU_12k", n_classes=4, n_conditions=4, recs_per_cell=4, wins_per_rec=2)
        sched = generate_multiround_fold_plans(
            records=recs, n_rounds=2, strategy="per_class_permuted", schedule_seed=42
        )
        ssda_r1 = create_loco_ssda_fold_splits(
            records=recs,
            seed=43,
            labeled_fraction=0.10,
            min_recordings_per_class=1,
            precomputed_fold_specs=sched.rounds[1],
        )
        self.assertEqual(len(ssda_r1), 4)
        for f in ssda_r1:
            self.assertTrue(set(f.labeled_recording_keys).isdisjoint(f.unlabeled_recording_keys))
            self.assertTrue(set(f.labeled_recording_keys).isdisjoint(f.test_recording_keys))
            self.assertTrue(set(f.unlabeled_recording_keys).isdisjoint(f.test_recording_keys))

        # 2. Real read-only HUST_Gearbox SHA-256 deduplication + SSDA split verification
        hust_root = PROJECT_ROOT / "data" / "processed"
        if (hust_root / "HUST_Gearbox").is_dir():
            hust_recs, _ = load_native_tl_dataset_records(
                dataset_name="HUST_Gearbox",
                data_root=hust_root,
                load_waveforms=False,
                deduplicate_identical_recordings_by_sha256=True,
                grouping_mode="by_speed",
            )
            cond_groups = [
                resolve_tl_condition_group("HUST_Gearbox", r.condition, grouping_mode="by_speed")
                for r in hust_recs
            ]
            # Confirm Cond_30_0/s00082 and Cond_30_1/s00031 share exact same recording_key
            keys_dup = {
                r.recording_key
                for r in hust_recs
                if r.raw_class == "Class_Normal"
                and (
                    (r.condition == "Cond_30_0" and r.recording_prefix == "s00082")
                    or (r.condition == "Cond_30_1" and r.recording_prefix == "s00031")
                )
            }
            self.assertEqual(len(keys_dup), 1)
            only_key = next(iter(keys_dup))
            self.assertIn("sha256grp_", only_key)

            hust_sched = generate_multiround_fold_plans(
                records=hust_recs,
                n_rounds=2,
                strategy="per_class_permuted",
                condition_group_labels=cond_groups,
                dataset_name="HUST_Gearbox",
            )
            for r_idx in (0, 1):
                splits = create_loco_ssda_fold_splits(
                    records=hust_recs,
                    seed=42 + r_idx,
                    condition_group_labels=cond_groups,
                    labeled_fraction=0.10,
                    min_recordings_per_class=1,
                    precomputed_fold_specs=hust_sched.rounds[r_idx],
                )
                self.assertEqual(len(splits), 6)

    def test_statistical_tests_exact_formulas_edge_cases_and_coupled_dedup(self) -> None:
        # Exact Nemenyi CD check vs scipy formula
        cd = compute_exact_nemenyi_cd(n_models=4, n_blocks=30, alpha=0.05)
        q_exp = float(studentized_range.ppf(0.95, 4, np.inf) / math.sqrt(2.0))
        self.assertAlmostEqual(cd, q_exp * math.sqrt(4 * 5 / (6 * 30)), places=10)

        # Holm-Bonferroni check
        adj = holm_bonferroni_adjust([0.005, 0.04, 0.02])
        self.assertAlmostEqual(adj[0], 0.015, places=10)
        self.assertAlmostEqual(adj[2], 0.04, places=10)
        self.assertAlmostEqual(adj[1], 0.04, places=10)

        # Strict dominance rank-biserial r == +1.0
        w_dom = compute_paired_wilcoxon_stats([0.90 + 0.01 * i for i in range(10)], [0.80] * 10)
        self.assertEqual(w_dom["wins"], 10)
        self.assertEqual(w_dom["losses"], 0)
        self.assertAlmostEqual(w_dom["rank_biserial_r"], 1.0, places=10)
        self.assertLess(w_dom["p_raw"], 0.01)

        # Degenerate all-zero differences must not crash
        w_tie = compute_paired_wilcoxon_stats([0.95] * 8, [0.95] * 8)
        self.assertEqual(w_tie["ties"], 8)
        self.assertEqual(w_tie["p_raw"], 1.0)
        self.assertEqual(w_tie["rank_biserial_r"], 0.0)
        self.assertEqual(w_tie["note"], "all_zero_differences")

        # Degenerate constant Friedman block
        piv_const = pd.DataFrame({"M1": [0.9] * 5, "M2": [0.9] * 5, "M3": [0.9] * 5})
        fn_const = compute_friedman_and_nemenyi(piv_const)
        self.assertEqual(fn_const["friedman_p"], 1.0)

        # Verify coupled_loco multi-round emits deduplicated canonical fold check
        rows = []
        for tgt, n_f in (("CWRU_12k", 4), ("CWRU_48k", 3)):
            for r_i in range(3):
                for f_i in range(n_f):
                    for m_n, score in (
                        ("TabNet_SSDA_Prototype_FT", 0.92 + 0.01 * f_i),
                        ("TabNet_TL_FineTuning", 0.87 + 0.01 * f_i),
                        ("TabNet_TL_Scratch", 0.80 + 0.01 * f_i),
                    ):
                        rows.append(
                            {
                                "job_id": f"J_{m_n}_{tgt}_r{r_i}",
                                "protocol": "SSDA" if "SSDA" in m_n else "TL",
                                "feature_mode": "full_141",
                                "source_config": "S6_All7",
                                "target": tgt,
                                "fold_strategy": "coupled_loco",
                                "round_idx": r_i,
                                "round_seed": 42 + r_i,
                                "pretrain_seed": 42,
                                "fold_idx": f_i,
                                "fold_name": f"F{f_i}",
                                "split_signature": f"sig_{tgt}_{f_i}",
                                "model": m_n,
                                "macro_f1": score,
                                "accuracy": score,
                                "balanced_accuracy": score,
                                "roc_auc_ovr": np.nan,
                                "pseudo_label_macro_f1": np.nan,
                            }
                        )
        stat_out = run_statistical_analysis(pd.DataFrame(rows))
        self.assertTrue(
            any("CANONICAL_FOLDS_DEDUP" in s for s in stat_out["df_global"]["scope"].unique())
        )

    def test_dg_fold_spec_alignment_and_config_plan(self) -> None:
        cfg = load_yaml_config(PROJECT_ROOT / "configs" / "da_dg_tl_matrix.yaml")
        plan = build_execution_plan(
            config=cfg,
            protocols=["TL", "SSDA", "DG"],
            source_configs=["S6_All7"],
            targets=["CWRU_12k", "CWRU_48k"],
            seeds=[42],
            dg_feature_modes=["full_141"],
            fold_strategy="per_class_permuted",
            round_mode="min_30",
            target_min_evals=30,
            pretrain_seed=42,
        )
        self.assertEqual(plan["multiround_schedule_by_target"]["CWRU_12k"]["n_rounds"], 8)
        self.assertEqual(plan["multiround_schedule_by_target"]["CWRU_48k"]["n_rounds"], 10)
        # 2 datasets x (8 + 10 = 18 rounds) x 3 protocols = 54 jobs
        self.assertEqual(plan["total_planned_runs"], 54)

        # Synthetic DG alignment via sample_id excluding healthy subset
        recs = []
        for c_idx in range(3):
            for cls_idx, (raw_c, harm_c) in enumerate((("Class_0", "Normal"), ("Class_1", "Inner"), ("Class_2", "Outer"))):
                recs.append(
                    WindowRecord(
                        sample_id=f"PU/Cond_{c_idx}/{raw_c}/s{c_idx}_{cls_idx}_w00.npy",
                        dataset="PU",
                        condition=f"Cond_{c_idx}",
                        raw_class=raw_c,
                        harmonized_class=harm_c,
                        harmonized_class_id=cls_idx,
                        recording_prefix=f"s{c_idx}_{cls_idx}",
                        recording_key=f"PU::Cond_{c_idx}::{raw_c}::s{c_idx}_{cls_idx}",
                        window_index=0,
                    )
                )
        sched = generate_multiround_fold_plans(
            records=recs, n_rounds=2, strategy="per_class_permuted", label_attr="raw_class"
        )
        # Exclude Cond_0 Normal (index 0) simulating PU DG calibration exclusion
        eval_sids = [r.sample_id for i, r in enumerate(recs) if i != 0]
        y_t = ["Normal" if "Class_0" in sid else ("Inner" if "Class_1" in sid else "Outer") for sid in eval_sids]
        dg_res = evaluate_dg_predictions_by_fold_specs(
            fold_specs=sched.rounds[1],
            all_sample_ids=[r.sample_id for r in recs],
            eval_sample_ids=eval_sids,
            y_true=y_t,
            y_pred=y_t,
        )
        self.assertEqual(len(dg_res["per_fold"]), 3)
        self.assertAlmostEqual(dg_res["summary"]["macro_f1_mean"], 1.0, places=8)

    def test_synthetic_pipeline_fold_csv_stats_and_excel_export(self) -> None:
        # Build synthetic completed run directory and verify consolidate -> stats -> Excel report
        with tempfile.TemporaryDirectory() as tmpd:
            run_dir = Path(tmpd)
            jobs_dir = run_dir / "jobs"
            jobs_dir.mkdir(parents=True)

            exec_jobs = []
            plan_meta = {
                "experiment_id": "synthetic_test",
                "protocols": ["TL", "SSDA", "DG"],
                "fold_strategy": "per_class_permuted",
                "round_mode": "explicit",
                "pretrain_seed": 42,
                "jobs": exec_jobs,
            }

            rng = np.random.default_rng(7)
            for tgt, n_folds in (("CWRU_12k", 4), ("CWRU_48k", 3), ("PU", 4)):
                for r_idx in range(3):
                    seed = 42 + r_idx
                    for proto in ("TL", "SSDA", "DG"):
                        f_mode = "full_141"
                        jid = f"{proto}__S6_All7__{tgt}__r{r_idx:02d}_seed{seed}"
                        jdir = jobs_dir / jid
                        jdir.mkdir(parents=True)
                        exec_jobs.append(
                            {
                                "protocol": proto,
                                "feature_mode": f_mode,
                                "source_config": "S6_All7",
                                "target": tgt,
                                "seed": seed,
                                "round_idx": r_idx,
                                "execution_status": "READY",
                            }
                        )
                        if proto == "TL":
                            model_offsets = {
                                "TabNet_TL_FineTuning": 0.90,
                                "TabNet_TL_Scratch": 0.82,
                                "TabNet_TL_LinearProbing": 0.84,
                                "RandomForest_TL_LOCO": 0.85,
                                "SVM_TL_LOCO": 0.83,
                                "LightGBM_TL_LOCO": 0.86,
                            }
                        elif proto == "SSDA":
                            model_offsets = {
                                "TabNet_SSDA_Prototype_FT": 0.93,
                                "TabNet_SSDA_10pctOnly_Scratch": 0.72,
                                "TabNet_SSDA_Centroid100_Scratch": 0.80,
                                "RF_SSDA_10pctOnly": 0.74,
                                "RF_SSDA_Centroid100": 0.81,
                                "SVM_SSDA_10pctOnly": 0.71,
                                "SVM_SSDA_Centroid100": 0.79,
                                "LightGBM_SSDA_10pctOnly": 0.73,
                                "LightGBM_SSDA_Centroid100": 0.80,
                            }
                        else:
                            model_offsets = {
                                "TabNet_DG": 0.65,
                                "TabNet_DG_Scratch_SourceOnly": 0.55,
                                "RandomForest_DG_SourceOnly": 0.60,
                                "SVM_DG_SourceOnly": 0.58,
                                "LightGBM_DG_SourceOnly": 0.59,
                            }

                        models_payload = {}
                        models_macro = {}
                        models_loco_macro = {}
                        for m_name, base_v in model_offsets.items():
                            folds_list = []
                            for f_idx in range(n_folds):
                                val = float(np.clip(base_v + rng.normal(0.0, 0.015), 0.1, 0.999))
                                folds_list.append(
                                    {
                                        "fold_index": f_idx,
                                        "round_index": r_idx,
                                        "round_seed": seed,
                                        "test_condition": f"F{f_idx}",
                                        "split_signature": f"sig_{tgt}_{r_idx}_{f_idx}",
                                        "accuracy": val,
                                        "balanced_accuracy": val,
                                        "macro_f1": val,
                                        "weighted_f1": val,
                                        "precision_macro": val,
                                        "recall_macro": val,
                                        "roc_auc_ovr": val,
                                        "roc_auc_valid": True,
                                    }
                                )
                            m_mean = float(np.mean([f["macro_f1"] for f in folds_list]))
                            m_std = float(np.std([f["macro_f1"] for f in folds_list], ddof=0))
                            models_macro[m_name] = m_mean
                            models_loco_macro[m_name] = m_mean
                            if proto == "DG":
                                models_payload[m_name] = {
                                    "metrics": {
                                        "macro_f1": m_mean,
                                        "accuracy": m_mean,
                                        "balanced_accuracy": m_mean,
                                        "roc_auc_ovr": m_mean,
                                        "roc_auc_valid": True,
                                    },
                                    "loco_fold_breakdown": {
                                        "summary": {
                                            "n_folds": n_folds,
                                            "macro_f1_mean": m_mean,
                                            "macro_f1_std": m_std,
                                            "balanced_accuracy_mean": m_mean,
                                            "balanced_accuracy_std": m_std,
                                        },
                                        "per_fold": folds_list,
                                    },
                                }
                            else:
                                models_payload[m_name] = {
                                    "summary": {
                                        "n_folds": n_folds,
                                        "macro_f1_mean": m_mean,
                                        "macro_f1_std": m_std,
                                        "accuracy_mean": m_mean,
                                        "accuracy_std": m_std,
                                        "balanced_accuracy_mean": m_mean,
                                        "balanced_accuracy_std": m_std,
                                        "roc_auc_ovr_mean": m_mean,
                                        "roc_auc_ovr_std": m_std,
                                        "roc_auc_valid_folds": n_folds,
                                    },
                                    "per_fold": folds_list,
                                }

                        m_json = {
                            "status": "COMPLETED",
                            "protocol": proto,
                            "feature_mode": f_mode,
                            "source_config": "S6_All7",
                            "target": tgt,
                            "fold_strategy": "per_class_permuted",
                            "round_idx": r_idx,
                            "round_seed": seed,
                            "pretrain_seed": 42,
                            "seed": seed,
                            "elapsed_seconds": 1.0,
                            "models": models_payload,
                        }
                        if proto == "SSDA":
                            m_json["pseudo_label_audit"] = {
                                "latent_16d": {"macro_f1_mean": 0.88},
                                "raw_141d": {"macro_f1_mean": 0.78},
                            }
                        (jdir / "metrics.json").write_text(json.dumps(m_json), encoding="utf-8")
                        c_json = {
                            "status": "COMPLETED",
                            "protocol": proto,
                            "feature_mode": f_mode,
                            "source_config": "S6_All7",
                            "target": tgt,
                            "fold_strategy": "per_class_permuted",
                            "round_idx": r_idx,
                            "round_seed": seed,
                            "pretrain_seed": 42,
                            "seed": seed,
                            "elapsed_seconds": 1.0,
                            "models_macro_f1": models_macro,
                            "timestamp_utc": "2026-12-01T00:00:00Z",
                        }
                        if proto == "DG":
                            c_json["models_loco_macro_f1_mean"] = models_loco_macro
                        (jdir / "COMPLETED.json").write_text(json.dumps(c_json), encoding="utf-8")

            (run_dir / "execution_plan.json").write_text(json.dumps(plan_meta), encoding="utf-8")
            summary = consolidate_matrix_summary(run_dir)
            fold_csv = run_dir / "fold_level_results.csv"
            self.assertTrue(fold_csv.is_file())
            self.assertGreater(summary["fold_level_csv_rows"], 0)

            out_xlsx = run_dir / "relatorio.xlsx"
            out_md = run_dir / "resumo.md"
            audit = export_report(run_dir=run_dir, output_xlsx=out_xlsx, output_md=out_md)
            self.assertEqual(len(audit["missing_jobs"]), 0)
            self.assertEqual(len(audit["extra_jobs"]), 0)
            self.assertTrue(out_xlsx.is_file())
            wb = openpyxl.load_workbook(out_xlsx)
            self.assertIn("Testes_Estatisticos_Por_Dataset", wb.sheetnames)
            self.assertIn("Testes_Estatisticos_Global", wb.sheetnames)
            self.assertIn("SSDA_Proto10", wb.sheetnames)
            self.assertIn("TL_LOCO", wb.sheetnames)
            self.assertIn("DG_full_141", wb.sheetnames)


if __name__ == "__main__":
    unittest.main()

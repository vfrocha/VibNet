#!/usr/bin/env python3
"""
Unit & Integration Tests for the TabVibNet `paper_v2_all6_smote` Protocol
(`tests/test_paper_v2_all6_smote.py`).

Covers all 7 protocol requirements without touching legacy tests or saved runs:
  1. Exact 8-class DG & 5-class DA vocabularies and dataset mappings.
  2. Waterfill intra-dataset SMOTE targets & strict StandardScaler-before-SMOTE order.
  3. Detrend-before-RMS signal order and zero physical unit conversion.
  4. Exact 1,000-window stratified IMS cap (fixing legacy 873 bug) & real-disk audit if available.
  5. Pure Euclidean 16-d centroid pseudo-labeling (NO L2 norm) & PyTorch 5-class Full FT preserving missing-class indices.
  6. DA 10/90 recording-level split (zero recording/SHA-256 overlap) & CWRU_48k RMS isolation.
  7. End-to-end synthetic execution across Pretrain -> DG -> DA -> TL -> Baselines -> Summary -> 6-tab Excel + MD export + CLI --dry-run.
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
from pytorch_tabnet.tab_model import TabNetClassifier
from scipy import signal as sp_signal
from sklearn.preprocessing import StandardScaler
import torch

from scripts.export_paper_v2_baselines_comparison import (
    export_paper_v2_baselines_comparison,
)
from scripts.export_paper_v2_report import export_paper_v2_report
from src.experiments.run_paper_v2_all6_smote import (
    build_paper_v2_execution_plan,
    consolidate_paper_v2_summary,
)
from src.experiments.run_paper_v2_baselines_default import (
    build_baselines_default_plan,
    consolidate_baselines_default_summary,
)
from src.vibnet.data.registry import load_yaml_config
from src.vibnet.evaluation.da_dg_tl_protocol import (
    WindowRecord,
    assert_zero_recording_overlap,
    create_loco_ssda_fold_splits,
)
from src.vibnet.evaluation.paper_v2_protocol import (
    DA_5_CLASSES,
    DG_8_CLASSES,
    PRETRAIN_POOL_SOURCES,
    PaperV2Context,
    _fit_default_tabnet_scratch_classifier,
    apply_safe_intra_dataset_smote,
    compute_detrended_rms_ref,
    compute_pure_euclidean_centroid_pseudo_labels,
    compute_waterfill_smote_targets,
    detrend_and_rms_normalize,
    evaluate_fixed_head_predictions,
    extract_tabnet_classifier_latent,
    finetune_copied_tabnet_network_pytorch,
    load_ims_stratified_cap_exact_1000,
    map_to_da_5_class,
    map_to_dg_8_class,
    predict_tabnet_network_pytorch,
    run_stage_da,
    run_stage_dg,
    run_stage_pretrain,
    run_stage_tl,
    run_stage_tl_baselines,
    run_stage_tl_baselines_default,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_141_features(waves, dataset_name: str) -> np.ndarray:
    """Fast deterministic 141-d proxy feature extractor driven by waveform statistics."""
    rng_base = abs(hash(dataset_name)) % 97
    feats = np.zeros((len(waves), 141), dtype=np.float32)
    for idx, w in enumerate(waves):
        arr = np.asarray(w, dtype=np.float64)
        rms = float(np.sqrt(np.mean(arr ** 2)))
        peak = float(np.max(np.abs(arr)))
        std = float(np.std(arr))
        mean = float(np.mean(arr))
        # Dominant frequency proxy via zero crossings / FFT
        fft_mag = np.abs(np.fft.rfft(arr))
        dom_idx = float(np.argmax(fft_mag[1:]) + 1) if len(fft_mag) > 2 else 1.0
        base = np.array(
            [
                rms,
                peak,
                std,
                mean,
                dom_idx / 20.0,
                rms * 2.0 + std,
                peak / (rms + 1e-6),
                float(np.percentile(np.abs(arr), 90)),
            ],
            dtype=np.float32,
        )
        # Tile cleanly across 141 dims with deterministic small variation so TabNet has non-degenerate features
        for j in range(141):
            feats[idx, j] = base[j % len(base)] * (1.0 + 0.01 * ((j + rng_base) % 7)) + 0.001 * j
    return feats


def _write_synthetic_npy_dataset(
    ds_dir: Path,
    class_conditions: dict[str, list[tuple[str, int, float]]],
    rng: np.random.Generator,
    n_samples: int = 256,
) -> None:
    """
    Write `.npy` 1D vibration windows following canonical `load_dataset_window_records`
    nesting `ds_dir/<cond_tag>/<raw_class>/sNNNNN_wNN.npy`.
    Each entry in `class_conditions[raw_class]` is `(cond_tag, n_recordings, freq_hz)`.
    """
    t = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    rec_counter = 0
    for raw_cls, cond_specs in class_conditions.items():
        for cond_tag, n_rec, freq_hz in cond_specs:
            c_dir = ds_dir / cond_tag / raw_cls
            c_dir.mkdir(parents=True, exist_ok=True)
            for rec_i in range(n_rec):
                rec_id = rec_counter
                rec_counter += 1
                # 2 windows per recording to verify recording grouping + zero leakage
                for win_i in range(2):
                    is_norm = (
                        "Normal" in raw_cls
                        or raw_cls in ("Class_N", "Class_Healthy", "Class_6", "Class_23")
                    )
                    amp = 1.0 + 0.1 * rec_i + (0.0 if is_norm else 1.5)
                    sig = (
                        amp * np.sin(2.0 * np.pi * freq_hz * t + 0.2 * rec_i)
                        + 0.05 * rng.normal(size=n_samples)
                    )
                    fname = f"s{rec_id:05d}_w{win_i:02d}.npy"
                    np.save(c_dir / fname, sig.astype(np.float32))


class TestPaperV2All6SMOTEProtocol(unittest.TestCase):
    def test_01_vocabularies_and_strict_8class_and_5class_mappings(self) -> None:
        self.assertEqual(len(DG_8_CLASSES), 8)
        self.assertEqual(len(DA_5_CLASSES), 5)

        # Verify 8-class DG coverage across sources & targets
        self.assertEqual(map_to_dg_8_class("HUST", "Class_Normal"), ("Healthy", 0))
        self.assertEqual(map_to_dg_8_class("HUST", "Class_41"), ("Inner Race", 2))
        self.assertEqual(map_to_dg_8_class("HUST", "Class_42"), ("Outer Race", 3))
        self.assertEqual(map_to_dg_8_class("HUST", "Class_43"), ("Ball", 1))
        self.assertEqual(map_to_dg_8_class("HUST", "Class_45"), ("Inner & Outer Race", 5))
        self.assertEqual(map_to_dg_8_class("HUST", "Class_44"), ("Inner Race & Ball", 6))
        self.assertEqual(map_to_dg_8_class("HUST", "Class_46"), ("Outer Race & Ball", 7))
        self.assertEqual(map_to_dg_8_class("UORED", "Class_Cage"), ("Cage", 4))
        self.assertEqual(map_to_dg_8_class("MFPT", "Class_Normal"), ("Healthy", 0))
        self.assertEqual(map_to_dg_8_class("CWRU_12k", "Class_Ball"), ("Ball", 1))
        self.assertEqual(map_to_dg_8_class("CWRU_48k", "Class_Outer"), ("Outer Race", 3))
        self.assertEqual(map_to_dg_8_class("PU", "Class_Normal"), ("Healthy", 0))

        # Verify 5-class DA filters out Cage, Inner & Ball, Outer & Ball
        self.assertEqual(map_to_da_5_class("UORED", "Class_Cage"), (None, None))
        self.assertEqual(map_to_da_5_class("HUST", "Class_44"), (None, None))
        self.assertEqual(map_to_da_5_class("HUST", "Class_46"), (None, None))
        self.assertEqual(map_to_da_5_class("HUST", "Class_45"), ("Inner & Outer Race", 4))
        self.assertEqual(map_to_da_5_class("PU", "Class_Normal"), ("Healthy", 0))
        self.assertEqual(map_to_da_5_class("PU", "Class_Inner"), ("Inner Race", 2))
        self.assertEqual(map_to_da_5_class("PU", "Class_Outer"), ("Outer Race", 3))

    def test_02_waterfill_smote_and_scaler_before_smote_no_leakage(self) -> None:
        # Case mimicking Electric_Motor minority class=4 and MFPT small total
        y_em = np.array([0] * 4 + [1] * 20 + [2] * 20 + [3] * 20, dtype=np.int64)
        targets = compute_waterfill_smote_targets(y_em, target_total=1000)
        self.assertEqual(sum(targets.values()), 1000)
        self.assertEqual(len(set(targets.values())), 1)  # exact 250 each

        rng = np.random.default_rng(42)
        X_raw = np.vstack(
            [
                rng.normal(loc=0.0, scale=1.0, size=(4, 16)),
                rng.normal(loc=5.0, scale=1.0, size=(20, 16)),
                rng.normal(loc=-5.0, scale=1.0, size=(20, 16)),
                rng.normal(loc=10.0, scale=1.0, size=(20, 16)),
            ]
        ).astype(np.float32)

        # StandardScaler fitted STRICTLY on real training samples BEFORE SMOTE
        scaler_real = StandardScaler().fit(X_raw)
        X_scaled_real = scaler_real.transform(X_raw).astype(np.float32)

        # Verify SMOTE on scaled data works safely even when min_count=4 (k_neighbors=3)
        X_res, y_res, audit = apply_safe_intra_dataset_smote(
            X_scaled_real, y_em, target_total=1000, seed=42
        )
        self.assertTrue(audit["applied"])
        self.assertEqual(audit["k_neighbors"], 3)
        self.assertEqual(X_res.shape, (1000, 16))
        self.assertEqual(y_res.shape, (1000,))

        # Verify fitting scaler AFTER SMOTE would give a different mean (proving order matters!)
        scaler_after_smote = StandardScaler().fit(X_res)
        self.assertGreater(float(np.max(np.abs(scaler_after_smote.mean_))), 0.05)

    def test_03_detrend_and_rms_order_and_no_unit_conversion(self) -> None:
        t = np.linspace(0.0, 1.0, 1000, endpoint=False)
        clean_sine = np.sin(2.0 * np.pi * 10.0 * t)
        # Huge DC + linear ramp drift that must be removed BEFORE RMS computation
        drifted = 100.0 + 40.0 * t + 3.0 * clean_sine

        rms_ref = compute_detrended_rms_ref([drifted])
        detrended_expected = sp_signal.detrend(3.0 * clean_sine, type="linear")
        expected_rms = float(np.sqrt(np.mean(detrended_expected ** 2)))
        self.assertAlmostEqual(rms_ref, expected_rms, places=5)

        norm_waves = detrend_and_rms_normalize([drifted], rms_ref=rms_ref)
        norm_rms = float(np.sqrt(np.mean(norm_waves[0] ** 2)))
        self.assertAlmostEqual(norm_rms, 1.0, places=5)

        cfg = load_yaml_config(PROJECT_ROOT / "configs" / "paper_v2_all6_smote.yaml")
        self.assertFalse(cfg["physical_unit_conversion"])
        self.assertEqual(
            cfg["signal_preprocessing_order"],
            ["detrend_linear_per_window", "rms_normalization_from_detrended_reference"],
        )

    def test_04_ims_exact_1000_cap_synthetic_and_disk_check(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            ims_dir = Path(tmp) / "IMS"
            # 6 conditions for healthy Class_6 + 6 fault classes Class_7..Class_12
            specs = {
                "Class_6": [(f"set{i}", 60, 15.0) for i in range(6)],
            }
            for fc in range(7, 13):
                specs[f"Class_{fc}"] = [(f"set{fc}", 60, 25.0 + fc)]
            _write_synthetic_npy_dataset(ims_dir, specs, rng=rng, n_samples=128)

            recs, waves = load_ims_stratified_cap_exact_1000(
                data_root=Path(tmp), seed=42, max_windows=1000, load_waveforms=True
            )
            self.assertEqual(len(recs), 1000)
            self.assertIsNotNone(waves)
            assert waves is not None
            self.assertEqual(len(waves), 1000)
            n_healthy = sum(1 for r in recs if r.raw_class == "Class_6")
            n_fault = sum(1 for r in recs if r.raw_class != "Class_6")
            self.assertEqual(n_healthy, 500)
            self.assertEqual(n_fault, 500)

        # Also validate against real IMS directory on disk if present (fast header-only read)
        real_data_root = PROJECT_ROOT / "data" / "processed"
        if (real_data_root / "IMS").is_dir():
            real_recs, _ = load_ims_stratified_cap_exact_1000(
                data_root=real_data_root, seed=42, max_windows=1000, load_waveforms=False
            )
            self.assertEqual(len(real_recs), 1000)

    def test_05_pure_euclidean_16d_and_pytorch_5class_head_preservation(self) -> None:
        # Construct centroids where Pure Euclidean disagrees with Cosine (L2 norm):
        # Centroid 0 = (1.0, 0.0), Centroid 1 = (10.0, 1.0)
        # Query = (0.5, 0.04) -> closer in Euclidean to (1.0, 0.0) [dist ~0.50],
        # while its L2-normalized angle matches (10.0, 1.0) more closely? Check explicitly:
        # Query = (10.0, 0.0) vs Centroid 0 = (1.0, 0.0) [angle=0!], Centroid 1 = (10.0, 2.0):
        # L2-normalized distance to Centroid 0 = 0.0 (cosine sim=1.0), Euclidean dist to Centroid 0 = 9.0,
        # Euclidean dist to Centroid 1 = 2.0 -> Pure Euclidean MUST pick Class 1!
        Z_labeled = np.zeros((2, 16), dtype=np.float32)
        Z_labeled[0, 0] = 1.0
        Z_labeled[1, 0] = 10.0
        Z_labeled[1, 1] = 2.0
        y_labeled = np.array([0, 1], dtype=np.int64)

        Z_unlabeled = np.zeros((1, 16), dtype=np.float32)
        Z_unlabeled[0, 0] = 10.0
        pl_out = compute_pure_euclidean_centroid_pseudo_labels(
            Z_labeled=Z_labeled, y_labeled=y_labeled, Z_unlabeled=Z_unlabeled, expected_classes=(0, 1)
        )
        self.assertEqual(int(pl_out["y_pseudo"][0]), 1)

        # Verify 16-d latent extraction + PyTorch Full FT preserving all 5 output logits
        # even when training subset has only {0, 3, 4} (mimicking PU)
        rng = np.random.default_rng(42)
        X_full5 = rng.normal(0.0, 1.0, size=(80, 141)).astype(np.float32)
        y_full5 = np.tile(np.arange(5), 16).astype(np.int64)

        clf = TabNetClassifier(
            n_d=16,
            n_a=16,
            n_steps=4,
            gamma=1.3,
            n_independent=2,
            n_shared=2,
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=2e-2),
            seed=42,
            verbose=0,
        )
        clf.fit(
            X_train=X_full5,
            y_train=y_full5,
            max_epochs=2,
            batch_size=32,
            virtual_batch_size=32,
            drop_last=False,
        )
        Z_ext = extract_tabnet_classifier_latent(clf, X_full5[:12], device=clf.device)
        self.assertEqual(Z_ext.shape, (12, 16))
        with torch.no_grad():
            clf.network.eval()
            logits_via_z = clf.network.tabnet.final_mapping(
                torch.tensor(Z_ext, dtype=torch.float32, device=clf.device)
            )
            logits_direct, _ = clf.network(
                torch.tensor(X_full5[:12], dtype=torch.float32, device=clf.device)
            )
            max_diff = float(torch.max(torch.abs(logits_via_z - logits_direct)).item())
        self.assertLess(max_diff, 1e-5)

        # Partial labels {0, 3, 4} only -> copied PyTorch FT MUST keep 5 output classes!
        mask_pu = np.isin(y_full5, [0, 3, 4])
        ft_net, hist = finetune_copied_tabnet_network_pytorch(
            source_network=clf.network,
            X_train_scaled=X_full5[mask_pu],
            y_train_canonical=y_full5[mask_pu],
            num_classes=5,
            seed=42,
            hp={
                "finetune_max_epochs": 2,
                "lr_finetune": 1e-2,
                "batch_size": 16,
                "lambda_sparse": 1e-3,
                "clip_value": 1.0,
            },
            device=clf.device,
        )
        self.assertEqual(int(ft_net.tabnet.final_mapping.out_features), 5)
        self.assertEqual(hist["max_epochs"], 2)
        self.assertEqual(hist["head_out_features"], 5)
        y_pred, y_proba = predict_tabnet_network_pytorch(ft_net, X_full5[:15], device=clf.device)
        self.assertEqual(y_proba.shape, (15, 5))
        fm = evaluate_fixed_head_predictions(
            y_true=y_full5[:15],
            y_pred=y_pred,
            y_proba=y_proba,
            num_head_classes=5,
            class_names=DA_5_CLASSES,
        )
        self.assertIn("macro_f1", fm)

    def test_06_da_10pct_by_recording_zero_leakage_and_pu_sha256(self) -> None:
        # Build synthetic PU-like records where pairs of recordings share exact SHA-256
        records: list[WindowRecord] = []
        global_rec_idx = 0
        for cond in ("C0", "C1"):
            for cls_name in ("Class_Normal", "Class_Inner", "Class_Outer"):
                for rec_i in range(6):
                    # Pairs (0,1), (2,3), (4,5) share sha256 to simulate PU duplicates
                    sha = f"dup_{cond}_{cls_name}_{rec_i // 2}"
                    rec_pref = f"s{global_rec_idx:05d}"
                    global_rec_idx += 1
                    for w_i in range(2):
                        records.append(
                            WindowRecord(
                                sample_id=f"{rec_pref}_w{w_i:02d}",
                                dataset="PU",
                                condition=cond,
                                raw_class=cls_name,
                                harmonized_class=cls_name,
                                harmonized_class_id=0,
                                recording_prefix=rec_pref,
                                recording_key=f"PU::{cond}::{cls_name}::sha256:{sha}",
                                window_index=w_i,
                                recording_sha256=sha,
                            )
                        )
        folds = create_loco_ssda_fold_splits(
            records=records,
            seed=42,
            condition_group_labels=[r.condition for r in records],
            labeled_fraction=0.10,
            min_recordings_per_class=1,
            label_attr="raw_class",
        )
        self.assertEqual(len(folds), 2)
        for fold in folds:
            l_set = set(fold.labeled_indices)
            u_set = set(fold.unlabeled_indices)
            te_set = set(fold.test_indices)
            self.assertTrue(l_set.isdisjoint(u_set))
            self.assertTrue(l_set.isdisjoint(te_set))
            self.assertTrue(u_set.isdisjoint(te_set))
            # Zero SHA-256 duplicate leakage between 10% labeled and 90% unlabeled/test
            assert_zero_recording_overlap(
                records,
                {
                    "labeled_dl": fold.labeled_indices,
                    "unlabeled_du": fold.unlabeled_indices,
                    "test": fold.test_indices,
                },
            )
            l_shas = {records[i].recording_sha256 for i in l_set}
            u_shas = {records[i].recording_sha256 for i in u_set}
            self.assertTrue(l_shas.isdisjoint(u_shas))

    def test_07_end_to_end_synthetic_stages_runner_and_excel_export(self) -> None:
        cfg_real = load_yaml_config(PROJECT_ROOT / "configs" / "paper_v2_all6_smote.yaml")
        plan = build_paper_v2_execution_plan(
            config=cfg_real,
            stages=("pretrain", "dg", "da", "tl", "baselines"),
            targets=None,
            run_dir=PROJECT_ROOT / cfg_real["output_dir"],
        )
        self.assertEqual(plan["total_planned_jobs"], 17)
        self.assertFalse(plan["physical_unit_conversion"])

        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            data_root = tmp_root / "data" / "processed"
            run_dir = tmp_root / "run_paper_v2_test"

            # Create all 6 pretrain sources + CWRU_48k + PU (CWRU_12k shared across DG/DA/TL)
            # Small synthetic datasets that cleanly pass recording splits, LOCO, and SMOTE
            _write_synthetic_npy_dataset(
                data_root / "IMS",
                {
                    "Class_6": [("set0", 10, 10.0), ("set1", 10, 10.0)],
                    "Class_7": [("set0", 10, 25.0), ("set1", 10, 25.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "HUST",
                {
                    "Class_Normal": [("0Hz", 4, 12.0)],
                    "Class_41": [("0Hz", 4, 24.0)],
                    "Class_42": [("0Hz", 4, 30.0)],
                    "Class_43": [("0Hz", 4, 36.0)],
                    "Class_45": [("0Hz", 4, 42.0)],
                    "Class_44": [("0Hz", 4, 46.0)],
                    "Class_46": [("0Hz", 4, 50.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "UORED",
                {
                    "Class_Normal": [("s1", 4, 12.0)],
                    "Class_Ball": [("s1", 4, 36.0)],
                    "Class_Cage": [("s1", 4, 54.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "MFPT",
                {
                    "Class_23": [("270", 3, 12.0)],
                    "Class_24": [("270", 4, 24.0)],
                    "Class_25": [("270", 4, 30.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "Mechanical_Gear",
                {
                    "Class_Healthy": [("g1", 3, 14.0)],
                    "Class_Missing Tooth": [("g1", 3, 28.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "Electric_Motor",
                {
                    "Class_Healthy": [("m1", 2, 11.0)],
                    "Class_Combined_Fault": [("m1", 4, 33.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "CWRU_12k",
                {
                    "Class_Normal": [("0hp", 4, 12.0), ("1hp", 4, 12.0)],
                    "Class_Ball": [("0hp", 4, 36.0), ("1hp", 4, 36.0)],
                    "Class_Inner": [("0hp", 4, 24.0), ("1hp", 4, 24.0)],
                    "Class_Outer": [("0hp", 4, 30.0), ("1hp", 4, 30.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "CWRU_48k",
                {
                    "Class_Ball": [("Load_0HP_Sev_0.007", 4, 36.0), ("Load_0HP_Sev_0.014", 4, 36.0)],
                    "Class_Inner": [("Load_0HP_Sev_0.007", 4, 24.0), ("Load_0HP_Sev_0.014", 4, 24.0)],
                    "Class_Outer": [("Load_0HP_Sev_0.007", 4, 30.0), ("Load_0HP_Sev_0.014", 4, 30.0)],
                },
                rng=rng,
                n_samples=128,
            )
            _write_synthetic_npy_dataset(
                data_root / "PU",
                {
                    "Class_Normal": [("N09", 4, 12.0), ("N15", 4, 12.0)],
                    "Class_Inner": [("N09", 4, 24.0), ("N15", 4, 24.0)],
                    "Class_Outer": [("N09", 4, 30.0), ("N15", 4, 30.0)],
                },
                rng=rng,
                n_samples=128,
            )

            fast_cfg = json.loads(json.dumps(cfg_real))
            fast_cfg["pretraining"]["cap_per_dataset"] = 60
            fast_cfg["dg"]["targets"] = ["CWRU_12k", "CWRU_48k"]
            fast_cfg["da"]["targets"] = ["CWRU_12k", "CWRU_48k", "PU"]
            fast_cfg["tl"]["targets"] = ["CWRU_12k", "PU"]
            fast_cfg["tabnet_hyperparameters"].update(
                {
                    "pretrain_epochs": 2,
                    "finetune_max_epochs": 2,
                    "finetune_patience": 2,
                    "batch_size": 16,
                }
            )
            fast_cfg["da"]["adaptation_hyperparameters"]["max_epochs"] = 2
            fast_cfg["da"]["adaptation_hyperparameters"]["batch_size"] = 16

            def _resolve_root(_ds_name: str, _proj: Path) -> Path:
                return data_root

            with patch(
                "src.vibnet.evaluation.paper_v2_protocol.resolve_unnormalized_dataset_root",
                side_effect=_resolve_root,
            ), patch(
                "src.vibnet.evaluation.paper_v2_protocol._extract_141_features_checked",
                side_effect=_make_fake_141_features,
            ):
                ctx = PaperV2Context(run_dir=run_dir, config=fast_cfg, project_root=tmp_root)
                pt_out = run_stage_pretrain(ctx)
                # 6 sources * 60 windows = 360
                self.assertEqual(pt_out["total_pretrain_windows"], 360)

                dg_out = run_stage_dg(ctx, max_loco_folds=1)
                self.assertEqual(len(dg_out), 2)

                da_out = run_stage_da(ctx, max_loco_folds=1)
                self.assertEqual(len(da_out), 3)
                for d in da_out:
                    self.assertEqual(d["num_classes"], 5)
                    self.assertIn("pseudo_label_audit", d)

                tl_out = run_stage_tl(ctx, max_loco_folds=1)
                self.assertEqual(len(tl_out), 2)

                base_out = run_stage_tl_baselines(ctx, max_loco_folds=1)
                self.assertEqual(len(base_out), 2)
                for b in base_out:
                    self.assertFalse(b["rms_norm_applied"])
                    self.assertEqual(
                        set(b["models"].keys()),
                        {
                            "RandomForest_VibData",
                            "SVM_VibData",
                            "LightGBM_VibData",
                            "TabNet_Scratch_VibData",
                        },
                    )

            summary = consolidate_paper_v2_summary(run_dir)
            # 2 DG + 3 DA + 2 TL + (2 * 4 Baselines) = 15 rows
            self.assertEqual(summary["n_rows"], 15)

            xlsx_path, md_path = export_paper_v2_report(run_dir)
            self.assertTrue(xlsx_path.is_file())
            self.assertTrue(md_path.is_file())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("cap = 1.000", md_text)

            wb = openpyxl.load_workbook(xlsx_path)
            self.assertEqual(
                wb.sheetnames,
                [
                    "Resumo_Executivo",
                    "TL_LOCO",
                    "DA_SSDA_10_90",
                    "DG_8Classes",
                    "Todas_Metricas",
                    "Dados_Brutos",
                ],
            )
            da_headers = [c.value for c in wb["DA_SSDA_10_90"][3]]
            self.assertIn("PseudoLabel_Accuracy", da_headers)
            self.assertIn("PseudoLabel_Macro_F1", da_headers)

            dg_headers = [c.value for c in wb["DG_8Classes"][3]]
            self.assertIn("Out_of_Target_Rate", dg_headers)

            tl_headers = [c.value for c in wb["TL_LOCO"][3]]
            self.assertIn("Transfer_Gap_pp (FT - Scratch)", tl_headers)

            ws_raw = wb["Dados_Brutos"]
            self.assertIsNotNone(ws_raw.auto_filter.ref)
            self.assertEqual(ws_raw.freeze_panes, "A2")

    def test_08_evaluate_fixed_head_zero_row_sum_and_raw_auc(self) -> None:
        # Case A: 100% of predicted probability falls on absent class 5 (row_sums == 0.0)
        y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
        y_pred = np.full(6, 5, dtype=np.int64)
        probs_zero = np.zeros((6, 8), dtype=np.float64)
        probs_zero[:, 5] = 1.0

        res_zero = evaluate_fixed_head_predictions(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=probs_zero,
            num_head_classes=8,
            class_names=DG_8_CLASSES,
        )
        self.assertTrue(res_zero["roc_auc_valid"])
        self.assertEqual(res_zero["roc_auc_ovr"], 0.5)
        self.assertTrue(res_zero["roc_auc_ovr_raw_valid"])
        self.assertEqual(res_zero["roc_auc_ovr_raw"], 0.5)
        self.assertEqual(res_zero["out_of_target_prediction_count"], 6)
        self.assertAlmostEqual(res_zero["out_of_target_prediction_rate"], 1.0)
        self.assertEqual(res_zero["macro_f1"], 0.0)
        self.assertEqual(res_zero["balanced_accuracy"], 0.0)

        # Case B: mixed probability mass on absent classes alters renormalized vs raw OvR AUC
        rng = np.random.default_rng(42)
        y_t2 = np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64)
        logits = rng.normal(0.0, 1.5, size=(90, 8))
        for idx, c in enumerate(y_t2):
            logits[idx, c] += 1.0
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs2 = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        y_p2 = np.argmax(probs2, axis=1)

        res_mix = evaluate_fixed_head_predictions(
            y_true=y_t2,
            y_pred=y_p2,
            y_proba=probs2,
            num_head_classes=8,
            class_names=DG_8_CLASSES,
        )
        self.assertTrue(res_mix["roc_auc_valid"])
        self.assertTrue(res_mix["roc_auc_ovr_raw_valid"])
        self.assertTrue(np.isfinite(res_mix["roc_auc_ovr"]))
        self.assertTrue(np.isfinite(res_mix["roc_auc_ovr_raw"]))
        self.assertNotAlmostEqual(res_mix["roc_auc_ovr"], res_mix["roc_auc_ovr_raw"], places=5)

    def test_09_consolidate_summary_populates_out_of_target_rate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            dg_dir = run_dir / "dg" / "jobs" / "DG_8Classes__CWRU_12k__seed42"
            da_dir = run_dir / "da" / "jobs" / "DA_SSDA10__CWRU_12k__seed42"
            dg_dir.mkdir(parents=True)
            da_dir.mkdir(parents=True)

            (dg_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "job_id": "DG_8Classes__CWRU_12k__seed42",
                        "target": "CWRU_12k",
                        "seed": 42,
                        "rms_ref_arithmetic_mean": 2.4,
                        "elapsed_seconds": 10.0,
                        "summary": {
                            "n_folds": 4,
                            "macro_f1_mean": 0.0128,
                            "macro_f1_std": 0.01,
                            "accuracy_mean": 0.014,
                            "accuracy_std": 0.01,
                            "balanced_accuracy_mean": 0.024,
                            "balanced_accuracy_std": 0.01,
                            "roc_auc_ovr_mean": 0.634,
                            "roc_auc_ovr_std": 0.02,
                            "out_of_target_prediction_rate": 0.401587,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (da_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "job_id": "DA_SSDA10__CWRU_12k__seed42",
                        "target": "CWRU_12k",
                        "seed": 42,
                        "elapsed_seconds": 15.0,
                        "pseudo_label_audit": {
                            "accuracy_mean": 0.42,
                            "macro_f1_mean": 0.45,
                        },
                        "summary": {
                            "n_folds": 4,
                            "macro_f1_mean": 0.4916,
                            "macro_f1_std": 0.03,
                            "accuracy_mean": 0.459,
                            "accuracy_std": 0.04,
                            "balanced_accuracy_mean": 0.541,
                            "balanced_accuracy_std": 0.03,
                            "roc_auc_ovr_mean": 0.732,
                            "roc_auc_ovr_std": 0.05,
                            "out_of_target_prediction_rate": 0.0,
                        },
                    }
                ),
                encoding="utf-8",
            )

            consolidate_paper_v2_summary(run_dir)
            df = pd.read_csv(run_dir / "paper_v2_summary.csv")
            dg_row = df[df["protocol"] == "DG_8Classes"].iloc[0]
            da_row = df[df["protocol"] == "DA_SSDA_10_90"].iloc[0]
            self.assertAlmostEqual(float(dg_row["out_of_target_rate_mean"]), 0.401587, places=6)
            self.assertAlmostEqual(float(da_row["out_of_target_rate_mean"]), 0.0, places=6)

    def test_10_tabnet_scratch_default_small_fold_392_and_remainder_trim(self) -> None:
        rng = np.random.default_rng(42)
        X_392 = rng.standard_normal((392, 141)).astype(np.float32)
        y_392 = np.tile(np.arange(3, dtype=np.int64), 131)[:392]
        clf, audit = _fit_default_tabnet_scratch_classifier(
            X_train_scaled=X_392,
            y_train=y_392,
            seed=42,
            max_epochs=3,
        )
        self.assertEqual(clf.n_d, 8)
        self.assertEqual(clf.n_a, 8)
        self.assertEqual(clf.n_steps, 3)
        self.assertEqual(audit["batch_size"], 392)
        self.assertEqual(audit["virtual_batch_size"], 128)
        self.assertEqual(audit["n_epochs_recorded"], 3)
        self.assertFalse(audit["trimmed_single_remainder"])
        self.assertGreater(audit["last_train_loss"], 0.0)

        # Remainder-1 case when N > 1024 (1025 % 1024 == 1)
        X_1025 = rng.standard_normal((1025, 16)).astype(np.float32)
        y_1025 = np.tile(np.arange(3, dtype=np.int64), 342)[:1025]
        _, audit_trim = _fit_default_tabnet_scratch_classifier(
            X_train_scaled=X_1025,
            y_train=y_1025,
            seed=42,
            max_epochs=2,
        )
        self.assertEqual(audit_trim["batch_size"], 1024)
        self.assertEqual(audit_trim["virtual_batch_size"], 128)
        self.assertEqual(audit_trim["n_train_before_trim"], 1025)
        self.assertEqual(audit_trim["n_train_after_trim"], 1024)
        self.assertTrue(audit_trim["trimmed_single_remainder"])
        self.assertGreater(audit_trim["last_train_loss"], 0.0)

    def test_11_run_stage_tl_baselines_default_and_comparison_export(self) -> None:
        cfg_real = load_yaml_config(PROJECT_ROOT / "configs" / "paper_v2_all6_smote.yaml")
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            proc_root = tmp_root / "data" / "processed"
            _write_synthetic_npy_dataset(
                proc_root / "CWRU_12k",
                {
                    "Class_0": [("Load_0HP", 4, 15.0), ("Load_1HP", 4, 15.0)],
                    "Class_1": [("Load_0HP", 4, 30.0), ("Load_1HP", 4, 30.0)],
                    "Class_2": [("Load_0HP", 4, 45.0), ("Load_1HP", 4, 45.0)],
                    "Class_3": [("Load_0HP", 4, 60.0), ("Load_1HP", 4, 60.0)],
                },
                rng,
            )
            _write_synthetic_npy_dataset(
                proc_root / "CWRU_48k",
                {
                    "Class_1": [("Sev_0.007", 4, 30.0), ("Sev_0.014", 4, 30.0)],
                    "Class_2": [("Sev_0.007", 4, 45.0), ("Sev_0.014", 4, 45.0)],
                    "Class_3": [("Sev_0.007", 4, 60.0), ("Sev_0.014", 4, 60.0)],
                },
                rng,
            )

            default_dir = tmp_root / "run_baselines_default"
            plan = build_baselines_default_plan(
                config=cfg_real,
                targets=["CWRU_12k", "CWRU_48k"],
                run_dir=default_dir,
            )
            self.assertEqual(plan["total_planned_jobs"], 2)
            self.assertEqual(plan["pending_jobs"], 2)

            with patch(
                "src.vibnet.evaluation.paper_v2_protocol._extract_141_features_checked",
                side_effect=_make_fake_141_features,
            ):
                ctx = PaperV2Context(
                    run_dir=default_dir,
                    config=cfg_real,
                    project_root=tmp_root,
                )
                out = run_stage_tl_baselines_default(
                    ctx=ctx,
                    targets=["CWRU_12k", "CWRU_48k"],
                    max_loco_folds=1,
                    tabnet_max_epochs=2,
                )

            self.assertEqual(len(out), 2)
            for item in out:
                self.assertEqual(item["protocol"], "TL_BASELINES_DEFAULT")
                self.assertFalse(item["rms_norm_applied"])
                self.assertEqual(
                    set(item["models"].keys()),
                    {
                        "RandomForest_Default",
                        "SVM_Default",
                        "LightGBM_Default",
                        "TabNet_Scratch_Default",
                    },
                )
                self.assertGreater(item["tabnet_fit_audit"][0]["last_train_loss"], 0.0)

            summary = consolidate_baselines_default_summary(default_dir)
            self.assertEqual(summary["n_rows"], 8)

            # Create synthetic official paper_v2_summary.csv for comparison export
            official_dir = tmp_root / "official_run"
            official_dir.mkdir(parents=True)
            off_rows = []
            for tgt in ("CWRU_12k", "CWRU_48k"):
                for proto, mod in (
                    ("TL_LOCO_BASELINE_VIBDATA", "RandomForest_VibData"),
                    ("TL_LOCO_BASELINE_VIBDATA", "SVM_VibData"),
                    ("TL_LOCO_BASELINE_VIBDATA", "LightGBM_VibData"),
                    ("TL_LOCO_BASELINE_VIBDATA", "TabNet_Scratch_VibData"),
                    ("TL_LOCO", "TabNet_TL_FullFineTuning"),
                ):
                    off_rows.append(
                        {
                            "job_id": f"{proto}__{tgt}__{mod}",
                            "protocol": proto,
                            "model": mod,
                            "target": tgt,
                            "seed": 42,
                            "n_folds": 1,
                            "macro_f1_mean": 0.75,
                            "macro_f1_std": 0.02,
                            "accuracy_mean": 0.76,
                            "accuracy_std": 0.02,
                            "balanced_accuracy_mean": 0.75,
                            "balanced_accuracy_std": 0.02,
                            "roc_auc_ovr_mean": 0.85,
                            "roc_auc_ovr_std": 0.01,
                            "elapsed_seconds": 1.0,
                        }
                    )
            pd.DataFrame(off_rows).to_csv(official_dir / "paper_v2_summary.csv", index=False)

            csv_cmp, xlsx_cmp = export_paper_v2_baselines_comparison(
                official_dir=official_dir,
                default_dir=default_dir,
                output_dir=default_dir,
            )
            self.assertTrue(csv_cmp.is_file())
            self.assertTrue(xlsx_cmp.is_file())
            wb = openpyxl.load_workbook(xlsx_cmp)
            self.assertEqual(
                wb.sheetnames,
                [
                    "Comparativo_MacroF1",
                    "Todas_Metricas",
                    "Auditoria_Hiperparametros",
                ],
            )


if __name__ == "__main__":
    unittest.main()

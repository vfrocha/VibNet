#!/usr/bin/env python3
"""
Unit and synthetic end-to-end tests for VibNet-1D Wave 4 modules:
  - `phys3_channel` preprocessing (`src.vibnet.signal.preprocessing`)
  - `norm_layer='batch'|'instance'`, `sincnet_1d`, `tcn_se_1d`, and legacy cache loading
  - Explicit adaptation: AdaBN, TENT, CORAL, MMD, confidence pseudo-labeling
  - Hybrid fusion: Late Fusion (LGBM/MLP), Cross-Modal Gated Fusion (GMU), alignment guards
  - Wave 4 config, runner end-to-end (Blocks A/B/C/D), resume, and statistical test compatibility
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from experiments.time_domain.run_time_benchmark import (
    build_wave_execution_plan,
    execute_wave_benchmark,
)
from scripts.run_statistical_tests import load_fold_level_dataframe, run_statistical_analysis
from src.vibnet.data.registry import load_yaml_config
from src.vibnet.signal.adaptation import (
    adabn_adapt_and_predict,
    coral_loss,
    generate_confidence_pseudo_labels,
    mmd_rbf_loss,
    tent_adapt_and_predict,
    train_ssda_with_alignment,
)
from src.vibnet.signal.fusion import (
    GatedMultimodalFusionNet,
    TabularMLP141,
    fit_predict_gated_fusion_fold,
    fit_predict_late_fusion_fold,
    load_or_extract_tabular_141,
    verify_recording_key_alignment,
)
from src.vibnet.signal.models import (
    SUPPORTED_1D_ARCHITECTURES,
    SUPPORTED_NORM_LAYERS,
    TCNSEBackbone1D,
    TimeDomainClassifier,
    build_1d_backbone,
)
from src.vibnet.signal.preprocessing import (
    SignalPreprocessor,
    compute_phys3_channels,
    get_norm_mode_in_channels,
)
from src.vibnet.signal.pretraining import build_pretrain_cache_key
from tests.test_vibnet_signal_pipeline import _make_sine_wave, _write_synthetic_dataset_tree

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fake_141_extractor(waveforms, dataset_name: str) -> np.ndarray:
    rng = np.random.default_rng(abs(hash(dataset_name)) % (2**32))
    out = np.zeros((len(waveforms), 141), dtype=np.float32)
    for i, w in enumerate(waveforms):
        arr = np.asarray(w, dtype=np.float32).ravel()
        out[i, 0] = float(np.mean(arr))
        out[i, 1] = float(np.std(arr))
        out[i, 2] = float(np.max(np.abs(arr)))
        out[i, 3:] = rng.normal(scale=0.1, size=138).astype(np.float32)
    return out


class TestVibNetWave4(unittest.TestCase):
    def test_01_phys3_channel_preprocessing(self) -> None:
        self.assertEqual(get_norm_mode_in_channels("detrended_rms"), 1)
        self.assertEqual(get_norm_mode_in_channels("window_zscore"), 1)
        self.assertEqual(get_norm_mode_in_channels("dual_channel"), 2)
        self.assertEqual(get_norm_mode_in_channels("phys3_channel"), 3)

        # Amplitude-modulated signal so Hilbert envelope has non-trivial variance
        t = np.linspace(0.0, 1.0, 12000, endpoint=False, dtype=np.float64)
        am = (1.0 + 0.6 * np.sin(2.0 * np.pi * 15.0 * t)) * np.sin(2.0 * np.pi * 300.0 * t) + 0.5 * t
        out = compute_phys3_channels(am, target_len=6144, resample_mode="poly")
        self.assertEqual(out.shape, (3, 6144))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.isfinite(out).all())
        for ch in range(3):
            self.assertAlmostEqual(float(np.mean(out[ch])), 0.0, places=4)
            self.assertAlmostEqual(float(np.std(out[ch])), 1.0, places=3)

        # Works without Normal reference windows (e.g., CWRU_48k)
        prep = SignalPreprocessor(target_len=6144, resample_mode="poly", norm_mode="phys3_channel")
        batch = prep.fit_transform([am.astype(np.float32), am.astype(np.float32)], normal_indices=[])
        self.assertEqual(batch.shape, (2, 3, 6144))
        self.assertEqual(prep.calibration_mode_, "per_window_phys3_channel")
        self.assertIsNone(prep.rms_ref_)

    def test_02_norm_layers_new_backbones_and_legacy_cache_compat(self) -> None:
        torch.manual_seed(0)
        self.assertIn("sincnet_1d", SUPPORTED_1D_ARCHITECTURES)
        self.assertIn("tcn_se_1d", SUPPORTED_1D_ARCHITECTURES)

        # Check exact dilation schedule on tcn_se_1d
        tcn = TCNSEBackbone1D(in_channels=2, latent_dim=256, norm_layer="batch")
        self.assertEqual(tcn.dilations, (1, 2, 4, 8, 16, 32))

        for arch in ("resnet18_1d", "multiscale_resnet1d", "sincnet_1d", "tcn_se_1d"):
            for norm_layer in SUPPORTED_NORM_LAYERS:
                in_ch = 3 if norm_layer == "instance" else 2
                bb = build_1d_backbone(arch, in_channels=in_ch, latent_dim=256, norm_layer=norm_layer)
                if norm_layer == "instance":
                    has_in = any(isinstance(m, nn.InstanceNorm1d) for m in bb.modules())
                    has_bn = any(isinstance(m, nn.BatchNorm1d) for m in bb.modules())
                    self.assertTrue(has_in, f"{arch} missing InstanceNorm1d")
                    self.assertFalse(has_bn, f"{arch} unexpectedly has BatchNorm1d")
                x = torch.randn(2, in_ch, 2048)
                z = bb.encode(x)
                self.assertEqual(z.shape, (2, 256))
                self.assertTrue(torch.isfinite(z).all())
                z.sum().backward()

        # Verify cache key preserves Wave 1-3 format when norm_layer="batch"
        k_batch = build_pretrain_cache_key("resnet18_1d", "dual_channel", "poly", "contrastive_1d", 42, 6144, "batch")
        self.assertEqual(k_batch, "resnet18_1d__dual_channel__poly_L6144__contrastive_1d__seed42")
        k_inst = build_pretrain_cache_key("resnet18_1d", "phys3_channel", "poly", "contrastive_1d", 42, 6144, "instance")
        self.assertEqual(k_inst, "resnet18_1d__norm_instance__phys3_channel__poly_L6144__contrastive_1d__seed42")

        # Verify real Wave 1-3 cached checkpoints load cleanly without key mismatch
        real_ckpts = [
            ("resnet18_1d", "resnet18_1d__dual_channel__poly_L6144__contrastive_1d__seed42"),
            ("multiscale_resnet1d", "multiscale_resnet1d__dual_channel__poly_L6144__mae_1d__seed42"),
        ]
        for arch, key in real_ckpts:
            p = PROJECT_ROOT / "results" / "time_domain" / "pretrain_cache" / key / "backbone.pt"
            if p.is_file():
                bb = build_1d_backbone(arch, in_channels=2, latent_dim=256, norm_layer="batch")
                bb.load_state_dict(torch.load(p, map_location="cpu"))

    def test_03_adaptation_adabn_tent_coral_mmd(self) -> None:
        torch.manual_seed(5)
        rng = np.random.default_rng(5)
        bb = build_1d_backbone("resnet18_1d", in_channels=2, latent_dim=64, norm_layer="batch")
        clf = TimeDomainClassifier(bb, num_classes=5)
        src_snap = {k: v.detach().clone() for k, v in clf.state_dict().items()}

        X_test = (rng.normal(loc=3.0, scale=2.5, size=(12, 2, 2048))).astype(np.float32)

        p_ada, pr_ada, info_ada = adabn_adapt_and_predict(clf, X_test, batch_size=6, device="cpu")
        self.assertEqual(p_ada.shape, (12,))
        self.assertEqual(pr_ada.shape, (12, 5))
        self.assertGreater(info_ada["n_bn_layers_adapted"], 0)
        self.assertGreater(info_ada["n_updated_batches"], 0)

        p_tent, pr_tent, info_tent = tent_adapt_and_predict(
            clf, X_test, steps=2, lr=1e-2, batch_size=6, device="cpu"
        )
        self.assertEqual(p_tent.shape, (12,))
        self.assertEqual(pr_tent.shape, (12, 5))
        self.assertGreater(info_tent["n_adapted_params"], 0)
        self.assertIsNotNone(info_tent["initial_mean_entropy"])
        self.assertIsNotNone(info_tent["final_mean_entropy"])

        # Source model MUST never be mutated by TTA
        for k, v in clf.state_dict().items():
            self.assertTrue(torch.equal(v, src_snap[k]), f"Source parameter mutated: {k}")

        # CORAL & MMD losses
        zs = torch.randn(8, 64, requires_grad=True)
        zt = torch.randn(8, 64) + 2.0
        l_coral = coral_loss(zs, zt)
        l_mmd = mmd_rbf_loss(zs, zt)
        self.assertTrue(torch.isfinite(l_coral) and float(l_coral.item()) > 0.0)
        self.assertTrue(torch.isfinite(l_mmd) and float(l_mmd.item()) >= 0.0)
        (l_coral + l_mmd).backward()

        # Confidence pseudo-labeling (with fallback check) + aligned SSDA training
        X_L = rng.normal(size=(6, 2, 2048)).astype(np.float32)
        y_L = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
        X_U = rng.normal(size=(10, 2, 2048)).astype(np.float32)
        X_S = rng.normal(size=(8, 2, 2048)).astype(np.float32)

        pl = generate_confidence_pseudo_labels(
            clf, X_L, y_L, X_U, conf_threshold=0.99, min_keep_ratio=0.30, device="cpu"
        )
        self.assertTrue(pl["used_fallback_topk"])
        self.assertEqual(int(pl["selected_mask"].sum()), 3)

        for method in ("coral", "mmd"):
            clf_copy = TimeDomainClassifier(
                build_1d_backbone("resnet18_1d", in_channels=2, latent_dim=64), num_classes=5
            )
            stats = train_ssda_with_alignment(
                model=clf_copy,
                X_source=X_S,
                X_labeled=X_L,
                y_labeled=y_L,
                X_unlabeled=X_U,
                y_unlabeled_pseudo=pl["y_pseudo_all"],
                unlabeled_mask=pl["selected_mask"],
                num_classes=5,
                align_method=method,
                epochs=1,
                batch_size=4,
                device="cpu",
            )
            self.assertEqual(stats["align_method"], method)
            self.assertTrue(np.isfinite(stats["last_sup_loss"]))
            self.assertTrue(np.isfinite(stats["last_align_loss"]))

    def test_04_hybrid_fusion_alignment_late_and_gated(self) -> None:
        from dataclasses import dataclass

        @dataclass
        class _Rec:
            sample_id: str
            recording_key: str

        recs = [_Rec(f"ds/c/k/s0000{i}_w00.npy", f"rk_{i}") for i in range(10)]
        verify_recording_key_alignment(recs, [r.sample_id for r in recs], [r.recording_key for r in recs])
        with self.assertRaises(ValueError):
            verify_recording_key_alignment(recs, [r.sample_id for r in recs], ["WRONG"] + [r.recording_key for r in recs[1:]])

        waves = [_make_sine_wave(4000, 40.0 + 10.0 * i, 1.0) for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            X_tab1, meta1 = load_or_extract_tabular_141(
                "SYNTH", recs, waves, Path(tmp), extractor_fn=_fake_141_extractor
            )
            self.assertFalse(meta1["cache_hit"])
            self.assertEqual(X_tab1.shape, (10, 141))
            X_tab2, meta2 = load_or_extract_tabular_141(
                "SYNTH", recs, waves, Path(tmp), extractor_fn=lambda *a: (_ for _ in ()).throw(AssertionError("cache miss!"))
            )
            self.assertTrue(meta2["cache_hit"])
            np.testing.assert_array_equal(X_tab1, X_tab2)

        rng = np.random.default_rng(19)
        X_1d_tr = rng.normal(size=(12, 2, 2048)).astype(np.float32)
        X_1d_te = rng.normal(size=(4, 2, 2048)).astype(np.float32)
        X_tab_tr = rng.normal(size=(12, 141)).astype(np.float32)
        X_tab_te = rng.normal(size=(4, 141)).astype(np.float32)
        y_tr = np.tile([0, 1, 2], 4).astype(np.int64)
        probs_1d = np.full((4, 3), 1.0 / 3.0, dtype=np.float64)

        for tm in ("lgbm", "mlp"):
            p, pr, info = fit_predict_late_fusion_fold(
                probs_1d_test=probs_1d,
                X_tab_train=X_tab_tr,
                y_train=y_tr,
                X_tab_test=X_tab_te,
                num_classes=3,
                tab_model=tm,
                epochs=1,
                batch_size=4,
                device="cpu",
            )
            self.assertEqual(p.shape, (4,))
            self.assertEqual(pr.shape, (4, 3))
            np.testing.assert_allclose(pr.sum(axis=1), 1.0, atol=1e-5)
            self.assertEqual(info["tab_model"], tm)

        mlp = TabularMLP141(in_dim=141, hidden_dim=128, num_classes=3)
        self.assertEqual(mlp(torch.from_numpy(X_tab_te)).shape, (4, 3))

        bb = build_1d_backbone("resnet18_1d", in_channels=2, latent_dim=256)
        gmu = GatedMultimodalFusionNet(bb, tab_dim=141, fusion_dim=128, num_classes=3)
        gates = gmu.get_gate_values(torch.from_numpy(X_1d_te), torch.from_numpy(X_tab_te))
        self.assertEqual(gates.shape, (4, 128))
        self.assertTrue(((gates >= 0.0) & (gates <= 1.0)).all())

        p_g, pr_g, info_g = fit_predict_gated_fusion_fold(
            backbone_1d=build_1d_backbone("resnet18_1d", in_channels=2, latent_dim=256),
            X_1d_train=X_1d_tr,
            X_tab_train=X_tab_tr,
            y_train=y_tr,
            X_1d_test=X_1d_te,
            X_tab_test=X_tab_te,
            num_classes=3,
            epochs=1,
            batch_size=4,
            device="cpu",
        )
        self.assertEqual(p_g.shape, (4,))
        self.assertEqual(pr_g.shape, (4, 3))
        self.assertTrue(0.0 <= info_g["mean_gate_1d"] <= 1.0)

    def test_05_wave4_plan_and_end_to_end_synthetic_blocks_abcd_stats(self) -> None:
        cfg = load_yaml_config(PROJECT_ROOT / "configs" / "time_domain" / "wave4_all_1d.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = build_wave_execution_plan(
                cfg,
                wave=4,
                run_dir=tmp_dir / "w4",
                cache_dir=PROJECT_ROOT / "results" / "time_domain" / "pretrain_cache",
            )
            self.assertEqual(plan["jobs_by_block"], {"A": 66, "B": 66, "C": 144, "D": 90})
            self.assertEqual(plan["total_planned_jobs"], 366)
            self.assertEqual(plan["seeds"], [42, 123, 2026])
            # All 12 unique checkpoints for Blocks C & D (2 archs x 2 pretrains x 3 seeds) hit cache!
            self.assertEqual(plan["pretrain_cache_audit"]["cache_hits"], 12)
            self.assertEqual(plan["pretrain_cache_audit"]["to_train"], 12)

            # Tiny synthetic end-to-end execution across ALL 4 blocks (A, B, C, D)
            base = tmp_dir / "synth"
            _write_synthetic_dataset_tree(base)
            cfg_fast = dict(cfg)
            cfg_fast["training"] = dict(cfg["training"])
            for k in (
                "pretrain_epochs",
                "finetune_epochs",
                "linear_probe_epochs",
                "scratch_epochs",
                "dg_epochs",
                "da_intermediate_epochs",
                "ssda_epochs",
            ):
                cfg_fast["training"][k] = 1
            cfg_fast["training"]["batch_size"] = 4
            cfg_fast["training"]["tent_steps"] = 1
            cfg_fast["data"] = dict(cfg["data"])
            cfg_fast["data"]["cap_ims_pretrain"] = 4

            run_dir = base / "results" / "wave4"
            cache_dir = base / "results" / "cache"
            tab_cache_dir = base / "results" / "tab141"

            # Restrict to 1 arch per block, 1 pretrain, 1 target (CWRU_12k), 1 seed, 2 folds for speed
            cfg_fast["wave4"] = {
                "default_seeds": [42],
                "blocks": {
                    "A": {
                        "architectures": ["resnet18_1d"],
                        "norm_mode": "phys3_channel",
                        "norm_layer": "instance",
                        "resample_mode": "poly",
                        "pretrain_modes": ["contrastive_1d"],
                        "protocols": ["dg", "ssda", "tl_ft"],
                    },
                    "B": {
                        "architectures": ["sincnet_1d", "tcn_se_1d"],
                        "norm_mode": "dual_channel",
                        "norm_layer": "batch",
                        "resample_mode": "poly",
                        "pretrain_modes": ["contrastive_1d"],
                        "protocols": ["tl_ft"],
                    },
                    "C": {
                        "architectures": ["resnet18_1d"],
                        "norm_mode": "dual_channel",
                        "norm_layer": "batch",
                        "resample_mode": "poly",
                        "pretrain_modes": ["contrastive_1d"],
                        "protocols": ["dg_adabn", "dg_tent", "ssda_coral_conf", "ssda_mmd_conf"],
                    },
                    "D": {
                        "architectures": ["resnet18_1d"],
                        "norm_mode": "dual_channel",
                        "norm_layer": "batch",
                        "resample_mode": "poly",
                        "pretrain_modes": ["contrastive_1d"],
                        "protocols": ["tl_late_fusion_lgbm", "tl_late_fusion_mlp", "tl_gated_fusion"],
                    },
                },
            }

            summary = execute_wave_benchmark(
                config=cfg_fast,
                wave=4,
                run_dir=run_dir,
                cache_dir=cache_dir,
                project_root=base,
                seeds=[42],
                targets=["CWRU_12k"],
                target_len=2048,
                max_loco_folds=2,
                device="cpu",
                tabular_cache_dir=tab_cache_dir,
                tabular_extractor_fn=_fake_141_extractor,
            )
            # Jobs: A=3 + B=2 + C=4 + D=3 = 12 jobs; 2 folds each = 24 rows
            self.assertEqual(summary["n_jobs"], 12)
            self.assertEqual(summary["n_fold_rows"], 24)

            # Confirm resume detects 12/12 completed
            plan_after = build_wave_execution_plan(
                config=cfg_fast,
                wave=4,
                run_dir=run_dir,
                seeds=[42],
                targets=["CWRU_12k"],
                target_len=2048,
                cache_dir=cache_dir,
            )
            self.assertEqual(plan_after["completed_jobs"], 12)
            self.assertEqual(plan_after["pending_jobs"], 0)

            # Confirm statistical tests run cleanly on Wave 4 fold_level_results.csv
            csv_path = run_dir / "fold_level_results.csv"
            df_stats = load_fold_level_dataframe(input_csv=csv_path)
            self.assertEqual(len(df_stats), 24)
            self.assertEqual(df_stats["model_label"].nunique(), 12)
            stats_res = run_statistical_analysis(
                fold_source=csv_path,
                out_dir=run_dir / "statistical_tests",
                metric="macro_f1",
                alpha=0.05,
            )
            self.assertGreater(len(stats_res["written_files"]), 0)


if __name__ == "__main__":
    unittest.main()

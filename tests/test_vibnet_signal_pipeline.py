#!/usr/bin/env python3
"""
Unit and synthetic end-to-end tests for the VibNet-1D time-domain pipeline
(`src.vibnet.signal.*`, `configs/time_domain/benchmark_1d.yaml`, and
`experiments/time_domain/run_time_benchmark.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.time_domain.run_time_benchmark import (
    build_wave_execution_plan,
    execute_wave_benchmark,
)
from scripts.run_statistical_tests import load_fold_level_dataframe
from src.vibnet.data.registry import load_yaml_config
from src.vibnet.signal.models import (
    MultiHeadTimeModel,
    SUPPORTED_1D_ARCHITECTURES,
    TimeDomainClassifier,
    build_1d_backbone,
)
from src.vibnet.signal.preprocessing import (
    SUPPORTED_NORM_MODES,
    SUPPORTED_RESAMPLE_MODES,
    SUPPORTED_TARGET_LENGTHS,
    SignalPreprocessor,
)
from src.vibnet.signal.pretraining import (
    S5_ALL6_SOURCES,
    SUPPORTED_PRETRAIN_MODES,
    amplitude_scaling,
    circular_time_shift,
    create_contiguous_block_mask,
    gaussian_jitter,
    get_or_train_pretrained_backbone,
    nt_xent_loss,
    pretrain_contrastive_1d,
    pretrain_mae_1d,
    pretrain_multihead_sup,
    random_frequency_masking,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_sine_wave(fs: int, freq: float, amp: float, drift: float = 0.0) -> np.ndarray:
    t = np.linspace(0.0, 1.0, fs, endpoint=False, dtype=np.float64)
    return (amp * np.sin(2.0 * np.pi * freq * t) + drift * t).astype(np.float32)


def _write_synthetic_dataset_tree(project_root: Path) -> None:
    """Create a tiny synthetic 1-second dataset tree matching `resolve_unnormalized_dataset_root`."""
    rng = np.random.default_rng(42)

    def _save_win(ds: str, cond: str, cls: str, idx: int, fs: int, freq: float, amp: float) -> None:
        base_dir = (
            project_root / "data" / "processed_tl" / "detrended"
            if ds == "MFPT"
            else project_root / "data" / "processed"
        )
        out_dir = base_dir / ds / cond / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        w = _make_sine_wave(fs, freq=freq, amp=amp, drift=0.25) + 0.05 * rng.normal(size=fs).astype(np.float32)
        np.save(out_dir / f"s{idx:05d}_w00.npy", w.astype(np.float32))

    # 6 Sources (S5_All6)
    source_specs = [
        ("UORED", 8000, ("Class_Normal", "Class_Ball", "Class_Cage")),
        ("HUST", 8000, ("Class_Normal", "Class_41", "Class_42", "Class_43")),
        ("MFPT", 8000, ("Class_23", "Class_24", "Class_25")),
        ("IMS", 8000, ("Class_6", "Class_7")),
        ("Mechanical_Gear", 5000, ("Class_Healthy", "Class_Root Crack")),
        ("Electric_Motor", 8000, ("Class_Healthy", "Class_Electrical_Fault")),
    ]
    for ds, fs, classes in source_specs:
        for c_idx, cls in enumerate(classes):
            n_recs = 5 if ds in ("UORED", "HUST", "MFPT") else 4
            for r_i in range(n_recs):
                _save_win(ds, "Default", cls, idx=r_i + 1, fs=fs, freq=30.0 + 15.0 * c_idx, amp=1.0 + 0.5 * c_idx)

    # Targets: CWRU_12k (4 conds), CWRU_48k (3 severities, no Normal), PU (4 conds)
    for cond_i, cond in enumerate(["Load_0HP", "Load_1HP", "Load_2HP", "Load_3HP"]):
        for cls_i, cls in enumerate(["Class_0", "Class_1", "Class_2"]):
            for r_i in range(3):
                _save_win("CWRU_12k", cond, cls, idx=cond_i * 10 + r_i + 1, fs=6400, freq=40.0 + 20.0 * cls_i, amp=0.8 + 0.5 * cls_i)

    for cond_i, cond in enumerate(["Load_0HP_Sev_0.007", "Load_0HP_Sev_0.014", "Load_0HP_Sev_0.021"]):
        for cls_i, cls in enumerate(["Class_1", "Class_2", "Class_3"]):
            for r_i in range(3):
                _save_win("CWRU_48k", cond, cls, idx=cond_i * 10 + r_i + 1, fs=8000, freq=50.0 + 20.0 * cls_i, amp=1.2 + 0.5 * cls_i)

    for cond_i, cond in enumerate(["C1", "C2", "C3", "C4"]):
        for cls_i, cls in enumerate(["Class_Normal", "Class_KA01", "Class_KI01"]):
            for r_i in range(3):
                _save_win("PU", cond, cls, idx=cond_i * 10 + r_i + 1, fs=8000, freq=35.0 + 20.0 * cls_i, amp=0.9 + 0.4 * cls_i)


class TestVibNetSignalPipeline(unittest.TestCase):
    def test_01_preprocessing_shapes_modes_and_leak_free_rms(self) -> None:
        train_norm = [_make_sine_wave(12000, 50.0, amp=2.0, drift=1.5) for _ in range(4)]
        train_fault = [_make_sine_wave(12000, 120.0, amp=6.0, drift=-2.0) for _ in range(4)]
        train_waves = train_norm + train_fault
        # Extreme amplitude in test must NEVER alter fitted RMS_ref
        test_waves = [_make_sine_wave(12000, 120.0, amp=1000.0, drift=10.0) for _ in range(2)]

        for t_len in SUPPORTED_TARGET_LENGTHS:
            for r_mode in SUPPORTED_RESAMPLE_MODES:
                for n_mode in SUPPORTED_NORM_MODES:
                    prep = SignalPreprocessor(
                        target_len=t_len,
                        resample_mode=r_mode,
                        norm_mode=n_mode,
                    )
                    X_tr = prep.fit_transform(train_waves, normal_indices=[0, 1, 2, 3])
                    X_te = prep.transform(test_waves)
                    expected_c = 2 if n_mode == "dual_channel" else 1
                    self.assertEqual(X_tr.shape, (8, expected_c, t_len))
                    self.assertEqual(X_te.shape, (2, expected_c, t_len))
                    self.assertEqual(X_tr.dtype, np.float32)

                    if n_mode == "window_zscore":
                        self.assertAlmostEqual(float(np.mean(X_tr[0, 0])), 0.0, places=4)
                        self.assertAlmostEqual(float(np.std(X_tr[0, 0])), 1.0, places=3)
                    elif n_mode == "dual_channel":
                        # Channel 0 keeps relative severity (fault RMS > normal RMS), Channel 1 is Z-score
                        self.assertGreater(
                            float(np.sqrt(np.mean(X_tr[4, 0] ** 2))),
                            float(np.sqrt(np.mean(X_tr[0, 0] ** 2))) * 2.0,
                        )
                        self.assertAlmostEqual(float(np.std(X_tr[0, 1])), 1.0, places=3)

        # CWRU_48k external calibration + leakage guard
        prep_ext = SignalPreprocessor(target_len=2048, resample_mode="uniform", norm_mode="detrended_rms")
        prep_ext.fit(
            train_waveforms=train_fault,
            normal_indices=[],
            external_normal_waveforms=train_norm,
            external_recording_keys=["CWRU_12k_rec0"],
            forbidden_recording_keys=["CWRU_12k_rec9"],
        )
        self.assertEqual(prep_ext.calibration_mode_, "external_cwru12k_train_normal")
        self.assertIsNotNone(prep_ext.rms_ref_)

        with self.assertRaises(ValueError):
            prep_ext.fit(
                train_waveforms=train_fault,
                normal_indices=[],
                external_normal_waveforms=train_norm,
                external_recording_keys=["CWRU_12k_rec0"],
                forbidden_recording_keys=["CWRU_12k_rec0"],
            )

    def test_02_all_four_backbones_and_heads_shapes(self) -> None:
        torch.manual_seed(7)
        for arch in SUPPORTED_1D_ARCHITECTURES:
            for in_ch in (1, 2):
                for length in (2048, 6144):
                    backbone = build_1d_backbone(arch, in_channels=in_ch, latent_dim=256)
                    x = torch.randn(4, in_ch, length)
                    z = backbone.encode(x)
                    self.assertEqual(z.shape, (4, 256))
                    self.assertTrue(torch.isfinite(z).all())

                    clf = TimeDomainClassifier(backbone, num_classes=5)
                    logits = clf(x)
                    self.assertEqual(logits.shape, (4, 5))
                    clf.freeze_backbone()
                    self.assertTrue(all(not p.requires_grad for p in clf.backbone.parameters()))
                    clf.unfreeze_backbone()
                    self.assertTrue(all(p.requires_grad for p in clf.backbone.parameters()))

                    mh = MultiHeadTimeModel(backbone, {"UORED": 5, "MFPT": 3})
                    self.assertEqual(mh(x, "UORED").shape, (4, 5))
                    self.assertEqual(mh(x, "MFPT").shape, (4, 3))

    def test_03_pretraining_strategies_augmentations_and_disk_cache(self) -> None:
        torch.manual_seed(11)
        x = torch.randn(4, 2, 2048)
        self.assertEqual(circular_time_shift(x).shape, x.shape)
        self.assertEqual(gaussian_jitter(x).shape, x.shape)
        self.assertEqual(amplitude_scaling(x).shape, x.shape)
        self.assertEqual(random_frequency_masking(x).shape, x.shape)

        mask = create_contiguous_block_mask(batch_size=4, length=2048, block_size=64, mask_ratio=0.5)
        self.assertEqual(mask.shape, (4, 1, 2048))
        self.assertAlmostEqual(float(mask.float().mean().item()), 0.5, delta=0.05)

        z1 = torch.randn(4, 64, requires_grad=True)
        z2 = torch.randn(4, 64, requires_grad=True)
        loss = nt_xent_loss(z1, z2, temperature=0.2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        X_synth = np.random.default_rng(13).normal(size=(8, 2, 2048)).astype(np.float32)
        b_mae = build_1d_backbone("resnet18_1d", in_channels=2, latent_dim=256)
        s_mae = pretrain_mae_1d(b_mae, X_synth, target_len=2048, epochs=1, batch_size=4, seed=42, device="cpu")
        self.assertEqual(s_mae["pretrain_mode"], "mae_1d")
        self.assertTrue(np.isfinite(s_mae["final_loss"]))

        b_con = build_1d_backbone("wdcnn_resnet1d", in_channels=2, latent_dim=256)
        s_con = pretrain_contrastive_1d(b_con, X_synth, epochs=1, batch_size=4, seed=42, device="cpu")
        self.assertEqual(s_con["pretrain_mode"], "contrastive_1d")
        self.assertTrue(np.isfinite(s_con["final_loss"]))

        b_mh = build_1d_backbone("cnn1d_bigru", in_channels=2, latent_dim=256)
        X_by_dom = {d: X_synth for d in S5_ALL6_SOURCES}
        y_by_dom = {d: np.tile([0, 1], 4).astype(np.int64) for d in S5_ALL6_SOURCES}
        dom_cls = {d: 2 for d in S5_ALL6_SOURCES}
        s_mh = pretrain_multihead_sup(b_mh, X_by_dom, y_by_dom, dom_cls, epochs=1, batch_size=4, seed=42, device="cpu")
        self.assertEqual(s_mh["pretrain_mode"], "multihead_sup")
        self.assertTrue(np.isfinite(s_mh["final_loss"]))

        # Verify disk caching returns cache_hit=True on second call with identical weights
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"

            def _fake_pool():
                return {
                    "sources": S5_ALL6_SOURCES,
                    "X_train": X_synth,
                    "X_val": X_synth[:2],
                    "rms_refs": {d: 1.0 for d in S5_ALL6_SOURCES},
                    "X_train_by_domain": X_by_dom,
                    "y_train_by_domain": y_by_dom,
                    "domain_num_classes": dom_cls,
                }

            for pt_mode in SUPPORTED_PRETRAIN_MODES:
                bb1, meta1, ckpt = get_or_train_pretrained_backbone(
                    cache_dir=cache_dir,
                    arch_name="resnet18_1d",
                    in_channels=2,
                    latent_dim=256,
                    norm_mode="dual_channel",
                    resample_mode="poly",
                    target_len=2048,
                    pretrain_mode=pt_mode,
                    seed=42,
                    pool_loader_fn=_fake_pool,
                    epochs=1,
                    batch_size=4,
                    device="cpu",
                )
                self.assertFalse(meta1["cache_hit"])
                self.assertTrue(ckpt.is_file())

                bb2, meta2, _ = get_or_train_pretrained_backbone(
                    cache_dir=cache_dir,
                    arch_name="resnet18_1d",
                    in_channels=2,
                    latent_dim=256,
                    norm_mode="dual_channel",
                    resample_mode="poly",
                    target_len=2048,
                    pretrain_mode=pt_mode,
                    seed=42,
                    pool_loader_fn=lambda: (_ for _ in ()).throw(AssertionError("Cache should have been hit!")),
                    epochs=1,
                    batch_size=4,
                    device="cpu",
                )
                self.assertTrue(meta2["cache_hit"])
                for k in bb1.state_dict():
                    self.assertTrue(torch.equal(bb1.state_dict()[k].cpu(), bb2.state_dict()[k].cpu()))

    def test_04_wave_dry_run_plans_and_fold_counts(self) -> None:
        cfg = load_yaml_config(PROJECT_ROOT / "configs" / "time_domain" / "benchmark_1d.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p1 = build_wave_execution_plan(cfg, wave=1, run_dir=tmp_dir / "w1")
            # 4 archs * 3 norms * 2 resamples * 3 modes * 5 targets * 1 seed = 360 jobs
            self.assertEqual(p1["total_planned_jobs"], 360)
            # Sum of expected folds across one 5-target combo = 4+3+4+6+16 = 33
            one_combo_folds = sum(
                j["expected_folds"]
                for j in p1["jobs"][:5]
            )
            self.assertEqual(one_combo_folds, 33)

            p2 = build_wave_execution_plan(cfg, wave=2, run_dir=tmp_dir / "w2")
            # 4 archs * 3 pretrains * (3 + 3 + 5 + 5 = 16 target-protocol jobs) * 1 seed = 192 jobs
            self.assertEqual(p2["total_planned_jobs"], 192)

            p3 = build_wave_execution_plan(cfg, wave=3, run_dir=tmp_dir / "w3")
            self.assertEqual(p3["seeds"], [42, 123, 2026])
            self.assertEqual(p3["total_planned_jobs"], 192 * 3)

    def test_05_end_to_end_synthetic_tl_dg_ssda_resume_and_stats_compat(self) -> None:
        cfg = load_yaml_config(PROJECT_ROOT / "configs" / "time_domain" / "benchmark_1d.yaml")
        cfg["training"]["pretrain_epochs"] = 1
        cfg["training"]["finetune_epochs"] = 1
        cfg["training"]["linear_probe_epochs"] = 1
        cfg["training"]["scratch_epochs"] = 1
        cfg["training"]["dg_epochs"] = 1
        cfg["training"]["da_intermediate_epochs"] = 1
        cfg["training"]["ssda_epochs"] = 1
        cfg["training"]["batch_size"] = 4
        cfg["data"]["cap_ims_pretrain"] = 4

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _write_synthetic_dataset_tree(base)
            run_dir = base / "results" / "wave2"
            cache_dir = base / "results" / "cache"

            # Execute Wave 2 subset: DG + SSDA + TL (LP & FT) on CWRU_12k and CWRU_48k
            summary = execute_wave_benchmark(
                config=cfg,
                wave=2,
                run_dir=run_dir,
                cache_dir=cache_dir,
                project_root=base,
                seeds=[42],
                targets=["CWRU_12k", "CWRU_48k"],
                architectures=["resnet18_1d"],
                norm_modes=["dual_channel"],
                resample_modes=["poly"],
                pretrain_modes=["contrastive_1d"],
                protocols=["dg", "ssda", "tl_lp", "tl_ft"],
                target_len=2048,
                max_loco_folds=2,
                device="cpu",
                max_windows_per_source=None,
            )
            self.assertEqual(summary["n_jobs"], 8)
            self.assertEqual(summary["n_fold_rows"], 16)

            # Verify incremental resume skips already completed jobs
            plan_after = build_wave_execution_plan(
                config=cfg,
                wave=2,
                run_dir=run_dir,
                seeds=[42],
                targets=["CWRU_12k", "CWRU_48k"],
                architectures=["resnet18_1d"],
                norm_modes=["dual_channel"],
                resample_modes=["poly"],
                pretrain_modes=["contrastive_1d"],
                protocols=["dg", "ssda", "tl_lp", "tl_ft"],
                target_len=2048,
            )
            self.assertEqual(plan_after["completed_jobs"], 8)
            self.assertEqual(plan_after["pending_jobs"], 0)

            # Verify CWRU_48k external calibration recorded properly
            cwru48_tl = json.loads(
                (
                    run_dir
                    / "jobs"
                    / "W2__tl_ft__contrastive_1d__resnet18_1d__dual_channel__poly_L2048__CWRU_48k__seed42"
                    / "metrics.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                cwru48_tl["per_fold"][0]["calibration_mode"],
                "external_cwru12k_train_normal",
            )

            # Verify statistical tests loader reads fold_level_results.csv seamlessly
            df_stats = load_fold_level_dataframe(input_csv=run_dir / "fold_level_results.csv")
            self.assertEqual(len(df_stats), 16)
            self.assertIn("model_label", df_stats.columns)
            self.assertEqual(set(df_stats["protocol"].unique()), {"DG", "SSDA", "TL"})


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""
Idempotent Backfill Utility for LightGBM and TabNet (Scratch) Baselines
(`scripts/backfill_da_dg_tl_baselines.py`).

Safely adds missing `LightGBM_*` and `TabNet_*_Scratch*` entries into already
completed jobs inside an existing `--run-dir` (e.g., `S5_All6` in
`results/da_dg_tl_matrix/run_s5_all6_unified_loco`) WITHOUT re-training any
already-completed models (`TabNetPretrainer`, `TabNet_FT/LP/DA/DG`, `RandomForest`,
or `SVM`) and WITHOUT overwriting existing checkpoints.

Before modifying any file (when not `--dry-run`):
  - Saves a timestamped backup of `matrix_summary.csv` and `matrix_summary.json`
    under `<run-dir>/backups/pre_backfill_<YYYYMMDD_HHMMSS>/`.
  - Verifies exact `split_signature` / manifest parity against saved job manifests
    (`source_split_manifest.json`, `loco_da_folds_manifest.json`,
    `pu_dg_healthy_calibration_manifest.json`, `loco_folds_manifest.json`).
  - Merges only missing model keys into `metrics.json` and `COMPLETED.json`
    atomically, then rebuilds `matrix_summary.csv` and `matrix_summary.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.run_da_dg_tl_matrix import consolidate_matrix_summary
from src.vibnet.data.registry import load_yaml_config
from src.vibnet.evaluation.da_dg_tl_protocol import (
    DATASET_PHYSICAL_UNITS,
    IMS_PRETRAIN_MAX_WINDOWS_DEFAULT,
    PRETRAIN_SOURCE_CONFIGS,
    SOURCE_CONFIGS,
    compute_hierarchical_source_balance,
    compute_safe_lgbm_min_child_samples,
    create_da_recording_split,
    create_loco_da_fold_splits,
    create_pu_dg_healthy_calibration_split,
    create_source_recording_split,
    evaluate_dg_predictions_by_loco_fold,
    fit_da_rms_normalizer,
    fit_dg_rms_normalizer,
    select_feature_subset_for_ablation,
    train_eval_classical_da_dg_baseline,
    train_eval_tabnet_scratch_da_dg_baseline,
)
from src.vibnet.evaluation.da_dg_tl_runner import (
    MatrixExecutionContext,
    _aggregate_da_loco_fold_metrics,
    _aggregate_loco_fold_metrics,
    _extract_141_features_checked,
    _is_normal_raw_class,
    _normalize_source_self_rms,
    atomic_write_json,
    build_tl_loco_folds,
    resolve_tl_condition_group,
)
from src.vibnet.evaluation.metrics import compute_fold_metrics

DEFAULT_RUN_DIR = PROJECT_ROOT / "results" / "da_dg_tl_matrix" / "run_s5_all6_unified_loco"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "da_dg_tl_matrix.yaml"

EXPECTED_NEW_MODELS_BY_PROTOCOL: Dict[str, Tuple[str, ...]] = {
    "TL": ("LightGBM_TL_LOCO",),
    "DA": (
        "LightGBM_DA_TargetOnly20",
        "LightGBM_DA_SourcePlusTarget20",
        "TabNet_DA_TargetOnly20_Scratch",
        "TabNet_DA_SourcePlusTarget20_Scratch",
    ),
    "DG": (
        "LightGBM_DG_SourceOnly",
        "TabNet_DG_Scratch_SourceOnly",
    ),
}


def get_missing_backfill_models(
    protocol: str,
    existing_models: Mapping[str, Any],
) -> List[str]:
    """Return ordered list of backfill model keys absent from `existing_models`."""
    expected = EXPECTED_NEW_MODELS_BY_PROTOCOL.get(str(protocol).upper(), ())
    return [m for m in expected if m not in existing_models]


def create_matrix_summary_backup(run_dir: Path) -> Path:
    """Create a timestamped backup of `matrix_summary.csv` and `matrix_summary.json`."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_dir = run_dir / "backups" / f"pre_backfill_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("matrix_summary.csv", "matrix_summary.json"):
        src = run_dir / fname
        if src.is_file():
            shutil.copy2(src, backup_dir / fname)
    return backup_dir


def _get_or_build_source_feature_pack_no_pretrain(
    ctx: MatrixExecutionContext,
    source_feature_cache: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    protocol: str,
    source_config_id: str,
    seed: int,
    feature_mode: str,
) -> Dict[str, Any]:
    """
    Build source splits, RMS normalization, 141/selected features, and hierarchical
    balance weights WITHOUT running `TabNetPretrainer` or fitting any source head.
    """
    dg_source_norm_mode = str(
        ctx.config.get("protocols", {})
        .get("DG", {})
        .get("dg_source_normalization_mode", "per_source_rms")
    )
    if (
        protocol == "DG"
        and dg_source_norm_mode == "global_rms"
        and feature_mode == "full_141"
    ):
        norm_family = "DG_GLOBAL_MS2"
    else:
        norm_family = "SELF_RMS_TRAIN"

    key = (norm_family, feature_mode, source_config_id, int(seed))
    if key in source_feature_cache:
        return source_feature_cache[key]

    supervised_sources = SOURCE_CONFIGS[source_config_id]
    active_sources = PRETRAIN_SOURCE_CONFIGS.get(source_config_id, supervised_sources)
    sc_cfg = (
        ctx.config.get("source_configurations", {}).get(source_config_id, {})
        if isinstance(ctx.config.get("source_configurations"), dict)
        else {}
    )
    ims_cap = int(
        sc_cfg.get("ims_pretrain_max_windows", IMS_PRETRAIN_MAX_WINDOWS_DEFAULT)
    )

    source_records = []
    source_waveforms: List[np.ndarray] = []
    for s_name in active_sources:
        recs, waves = ctx.get_source_dataset_for_pretraining(
            s_name, seed=int(seed), ims_max_windows=ims_cap
        )
        source_records.extend(recs)
        source_waveforms.extend(waves)

    src_partitions, src_manifest = create_source_recording_split(
        records=source_records,
        seed=int(seed),
        val_fraction=0.20,
        source_config_id=source_config_id,
        include_additional_unsupervised_for_pretraining=True,
    )
    pretrain_idxs = list(src_partitions["pretrain_train"])
    sup_train_idxs = list(src_partitions["source_train"])
    sup_val_idxs = list(src_partitions["source_val"])

    sup_set = set(supervised_sources)
    source_normal_train_windows: Dict[str, List[np.ndarray]] = {
        s: [] for s in supervised_sources
    }
    for idx in pretrain_idxs:
        rec = source_records[idx]
        if rec.dataset in sup_set and (
            rec.harmonized_class == "Normal"
            or _is_normal_raw_class(rec.dataset, rec.raw_class)
        ):
            source_normal_train_windows[rec.dataset].append(source_waveforms[idx])
    source_units = {s: DATASET_PHYSICAL_UNITS[s] for s in supervised_sources}
    dg_norm = fit_dg_rms_normalizer(
        source_normal_windows=source_normal_train_windows,
        source_units=source_units,
        aggregation_mode="geometric_mean_ms2",
        apply_detrend=True,
    )

    X_source_141 = np.zeros((len(source_records), 141), dtype=np.float32)
    if norm_family == "DG_GLOBAL_MS2" and set(active_sources) == sup_set:
        for s_name in active_sources:
            ds_indices = [i for i, r in enumerate(source_records) if r.dataset == s_name]
            ds_norm_waves = dg_norm.transform_source_windows(
                source_name=s_name,
                windows=[source_waveforms[i] for i in ds_indices],
                feature_mode="full_141",
                source_norm_mode="global_rms",
            )
            X_source_141[ds_indices] = _extract_141_features_checked(ds_norm_waves, s_name)
    else:
        norm_waves_all, _ = _normalize_source_self_rms(
            records=source_records,
            waveforms=source_waveforms,
            pretrain_train_indices=pretrain_idxs,
            active_sources=active_sources,
        )
        for s_name in active_sources:
            ds_indices = [i for i, r in enumerate(source_records) if r.dataset == s_name]
            X_source_141[ds_indices] = _extract_141_features_checked(
                [norm_waves_all[i] for i in ds_indices], s_name
            )

    X_source_selected = select_feature_subset_for_ablation(
        X_source_141, mode=feature_mode
    )

    y_sup_train = [str(source_records[i].harmonized_class) for i in sup_train_idxs]
    ds_sup_train = [source_records[i].dataset for i in sup_train_idxs]
    y_sup_val = [str(source_records[i].harmonized_class) for i in sup_val_idxs]
    balance_mode = str(
        ctx.config.get("source_balancing", {}).get(
            "default_mode", "hierarchical_class_equalized"
        )
    )
    bal_res = compute_hierarchical_source_balance(
        datasets=ds_sup_train,
        class_ids=y_sup_train,
        mode=balance_mode,
        seed=int(seed),
        partition_name="source_train",
    )

    pack = {
        "src_manifest": src_manifest,
        "src_partitions": src_partitions,
        "dg_norm": dg_norm,
        "X_source_selected": X_source_selected,
        "X_sup_train_raw": X_source_selected[sup_train_idxs],
        "y_sup_train": y_sup_train,
        "w_sup_train": bal_res.sample_weights,
        "X_sup_val_raw": X_source_selected[sup_val_idxs],
        "y_sup_val": y_sup_val,
    }
    source_feature_cache[key] = pack
    return pack


def _verify_saved_source_manifest(job_dir: Path, src_manifest: Any) -> None:
    manifest_path = job_dir / "source_split_manifest.json"
    if not manifest_path.is_file():
        return
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    if saved.get("split_signature") != src_manifest.split_signature:
        raise AssertionError(
            f"Source split_signature mismatch in {job_dir.name}: "
            f"saved={saved.get('split_signature')} vs computed={src_manifest.split_signature}"
        )


def _backfill_dg_job(
    ctx: MatrixExecutionContext,
    source_feature_cache: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    job_dir: Path,
    metrics_data: Dict[str, Any],
    missing: Sequence[str],
) -> Dict[str, Any]:
    sc = str(metrics_data["source_config"])
    tgt = str(metrics_data["target"])
    seed = int(metrics_data["seed"])
    feature_mode = str(metrics_data.get("feature_mode", "full_141"))
    feature_dim = 141 if feature_mode == "full_141" else 126

    pack = _get_or_build_source_feature_pack_no_pretrain(
        ctx, source_feature_cache, "DG", sc, seed, feature_mode
    )
    _verify_saved_source_manifest(job_dir, pack["src_manifest"])

    dg_norm = pack["dg_norm"]
    dg_cfg = ctx.config.get("protocols", {}).get("DG", {})
    dg_calib_map = dict(dg_cfg.get("dg_target_calibration_mode_by_target", {}))
    target_calib_mode = str(
        metrics_data.get("dg_rms_normalization", {}).get(
            "dg_target_calibration_mode",
            dg_calib_map.get(tgt, "source_global_rms_ms2"),
        )
    )
    dg_loco_grouping = str(
        metrics_data.get(
            "loco_grouping_mode",
            dg_cfg.get("target_loco_grouping", {}).get(
                tgt, "by_severity" if tgt == "CWRU_48k" else "native_condition"
            ),
        )
    )
    pu_calib_k = int(dg_cfg.get("pu_healthy_calibration_recordings_per_condition", 2))
    target_unit = DATASET_PHYSICAL_UNITS.get(tgt, "unknown")
    is_volts_target = target_unit.lower() in ("v", "volt", "volts", "voltage")

    tgt_recs_all, tgt_waves_all = ctx.get_harmonized_dataset(tgt)
    if (
        feature_mode == "full_141"
        and is_volts_target
        and target_calib_mode == "healthy_baseline_subset_rms"
    ):
        calib_res = create_pu_dg_healthy_calibration_split(
            records=tgt_recs_all,
            waveforms=tgt_waves_all,
            seed=seed,
            recordings_per_condition=pu_calib_k,
            apply_detrend=True,
        )
        pu_man_path = job_dir / "pu_dg_healthy_calibration_manifest.json"
        if pu_man_path.is_file():
            saved_pu = json.loads(pu_man_path.read_text(encoding="utf-8"))
            if list(saved_pu.get("calibration_recording_keys", [])) != list(
                calib_res.calibration_recording_keys
            ):
                raise AssertionError(f"PU calibration recording keys mismatch in {job_dir.name}")
            if abs(float(saved_pu.get("rms_ref_pu", -1.0)) - float(calib_res.rms_ref_pu)) > 1e-9:
                raise AssertionError(f"PU calibration rms_ref mismatch in {job_dir.name}")

        tgt_recs = [tgt_recs_all[i] for i in calib_res.test_indices]
        tgt_waves = [tgt_waves_all[i] for i in calib_res.test_indices]
        tgt_norm_waves = dg_norm.transform_target_windows(
            windows=tgt_waves,
            target_dataset=tgt,
            feature_mode=feature_mode,
            target_calibration_rms_ref=calib_res.rms_ref_pu,
        )
    else:
        tgt_recs = list(tgt_recs_all)
        tgt_waves = list(tgt_waves_all)
        tgt_norm_waves = dg_norm.transform_target_windows(
            windows=tgt_waves,
            target_dataset=tgt,
            feature_mode=feature_mode,
        )

    X_tgt_141 = _extract_141_features_checked(tgt_norm_waves, tgt)
    X_tgt_selected = select_feature_subset_for_ablation(
        X_tgt_141, mode=feature_mode, expected_checkpoint_input_dim=feature_dim
    )
    y_tgt_true = [str(r.harmonized_class) for r in tgt_recs]
    eval_cond_groups = [
        resolve_tl_condition_group(tgt, r.condition, grouping_mode=dg_loco_grouping)
        for r in tgt_recs
    ]

    added: Dict[str, Any] = {}
    if "LightGBM_DG_SourceOnly" in missing:
        res_lgbm = train_eval_classical_da_dg_baseline(
            protocol="DG",
            variant="Source-Only",
            model_name="LightGBM",
            X_test_raw=X_tgt_selected,
            y_test=y_tgt_true,
            seed=seed,
            X_source_train_raw=pack["X_sup_train_raw"],
            y_source_train=pack["y_sup_train"],
            source_sample_weights=pack["w_sup_train"],
        )
        added["LightGBM_DG_SourceOnly"] = {
            "metrics": res_lgbm.metrics,
            "loco_grouping_mode": dg_loco_grouping,
            "loco_fold_breakdown": evaluate_dg_predictions_by_loco_fold(
                condition_groups=eval_cond_groups,
                y_true=y_tgt_true,
                y_pred=res_lgbm.y_pred_canonical_ids,
                head_class_names=res_lgbm.head_class_names,
                y_proba=res_lgbm.y_proba_head,
            ),
            "head_classes": list(res_lgbm.head_class_names),
            "hyperparameters": res_lgbm.hyperparameters,
        }

    if "TabNet_DG_Scratch_SourceOnly" in missing:
        res_tn = train_eval_tabnet_scratch_da_dg_baseline(
            protocol="DG",
            variant="Source-Only",
            X_test_raw=X_tgt_selected,
            y_test=y_tgt_true,
            seed=seed,
            X_source_train_raw=pack["X_sup_train_raw"],
            y_source_train=pack["y_sup_train"],
            source_sample_weights=pack["w_sup_train"],
            X_source_val_raw=pack["X_sup_val_raw"],
            y_source_val=pack["y_sup_val"],
            tabnet_params=ctx.hp,
        )
        added["TabNet_DG_Scratch_SourceOnly"] = {
            "metrics": res_tn.metrics,
            "loco_grouping_mode": dg_loco_grouping,
            "loco_fold_breakdown": evaluate_dg_predictions_by_loco_fold(
                condition_groups=eval_cond_groups,
                y_true=y_tgt_true,
                y_pred=res_tn.y_pred_canonical_ids,
                head_class_names=res_tn.head_class_names,
                y_proba=res_tn.y_proba_head,
            ),
            "head_classes": list(res_tn.head_class_names),
            "hyperparameters": res_tn.hyperparameters,
        }

    return added


def _backfill_da_job(
    ctx: MatrixExecutionContext,
    source_feature_cache: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    job_dir: Path,
    metrics_data: Dict[str, Any],
    missing: Sequence[str],
) -> Dict[str, Any]:
    sc = str(metrics_data["source_config"])
    tgt = str(metrics_data["target"])
    seed = int(metrics_data["seed"])
    da_split_mode = str(metrics_data.get("da_split_mode", "global_20_80"))

    pack = _get_or_build_source_feature_pack_no_pretrain(
        ctx, source_feature_cache, "DA", sc, seed, "full_141"
    )
    _verify_saved_source_manifest(job_dir, pack["src_manifest"])

    da_fixed_epochs = int(
        metrics_data.get("models", {})
        .get("TabNet_DA_ExpandedHead", {})
        .get("fixed_epochs_from_source", ctx.hp.get("head_max_epochs", 40))
    )

    tgt_recs, tgt_waves = ctx.get_harmonized_dataset(tgt)

    if da_split_mode == "loco_20pct":
        da_cfg = ctx.config.get("protocols", {}).get("DA", {})
        grouping_mode = str(
            metrics_data.get(
                "loco_grouping_mode",
                da_cfg.get("target_loco_grouping", {}).get(
                    tgt, "by_severity" if tgt == "CWRU_48k" else "native_condition"
                ),
            )
        )
        min_norm_c12 = int(
            da_cfg.get("cwru_12k_normal_exception", {}).get("min_adaptation_recordings", 2)
        )
        cond_groups = [
            resolve_tl_condition_group(tgt, r.condition, grouping_mode=grouping_mode)
            for r in tgt_recs
        ]
        all_folds = create_loco_da_fold_splits(
            records=tgt_recs,
            seed=seed,
            condition_group_labels=cond_groups,
            adapt_fraction=0.20,
            min_normal_recordings_cwru12k=min_norm_c12,
        )
        n_exec = int(metrics_data.get("n_loco_folds_executed", len(all_folds)))
        selected_folds = all_folds[:n_exec]

        folds_man_path = job_dir / "loco_da_folds_manifest.json"
        if folds_man_path.is_file():
            saved_folds = json.loads(folds_man_path.read_text(encoding="utf-8"))
            if len(saved_folds) != len(selected_folds):
                raise AssertionError(f"LOCO-DA fold count mismatch in {job_dir.name}")
            for sf, cf in zip(saved_folds, selected_folds):
                if sf.get("split_signature") != cf.split_signature:
                    raise AssertionError(
                        f"LOCO-DA split_signature mismatch in {job_dir.name} fold {cf.test_condition}"
                    )

        c12_norm_waves: Optional[List[np.ndarray]] = None
        c12_norm_rec_keys: Optional[List[str]] = None
        if tgt == "CWRU_48k":
            c12_recs, c12_waves = ctx.get_harmonized_dataset("CWRU_12k")
            c12_norm_idxs = [i for i, r in enumerate(c12_recs) if r.harmonized_class == "Normal"]
            c12_norm_waves = [c12_waves[i] for i in c12_norm_idxs]
            c12_norm_rec_keys = sorted({c12_recs[i].recording_key for i in c12_norm_idxs})

        per_model_folds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in missing}
        for fold in selected_folds:
            adapt_idxs = list(fold.adapt_indices)
            test_idxs = list(fold.test_indices)
            cache_key = (tgt, grouping_mode, seed, int(fold.fold_index))
            if cache_key in ctx._loco_da_fold_feature_cache:
                f_pack = ctx._loco_da_fold_feature_cache[cache_key]
                X_adapt_raw = f_pack["X_adapt_raw"]
                X_test_raw = f_pack["X_test_raw"]
            else:
                if tgt == "CWRU_48k":
                    da_norm = fit_da_rms_normalizer(
                        records=tgt_recs,
                        windows=tgt_waves,
                        adapt_indices=adapt_idxs,
                        test_indices=test_idxs,
                        apply_detrend=True,
                        cross_reference_normal_windows=c12_norm_waves,
                        cross_reference_recording_keys=c12_norm_rec_keys,
                        cross_reference_domain="CWRU_12k",
                    )
                else:
                    da_norm = fit_da_rms_normalizer(
                        records=tgt_recs,
                        windows=tgt_waves,
                        adapt_indices=adapt_idxs,
                        test_indices=test_idxs,
                        apply_detrend=True,
                    )
                X_adapt_raw = _extract_141_features_checked(
                    da_norm.transform_windows([tgt_waves[i] for i in adapt_idxs]), tgt
                )
                X_test_raw = _extract_141_features_checked(
                    da_norm.transform_windows([tgt_waves[i] for i in test_idxs]), tgt
                )
                ctx._loco_da_fold_feature_cache[cache_key] = {
                    "X_adapt_raw": X_adapt_raw,
                    "X_test_raw": X_test_raw,
                    "da_norm": da_norm,
                }

            y_adapt = [str(tgt_recs[i].harmonized_class) for i in adapt_idxs]
            y_test = [str(tgt_recs[i].harmonized_class) for i in test_idxs]

            if "LightGBM_DA_TargetOnly20" in per_model_folds:
                res_to = train_eval_classical_da_dg_baseline(
                    protocol="DA",
                    variant="Target-Only 20%",
                    model_name="LightGBM",
                    X_test_raw=X_test_raw,
                    y_test=y_test,
                    seed=seed,
                    X_target_adapt_raw=X_adapt_raw,
                    y_target_adapt=y_adapt,
                )
                m_to = dict(res_to.metrics)
                m_to["fold_index"] = fold.fold_index
                m_to["test_condition"] = fold.test_condition
                per_model_folds["LightGBM_DA_TargetOnly20"].append(m_to)

            if "LightGBM_DA_SourcePlusTarget20" in per_model_folds:
                res_st = train_eval_classical_da_dg_baseline(
                    protocol="DA",
                    variant="Source + Target 20%",
                    model_name="LightGBM",
                    X_test_raw=X_test_raw,
                    y_test=y_test,
                    seed=seed,
                    X_source_train_raw=pack["X_sup_train_raw"],
                    y_source_train=pack["y_sup_train"],
                    source_sample_weights=pack["w_sup_train"],
                    X_target_adapt_raw=X_adapt_raw,
                    y_target_adapt=y_adapt,
                )
                m_st = dict(res_st.metrics)
                m_st["fold_index"] = fold.fold_index
                m_st["test_condition"] = fold.test_condition
                per_model_folds["LightGBM_DA_SourcePlusTarget20"].append(m_st)

            if "TabNet_DA_TargetOnly20_Scratch" in per_model_folds:
                res_tn_to = train_eval_tabnet_scratch_da_dg_baseline(
                    protocol="DA",
                    variant="Target-Only 20%",
                    X_test_raw=X_test_raw,
                    y_test=y_test,
                    seed=seed,
                    X_target_adapt_raw=X_adapt_raw,
                    y_target_adapt=y_adapt,
                    tabnet_params=ctx.hp,
                    fixed_epochs=da_fixed_epochs,
                )
                m_tn_to = dict(res_tn_to.metrics)
                m_tn_to["fold_index"] = fold.fold_index
                m_tn_to["test_condition"] = fold.test_condition
                per_model_folds["TabNet_DA_TargetOnly20_Scratch"].append(m_tn_to)

            if "TabNet_DA_SourcePlusTarget20_Scratch" in per_model_folds:
                res_tn_st = train_eval_tabnet_scratch_da_dg_baseline(
                    protocol="DA",
                    variant="Source + Target 20%",
                    X_test_raw=X_test_raw,
                    y_test=y_test,
                    seed=seed,
                    X_source_train_raw=pack["X_sup_train_raw"],
                    y_source_train=pack["y_sup_train"],
                    source_sample_weights=pack["w_sup_train"],
                    X_target_adapt_raw=X_adapt_raw,
                    y_target_adapt=y_adapt,
                    tabnet_params=ctx.hp,
                    fixed_epochs=da_fixed_epochs,
                )
                m_tn_st = dict(res_tn_st.metrics)
                m_tn_st["fold_index"] = fold.fold_index
                m_tn_st["test_condition"] = fold.test_condition
                per_model_folds["TabNet_DA_SourcePlusTarget20_Scratch"].append(m_tn_st)

        added: Dict[str, Any] = {}
        for m_name, f_list in per_model_folds.items():
            agg_met = _aggregate_da_loco_fold_metrics(f_list)
            added[m_name] = {
                "metrics": agg_met,
                "loco_summary": agg_met,
                "per_fold": f_list,
            }
        return added

    # Legacy global_20_80 DA mode
    da_parts, da_manifest = create_da_recording_split(
        records=tgt_recs, seed=seed, adapt_fraction=0.20, adapt_val_fraction=0.0
    )
    tgt_man_path = job_dir / "target_da_split_manifest.json"
    if tgt_man_path.is_file():
        saved_da = json.loads(tgt_man_path.read_text(encoding="utf-8"))
        if saved_da.get("split_signature") != da_manifest.split_signature:
            raise AssertionError(f"DA split_signature mismatch in {job_dir.name}")

    adapt_idxs = list(da_parts["adapt"])
    test_idxs = list(da_parts["test"])
    if tgt == "CWRU_48k":
        c12_recs, c12_waves = ctx.get_harmonized_dataset("CWRU_12k")
        c12_parts, _ = create_da_recording_split(
            records=c12_recs, seed=seed, adapt_fraction=0.20, adapt_val_fraction=0.0
        )
        c12_adapt_norm_idxs = [
            i for i in c12_parts["adapt"] if c12_recs[i].harmonized_class == "Normal"
        ]
        c12_test_keys = sorted({c12_recs[i].recording_key for i in c12_parts["test"]})
        da_norm = fit_da_rms_normalizer(
            records=tgt_recs,
            windows=tgt_waves,
            adapt_indices=adapt_idxs,
            test_indices=test_idxs,
            apply_detrend=True,
            cross_reference_normal_windows=[c12_waves[i] for i in c12_adapt_norm_idxs],
            cross_reference_recording_keys=sorted(
                {c12_recs[i].recording_key for i in c12_adapt_norm_idxs}
            ),
            cross_reference_domain="CWRU_12k",
            cross_reference_forbidden_recording_keys=c12_test_keys,
        )
    else:
        da_norm = fit_da_rms_normalizer(
            records=tgt_recs,
            windows=tgt_waves,
            adapt_indices=adapt_idxs,
            test_indices=test_idxs,
            apply_detrend=True,
        )
    X_tgt_141 = _extract_141_features_checked(da_norm.transform_windows(tgt_waves), tgt)
    X_adapt_raw = X_tgt_141[adapt_idxs]
    y_adapt = [str(tgt_recs[i].harmonized_class) for i in adapt_idxs]
    X_test_raw = X_tgt_141[test_idxs]
    y_test = [str(tgt_recs[i].harmonized_class) for i in test_idxs]

    added = {}
    if "LightGBM_DA_TargetOnly20" in missing:
        r_to = train_eval_classical_da_dg_baseline(
            protocol="DA",
            variant="Target-Only 20%",
            model_name="LightGBM",
            X_test_raw=X_test_raw,
            y_test=y_test,
            seed=seed,
            X_target_adapt_raw=X_adapt_raw,
            y_target_adapt=y_adapt,
        )
        added["LightGBM_DA_TargetOnly20"] = {
            "metrics": r_to.metrics,
            "head_classes": list(r_to.head_class_names),
            "hyperparameters": r_to.hyperparameters,
        }
    if "LightGBM_DA_SourcePlusTarget20" in missing:
        r_st = train_eval_classical_da_dg_baseline(
            protocol="DA",
            variant="Source + Target 20%",
            model_name="LightGBM",
            X_test_raw=X_test_raw,
            y_test=y_test,
            seed=seed,
            X_source_train_raw=pack["X_sup_train_raw"],
            y_source_train=pack["y_sup_train"],
            source_sample_weights=pack["w_sup_train"],
            X_target_adapt_raw=X_adapt_raw,
            y_target_adapt=y_adapt,
        )
        added["LightGBM_DA_SourcePlusTarget20"] = {
            "metrics": r_st.metrics,
            "head_classes": list(r_st.head_class_names),
            "hyperparameters": r_st.hyperparameters,
            "joint_learning_note": r_st.joint_learning_note,
        }
    if "TabNet_DA_TargetOnly20_Scratch" in missing:
        r_tn_to = train_eval_tabnet_scratch_da_dg_baseline(
            protocol="DA",
            variant="Target-Only 20%",
            X_test_raw=X_test_raw,
            y_test=y_test,
            seed=seed,
            X_target_adapt_raw=X_adapt_raw,
            y_target_adapt=y_adapt,
            tabnet_params=ctx.hp,
            fixed_epochs=da_fixed_epochs,
        )
        added["TabNet_DA_TargetOnly20_Scratch"] = {
            "metrics": r_tn_to.metrics,
            "head_classes": list(r_tn_to.head_class_names),
            "hyperparameters": r_tn_to.hyperparameters,
        }
    if "TabNet_DA_SourcePlusTarget20_Scratch" in missing:
        r_tn_st = train_eval_tabnet_scratch_da_dg_baseline(
            protocol="DA",
            variant="Source + Target 20%",
            X_test_raw=X_test_raw,
            y_test=y_test,
            seed=seed,
            X_source_train_raw=pack["X_sup_train_raw"],
            y_source_train=pack["y_sup_train"],
            source_sample_weights=pack["w_sup_train"],
            X_target_adapt_raw=X_adapt_raw,
            y_target_adapt=y_adapt,
            tabnet_params=ctx.hp,
            fixed_epochs=da_fixed_epochs,
        )
        added["TabNet_DA_SourcePlusTarget20_Scratch"] = {
            "metrics": r_tn_st.metrics,
            "head_classes": list(r_tn_st.head_class_names),
            "hyperparameters": r_tn_st.hyperparameters,
            "joint_learning_note": r_tn_st.joint_learning_note,
        }
    return added


def _backfill_tl_job(
    ctx: MatrixExecutionContext,
    job_dir: Path,
    metrics_data: Dict[str, Any],
    missing: Sequence[str],
) -> Dict[str, Any]:
    if "LightGBM_TL_LOCO" not in missing:
        return {}
    from lightgbm import LGBMClassifier

    tgt = str(metrics_data["target"])
    seed = int(metrics_data["seed"])
    grouping_mode = str(
        metrics_data.get(
            "loco_grouping_mode",
            ctx.config.get("protocols", {})
            .get("TL", {})
            .get("target_loco_grouping", {})
            .get(tgt, "native_condition"),
        )
    )
    tgt_recs, _ = ctx.get_native_tl_dataset(tgt)
    native_classes = sorted({r.raw_class for r in tgt_recs})
    cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
    expected_ids = list(range(len(native_classes)))
    y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

    all_folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=grouping_mode)
    n_exec = int(metrics_data.get("n_loco_folds_executed", len(all_folds)))
    selected_folds = all_folds[:n_exec]

    loco_man_path = job_dir / "loco_folds_manifest.json"
    if loco_man_path.is_file():
        saved_folds = json.loads(loco_man_path.read_text(encoding="utf-8"))
        if len(saved_folds) != len(selected_folds):
            raise AssertionError(f"TL fold count mismatch in {job_dir.name}")
        for sf, cf in zip(saved_folds, selected_folds):
            if sf.get("test_condition") != cf.test_condition or int(
                sf.get("n_test_windows", -1)
            ) != len(cf.test_indices):
                raise AssertionError(
                    f"TL fold mismatch in {job_dir.name}: {sf.get('test_condition')} vs {cf.test_condition}"
                )

    per_fold: List[Dict[str, Any]] = []
    for fold in selected_folds:
        tr_idx = list(fold.train_indices)
        te_idx = list(fold.test_indices)
        y_tr = y_all[tr_idx]
        y_te = y_all[te_idx]

        fold_feats = ctx.get_or_extract_tl_fold_features(
            target_dataset=tgt,
            fold_index=fold.fold_index,
            fold_train_indices=tr_idx,
            fold_test_indices=te_idx,
            grouping_mode=grouping_mode,
        )
        fold_scaler = StandardScaler()
        X_tr_scaled = fold_scaler.fit_transform(fold_feats["X_train_raw"]).astype(np.float32)
        X_te_scaled = fold_scaler.transform(fold_feats["X_test_raw"]).astype(np.float32)

        lgbm = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=compute_safe_lgbm_min_child_samples(
                len(X_tr_scaled), len(expected_ids)
            ),
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
            force_col_wise=True,
        )
        lgbm.fit(X_tr_scaled, y_tr)
        preds = lgbm.predict(X_te_scaled)
        probs = lgbm.predict_proba(X_te_scaled)
        fm = compute_fold_metrics(y_te.tolist(), preds.tolist(), probs.tolist(), expected_ids)
        per_fold.append(
            {
                "test_condition": fold.test_condition,
                "accuracy": fm.accuracy,
                "macro_f1": fm.macro_f1,
                "weighted_f1": fm.weighted_f1,
                "precision_macro": fm.precision_macro,
                "recall_macro": fm.recall_macro,
                "roc_auc_ovr": fm.roc_auc_ovr,
                "roc_auc_valid": fm.roc_auc_valid,
            }
        )

    return {
        "LightGBM_TL_LOCO": {
            "summary": _aggregate_loco_fold_metrics(per_fold),
            "per_fold": per_fold,
        }
    }


def run_backfill(
    run_dir: Path,
    config: Dict[str, Any],
    protocols_filter: Optional[Sequence[str]] = None,
    source_configs_filter: Optional[Sequence[str]] = None,
    seeds_filter: Optional[Sequence[int]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    jobs_root = run_dir / "jobs"
    if not jobs_root.is_dir():
        raise FileNotFoundError(f"Diretório jobs/ não encontrado em: {run_dir}")

    proto_set = {p.upper() for p in protocols_filter} if protocols_filter else None
    sc_set = set(source_configs_filter) if source_configs_filter else None
    seed_set = {int(s) for s in seeds_filter} if seeds_filter else None

    planned: List[Dict[str, Any]] = []
    skipped_complete: List[str] = []
    skipped_blocked: List[str] = []

    for job_dir in sorted(jobs_root.iterdir()):
        if not job_dir.is_dir():
            continue
        sentinel_path = job_dir / "COMPLETED.json"
        metrics_path = job_dir / "metrics.json"
        if not sentinel_path.is_file():
            continue
        sentinel_data = json.loads(sentinel_path.read_text(encoding="utf-8"))
        status = str(sentinel_data.get("status", ""))
        if status == "BLOCKED_INCOMPATIBLE_UNIT":
            skipped_blocked.append(job_dir.name)
            continue
        if status != "COMPLETED" or not metrics_path.is_file():
            continue

        metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
        proto = str(metrics_data.get("protocol", "")).upper()
        sc = str(metrics_data.get("source_config", ""))
        seed = int(metrics_data.get("seed", -1))

        if proto_set is not None and proto not in proto_set:
            continue
        if sc_set is not None and sc not in sc_set:
            continue
        if seed_set is not None and seed not in seed_set:
            continue

        existing_models = metrics_data.get("models", {})
        missing = get_missing_backfill_models(proto, existing_models)
        if not missing:
            skipped_complete.append(job_dir.name)
            continue

        planned.append(
            {
                "job_id": job_dir.name,
                "job_dir": str(job_dir),
                "protocol": proto,
                "source_config": sc,
                "target": str(metrics_data.get("target", "")),
                "seed": seed,
                "existing_models_preserved": sorted(existing_models.keys()),
                "missing_models_to_add": missing,
            }
        )

    report: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "dry_run": bool(dry_run),
        "jobs_to_backfill": len(planned),
        "jobs_already_complete_skipped": len(skipped_complete),
        "jobs_blocked_skipped": len(skipped_blocked),
        "existing_models_retrained": 0,
        "backup_dir": None,
        "plan": [
            {k: v for k, v in item.items() if k != "job_dir"} for item in planned
        ],
    }

    if dry_run or not planned:
        return report

    backup_dir = create_matrix_summary_backup(run_dir)
    report["backup_dir"] = str(backup_dir)

    ctx = MatrixExecutionContext(run_dir=run_dir, config=config, project_root=PROJECT_ROOT)
    source_feature_cache: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}

    updated_count = 0
    for idx, item in enumerate(planned, start=1):
        job_dir = Path(item["job_dir"])
        metrics_path = job_dir / "metrics.json"
        sentinel_path = job_dir / "COMPLETED.json"
        metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
        sentinel_data = json.loads(sentinel_path.read_text(encoding="utf-8"))

        proto = item["protocol"]
        missing = item["missing_models_to_add"]
        print(f"[{idx}/{len(planned)}] [BACKFILL] {item['job_id']} -> adding {missing}")

        if proto == "DG":
            added = _backfill_dg_job(ctx, source_feature_cache, job_dir, metrics_data, missing)
        elif proto == "DA":
            added = _backfill_da_job(ctx, source_feature_cache, job_dir, metrics_data, missing)
        elif proto == "TL":
            added = _backfill_tl_job(ctx, job_dir, metrics_data, missing)
        else:
            raise ValueError(f"Unsupported protocol '{proto}' for backfill.")

        # Merge ONLY new keys into metrics.json["models"] and COMPLETED.json
        for k, v in added.items():
            if k in metrics_data["models"]:
                raise RuntimeError(f"Refusing to overwrite existing model '{k}' in {job_dir.name}")
            metrics_data["models"][k] = v

        models_macro = dict(sentinel_data.get("models_macro_f1", {}))
        for k, v in added.items():
            if proto == "TL":
                models_macro[k] = float(v["summary"]["macro_f1_mean"])
            else:
                models_macro[k] = float(v["metrics"]["macro_f1"])
        sentinel_data["models_macro_f1"] = models_macro

        if proto == "DG" and "models_loco_macro_f1_mean" in sentinel_data:
            loco_macro = dict(sentinel_data["models_loco_macro_f1_mean"])
            for k, v in added.items():
                if "loco_fold_breakdown" in v:
                    loco_macro[k] = float(v["loco_fold_breakdown"]["summary"]["macro_f1_mean"])
            sentinel_data["models_loco_macro_f1_mean"] = loco_macro

        atomic_write_json(metrics_path, metrics_data)
        atomic_write_json(sentinel_path, sentinel_data)
        updated_count += 1

    consolidate_matrix_summary(run_dir)
    report["jobs_updated"] = updated_count
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill idempotente de LightGBM e TabNet (Scratch) sem re-treinar modelos já concluídos."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--protocols", nargs="+", default=None, choices=["DA", "DG", "TL"])
    parser.add_argument("--source-configs", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    report = run_backfill(
        run_dir=args.run_dir.expanduser().resolve(),
        config=cfg,
        protocols_filter=args.protocols,
        source_configs_filter=args.source_configs,
        seeds_filter=args.seeds,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

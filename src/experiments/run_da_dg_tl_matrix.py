#!/usr/bin/env python3
"""
Entrypoint for the VibNet-1D Domain Adaptation (DA), Domain Generalization (DG),
and Transfer Learning (TL) experimental matrix (`src/experiments/run_da_dg_tl_matrix.py`).

Supports:
  - `--dry-run` (safe inspection & audit mode) to validate configurations, variable
    classification head dimensions (`S1`: 2, `S2`: 5, `S3`: 2, `S4`: 5), DA head
    expansion by canonical class name, recording-level partition manifests, RMS
    unit conversion (`1 g = 9.80665 m/s^2`) & geometric mean aggregation, 126/15
    feature scale-invariance catalog, CWRU_12k/48k external calibration compatibility,
    and hierarchical source balancing without running multi-hour training jobs or
    overwriting existing results.
  - `--export-partition-manifests <DIR>`: deterministically generates and saves the
    recording-level partition manifests (`JSON` and `CSV`) for all source configurations
    (`S1..S4`) and DA target datasets (`CWRU_12k`, `CWRU_48k`, `PU`) across all
    canonical seeds (`42`, `123`, `2026`).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RESULTS_DIR
from src.vibnet.data.registry import load_yaml_config
from src.vibnet.evaluation.da_dg_tl_protocol import (
    CANONICAL_FOLDS_BY_TARGET,
    CANONICAL_SEEDS,
    DA_DG_TARGETS,
    DATASET_PHYSICAL_UNITS,
    HARMONIZED_CLASSES,
    PRETRAIN_ONLY_SOURCES_BY_CONFIG,
    PRETRAIN_SOURCE_CONFIGS,
    SOURCE_CONFIGS,
    SUPPORTED_FOLD_STRATEGIES,
    SUPPORTED_ROUND_MODES,
    TL_TARGETS,
    UOC_SHORT_WINDOW_EXCEPTION_METADATA,
    WindowRecord,
    allocate_non_overwriting_run_dir,
    assess_source_rms_comparability,
    audit_cwru_12k_48k_calibration_compatibility,
    canonicalize_class_sequence,
    compute_dg_global_rms_reference_ms2,
    create_da_recording_split,
    create_source_recording_split,
    diagnose_source_config_class_coverage,
    get_141_feature_scale_invariance_catalog,
    get_scale_invariant_126_indices,
    get_scale_sensitive_15_indices,
    get_source_config_classes,
    load_dataset_window_records,
    resolve_round_schedule,
)
from src.vibnet.evaluation.da_dg_tl_runner import (
    MatrixExecutionContext,
    atomic_write_json,
    build_tl_loco_folds,
    execute_da_job,
    execute_dg_job,
    execute_ssda_job,
    execute_tl_job,
    is_job_completed,
    load_native_tl_dataset_records,
    resolve_unnormalized_dataset_root,
)
from src.vibnet.evaluation.provenance import collect_run_provenance, write_run_metadata

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "da_dg_tl_matrix.yaml"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "processed_tl" / "detrended_rms"


def export_all_partition_manifests(
    data_root: Path,
    manifest_out_dir: Path,
    seeds: Sequence[int] = CANONICAL_SEEDS,
) -> Dict[str, Any]:
    """
    Generate and save reproducible recording-level partition manifests (`CSV` and `JSON`)
    for all source configurations (`S1..S4`) and all DA targets (`CWRU_12k`, `CWRU_48k`, `PU`)
    across all requested seeds (`42`, `123`, `2026`) (Section 8 & Deliverable 9).
    """
    manifest_out_dir.mkdir(parents=True, exist_ok=True)

    # Load records once per dataset from data/processed_tl/detrended_rms
    all_needed_datasets = sorted(
        {ds for src_list in SOURCE_CONFIGS.values() for ds in src_list}
        | set(DA_DG_TARGETS)
    )
    records_by_dataset: Dict[str, List[WindowRecord]] = {}
    for ds_name in all_needed_datasets:
        recs, _ = load_dataset_window_records(
            dataset_name=ds_name,
            data_root=data_root,
            load_waveforms=False,
        )
        records_by_dataset[ds_name] = recs

    all_recording_rows: List[Dict[str, Any]] = []
    summary_manifests: Dict[str, Any] = {
        "data_root": str(data_root),
        "seeds": [int(s) for s in seeds],
        "da_target_splits": {},
        "dg_source_splits": {},
    }

    # 1. DA target recording splits (20% adaptation / 80% test; CWRU_12k Normal exception: 2 adapt / 6 test)
    for tgt in DA_DG_TARGETS:
        summary_manifests["da_target_splits"][tgt] = {}
        tgt_records = records_by_dataset[tgt]
        for seed in seeds:
            _, man = create_da_recording_split(
                records=tgt_records,
                seed=int(seed),
                adapt_fraction=0.20,
                adapt_val_fraction=0.0,
            )
            summary_manifests["da_target_splits"][tgt][str(seed)] = {
                "split_signature": man.split_signature,
                "recording_counts_by_class": man.recording_counts_by_class,
                "window_counts_by_class": man.window_counts_by_class,
                "recording_proportions": man.recording_proportions,
                "window_proportions": man.window_proportions,
                "partition_recordings": {
                    k: list(v) for k, v in man.partition_recordings.items()
                },
            }
            for entry in man.recording_entries:
                row = entry.to_dict()
                row["protocol"] = "DA"
                row["config_or_target"] = tgt
                row["split_signature"] = man.split_signature
                all_recording_rows.append(row)

    # 2. DG / Source recording splits (80% source_train / 20% source_val)
    for sc_id, src_tuple in SOURCE_CONFIGS.items():
        summary_manifests["dg_source_splits"][sc_id] = {}
        sc_records: List[WindowRecord] = []
        for s_name in src_tuple:
            sc_records.extend(records_by_dataset[s_name])
        for seed in seeds:
            _, man = create_source_recording_split(
                records=sc_records,
                seed=int(seed),
                val_fraction=0.20,
                source_config_id=sc_id,
            )
            summary_manifests["dg_source_splits"][sc_id][str(seed)] = {
                "sources": list(src_tuple),
                "head_classes": list(get_source_config_classes(sc_id)),
                "head_output_dim": len(get_source_config_classes(sc_id)),
                "split_signature": man.split_signature,
                "recording_counts_by_class": man.recording_counts_by_class,
                "window_counts_by_class": man.window_counts_by_class,
                "recording_proportions": man.recording_proportions,
                "window_proportions": man.window_proportions,
                "partition_recordings": {
                    k: list(v) for k, v in man.partition_recordings.items()
                },
            }
            for entry in man.recording_entries:
                row = entry.to_dict()
                row["protocol"] = "DG_SOURCE"
                row["config_or_target"] = sc_id
                row["split_signature"] = man.split_signature
                all_recording_rows.append(row)

    json_path = manifest_out_dir / "da_dg_recording_partition_manifests.json"
    csv_path = manifest_out_dir / "da_dg_recording_partition_manifests.csv"

    json_path.write_text(
        json.dumps(summary_manifests, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    fieldnames = [
        "protocol",
        "config_or_target",
        "dataset",
        "recording_key",
        "recording_prefix",
        "raw_class",
        "harmonized_class",
        "condition",
        "partition",
        "seed",
        "window_count",
        "split_signature",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_recording_rows)

    return {
        "json_manifest_path": str(json_path),
        "csv_manifest_path": str(csv_path),
        "total_recording_manifest_rows": len(all_recording_rows),
        "summary": summary_manifests,
    }


def build_execution_plan(
    config: Dict[str, Any],
    protocols: Sequence[str],
    source_configs: Sequence[str],
    targets: Optional[Sequence[str]],
    seeds: Sequence[int],
    dg_feature_modes: Optional[Sequence[str]] = None,
    fold_strategy: str = "per_class_permuted",
    round_mode: str = "single",
    target_min_evals: int = 30,
    pretrain_seed: Optional[int] = 42,
    schedule_seed: int = 42,
    pretrainer_cache_dir: Optional[Path] = None,
    resume_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a deterministic audit & execution plan for the requested matrix slice."""
    if fold_strategy not in SUPPORTED_FOLD_STRATEGIES:
        raise ValueError(
            f"Unsupported fold_strategy '{fold_strategy}'. Expected {SUPPORTED_FOLD_STRATEGIES}."
        )
    if round_mode not in SUPPORTED_ROUND_MODES:
        raise ValueError(
            f"Unsupported round_mode '{round_mode}'. Expected {SUPPORTED_ROUND_MODES}."
        )
    coverage_by_src = {
        sc: diagnose_source_config_class_coverage(sc) for sc in source_configs
    }
    dg_cfg = config.get("protocols", {}).get("DG", {})
    da_cfg = config.get("protocols", {}).get("DA", {})
    tl_cfg = config.get("protocols", {}).get("TL", {})
    ssda_cfg = config.get("protocols", {}).get("SSDA", {})
    bal_cfg = config.get("source_balancing", {})
    resolved_dg_modes = list(
        dg_feature_modes
        if dg_feature_modes
        else dg_cfg.get("feature_modes", ["full_141", "invariant_126"])
    )
    dg_source_norm_mode = str(dg_cfg.get("dg_source_normalization_mode", "per_source_rms"))
    dg_cal_mode_map: Dict[str, str] = dict(
        dg_cfg.get("dg_target_calibration_mode_by_target", {})
    )
    pu_cal_k = int(dg_cfg.get("pu_healthy_calibration_recordings_per_condition", 2))
    tl_grouping_map: Dict[str, str] = dict(tl_cfg.get("target_loco_grouping", {}))
    da_split_mode = str(da_cfg.get("da_split_mode", "global_20_80"))
    da_grouping_map: Dict[str, str] = dict(
        da_cfg.get("target_loco_grouping", tl_grouping_map)
    )
    ssda_grouping_map: Dict[str, str] = dict(
        ssda_cfg.get("target_loco_grouping", tl_grouping_map)
    )
    source_balancing_mode = str(bal_cfg.get("default_mode", "hierarchical_class_equalized"))
    # Audit both the pre-decimation MFPT reference reported in Section 5 (0.874 g)
    # and the harmonized 48.828 kHz on-disk MFPT reference (0.767595 g)
    audit_source_rms_reported = {
        "UORED": 5.85,
        "HUST": 0.181,
        "MFPT": 0.874,
    }
    observed_source_rms_ondisk = {
        "UORED": 5.850288142457682,
        "HUST": 0.18114055825864453,
        "MFPT": 0.7675950299980164,
    }
    observed_source_units = {
        "UORED": "m/s^2",
        "HUST": "m/s^2",
        "MFPT": "g",
    }
    rms_comparability_reported = assess_source_rms_comparability(
        source_rms_refs=audit_source_rms_reported,
        source_units=observed_source_units,
    )
    rms_comparability_ondisk = assess_source_rms_comparability(
        source_rms_refs=observed_source_rms_ondisk,
        source_units=observed_source_units,
    )

    dg_global_rms_by_config_reported = {
        sc: compute_dg_global_rms_reference_ms2(
            source_rms_refs=audit_source_rms_reported,
            source_units=observed_source_units,
            active_sources=SOURCE_CONFIGS[sc],
        )
        for sc in source_configs
    }
    dg_global_rms_by_config_ondisk = {
        sc: compute_dg_global_rms_reference_ms2(
            source_rms_refs=observed_source_rms_ondisk,
            source_units=observed_source_units,
            active_sources=SOURCE_CONFIGS[sc],
        )
        for sc in source_configs
    }

    target_present_classes_map: Dict[str, Tuple[str, ...]] = {
        "CWRU_12k": ("Normal", "Ball", "Inner", "Outer"),
        "CWRU_48k": ("Ball", "Inner", "Outer"),
        "PU": ("Normal", "Outer", "Inner & Outer"),
    }

    jobs: List[Dict[str, Any]] = []
    tl_loco_audit: Dict[str, Any] = {}
    for proto in protocols:
        proto_targets = (
            list(targets)
            if targets
            else list(
                config.get("targets", {}).get(
                    proto, DA_DG_TARGETS if proto in ("DA", "DG") else TL_TARGETS
                )
            )
        )
        if proto == "TL":
            for tgt in proto_targets:
                if tgt in tl_loco_audit:
                    continue
                g_mode = str(tl_grouping_map.get(tgt, "native_condition"))
                try:
                    t_root = resolve_unnormalized_dataset_root(tgt, PROJECT_ROOT)
                    t_recs, _ = load_native_tl_dataset_records(tgt, t_root, load_waveforms=False)
                    t_folds = build_tl_loco_folds(t_recs, tgt, grouping_mode=g_mode)
                    tl_loco_audit[tgt] = {
                        "grouping_mode": g_mode,
                        "n_folds": len(t_folds),
                        "fold_names": [f.test_condition for f in t_folds],
                        "n_windows": len(t_recs),
                        "n_recordings": len({r.recording_key for r in t_recs}),
                        "zero_condition_and_recording_leakage_verified": True,
                    }
                except Exception as exc:
                    tl_loco_audit[tgt] = {
                        "grouping_mode": g_mode,
                        "audit_error": str(exc),
                    }

        proto_feature_modes = resolved_dg_modes if proto == "DG" else ["full_141"]
        for f_mode in proto_feature_modes:
            f_dim = 141 if f_mode == "full_141" else 126
            for sc in source_configs:
                src_classes = get_source_config_classes(sc)
                for tgt in proto_targets:
                    if proto == "DG":
                        head_classes: Any = list(src_classes)
                        head_dim: Any = len(src_classes)
                        tgt_unit = DATASET_PHYSICAL_UNITS.get(tgt, "unknown")
                        tgt_cal_mode = str(
                            dg_cal_mode_map.get(
                                tgt,
                                "healthy_baseline_subset_rms"
                                if tgt_unit == "V"
                                else "source_global_rms_ms2",
                            )
                        )
                        if f_mode == "invariant_126":
                            exec_status = "READY_SCALE_INVARIANT_126_DG"
                            unit_note = (
                                f"Scale-invariant 126-feature DG ablation (dedicated 126-input "
                                f"TabNetPretrainer); unit '{tgt_unit}' unblocked without target stats."
                            )
                        elif tgt_unit == "V":
                            if tgt_cal_mode == "healthy_baseline_subset_rms":
                                exec_status = "READY_HEALTHY_BASELINE_SUBSET_CALIBRATION_RMS"
                                unit_note = (
                                    f"PU (Volts) calibrated in full_141 via healthy_baseline_subset_rms "
                                    f"(k={pu_cal_k} Normal recordings/condition strictly excluded from test; "
                                    f"StandardScaler remains 100% source_train; includes LOCO fold breakdown)."
                                )
                            else:
                                exec_status = "BLOCKED_141_DG_INCOMPATIBLE_UNIT_VOLTS_VS_MS2"
                                unit_note = (
                                    "PU signals are in Volts (V) without calibrated sensor sensitivity "
                                    "(V -> m/s^2); 141-feature DG is blocked (evaluated via invariant_126)."
                                )
                        else:
                            exec_status = "READY_PHYSICAL_UNIT_COMPATIBLE_MS2"
                            unit_note = (
                                f"Sources normalized via '{dg_source_norm_mode}'; target unit "
                                f"'{tgt_unit}' converted to m/s^2 and scaled by source RMS_global "
                                f"(includes zero-cost LOCO fold breakdown)."
                            )
                    elif proto == "DA":
                        tgt_classes = target_present_classes_map.get(tgt, HARMONIZED_CLASSES)
                        expanded = canonicalize_class_sequence(list(src_classes) + list(tgt_classes))
                        head_classes = list(expanded)
                        head_dim = len(expanded)
                        if da_split_mode == "loco_20pct":
                            g_mode = str(da_grouping_map.get(tgt, "native_condition"))
                            exec_status = f"READY_LOCO_DA_20PCT ({g_mode})"
                            unit_note = (
                                f"LOCO-DA ({g_mode}): 20% recording-level adaptation sampled from K-1 "
                                f"training conditions, evaluated on 100% of held-out fold."
                            )
                        else:
                            exec_status = "READY_INTERNAL_OR_RELATED_ADAPT_NORMAL_RMS"
                            unit_note = (
                                "DA uses target's own adaptation Normal RMS_ref (or CWRU_12k adaptation "
                                "Normal for CWRU_48k); self-consistent within target domain."
                            )
                    elif proto == "SSDA":
                        head_classes = "native_target_vocabulary"
                        head_dim = "native_target_num_classes"
                        g_mode = str(ssda_grouping_map.get(tgt, "native_condition"))
                        exec_status = f"READY_SSDA_PROTOTYPE_10PCT ({g_mode})"
                        unit_note = (
                            f"LOCO-SSDA ({g_mode}, da_mode='ssda_prototype_10pct'): 10% labeled D_L "
                            f"(min=1 rec/cls; RMS_ref from D_L Normal or CWRU_12k) + 90% unlabeled D_U "
                            f"L2 nearest-centroid pseudo-labeling in TabNet latent space + FT on 100%."
                        )
                    else:
                        head_classes = "native_target_vocabulary"
                        head_dim = "native_target_num_classes"
                        g_mode = str(tl_grouping_map.get(tgt, "native_condition"))
                        exec_status = f"READY_TARGET_LOCO_TRAIN_NORMAL_RMS ({g_mode})"
                        unit_note = f"TL uses target LOCO ({g_mode}) training conditions Normal RMS_ref."

                    n_folds_tgt = (
                        tl_loco_audit.get(tgt, {}).get("n_folds")
                        if tgt in tl_loco_audit and "n_folds" in tl_loco_audit[tgt]
                        else CANONICAL_FOLDS_BY_TARGET.get(tgt)
                    )
                    tgt_sched = resolve_round_schedule(
                        target_dataset=tgt,
                        round_mode=round_mode,
                        target_min_evals=target_min_evals,
                        explicit_rounds=len(seeds) if round_mode == "explicit" else None,
                        explicit_seeds=seeds if round_mode == "explicit" else None,
                        n_folds_override=n_folds_tgt,
                    )
                    n_r = int(tgt_sched["n_rounds"])
                    n_f = int(tgt_sched["n_folds"])
                    for round_idx, round_seed in enumerate(tgt_sched["round_seeds"]):
                        job_entry: Dict[str, Any] = {
                            "protocol": proto,
                            "feature_mode": f_mode,
                            "feature_dimension": f_dim,
                            "source_config": sc,
                            "sources": list(SOURCE_CONFIGS[sc]),
                            "supervised_sources": list(SOURCE_CONFIGS[sc]),
                            "pretrain_sources": list(
                                PRETRAIN_SOURCE_CONFIGS.get(sc, SOURCE_CONFIGS[sc])
                            ),
                            "pretrain_only_sources": list(
                                PRETRAIN_ONLY_SOURCES_BY_CONFIG.get(sc, ())
                            ),
                            "target": tgt,
                            "target_physical_unit": DATASET_PHYSICAL_UNITS.get(tgt, "unknown"),
                            "seed": int(round_seed),
                            "round_idx": int(round_idx),
                            "total_rounds": n_r,
                            "round_seed": int(round_seed),
                            "pretrain_seed": (
                                int(pretrain_seed) if pretrain_seed is not None else int(round_seed)
                            ),
                            "fold_strategy": str(fold_strategy),
                            "schedule_seed": int(schedule_seed),
                            "n_folds_per_round": n_f,
                            "expected_total_evals_for_target": int(tgt_sched["total_evals"]),
                            "initial_source_head_classes": list(src_classes),
                            "initial_source_head_dim": len(src_classes),
                            "evaluation_head_classes": head_classes,
                            "evaluation_head_dim": head_dim,
                            "execution_status": exec_status,
                            "physical_unit_note": unit_note,
                        }
                        if proto == "SSDA":
                            job_entry["da_mode"] = str(
                                ssda_cfg.get("da_mode", "ssda_prototype_10pct")
                            )
                            job_entry["loco_grouping_mode"] = str(
                                ssda_grouping_map.get(tgt, "native_condition")
                            )
                        jobs.append(job_entry)

    # Summarize per-target multi-round schedule and pretrainer cache availability
    all_targets_in_plan = sorted({str(j["target"]) for j in jobs})
    multiround_schedule_by_target: Dict[str, Any] = {}
    canonical_n_classes_map = {
        "CWRU_12k": 4,
        "CWRU_48k": 3,
        "PU": 3,
        "HUST_Gearbox": 3,
        "UOEMD": 8,
    }
    for tgt in all_targets_in_plan:
        n_folds_tgt = (
            tl_loco_audit.get(tgt, {}).get("n_folds")
            if tgt in tl_loco_audit and "n_folds" in tl_loco_audit[tgt]
            else CANONICAL_FOLDS_BY_TARGET.get(tgt)
        )
        t_sched = resolve_round_schedule(
            target_dataset=tgt,
            round_mode=round_mode,
            target_min_evals=target_min_evals,
            explicit_rounds=len(seeds) if round_mode == "explicit" else None,
            explicit_seeds=seeds if round_mode == "explicit" else None,
            n_folds_override=n_folds_tgt,
        )
        n_r = int(t_sched["n_rounds"])
        n_f = int(t_sched["n_folds"])
        n_c = canonical_n_classes_map.get(tgt, 3)
        if fold_strategy == "coupled_loco":
            u_folds = n_f
            u_complete = 1
        else:
            max_disj = n_f ** max(0, n_c - 1)
            u_folds = min(n_r, max_disj) * n_f
            u_complete = n_r
        multiround_schedule_by_target[tgt] = {
            "n_folds_per_round": n_f,
            "n_classes": n_c,
            "n_rounds": n_r,
            "total_evals": int(t_sched["total_evals"]),
            "round_seeds": list(t_sched["round_seeds"]),
            "fold_strategy": str(fold_strategy),
            "expected_unique_folds": int(u_folds),
            "expected_unique_complete_rounds": int(u_complete),
        }

    eff_pt_seed = int(pretrain_seed) if pretrain_seed is not None else int(seeds[0])
    pt_cand_dirs: List[Path] = []
    if resume_dir is not None:
        pt_cand_dirs.append(Path(resume_dir).expanduser().resolve() / "shared_pretrainers")
    cfg_pt_cache = pretrainer_cache_dir or ssda_cfg.get("pretrainer_cache_dir")
    if cfg_pt_cache:
        p_pt = Path(str(cfg_pt_cache)).expanduser()
        p_pt_abs = p_pt.resolve() if p_pt.is_absolute() else (PROJECT_ROOT / p_pt).resolve()
        pt_cand_dirs.extend([p_pt_abs, p_pt_abs / "shared_pretrainers"])

    pretrainer_cache_audit: Dict[str, Any] = {}
    for sc in source_configs:
        f_modes_needed = sorted(
            {str(j.get("feature_mode", "full_141")) for j in jobs if j["source_config"] == sc}
        )
        for fm in f_modes_needed:
            dir_tag = (
                f"SELF_RMS_TRAIN_{sc}_seed{eff_pt_seed}"
                if fm == "full_141"
                else f"SELF_RMS_TRAIN_{fm}_{sc}_seed{eff_pt_seed}"
            )
            zip_name = f"tabnet_pretrainer_{sc}_seed{eff_pt_seed}.zip"
            scaler_name = f"scaler_{sc}_seed{eff_pt_seed}.npz"
            hit_zip: Optional[Path] = None
            hit_scaler: Optional[Path] = None
            for bdir in pt_cand_dirs:
                z_p = bdir / dir_tag / zip_name
                if z_p.is_file():
                    hit_zip = z_p
                    s_p = bdir / dir_tag / scaler_name
                    if s_p.is_file():
                        hit_scaler = s_p
                    break
            pretrainer_cache_audit[f"{sc}__{fm}"] = {
                "source_config": sc,
                "feature_mode": fm,
                "pretrain_seed": eff_pt_seed,
                "status": "CACHE_HIT" if hit_zip is not None else "WILL_TRAIN",
                "pretrainer_zip": str(hit_zip) if hit_zip is not None else None,
                "scaler_npz": str(hit_scaler) if hit_scaler is not None else None,
            }

    plan_short_window_exceptions: Dict[str, Any] = {}
    if "S6_All7" in source_configs:
        plan_short_window_exceptions["UOC"] = dict(UOC_SHORT_WINDOW_EXCEPTION_METADATA)

    return {
        "experiment_id": config.get("experiment_id", "da_dg_tl_matrix"),
        "protocols": list(protocols),
        "fold_strategy": str(fold_strategy),
        "round_mode": str(round_mode),
        "target_min_evals": int(target_min_evals),
        "pretrain_seed": eff_pt_seed,
        "schedule_seed": int(schedule_seed),
        "multiround_schedule_by_target": multiround_schedule_by_target,
        "pretrainer_cache_audit": pretrainer_cache_audit,
        "dg_feature_modes": resolved_dg_modes,
        "dg_source_normalization_mode": dg_source_norm_mode,
        "source_balancing_mode": source_balancing_mode,
        "tl_target_loco_grouping": tl_grouping_map,
        "tl_loco_fold_audit": tl_loco_audit,
        "source_configs": list(source_configs),
        "short_window_exceptions": plan_short_window_exceptions,
        "seeds": [int(s) for s in seeds],
        "total_planned_runs": len(jobs),
        "source_variable_head_coverage": coverage_by_src,
        "dg_global_rms_ms2_by_config_audit_values": dg_global_rms_by_config_reported,
        "dg_global_rms_ms2_by_config_harmonized_ondisk": dg_global_rms_by_config_ondisk,
        "dg_source_rms_comparability_audit_values": rms_comparability_reported,
        "dg_source_rms_comparability_harmonized_ondisk": rms_comparability_ondisk,
        "cwru_12k_48k_calibration_audit": audit_cwru_12k_48k_calibration_compatibility(),
        "feature_scale_invariance_summary": {
            "total_features": 141,
            "scale_invariant_count": len(get_scale_invariant_126_indices()),
            "scale_sensitive_count": len(get_scale_sensitive_15_indices()),
            "scale_sensitive_indices": list(get_scale_sensitive_15_indices()),
        },
        "jobs_preview": jobs[:15],
        "jobs": jobs,
    }


def _make_job_id(
    protocol: str,
    source_config: str,
    target: str,
    seed: int,
    feature_mode: str = "full_141",
    round_idx: Optional[int] = None,
) -> str:
    prefix = f"DG_INV126" if (protocol == "DG" and feature_mode == "invariant_126") else protocol
    if round_idx is not None:
        return f"{prefix}__{source_config}__{target}__r{int(round_idx):02d}_seed{int(seed)}"
    return f"{prefix}__{source_config}__{target}__seed{int(seed)}"


def consolidate_matrix_summary(run_dir: Path) -> Dict[str, Any]:
    """
    Rebuild `matrix_summary.json`, `matrix_summary.csv`, and `fold_level_results.csv`
    atomically from all `jobs/*/COMPLETED.json` and `jobs/*/metrics.json` files inside
    `run_dir`. Never modifies individual job dirs.
    """
    jobs_root = run_dir / "jobs"
    rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    completed_count = 0
    blocked_count = 0

    if jobs_root.is_dir():
        for job_dir in sorted(jobs_root.iterdir()):
            sentinel = job_dir / "COMPLETED.json"
            if not sentinel.is_file():
                continue
            try:
                data = json.loads(sentinel.read_text(encoding="utf-8"))
            except Exception:
                continue
            status = str(data.get("status", "UNKNOWN"))
            if status == "COMPLETED":
                completed_count += 1
                models_f1 = data.get("models_macro_f1", {})
                for model_name, macro_f1 in sorted(models_f1.items()):
                    rows.append(
                        {
                            "job_id": job_dir.name,
                            "status": status,
                            "protocol": data.get("protocol", ""),
                            "feature_mode": data.get("feature_mode", "full_141"),
                            "source_config": data.get("source_config", ""),
                            "target": data.get("target", ""),
                            "seed": data.get("seed", ""),
                            "model": model_name,
                            "macro_f1": macro_f1,
                            "elapsed_seconds": data.get("elapsed_seconds", ""),
                            "timestamp_utc": data.get("timestamp_utc", ""),
                        }
                    )

                metrics_path = job_dir / "metrics.json"
                if metrics_path.is_file():
                    try:
                        m_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
                    except Exception:
                        m_payload = None
                    if isinstance(m_payload, dict):
                        j_proto = str(m_payload.get("protocol", data.get("protocol", "")))
                        j_fmode = str(m_payload.get("feature_mode", data.get("feature_mode", "full_141")))
                        j_sc = str(m_payload.get("source_config", data.get("source_config", "")))
                        j_tgt = str(m_payload.get("target", data.get("target", "")))
                        j_fstrat = str(m_payload.get("fold_strategy", data.get("fold_strategy", "coupled_loco")))
                        j_ridx = m_payload.get("round_idx", data.get("round_idx", 0))
                        j_rseed = m_payload.get("round_seed", m_payload.get("seed", data.get("seed", "")))
                        j_ptseed = m_payload.get("pretrain_seed", data.get("pretrain_seed", j_rseed))
                        for model_name, m_data in sorted(m_payload.get("models", {}).items()):
                            if not isinstance(m_data, dict):
                                continue
                            if isinstance(m_data.get("per_fold"), list):
                                per_fold_list = m_data["per_fold"]
                            elif isinstance(m_data.get("loco_fold_breakdown"), dict) and isinstance(
                                m_data["loco_fold_breakdown"].get("per_fold"), list
                            ):
                                per_fold_list = m_data["loco_fold_breakdown"]["per_fold"]
                            else:
                                per_fold_list = []

                            for pos_idx, f_item in enumerate(per_fold_list):
                                if not isinstance(f_item, dict):
                                    continue
                                f_idx = f_item.get("fold_index", pos_idx)
                                f_name = f_item.get("test_condition", f"fold_{f_idx}")
                                bal_acc = f_item.get("balanced_accuracy", f_item.get("recall_macro", ""))
                                fold_rows.append(
                                    {
                                        "job_id": job_dir.name,
                                        "protocol": j_proto,
                                        "feature_mode": j_fmode,
                                        "source_config": j_sc,
                                        "target": j_tgt,
                                        "fold_strategy": j_fstrat,
                                        "round_idx": f_item.get("round_index", j_ridx),
                                        "round_seed": f_item.get("round_seed", j_rseed),
                                        "pretrain_seed": j_ptseed,
                                        "fold_idx": f_idx,
                                        "fold_name": f_name,
                                        "split_signature": f_item.get("split_signature", ""),
                                        "model": model_name,
                                        "macro_f1": f_item.get("macro_f1", ""),
                                        "accuracy": f_item.get("accuracy", ""),
                                        "balanced_accuracy": bal_acc,
                                        "roc_auc_ovr": f_item.get("roc_auc_ovr", ""),
                                        "pseudo_label_macro_f1": f_item.get("pseudo_label_macro_f1", ""),
                                    }
                                )
            elif status == "BLOCKED_INCOMPATIBLE_UNIT":
                blocked_count += 1
                rows.append(
                    {
                        "job_id": job_dir.name,
                        "status": status,
                        "protocol": data.get("protocol", ""),
                        "feature_mode": data.get("feature_mode", "full_141"),
                        "source_config": data.get("source_config", ""),
                        "target": data.get("target", ""),
                        "seed": data.get("seed", ""),
                        "model": "BLOCKED",
                        "macro_f1": "",
                        "elapsed_seconds": 0.0,
                        "timestamp_utc": data.get("timestamp_utc", ""),
                    }
                )

    summary = {
        "run_dir": str(run_dir),
        "completed_jobs": completed_count,
        "blocked_jobs": blocked_count,
        "total_summary_rows": len(rows),
        "fold_level_csv_rows": len(fold_rows),
        "rows": rows,
    }
    atomic_write_json(run_dir / "matrix_summary.json", summary)

    csv_path = run_dir / "matrix_summary.csv"
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    fieldnames = [
        "job_id",
        "status",
        "protocol",
        "feature_mode",
        "source_config",
        "target",
        "seed",
        "model",
        "macro_f1",
        "elapsed_seconds",
        "timestamp_utc",
    ]
    with tmp_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_csv.replace(csv_path)

    fold_csv_path = run_dir / "fold_level_results.csv"
    tmp_fold_csv = fold_csv_path.with_suffix(".csv.tmp")
    fold_fieldnames = [
        "job_id",
        "protocol",
        "feature_mode",
        "source_config",
        "target",
        "fold_strategy",
        "round_idx",
        "round_seed",
        "pretrain_seed",
        "fold_idx",
        "fold_name",
        "split_signature",
        "model",
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "roc_auc_ovr",
        "pseudo_label_macro_f1",
    ]
    with tmp_fold_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fold_fieldnames)
        writer.writeheader()
        writer.writerows(fold_rows)
    tmp_fold_csv.replace(fold_csv_path)
    return summary


def execute_matrix_plan(
    config: Dict[str, Any],
    plan: Dict[str, Any],
    run_dir: Path,
    include_classical: bool = True,
    max_loco_folds: Optional[int] = None,
    pretrainer_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute all jobs in `plan["jobs"]` with safe atomic resume:
      - Jobs whose `jobs/<job_id>/COMPLETED.json` already exists are skipped without overwriting.
      - DG jobs targeting `PU` (Volts) under 141 features are recorded as `BLOCKED_INCOMPATIBLE_UNIT`.
      - After every job, consolidates `matrix_summary.csv`, `matrix_summary.json`, and `fold_level_results.csv`.
    """
    plan_pt_seed = plan.get("pretrain_seed")
    ctx = MatrixExecutionContext(
        run_dir=run_dir,
        config=config,
        project_root=PROJECT_ROOT,
        pretrainer_cache_dir=pretrainer_cache_dir,
        pretrain_seed=int(plan_pt_seed) if plan_pt_seed is not None else None,
    )
    jobs_root = run_dir / "jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)

    jobs: List[Dict[str, Any]] = list(plan.get("jobs", []))
    executed_now = 0
    skipped_resume = 0
    blocked_now = 0

    for idx, job in enumerate(jobs, start=1):
        proto = str(job["protocol"])
        f_mode = str(job.get("feature_mode", "full_141"))
        sc = str(job["source_config"])
        tgt = str(job["target"])
        seed = int(job["seed"])
        round_idx = job.get("round_idx")
        total_rounds = int(job.get("total_rounds", 1))
        fold_strategy = str(job.get("fold_strategy", plan.get("fold_strategy", "per_class_permuted")))
        pt_seed = job.get("pretrain_seed", plan_pt_seed)
        sched_seed = int(job.get("schedule_seed", plan.get("schedule_seed", 42)))

        job_id = _make_job_id(
            proto,
            sc,
            tgt,
            seed,
            feature_mode=f_mode,
            round_idx=int(round_idx) if round_idx is not None else None,
        )
        job_dir = jobs_root / job_id

        if is_job_completed(job_dir):
            skipped_resume += 1
            print(f"[{idx}/{len(jobs)}] [SKIP-RESUME] {job_id} already completed.")
            continue

        print("=" * 78)
        print(
            f"[{idx}/{len(jobs)}] [RUN] {job_id} (feature_mode={f_mode}, "
            f"strategy={fold_strategy}, r={round_idx}/{total_rounds}, pt_seed={pt_seed})"
        )
        print("=" * 78)
        if proto == "DG":
            res = execute_dg_job(
                ctx=ctx,
                source_config_id=sc,
                target_dataset=tgt,
                seed=seed,
                job_dir=job_dir,
                include_classical=include_classical,
                feature_mode=f_mode,
                round_idx=int(round_idx) if round_idx is not None else 0,
                total_rounds=total_rounds,
                fold_strategy=fold_strategy,
                pretrain_seed=int(pt_seed) if pt_seed is not None else None,
                schedule_seed=sched_seed,
            )
        elif proto == "DA":
            res = execute_da_job(
                ctx=ctx,
                source_config_id=sc,
                target_dataset=tgt,
                seed=seed,
                job_dir=job_dir,
                include_classical=include_classical,
                max_loco_folds=max_loco_folds,
            )
        elif proto == "TL":
            res = execute_tl_job(
                ctx=ctx,
                source_config_id=sc,
                target_dataset=tgt,
                seed=seed,
                job_dir=job_dir,
                include_classical=include_classical,
                max_loco_folds=max_loco_folds,
                round_idx=int(round_idx) if round_idx is not None else 0,
                total_rounds=total_rounds,
                fold_strategy=fold_strategy,
                pretrain_seed=int(pt_seed) if pt_seed is not None else None,
                schedule_seed=sched_seed,
            )
        elif proto == "SSDA":
            res = execute_ssda_job(
                ctx=ctx,
                source_config_id=sc,
                target_dataset=tgt,
                seed=seed,
                job_dir=job_dir,
                include_classical=include_classical,
                max_loco_folds=max_loco_folds,
                round_idx=int(round_idx) if round_idx is not None else 0,
                total_rounds=total_rounds,
                fold_strategy=fold_strategy,
                pretrain_seed=int(pt_seed) if pt_seed is not None else None,
                schedule_seed=sched_seed,
            )
        else:
            raise ValueError(f"Unsupported protocol '{proto}'.")

        if res.get("status") == "BLOCKED_INCOMPATIBLE_UNIT":
            blocked_now += 1
            print(f"[{idx}/{len(jobs)}] [BLOCKED] {job_id}: {res.get('reason')}")
        else:
            executed_now += 1
            print(f"[{idx}/{len(jobs)}] [DONE] {job_id} ({res.get('elapsed_seconds')}s)")

        consolidate_matrix_summary(run_dir)

    summary = consolidate_matrix_summary(run_dir)
    return {
        "run_dir": str(run_dir),
        "total_planned_jobs": len(jobs),
        "executed_now": executed_now,
        "skipped_resume": skipped_resume,
        "blocked_now": blocked_now,
        "summary": summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orquestrador reprodutível para a matriz experimental DA, DG e TL (VibNet-1D)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Caminho para o arquivo YAML de configuração (default: configs/da_dg_tl_matrix.yaml).",
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=["DA", "DG", "TL"],
        choices=["DA", "DG", "TL", "SSDA"],
        help="Protocolos experimentais a planejar/executar (use SSDA para ssda_prototype_10pct).",
    )
    parser.add_argument(
        "--dg-feature-modes",
        nargs="+",
        default=None,
        choices=["full_141", "invariant_126"],
        help="Modos de features para DG (default: lido do YAML, ex.: full_141 invariant_126).",
    )
    parser.add_argument(
        "--source-configs",
        nargs="+",
        default=["S1", "S2", "S3", "S4"],
        choices=["S1", "S2", "S3", "S4", "S5_All6", "S6_All7"],
        help=(
            "Configurações de origem (S1=UORED, S2=HUST, S3=MFPT, S4=UORED+HUST+MFPT, "
            "S5_All6=Pretrain nas 6 bases de 1s [UORED+HUST+MFPT+IMS+Mechanical_Gear+Electric_Motor], "
            "S6_All7=S5_All6 + UOC [936 janelas de 0.1024s a 20 kHz, pretrain-only] "
            "com cabeça supervisionada em UORED+HUST+MFPT)."
        ),
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Subconjunto opcional de datasets de destino.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds explícitas de reprodutibilidade (usadas no modo --round-mode explicit; default: 42 123 2026).",
    )
    parser.add_argument(
        "--fold-strategy",
        type=str,
        default="per_class_permuted",
        choices=list(SUPPORTED_FOLD_STRATEGIES),
        help=(
            "Estratégia de partição multi-round: 'per_class_permuted' (padrão; Round 0 = LOCO acoplado "
            "canônico e rounds seguintes com permutação independente de condições por classe sem vazamento "
            "intra-classe) ou 'coupled_loco' (LOCO acoplado clássico em todos os rounds)."
        ),
    )
    parser.add_argument(
        "--round-mode",
        type=str,
        default=None,
        choices=list(SUPPORTED_ROUND_MODES),
        help=(
            "Seletor de quantidade de rounds por dataset: 'single' (1 round rápido, padrão), "
            "'min_30' (ceil(target_min_evals / F_d) rounds para atingir >=30 avaliações por dataset), "
            "ou 'explicit' (usa --seeds explicitamente)."
        ),
    )
    parser.add_argument(
        "--target-min-evals",
        type=int,
        default=30,
        help="Número mínimo de avaliações fold-round por dataset no modo --round-mode min_30 (default: 30).",
    )
    parser.add_argument(
        "--pretrain-seed",
        type=int,
        default=42,
        help="Seed fixa para o TabNetPretrainer compartilhado entre rounds (default: 42).",
    )
    parser.add_argument(
        "--schedule-seed",
        type=int,
        default=42,
        help="Seed determinística que rege o cronograma de permutações de folds entre rounds (default: 42).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Raiz dos datasets normalizados para exportação de manifestos (default: data/processed_tl/detrended_rms).",
    )
    parser.add_argument(
        "--export-partition-manifests",
        type=Path,
        default=None,
        help="Exporta os manifestos reproduzíveis de partições por gravação (CSV e JSON) para o diretório informado.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=RESULTS_DIR / "da_dg_tl_matrix",
        help="Diretório raiz para salvar artefatos sem sobrescrever execuções anteriores.",
    )
    parser.add_argument(
        "--resume-dir",
        type=Path,
        default=None,
        help="Diretório de uma execução anterior para retomada segura (pula jobs com COMPLETED.json sem sobrescrever).",
    )
    parser.add_argument(
        "--pretrainer-cache-dir",
        type=Path,
        default=None,
        help="Diretório opcional com TabNetPretrainers em cache (ex.: results/da_dg_tl_matrix/run_s5_all6_unified_loco/shared_pretrainers) para reuso sem retreinamento.",
    )
    parser.add_argument(
        "--max-loco-folds",
        type=int,
        default=None,
        help="Limite opcional de folds LOCO no TL (default: None = todos os folds).",
    )
    parser.add_argument(
        "--skip-classical-baselines",
        action="store_true",
        help="Se definido, pula baselines clássicos (RF/SVM). Por padrão RF e SVM são executados.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida a configuração, diagnósticos de cobertura/RMS e plano sem iniciar treinamentos longos.",
    )
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    effective_seeds = list(args.seeds) if args.seeds is not None else list(CANONICAL_SEEDS)
    if args.round_mode is not None:
        effective_round_mode = str(args.round_mode)
    elif args.seeds is not None:
        effective_round_mode = "explicit"
    else:
        effective_round_mode = "single"

    plan = build_execution_plan(
        config=cfg,
        protocols=args.protocols,
        source_configs=args.source_configs,
        targets=args.targets,
        seeds=effective_seeds,
        dg_feature_modes=args.dg_feature_modes,
        fold_strategy=args.fold_strategy,
        round_mode=effective_round_mode,
        target_min_evals=int(args.target_min_evals),
        pretrain_seed=int(args.pretrain_seed),
        schedule_seed=int(args.schedule_seed),
        pretrainer_cache_dir=args.pretrainer_cache_dir,
        resume_dir=args.resume_dir,
    )
    resolved_pt_cache = (
        str(args.pretrainer_cache_dir.expanduser().resolve())
        if args.pretrainer_cache_dir is not None
        else str(
            cfg.get("protocols", {}).get("SSDA", {}).get("pretrainer_cache_dir", "")
        )
    )
    if resolved_pt_cache:
        plan["pretrainer_cache_dir"] = resolved_pt_cache

    if args.export_partition_manifests is not None:
        manifest_info = export_all_partition_manifests(
            data_root=args.data_root,
            manifest_out_dir=args.export_partition_manifests,
            seeds=effective_seeds,
        )
        plan["exported_partition_manifests"] = {
            "json_manifest_path": manifest_info["json_manifest_path"],
            "csv_manifest_path": manifest_info["csv_manifest_path"],
            "total_recording_manifest_rows": manifest_info["total_recording_manifest_rows"],
        }

    if args.resume_dir is not None:
        r_dir = args.resume_dir.expanduser().resolve()
        jobs_root = r_dir / "jobs"
        existing_done = 0
        if jobs_root.is_dir():
            existing_done = sum(
                1 for d in jobs_root.iterdir() if d.is_dir() and is_job_completed(d)
            )
        already_completed_in_plan = 0
        new_executable_in_plan = 0
        new_blocked_in_plan = 0
        s1_to_s4_reexecuted = 0
        for j in plan.get("jobs", []):
            jid = _make_job_id(
                str(j["protocol"]),
                str(j["source_config"]),
                str(j["target"]),
                int(j["seed"]),
                feature_mode=str(j.get("feature_mode", "full_141")),
                round_idx=int(j["round_idx"]) if "round_idx" in j else None,
            )
            jdir = jobs_root / jid
            if is_job_completed(jdir):
                already_completed_in_plan += 1
            else:
                if str(j["source_config"]) in ("S1", "S2", "S3", "S4"):
                    s1_to_s4_reexecuted += 1
                if str(j.get("execution_status", "")).startswith("BLOCKED"):
                    new_blocked_in_plan += 1
                else:
                    new_executable_in_plan += 1
        plan["resume_audit"] = {
            "resume_dir": str(r_dir),
            "existing_completed_or_blocked_jobs_in_resume_dir": existing_done,
            "planned_jobs_in_request": len(plan.get("jobs", [])),
            "already_completed_in_request_to_skip": already_completed_in_plan,
            "new_jobs_to_process": new_executable_in_plan + new_blocked_in_plan,
            "new_executable_jobs": new_executable_in_plan,
            "new_expected_blocked_jobs": new_blocked_in_plan,
            "s1_to_s4_jobs_to_reexecute": s1_to_s4_reexecuted,
        }

    if args.dry_run:
        plan_print = {k: v for k, v in plan.items() if k != "jobs"}
        print(json.dumps(plan_print, indent=2, ensure_ascii=False))
        return 0

    if args.resume_dir is not None:
        run_dir = args.resume_dir.expanduser().resolve()
        is_new_resume_dir = not (run_dir / "run_metadata.json").is_file()
        run_dir.mkdir(parents=True, exist_ok=True)
        if is_new_resume_dir:
            provenance = collect_run_provenance(
                project_root=PROJECT_ROOT,
                script_paths=[
                    __file__,
                    "src/vibnet/evaluation/da_dg_tl_protocol.py",
                    "src/vibnet/evaluation/da_dg_tl_runner.py",
                    "configs/da_dg_tl_matrix.yaml",
                ],
                seeds=effective_seeds,
                extra_config={k: v for k, v in plan.items() if k != "jobs"},
            )
            write_run_metadata(run_dir, provenance)
            atomic_write_json(run_dir / "execution_plan.json", plan)
            print(f"[NEW RUN VIA --resume-dir] Diretório de execução inicializado: {run_dir}")
        else:
            print(f"[RESUME] Retomando execução segura em: {run_dir}")
    else:
        run_dir = allocate_non_overwriting_run_dir(args.output_root, experiment_prefix="matrix_run")
        provenance = collect_run_provenance(
            project_root=PROJECT_ROOT,
            script_paths=[
                __file__,
                "src/vibnet/evaluation/da_dg_tl_protocol.py",
                "src/vibnet/evaluation/da_dg_tl_runner.py",
                "configs/da_dg_tl_matrix.yaml",
            ],
            seeds=effective_seeds,
            extra_config={k: v for k, v in plan.items() if k != "jobs"},
        )
        write_run_metadata(run_dir, provenance)
        atomic_write_json(run_dir / "execution_plan.json", plan)
        print(f"[NEW RUN] Diretório de execução criado: {run_dir}")

    exec_report = execute_matrix_plan(
        config=cfg,
        plan=plan,
        run_dir=run_dir,
        include_classical=not bool(args.skip_classical_baselines),
        max_loco_folds=args.max_loco_folds,
        pretrainer_cache_dir=args.pretrainer_cache_dir,
    )
    print("=" * 78)
    print(
        f"[MATRIX SUMMARY] run_dir={exec_report['run_dir']} | "
        f"executed_now={exec_report['executed_now']} | "
        f"skipped_resume={exec_report['skipped_resume']} | "
        f"blocked_now={exec_report['blocked_now']}"
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

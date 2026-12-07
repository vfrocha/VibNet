#!/usr/bin/env python3
"""
CLI Runner for the Definitive TabVibNet `paper_v2_all6_smote` Protocol
(`src/experiments/run_paper_v2_all6_smote.py`).

Executes sequentially (with safe `COMPLETED.json` resume, zero overwrites of legacy
runs, and `--dry-run` audit):
  1. `pretrain`  : 6,000-window All6_SMOTE unsupervised TabNetPretrainer (seed=42)
  2. `dg`        : 8-class Zero-Shot DG on CWRU_12k, CWRU_48k, PU (head from HUST+UORED+MFPT)
  3. `da`        : 5-class SSDA 10/90 by recording + pure Euclidean centroid pseudo-labels + PyTorch Full FT
  4. `tl`        : LOCO Full Fine-Tuning across all 5 native targets (RMS normalized)
  5. `baselines` : 4 VibData-default LOCO baselines (RF, SVM, LightGBM, TabNet_Scratch)
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vibnet.data.registry import load_yaml_config
from src.vibnet.evaluation.da_dg_tl_runner import atomic_write_json
from src.vibnet.evaluation.paper_v2_protocol import (
    DG_DA_TARGETS,
    PRETRAIN_POOL_SOURCES,
    SUPERVISED_BEARING_SOURCES,
    TL_ALL_TARGETS,
    PaperV2Context,
    run_stage_da,
    run_stage_dg,
    run_stage_pretrain,
    run_stage_tl,
    run_stage_tl_baselines,
)
from src.vibnet.evaluation.provenance import collect_run_provenance, write_run_metadata

DEFAULT_CONFIG_PATH = Path("configs/paper_v2_all6_smote.yaml")
VALID_STAGES = ("pretrain", "dg", "da", "tl", "baselines")


def _parse_csv_tokens(raw_values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw_values:
        return None
    tokens: List[str] = []
    for item in raw_values:
        for part in str(item).split(","):
            stripped = part.strip()
            if stripped and stripped not in tokens:
                tokens.append(stripped)
    return tokens or None


def build_paper_v2_execution_plan(
    config: Mapping[str, Any],
    stages: Sequence[str],
    targets: Optional[Sequence[str]],
    run_dir: Path,
) -> Dict[str, Any]:
    """
    Build the deterministic execution plan and resume audit without mutating disk.
    """
    seed = int(config.get("seed", 42))
    target_filter = set(targets) if targets is not None else None

    dg_cfg_targets = list(config.get("dg", {}).get("targets", DG_DA_TARGETS))
    da_cfg_targets = list(config.get("da", {}).get("targets", DG_DA_TARGETS))
    tl_cfg_targets = list(config.get("tl", {}).get("targets", TL_ALL_TARGETS))

    if target_filter is not None:
        dg_targets = [t for t in dg_cfg_targets if t in target_filter]
        da_targets = [t for t in da_cfg_targets if t in target_filter]
        tl_targets = [t for t in tl_cfg_targets if t in target_filter]
    else:
        dg_targets = dg_cfg_targets
        da_targets = da_cfg_targets
        tl_targets = tl_cfg_targets

    planned_jobs: List[Dict[str, Any]] = []

    if "pretrain" in stages:
        pt_sentinel = run_dir / "pretrain" / "COMPLETED.json"
        pt_zip = run_dir / "pretrain" / f"tabnet_pretrainer_All6_SMOTE_seed{seed}.zip"
        planned_jobs.append(
            {
                "stage": "pretrain",
                "job_id": f"Pretrain__All6_SMOTE__seed{seed}",
                "target": "All6_SMOTE",
                "completed_on_disk": bool(pt_sentinel.is_file() and pt_zip.is_file()),
                "sentinel": str(pt_sentinel),
            }
        )

    if "dg" in stages:
        for tgt in dg_targets:
            job_id = f"DG_8Classes__{tgt}__seed{seed}"
            sentinel = run_dir / "dg" / "jobs" / job_id / "COMPLETED.json"
            planned_jobs.append(
                {
                    "stage": "dg",
                    "job_id": job_id,
                    "target": tgt,
                    "completed_on_disk": bool(sentinel.is_file()),
                    "sentinel": str(sentinel),
                }
            )

    if "da" in stages:
        for tgt in da_targets:
            job_id = f"DA_SSDA10__{tgt}__seed{seed}"
            sentinel = run_dir / "da" / "jobs" / job_id / "COMPLETED.json"
            planned_jobs.append(
                {
                    "stage": "da",
                    "job_id": job_id,
                    "target": tgt,
                    "completed_on_disk": bool(sentinel.is_file()),
                    "sentinel": str(sentinel),
                }
            )

    if "tl" in stages:
        for tgt in tl_targets:
            job_id = f"TL_TabNet_FT__{tgt}__seed{seed}"
            sentinel = run_dir / "tl" / "jobs" / job_id / "COMPLETED.json"
            planned_jobs.append(
                {
                    "stage": "tl",
                    "job_id": job_id,
                    "target": tgt,
                    "completed_on_disk": bool(sentinel.is_file()),
                    "sentinel": str(sentinel),
                }
            )

    if "baselines" in stages:
        for tgt in tl_targets:
            job_id = f"TL_Baselines_VibData__{tgt}__seed{seed}"
            sentinel = run_dir / "tl" / "jobs" / job_id / "COMPLETED.json"
            planned_jobs.append(
                {
                    "stage": "baselines",
                    "job_id": job_id,
                    "target": tgt,
                    "completed_on_disk": bool(sentinel.is_file()),
                    "sentinel": str(sentinel),
                }
            )

    completed_count = sum(1 for j in planned_jobs if j["completed_on_disk"])
    pending_count = len(planned_jobs) - completed_count

    pre_cfg = config.get("pretraining", {})
    return {
        "experiment_id": str(config.get("experiment_id", "paper_v2_all6_smote")),
        "seed": seed,
        "run_dir": str(run_dir),
        "stages": list(stages),
        "targets_filter": sorted(target_filter) if target_filter is not None else None,
        "pretrain_sources": list(pre_cfg.get("sources", PRETRAIN_POOL_SOURCES)),
        "supervised_bearing_sources": list(SUPERVISED_BEARING_SOURCES),
        "physical_unit_conversion": False,
        "signal_order": "detrend_linear -> rms_ref",
        "tabular_order": "StandardScaler(fit real train only) -> intra-dataset SMOTE",
        "cap_per_dataset": int(pre_cfg.get("cap_per_dataset", 1000)),
        "cap_justification": str(pre_cfg.get("cap_justification", "")),
        "rms_policies": {
            "pretrain": "per_source_rms on detrended training windows (each of the 6 sources independently)",
            "dg": "arithmetic mean of detrended training RMS_ref across {HUST, UORED, MFPT} applied uniformly to CWRU_12k, CWRU_48k, PU",
            "da": "per-fold RMS_ref from 10% labeled Normals (CWRU_12k, PU) or 10% own fault windows (CWRU_48k)",
            "tl_tabnet_ft": "per-fold RMS_ref from fold training Normals (Fallback: all fold train)",
            "tl_baselines_vibdata": "NO VibNet RMS normalization (vibdata default detrended windows only)",
        },
        "total_planned_jobs": len(planned_jobs),
        "completed_jobs": completed_count,
        "pending_jobs": pending_count,
        "jobs": planned_jobs,
    }


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        out = float(val)
        return out
    except (TypeError, ValueError):
        return None


def consolidate_paper_v2_summary(run_dir: Path) -> Dict[str, Any]:
    """
    Scan completed stage artifacts under `run_dir` and write `paper_v2_summary.json`
    and `paper_v2_summary.csv` atomically.
    """
    rows: List[Dict[str, Any]] = []

    pretrain_sentinel = run_dir / "pretrain" / "COMPLETED.json"
    pretrain_payload: Optional[Dict[str, Any]] = None
    if pretrain_sentinel.is_file():
        pretrain_payload = json.loads(pretrain_sentinel.read_text(encoding="utf-8"))

    # DG (8 classes)
    dg_jobs_dir = run_dir / "dg" / "jobs"
    if dg_jobs_dir.is_dir():
        for mpath in sorted(dg_jobs_dir.glob("*/metrics.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            s = data.get("summary", {})
            rows.append(
                {
                    "job_id": data.get("job_id"),
                    "protocol": "DG_8Classes",
                    "model": "TabNet_DG_ZeroShot",
                    "target": data.get("target"),
                    "seed": data.get("seed"),
                    "n_folds": s.get("n_folds"),
                    "macro_f1_mean": _safe_float(s.get("macro_f1_mean")),
                    "macro_f1_std": _safe_float(s.get("macro_f1_std")),
                    "accuracy_mean": _safe_float(s.get("accuracy_mean")),
                    "accuracy_std": _safe_float(s.get("accuracy_std")),
                    "balanced_accuracy_mean": _safe_float(s.get("balanced_accuracy_mean")),
                    "balanced_accuracy_std": _safe_float(s.get("balanced_accuracy_std")),
                    "roc_auc_ovr_mean": _safe_float(s.get("roc_auc_ovr_mean")),
                    "roc_auc_ovr_std": _safe_float(s.get("roc_auc_ovr_std")),
                    "pseudo_label_accuracy_mean": None,
                    "pseudo_label_macro_f1_mean": None,
                    "out_of_target_rate_mean": _safe_float(s.get("out_of_target_prediction_rate")),
                    "rms_ref": _safe_float(data.get("rms_ref_arithmetic_mean")),
                    "elapsed_seconds": _safe_float(data.get("elapsed_seconds")),
                    "metrics_path": str(mpath),
                }
            )

    # DA (5 classes, SSDA 10/90)
    da_jobs_dir = run_dir / "da" / "jobs"
    if da_jobs_dir.is_dir():
        for mpath in sorted(da_jobs_dir.glob("*/metrics.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            s = data.get("summary", {})
            pl = data.get("pseudo_label_audit", {})
            rows.append(
                {
                    "job_id": data.get("job_id"),
                    "protocol": "DA_SSDA_10_90",
                    "model": "TabNet_SSDA_Euclidean_FT",
                    "target": data.get("target"),
                    "seed": data.get("seed"),
                    "n_folds": s.get("n_folds"),
                    "macro_f1_mean": _safe_float(s.get("macro_f1_mean")),
                    "macro_f1_std": _safe_float(s.get("macro_f1_std")),
                    "accuracy_mean": _safe_float(s.get("accuracy_mean")),
                    "accuracy_std": _safe_float(s.get("accuracy_std")),
                    "balanced_accuracy_mean": _safe_float(s.get("balanced_accuracy_mean")),
                    "balanced_accuracy_std": _safe_float(s.get("balanced_accuracy_std")),
                    "roc_auc_ovr_mean": _safe_float(s.get("roc_auc_ovr_mean")),
                    "roc_auc_ovr_std": _safe_float(s.get("roc_auc_ovr_std")),
                    "pseudo_label_accuracy_mean": _safe_float(pl.get("accuracy_mean")),
                    "pseudo_label_macro_f1_mean": _safe_float(pl.get("macro_f1_mean")),
                    "out_of_target_rate_mean": _safe_float(s.get("out_of_target_prediction_rate")),
                    "rms_ref": None,
                    "elapsed_seconds": _safe_float(data.get("elapsed_seconds")),
                    "metrics_path": str(mpath),
                }
            )

    # TL TabNet FT + VibData Baselines
    tl_jobs_dir = run_dir / "tl" / "jobs"
    if tl_jobs_dir.is_dir():
        for mpath in sorted(tl_jobs_dir.glob("*/metrics.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            proto = data.get("protocol")
            if proto == "TL":
                s = data.get("summary", {})
                rows.append(
                    {
                        "job_id": data.get("job_id"),
                        "protocol": "TL_LOCO",
                        "model": data.get("model_name", "TabNet_TL_FullFineTuning"),
                        "target": data.get("target"),
                        "seed": data.get("seed"),
                        "n_folds": s.get("n_folds"),
                        "macro_f1_mean": _safe_float(s.get("macro_f1_mean")),
                        "macro_f1_std": _safe_float(s.get("macro_f1_std")),
                        "accuracy_mean": _safe_float(s.get("accuracy_mean")),
                        "accuracy_std": _safe_float(s.get("accuracy_std")),
                        "balanced_accuracy_mean": _safe_float(s.get("balanced_accuracy_mean")),
                        "balanced_accuracy_std": _safe_float(s.get("balanced_accuracy_std")),
                        "roc_auc_ovr_mean": _safe_float(s.get("roc_auc_ovr_mean")),
                        "roc_auc_ovr_std": _safe_float(s.get("roc_auc_ovr_std")),
                        "pseudo_label_accuracy_mean": None,
                        "pseudo_label_macro_f1_mean": None,
                        "out_of_target_rate_mean": None,
                        "rms_ref": None,
                        "elapsed_seconds": _safe_float(data.get("elapsed_seconds")),
                        "metrics_path": str(mpath),
                    }
                )
            elif proto == "TL_BASELINES":
                models_map = data.get("models", {})
                for m_name, m_data in models_map.items():
                    s = m_data.get("summary", {})
                    rows.append(
                        {
                            "job_id": f"{data.get('job_id')}__{m_name}",
                            "protocol": "TL_LOCO_BASELINE_VIBDATA",
                            "model": m_name,
                            "target": data.get("target"),
                            "seed": data.get("seed"),
                            "n_folds": s.get("n_folds"),
                            "macro_f1_mean": _safe_float(s.get("macro_f1_mean")),
                            "macro_f1_std": _safe_float(s.get("macro_f1_std")),
                            "accuracy_mean": _safe_float(s.get("accuracy_mean")),
                            "accuracy_std": _safe_float(s.get("accuracy_std")),
                            "balanced_accuracy_mean": _safe_float(s.get("balanced_accuracy_mean")),
                            "balanced_accuracy_std": _safe_float(s.get("balanced_accuracy_std")),
                            "roc_auc_ovr_mean": _safe_float(s.get("roc_auc_ovr_mean")),
                            "roc_auc_ovr_std": _safe_float(s.get("roc_auc_ovr_std")),
                            "pseudo_label_accuracy_mean": None,
                            "pseudo_label_macro_f1_mean": None,
                            "out_of_target_rate_mean": None,
                            "rms_ref": None,
                            "elapsed_seconds": _safe_float(data.get("elapsed_seconds")),
                            "metrics_path": str(mpath),
                        }
                    )

    summary_payload = {
        "schema_version": "paper_v2_all6_smote_summary_1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "pretrain": pretrain_payload,
        "n_rows": len(rows),
        "rows": rows,
    }
    atomic_write_json(run_dir / "paper_v2_summary.json", summary_payload)

    fieldnames = [
        "job_id",
        "protocol",
        "model",
        "target",
        "seed",
        "n_folds",
        "macro_f1_mean",
        "macro_f1_std",
        "accuracy_mean",
        "accuracy_std",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "roc_auc_ovr_mean",
        "roc_auc_ovr_std",
        "pseudo_label_accuracy_mean",
        "pseudo_label_macro_f1_mean",
        "out_of_target_rate_mean",
        "rms_ref",
        "elapsed_seconds",
        "metrics_path",
    ]
    csv_path = run_dir / "paper_v2_summary.csv"
    tmp_csv = run_dir / "paper_v2_summary.csv.tmp"
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp_csv.replace(csv_path)

    return summary_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute the definitive TabVibNet paper_v2_all6_smote protocol."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: configs/paper_v2_all6_smote.yaml).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=list(VALID_STAGES),
        help="Stages to run (subset/order from: pretrain dg da tl baselines).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target filter (e.g. CWRU_12k PU).",
    )
    parser.add_argument(
        "--resume-dir",
        type=Path,
        default=None,
        help="Output/resume directory (defaults to config['output_dir']).",
    )
    parser.add_argument(
        "--max-loco-folds",
        type=int,
        default=None,
        help="Optional cap on LOCO folds per target for quick smoke tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan and resume audit without creating files or training.",
    )
    parser.add_argument(
        "--consolidate-only",
        action="store_true",
        help=(
            "Re-consolidate paper_v2_summary.csv and paper_v2_summary.json strictly from "
            "existing metrics.json artifacts under --resume-dir without running any stage "
            "or overwriting run_metadata_paper_v2.json."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg_path = args.config if args.config.is_absolute() else (PROJECT_ROOT / args.config)
    config = load_yaml_config(cfg_path)

    stages = _parse_csv_tokens(args.stages) or list(VALID_STAGES)
    unknown_stages = [s for s in stages if s not in VALID_STAGES]
    if unknown_stages:
        raise ValueError(
            f"Stages desconhecidos: {unknown_stages}. Válidos: {list(VALID_STAGES)}"
        )

    targets = _parse_csv_tokens(args.targets)
    run_dir_raw = args.resume_dir if args.resume_dir is not None else Path(
        config.get("output_dir", "results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10")
    )
    run_dir = run_dir_raw if run_dir_raw.is_absolute() else (PROJECT_ROOT / run_dir_raw)

    if args.consolidate_only:
        summary = consolidate_paper_v2_summary(run_dir)
        print(
            f"Reconsolidado! {summary['n_rows']} linhas gravadas em "
            f"{run_dir / 'paper_v2_summary.csv'}",
            flush=True,
        )
        return 0

    plan = build_paper_v2_execution_plan(
        config=config,
        stages=stages,
        targets=targets,
        run_dir=run_dir,
    )

    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = collect_run_provenance(
        project_root=PROJECT_ROOT,
        script_paths=[
            Path("src/experiments/run_paper_v2_all6_smote.py"),
            Path("src/vibnet/evaluation/paper_v2_protocol.py"),
            cfg_path,
        ],
        seeds=[int(config.get("seed", 42))],
        extra_config={
            "experiment_id": config.get("experiment_id"),
            "stages": stages,
            "targets_filter": targets,
            "max_loco_folds": args.max_loco_folds,
            "config": config,
        },
    )
    write_run_metadata(run_dir, metadata, filename="run_metadata_paper_v2.json")

    ctx = PaperV2Context(
        run_dir=run_dir,
        config=config,
        project_root=PROJECT_ROOT,
    )

    # Order execution canonically while respecting requested stages
    if "pretrain" in stages:
        print("[Stage 1/5] Pretraining All6_SMOTE (6,000 windows)...", flush=True)
        run_stage_pretrain(ctx)

    if "dg" in stages:
        print("[Stage 2/5] Evaluating DG 8-Classes Zero-Shot...", flush=True)
        run_stage_dg(ctx, targets=targets, max_loco_folds=args.max_loco_folds)

    if "da" in stages:
        print("[Stage 3/5] Evaluating DA SSDA 10/90 Pure Euclidean...", flush=True)
        run_stage_da(ctx, targets=targets, max_loco_folds=args.max_loco_folds)

    if "tl" in stages:
        print("[Stage 4/5] Evaluating TL LOCO TabNet Full Fine-Tuning...", flush=True)
        run_stage_tl(ctx, targets=targets, max_loco_folds=args.max_loco_folds)

    if "baselines" in stages:
        print("[Stage 5/5] Evaluating TL LOCO VibData Baselines...", flush=True)
        run_stage_tl_baselines(ctx, targets=targets, max_loco_folds=args.max_loco_folds)

    summary = consolidate_paper_v2_summary(run_dir)
    print(
        f"Concluído! {summary['n_rows']} linhas consolidadas em "
        f"{run_dir / 'paper_v2_summary.csv'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

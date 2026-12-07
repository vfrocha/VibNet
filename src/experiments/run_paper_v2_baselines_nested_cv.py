#!/usr/bin/env python3
"""
Additive TL Nested-CV Baseline Runner Optimizing Macro-F1
(`src/experiments/run_paper_v2_baselines_nested_cv.py`).

Evaluates `RandomForest_Tuned`, `SVM_Tuned`, `LightGBM_Tuned`, and
`TabNet_Scratch_Tuned` across the 5 TL targets (`CWRU_12k`, `CWRU_48k`, `PU`,
`HUST_Gearbox`, `UOEMD`) using leak-free inner `GroupKFold` tuning on
`data/processed` without VibNet RMS normalization.

Writes strictly into `results/da_dg_tl_matrix/run_paper_v2_baselines_nested_cv/`
with incremental per-model resume inside `metrics.json`, leaving both
`run_paper_v2_all6_smote_ssda10/` and `run_paper_v2_baselines_default/` intact.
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
    NESTED_CV_GRIDS,
    NESTED_CV_MODEL_NAMES,
    TL_ALL_TARGETS,
    PaperV2Context,
    run_stage_tl_baselines_nested_cv,
)
from src.vibnet.evaluation.provenance import collect_run_provenance, write_run_metadata

DEFAULT_CONFIG_PATH = Path("configs/paper_v2_all6_smote.yaml")
DEFAULT_OUTPUT_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_baselines_nested_cv")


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


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def build_baselines_nested_cv_plan(
    config: Mapping[str, Any],
    targets: Optional[Sequence[str]],
    models: Optional[Sequence[str]],
    run_dir: Path,
) -> Dict[str, Any]:
    """Build deterministic `--dry-run` plan with incremental per-model resume audit."""
    seed = int(config.get("seed", 42))
    tl_cfg = config.get("tl", {})
    tl_cfg_targets = list(tl_cfg.get("targets", TL_ALL_TARGETS))
    target_filter = set(targets) if targets is not None else None
    tl_targets = (
        [t for t in tl_cfg_targets if t in target_filter]
        if target_filter is not None
        else tl_cfg_targets
    )

    requested_models = list(models) if models is not None else list(NESTED_CV_MODEL_NAMES)
    unknown_models = [m for m in requested_models if m not in NESTED_CV_MODEL_NAMES]
    if unknown_models:
        raise ValueError(
            f"Modelos Nested CV desconhecidos: {unknown_models}. Válidos: {list(NESTED_CV_MODEL_NAMES)}"
        )

    planned_jobs: List[Dict[str, Any]] = []
    for tgt in tl_targets:
        job_id = f"TL_Baselines_NestedCV__{tgt}__seed{seed}"
        job_dir = run_dir / "tl" / "jobs" / job_id
        metrics_path = job_dir / "metrics.json"
        existing_models: List[str] = []
        if metrics_path.is_file():
            try:
                data = json.loads(metrics_path.read_text(encoding="utf-8"))
                existing_models = sorted(data.get("models", {}).keys())
            except Exception:
                existing_models = []
        pending_models = [m for m in requested_models if m not in existing_models]
        planned_jobs.append(
            {
                "stage": "baselines_nested_cv",
                "job_id": job_id,
                "target": tgt,
                "completed_models_on_disk": existing_models,
                "pending_models": pending_models,
                "completed_on_disk": len(pending_models) == 0,
                "metrics_path": str(metrics_path),
            }
        )

    completed_count = sum(1 for j in planned_jobs if j["completed_on_disk"])
    return {
        "experiment_id": "paper_v2_baselines_nested_cv",
        "seed": seed,
        "run_dir": str(run_dir),
        "targets_filter": sorted(target_filter) if target_filter is not None else None,
        "requested_models": requested_models,
        "data_root": "data/processed",
        "rms_norm_applied": False,
        "outer_cv": "Official LOCO folds per target (33 total across all 5 targets)",
        "inner_cv": "GroupKFold(n_splits=min(3, n_unique_train_groups)) [k_inner=2 on CWRU_48k, 3 elsewhere]",
        "scaler_scope": "StandardScaler fitted strictly inside each inner training fold and refitted on outer training fold",
        "inner_scoring": "f1_macro (zero_division=0)",
        "grids": {
            "RandomForest_Tuned": {
                "grid": {k.replace("clf__", ""): v for k, v in NESTED_CV_GRIDS["RandomForest_Tuned"].items()},
                "parallelism": "GridSearchCV(n_jobs=-1) + RandomForestClassifier(n_jobs=1); outer refit n_jobs=-1",
            },
            "SVM_Tuned": {
                "grid": {k.replace("clf__", ""): v for k, v in NESTED_CV_GRIDS["SVM_Tuned"].items()},
                "probability_policy": "probability=False during inner search; probability=True only at final outer refit",
            },
            "LightGBM_Tuned": {
                "grid": {k.replace("clf__", ""): v for k, v in NESTED_CV_GRIDS["LightGBM_Tuned"].items()},
                "parallelism": "GridSearchCV(n_jobs=-1) + LGBMClassifier(n_jobs=1, min_child_samples<=20); outer refit n_jobs=-1",
            },
            "TabNet_Scratch_Tuned": {
                "n_candidates": len(NESTED_CV_GRIDS["TabNet_Scratch_Tuned"]),
                "candidates": NESTED_CV_GRIDS["TabNet_Scratch_Tuned"],
                "fixed": "gamma=1.3, n_independent=2, n_shared=2, mask_type='sparsemax', lambda_sparse=0.001, clip_value=1.0, batch_size=min(64, max(2, len)), drop_last=False+trim1, max_epochs=40, weights=0, eval_set=None, seed=42",
            },
        },
        "total_planned_jobs": len(planned_jobs),
        "completed_jobs": completed_count,
        "pending_jobs": len(planned_jobs) - completed_count,
        "jobs": planned_jobs,
    }


def consolidate_baselines_nested_cv_summary(run_dir: Path) -> Dict[str, Any]:
    """Scan `tl/jobs/TL_Baselines_NestedCV__*/metrics.json` and write JSON + CSV."""
    rows: List[Dict[str, Any]] = []
    tl_jobs_dir = run_dir / "tl" / "jobs"
    if tl_jobs_dir.is_dir():
        for mpath in sorted(tl_jobs_dir.glob("TL_Baselines_NestedCV__*/metrics.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            if data.get("protocol") != "TL_BASELINES_NESTED_CV":
                continue
            for m_name, m_data in data.get("models", {}).items():
                s = m_data.get("summary", {})
                rows.append(
                    {
                        "job_id": f"{data.get('job_id')}__{m_name}",
                        "protocol": "TL_LOCO_BASELINE_NESTED_CV",
                        "model": m_name,
                        "target": data.get("target"),
                        "seed": data.get("seed"),
                        "n_folds": s.get("n_folds"),
                        "macro_f1_mean": _safe_float(s.get("macro_f1_mean")),
                        "macro_f1_std": _safe_float(s.get("macro_f1_std")),
                        "best_inner_macro_f1_mean": _safe_float(s.get("best_inner_macro_f1_mean")),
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
        "schema_version": "paper_v2_baselines_nested_cv_summary_1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "n_rows": len(rows),
        "rows": rows,
    }
    atomic_write_json(run_dir / "baselines_nested_cv_summary.json", summary_payload)

    fieldnames = [
        "job_id",
        "protocol",
        "model",
        "target",
        "seed",
        "n_folds",
        "macro_f1_mean",
        "macro_f1_std",
        "best_inner_macro_f1_mean",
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
    csv_path = run_dir / "baselines_nested_cv_summary.csv"
    tmp_csv = run_dir / "baselines_nested_cv_summary.csv.tmp"
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp_csv.replace(csv_path)
    return summary_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute additive TL Nested-CV baselines optimizing Macro-F1."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: configs/paper_v2_all6_smote.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Dedicated output/resume directory (default: results/da_dg_tl_matrix/run_paper_v2_baselines_nested_cv).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target filter (e.g. CWRU_12k PU).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional model subset (RandomForest_Tuned SVM_Tuned LightGBM_Tuned TabNet_Scratch_Tuned).",
    )
    parser.add_argument(
        "--max-loco-folds",
        type=int,
        default=None,
        help="Optional cap on outer LOCO folds per target for quick smoke tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan and incremental resume audit without creating files or training.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg_path = args.config if args.config.is_absolute() else (PROJECT_ROOT / args.config)
    config = load_yaml_config(cfg_path)
    targets = _parse_csv_tokens(args.targets)
    models = _parse_csv_tokens(args.models)
    run_dir = args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir)

    plan = build_baselines_nested_cv_plan(
        config=config, targets=targets, models=models, run_dir=run_dir
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = collect_run_provenance(
        project_root=PROJECT_ROOT,
        script_paths=[
            Path("src/experiments/run_paper_v2_baselines_nested_cv.py"),
            Path("src/vibnet/evaluation/paper_v2_protocol.py"),
            cfg_path,
        ],
        seeds=[int(config.get("seed", 42))],
        extra_config={
            "experiment_id": "paper_v2_baselines_nested_cv",
            "targets_filter": targets,
            "models_filter": models,
            "max_loco_folds": args.max_loco_folds,
            "config": config,
        },
    )
    write_run_metadata(run_dir, metadata, filename="run_metadata_baselines_nested_cv.json")

    ctx = PaperV2Context(
        run_dir=run_dir,
        config=config,
        project_root=PROJECT_ROOT,
    )
    print(
        f"[TL Baselines Nested CV] Running models={models or list(NESTED_CV_MODEL_NAMES)}...",
        flush=True,
    )
    run_stage_tl_baselines_nested_cv(
        ctx=ctx,
        targets=targets,
        models=models,
        max_loco_folds=args.max_loco_folds,
    )
    summary = consolidate_baselines_nested_cv_summary(run_dir)
    print(
        f"Concluído! {summary['n_rows']} linhas consolidadas em "
        f"{run_dir / 'baselines_nested_cv_summary.csv'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

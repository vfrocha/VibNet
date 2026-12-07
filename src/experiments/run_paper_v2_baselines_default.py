#!/usr/bin/env python3
"""
Additive TL Baseline Runner Using Library Default Hyperparameters
(`src/experiments/run_paper_v2_baselines_default.py`).

Evaluates `RandomForest_Default`, `SVM_Default`, `LightGBM_Default`, and
`TabNet_Scratch_Default` across all 5 TL targets (`CWRU_12k`, `CWRU_48k`, `PU`,
`HUST_Gearbox`, `UOEMD`) on `data/processed` without VibNet RMS normalization,
writing strictly to a dedicated directory (`run_paper_v2_baselines_default/`)
so legacy/official `run_paper_v2_all6_smote_ssda10/` results are never mutated.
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
    TL_ALL_TARGETS,
    PaperV2Context,
    run_stage_tl_baselines_default,
)
from src.vibnet.evaluation.provenance import collect_run_provenance, write_run_metadata

DEFAULT_CONFIG_PATH = Path("configs/paper_v2_all6_smote.yaml")
DEFAULT_OUTPUT_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_baselines_default")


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


def build_baselines_default_plan(
    config: Mapping[str, Any],
    targets: Optional[Sequence[str]],
    run_dir: Path,
) -> Dict[str, Any]:
    """Build deterministic `--dry-run` plan and resume audit without mutating disk."""
    seed = int(config.get("seed", 42))
    tl_cfg = config.get("tl", {})
    tl_cfg_targets = list(tl_cfg.get("targets", TL_ALL_TARGETS))
    target_filter = set(targets) if targets is not None else None
    tl_targets = (
        [t for t in tl_cfg_targets if t in target_filter]
        if target_filter is not None
        else tl_cfg_targets
    )

    planned_jobs: List[Dict[str, Any]] = []
    for tgt in tl_targets:
        job_id = f"TL_Baselines_Default__{tgt}__seed{seed}"
        sentinel = run_dir / "tl" / "jobs" / job_id / "COMPLETED.json"
        planned_jobs.append(
            {
                "stage": "baselines_default",
                "job_id": job_id,
                "target": tgt,
                "completed_on_disk": bool(sentinel.is_file()),
                "sentinel": str(sentinel),
            }
        )

    completed_count = sum(1 for j in planned_jobs if j["completed_on_disk"])
    return {
        "experiment_id": "paper_v2_baselines_default",
        "seed": seed,
        "run_dir": str(run_dir),
        "targets_filter": sorted(target_filter) if target_filter is not None else None,
        "data_root": "data/processed",
        "rms_norm_applied": False,
        "scaler_scope": "StandardScaler fitted strictly on LOCO train fold",
        "models": {
            "RandomForest_Default": "RandomForestClassifier(random_state=42, n_jobs=-1) [n_estimators=100, class_weight=None]",
            "SVM_Default": "SVC(probability=True, random_state=42) [C=1.0, kernel='rbf', gamma='scale', class_weight=None]",
            "LightGBM_Default": "LGBMClassifier(random_state=42, n_jobs=-1, verbosity=-1) [n_estimators=100, lr=0.1, num_leaves=31, min_child_samples=20, class_weight=None]",
            "TabNet_Scratch_Default": (
                "TabNetClassifier(seed=42, verbose=0) [n_d=8, n_a=8, n_steps=3, gamma=1.3, lr=0.02, scheduler_fn=None]; "
                "fit(max_epochs=100, batch_size=min(1024, max(2, len)), virtual_batch_size=min(128, bs), "
                "drop_last=False, weights=0, eval_set=None) + trim_single_remainder_sample"
            ),
        },
        "total_planned_jobs": len(planned_jobs),
        "completed_jobs": completed_count,
        "pending_jobs": len(planned_jobs) - completed_count,
        "jobs": planned_jobs,
    }


def consolidate_baselines_default_summary(run_dir: Path) -> Dict[str, Any]:
    """Scan `tl/jobs/TL_Baselines_Default__*/metrics.json` and write JSON + CSV."""
    rows: List[Dict[str, Any]] = []
    tl_jobs_dir = run_dir / "tl" / "jobs"
    if tl_jobs_dir.is_dir():
        for mpath in sorted(tl_jobs_dir.glob("TL_Baselines_Default__*/metrics.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            if data.get("protocol") != "TL_BASELINES_DEFAULT":
                continue
            for m_name, m_data in data.get("models", {}).items():
                s = m_data.get("summary", {})
                rows.append(
                    {
                        "job_id": f"{data.get('job_id')}__{m_name}",
                        "protocol": "TL_LOCO_BASELINE_DEFAULT",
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
        "schema_version": "paper_v2_baselines_default_summary_1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "n_rows": len(rows),
        "rows": rows,
    }
    atomic_write_json(run_dir / "baselines_default_summary.json", summary_payload)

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
    csv_path = run_dir / "baselines_default_summary.csv"
    tmp_csv = run_dir / "baselines_default_summary.csv.tmp"
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp_csv.replace(csv_path)
    return summary_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute additive TL baselines using library default hyperparameters."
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
        help="Dedicated output/resume directory (default: results/da_dg_tl_matrix/run_paper_v2_baselines_default).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target filter (e.g. CWRU_12k PU).",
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
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg_path = args.config if args.config.is_absolute() else (PROJECT_ROOT / args.config)
    config = load_yaml_config(cfg_path)
    targets = _parse_csv_tokens(args.targets)
    run_dir = args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir)

    plan = build_baselines_default_plan(config=config, targets=targets, run_dir=run_dir)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = collect_run_provenance(
        project_root=PROJECT_ROOT,
        script_paths=[
            Path("src/experiments/run_paper_v2_baselines_default.py"),
            Path("src/vibnet/evaluation/paper_v2_protocol.py"),
            cfg_path,
        ],
        seeds=[int(config.get("seed", 42))],
        extra_config={
            "experiment_id": "paper_v2_baselines_default",
            "targets_filter": targets,
            "max_loco_folds": args.max_loco_folds,
            "config": config,
        },
    )
    write_run_metadata(run_dir, metadata, filename="run_metadata_baselines_default.json")

    ctx = PaperV2Context(
        run_dir=run_dir,
        config=config,
        project_root=PROJECT_ROOT,
    )
    print("[TL Baselines Default] Running RF, SVM, LightGBM, TabNet_Scratch (library defaults)...", flush=True)
    run_stage_tl_baselines_default(
        ctx=ctx,
        targets=targets,
        max_loco_folds=args.max_loco_folds,
    )
    summary = consolidate_baselines_default_summary(run_dir)
    print(
        f"Concluído! {summary['n_rows']} linhas consolidadas em "
        f"{run_dir / 'baselines_default_summary.csv'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

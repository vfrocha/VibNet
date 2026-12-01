#!/usr/bin/env python3
"""
Reusable Report Exporter for the VibNet-1D DA / DG / TL Experimental Matrix
(`scripts/export_da_dg_tl_report.py`).

Reads `matrix_summary.csv`, `matrix_summary.json`, and per-job `metrics.json` files
from a completed matrix run directory, audits all 168 expected jobs (156 completed +
12 expected PU blocks under DG full_141), and generates:
  1. Formatted Excel workbook (`relatorio_reuniao_da_dg_tl.xlsx`) with tabs:
     - `Resumo_Executivo`
     - `Legenda_e_Auditoria`
     - `TL_LOCO`
     - `DA_20_80`
     - `DG_full_141`
     - `DG_invariant_126`
     - `Todas_Metricas`
     - `Dados_Brutos`
  2. Compact Markdown meeting summary (`resumo_reuniao.md`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
except ImportError as exc:
    raise ImportError(
        "O pacote 'openpyxl' é obrigatório para gerar a planilha Excel. "
        "Instale com: python3 -m pip install openpyxl"
    ) from exc


DEFAULT_RUN_DIR = Path("results/da_dg_tl_matrix/matrix_run_20261119_174558")

BASE_EXPECTED_SOURCES = ("S1", "S2", "S3", "S4")
EXTENDED_EXPECTED_SOURCES = ("S1", "S2", "S3", "S4", "S5_All6", "S6_All7")
EXPECTED_SOURCES = EXTENDED_EXPECTED_SOURCES
EXPECTED_SEEDS = (42, 123, 2026)
EXPECTED_TARGETS_BY_BLOCK = {
    "TL_LOCO": ("CWRU_12k", "CWRU_48k", "PU", "HUST_Gearbox", "UOEMD"),
    "SSDA_Proto10": ("CWRU_12k", "CWRU_48k", "PU", "HUST_Gearbox", "UOEMD"),
    "DA_20_80": ("CWRU_12k", "CWRU_48k", "PU"),
    "DG_full_141": ("CWRU_12k", "CWRU_48k", "PU"),
    "DG_invariant_126": ("CWRU_12k", "CWRU_48k", "PU"),
}
BLOCK_ORDER = ("TL_LOCO", "SSDA_Proto10", "DA_20_80", "DG_full_141", "DG_invariant_126")
TARGET_ORDER = ("CWRU_12k", "CWRU_48k", "PU", "HUST_Gearbox", "UOEMD")

# Visual styles (clean executive palette)
HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=10, color="1F1F1F")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1F1F1F")
GREEN_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
GREEN_FONT = Font(name="Calibri", size=10, bold=True, color="274E13")
RED_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
RED_FONT = Font(name="Calibri", size=10, bold=True, color="9C0006")
MUTED_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
MUTED_FONT = Font(name="Calibri", size=10, italic=True, color="595959")
SECTION_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1F4E78")
FOOTNOTE_FILL = PatternFill(start_color="FFF9E6", end_color="FFF9E6", fill_type="solid")
FOOTNOTE_FONT = Font(name="Calibri", size=9, italic=True, color="404040")
THIN_BORDER_SIDE = Side(style="thin", color="D9D9D9")
CELL_BORDER = Border(
    left=THIN_BORDER_SIDE,
    right=THIN_BORDER_SIDE,
    top=THIN_BORDER_SIDE,
    bottom=THIN_BORDER_SIDE,
)


def _protocol_block_name(protocol: str, feature_mode: str) -> str:
    p = str(protocol).upper()
    fm = str(feature_mode)
    if p == "TL":
        return "TL_LOCO"
    if p == "SSDA":
        return "SSDA_Proto10"
    if p == "DA":
        return "DA_20_80"
    if p == "DG" and fm == "invariant_126":
        return "DG_invariant_126"
    if p == "DG":
        return "DG_full_141"
    return f"{p}_{fm}"


def _fmt_mean_std(mean_val: Optional[float], std_val: Optional[float], decimals: int = 4) -> str:
    if mean_val is None or (isinstance(mean_val, float) and math.isnan(mean_val)):
        return "N/A"
    if std_val is None or (isinstance(std_val, float) and math.isnan(std_val)):
        return f"{mean_val:.{decimals}f}"
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def audit_and_load_run(run_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Audit `matrix_summary.csv`, `matrix_summary.json`, and all `jobs/*/metrics.json`.
    Returns `(df_raw_csv, df_full_metrics, audit_report)`.
    """
    csv_path = run_dir / "matrix_summary.csv"
    json_path = run_dir / "matrix_summary.json"
    jobs_dir = run_dir / "jobs"

    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {json_path}")

    df_raw = pd.read_csv(csv_path)
    summary_json = json.loads(json_path.read_text(encoding="utf-8"))

    observed_source_configs = set(df_raw["source_config"].dropna().astype(str).unique())
    active_expected_sources = tuple(
        s for s in EXTENDED_EXPECTED_SOURCES if s in observed_source_configs
    ) or BASE_EXPECTED_SOURCES

    df_raw["protocol_block"] = [
        _protocol_block_name(p, fm)
        for p, fm in zip(df_raw["protocol"], df_raw["feature_mode"])
    ]
    observed_blocks = tuple(
        b for b in BLOCK_ORDER if b in set(df_raw["protocol_block"].dropna().astype(str).unique())
    ) or BLOCK_ORDER

    unique_jobs_df = df_raw.drop_duplicates(subset=["job_id"]).copy()
    observed_keys: Dict[Tuple[str, str, str, int], str] = {}
    for _, row in unique_jobs_df.iterrows():
        key = (
            str(row["protocol_block"]),
            str(row["source_config"]),
            str(row["target"]),
            int(row["seed"]),
        )
        observed_keys[key] = str(row["status"])

    # Determine whether PU under DG_full_141 is unblocked (healthy_baseline_subset_rms) in this run
    pu_dg141_statuses = {
        status
        for (blk, _sc, tgt, _sd), status in observed_keys.items()
        if blk == "DG_full_141" and tgt == "PU"
    }
    pu_dg141_unblocked = "COMPLETED" in pu_dg141_statuses

    expected_keys: Dict[Tuple[str, str, str, int], str] = {}
    exec_plan_path = run_dir / "execution_plan.json"
    used_execution_plan = False
    if exec_plan_path.is_file():
        try:
            ep_data = json.loads(exec_plan_path.read_text(encoding="utf-8"))
        except Exception:
            ep_data = {}
        ep_jobs = ep_data.get("jobs") if isinstance(ep_data, dict) else None
        if isinstance(ep_jobs, list) and ep_jobs and (
            "round_idx" in ep_jobs[0] or "round_mode" in ep_data
        ):
            used_execution_plan = True
            for j in ep_jobs:
                blk = _protocol_block_name(str(j.get("protocol", "")), str(j.get("feature_mode", "full_141")))
                sc = str(j.get("source_config", ""))
                tgt = str(j.get("target", ""))
                sd = int(j.get("seed", 42))
                st = (
                    "BLOCKED_INCOMPATIBLE_UNIT"
                    if str(j.get("execution_status", "")).startswith("BLOCKED")
                    else "COMPLETED"
                )
                expected_keys[(blk, sc, tgt, sd)] = st
                if blk not in observed_blocks:
                    observed_blocks.append(blk)
            observed_blocks = [b for b in BLOCK_ORDER if b in set(observed_blocks)]

    if not used_execution_plan:
        for block in observed_blocks:
            targets = EXPECTED_TARGETS_BY_BLOCK[block]
            for sc in active_expected_sources:
                for tgt in targets:
                    for seed in EXPECTED_SEEDS:
                        if (block, sc, tgt, int(seed)) not in observed_keys and len(active_expected_sources) > 1:
                            # Allow partial source slices alongside complete S5_All6 / S6_All7 runs
                            if sc not in ("S5_All6", "S6_All7") and (block, sc, tgt, int(seed)) not in observed_keys:
                                continue
                        exp_status = (
                            "BLOCKED_INCOMPATIBLE_UNIT"
                            if (block == "DG_full_141" and tgt == "PU" and not pu_dg141_unblocked)
                            else "COMPLETED"
                        )
                        expected_keys[(block, sc, tgt, int(seed))] = exp_status

    expected_completed_count = sum(1 for v in expected_keys.values() if v == "COMPLETED")
    expected_blocked_count = sum(1 for v in expected_keys.values() if v == "BLOCKED_INCOMPATIBLE_UNIT")

    missing_jobs = sorted(set(expected_keys.keys()) - set(observed_keys.keys()))
    extra_jobs = sorted(set(observed_keys.keys()) - set(expected_keys.keys()))
    status_mismatches = [
        (k, expected_keys[k], observed_keys[k])
        for k in sorted(set(expected_keys.keys()) & set(observed_keys.keys()))
        if expected_keys[k] != observed_keys[k]
    ]

    # Check unexpected NaNs in CSV (excluding BLOCKED rows)
    completed_csv = df_raw[df_raw["status"] == "COMPLETED"]
    unexpected_csv_nans = int(completed_csv["macro_f1"].isna().sum())

    # Check CSV vs JSON row count parity
    json_rows_count = len(summary_json.get("rows", []))
    csv_json_parity = json_rows_count == len(df_raw)

    # Load all metrics from jobs/<job_id>/metrics.json
    detailed_rows: List[Dict[str, Any]] = []
    missing_metrics_files: List[str] = []
    unexpected_metric_nans: List[str] = []

    for _, jrow in unique_jobs_df.iterrows():
        job_id = str(jrow["job_id"])
        status = str(jrow["status"])
        block = str(jrow["protocol_block"])
        protocol = str(jrow["protocol"])
        feature_mode = str(jrow["feature_mode"])
        sc = str(jrow["source_config"])
        tgt = str(jrow["target"])
        seed = int(jrow["seed"])

        if status == "BLOCKED_INCOMPATIBLE_UNIT":
            detailed_rows.append(
                {
                    "job_id": job_id,
                    "status": status,
                    "protocol": protocol,
                    "feature_mode": feature_mode,
                    "protocol_block": block,
                    "source_config": sc,
                    "target": tgt,
                    "seed": seed,
                    "model": "BLOCKED",
                    "macro_f1": np.nan,
                    "accuracy": np.nan,
                    "balanced_accuracy": np.nan,
                    "roc_auc_ovr": np.nan,
                    "roc_auc_valid": False,
                }
            )
            continue

        metrics_path = jobs_dir / job_id / "metrics.json"
        if not metrics_path.is_file():
            missing_metrics_files.append(job_id)
            continue

        mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
        models_dict = mdata.get("models", {})
        da_mode = str(mdata.get("da_split_mode", "global_20_80")) if protocol == "DA" else ""
        pl_audit = mdata.get("pseudo_label_audit", {}) if protocol == "SSDA" else {}
        pl_lat_f1 = _safe_float(pl_audit.get("latent_16d", {}).get("macro_f1_mean"))
        pl_raw_f1 = _safe_float(pl_audit.get("raw_141d", {}).get("macro_f1_mean"))
        for model_name, model_payload in sorted(models_dict.items()):
            loco_f1_mean: Optional[float] = None
            if protocol in ("TL", "SSDA"):
                summ = model_payload.get("summary", {})
                macro_f1 = _safe_float(summ.get("macro_f1_mean"))
                acc = _safe_float(summ.get("accuracy_mean"))
                bal_acc = _safe_float(
                    summ.get("balanced_accuracy_mean", summ.get("recall_macro_mean"))
                )
                valid_folds = int(summ.get("roc_auc_valid_folds", 0) or 0)
                roc_valid = valid_folds > 0 and _safe_float(summ.get("roc_auc_ovr_mean")) is not None
                roc_auc = _safe_float(summ.get("roc_auc_ovr_mean")) if roc_valid else None
                loco_f1_mean = macro_f1
            elif protocol == "DA" and "summary" in model_payload and "metrics" not in model_payload:
                summ = model_payload.get("summary", {})
                macro_f1 = _safe_float(summ.get("macro_f1_mean"))
                acc = _safe_float(summ.get("accuracy_mean"))
                bal_acc = _safe_float(summ.get("balanced_accuracy_mean"))
                valid_folds = int(summ.get("roc_auc_valid_folds", 0) or 0)
                roc_valid = valid_folds > 0 and _safe_float(summ.get("roc_auc_ovr_mean")) is not None
                roc_auc = _safe_float(summ.get("roc_auc_ovr_mean")) if roc_valid else None
                loco_f1_mean = macro_f1
            else:
                met = model_payload.get("metrics", {})
                macro_f1 = _safe_float(met.get("macro_f1"))
                acc = _safe_float(met.get("accuracy"))
                bal_acc = _safe_float(met.get("balanced_accuracy"))
                roc_valid = bool(met.get("roc_auc_valid", False))
                roc_auc = _safe_float(met.get("roc_auc_ovr")) if roc_valid else None
                loco_b = model_payload.get("loco_fold_breakdown", {})
                if isinstance(loco_b, dict):
                    loco_f1_mean = _safe_float(loco_b.get("summary", {}).get("macro_f1_mean"))

            if macro_f1 is None or acc is None or bal_acc is None:
                unexpected_metric_nans.append(f"{job_id}::{model_name}")
            if roc_valid and roc_auc is None:
                unexpected_metric_nans.append(f"{job_id}::{model_name}::roc_auc_valid_but_nan")

            detailed_rows.append(
                {
                    "job_id": job_id,
                    "status": status,
                    "protocol": protocol,
                    "feature_mode": feature_mode,
                    "protocol_block": block,
                    "da_split_mode": da_mode,
                    "source_config": sc,
                    "target": tgt,
                    "seed": seed,
                    "model": model_name,
                    "macro_f1": macro_f1,
                    "loco_fold_macro_f1": loco_f1_mean if loco_f1_mean is not None else np.nan,
                    "pseudo_label_latent16_f1": pl_lat_f1 if pl_lat_f1 is not None else np.nan,
                    "pseudo_label_raw141_f1": pl_raw_f1 if pl_raw_f1 is not None else np.nan,
                    "accuracy": acc,
                    "balanced_accuracy": bal_acc,
                    "roc_auc_ovr": roc_auc if roc_valid else np.nan,
                    "roc_auc_valid": bool(roc_valid),
                }
            )

    df_full = pd.DataFrame(detailed_rows)

    # Check empty/stray directories in jobs/
    stray_job_dirs = sorted(
        d.name
        for d in jobs_dir.iterdir()
        if d.is_dir() and d.name not in set(unique_jobs_df["job_id"])
    )

    audit = {
        "run_dir": str(run_dir),
        "total_expected_jobs": len(expected_keys),
        "total_observed_unique_jobs": int(unique_jobs_df["job_id"].nunique()),
        "completed_jobs": int((unique_jobs_df["status"] == "COMPLETED").sum()),
        "blocked_jobs": int((unique_jobs_df["status"] == "BLOCKED_INCOMPATIBLE_UNIT").sum()),
        "missing_jobs": [list(x) for x in missing_jobs],
        "extra_jobs": [list(x) for x in extra_jobs],
        "status_mismatches": status_mismatches,
        "missing_metrics_files": missing_metrics_files,
        "unexpected_csv_nans": unexpected_csv_nans,
        "unexpected_metric_nans": unexpected_metric_nans,
        "csv_json_row_parity": csv_json_parity,
        "csv_rows": int(len(df_raw)),
        "json_rows": int(json_rows_count),
        "stray_empty_job_dirs": stray_job_dirs,
        "active_source_configs": list(active_expected_sources),
        "observed_blocks": list(observed_blocks),
        "pu_dg141_unblocked": bool(pu_dg141_unblocked),
        "all_168_jobs_intact": (
            len(missing_jobs) == 0
            and len(extra_jobs) == 0
            and len(status_mismatches) == 0
            and len(missing_metrics_files) == 0
            and unexpected_csv_nans == 0
            and len(unexpected_metric_nans) == 0
            and int((unique_jobs_df["status"] == "COMPLETED").sum()) == expected_completed_count
            and int((unique_jobs_df["status"] == "BLOCKED_INCOMPATIBLE_UNIT").sum()) == expected_blocked_count
        ),
    }
    return df_raw, df_full, audit


def _agg_mean_std(series: pd.Series) -> Tuple[Optional[float], Optional[float], int]:
    clean = series.dropna().astype(float)
    n = int(len(clean))
    if n == 0:
        return None, None, 0
    mean_v = float(clean.mean())
    std_v = float(clean.std(ddof=1)) if n > 1 else 0.0
    return mean_v, std_v, n


def build_all_metrics_table(df_full: pd.DataFrame) -> pd.DataFrame:
    """Build aggregated `Todas_Metricas` table across the 3 seeds."""
    completed = df_full[df_full["status"] == "COMPLETED"].copy()
    rows: List[Dict[str, Any]] = []

    block_rank = {b: i for i, b in enumerate(BLOCK_ORDER)}
    target_rank = {t: i for i, t in enumerate(TARGET_ORDER)}
    source_rank = {s: i for i, s in enumerate(EXPECTED_SOURCES)}

    grouped = completed.groupby(["protocol_block", "target", "source_config", "model"], sort=False)
    for (block, target, sc, model), grp in grouped:
        f1_m, f1_s, n_seeds = _agg_mean_std(grp["macro_f1"])
        loco_f1_m, loco_f1_s, n_loco = (
            _agg_mean_std(grp["loco_fold_macro_f1"])
            if "loco_fold_macro_f1" in grp.columns
            else (None, None, 0)
        )
        acc_m, acc_s, _ = _agg_mean_std(grp["accuracy"])
        bal_m, bal_s, _ = _agg_mean_std(grp["balanced_accuracy"])
        valid_auc = grp.loc[grp["roc_auc_valid"] == True, "roc_auc_ovr"]  # noqa: E712
        auc_m, auc_s, n_auc = _agg_mean_std(valid_auc)

        row_dict: Dict[str, Any] = {
            "_b_ord": block_rank.get(block, 99),
            "_t_ord": target_rank.get(target, 99),
            "_s_ord": source_rank.get(sc, 99),
            "Protocolo": block,
            "Alvo": target,
            "Origem": sc,
            "Modelo": model,
            "N_Seeds": n_seeds,
            "Macro_F1": _fmt_mean_std(f1_m, f1_s),
            "Macro_F1_Mean": f1_m,
            "Macro_F1_Std": f1_s,
        }
        if n_loco > 0 and block == "DG_full_141":
            row_dict["Macro_F1_LOCO_Folds"] = _fmt_mean_std(loco_f1_m, loco_f1_s)
            row_dict["Macro_F1_LOCO_Mean"] = loco_f1_m
            row_dict["Macro_F1_LOCO_Std"] = loco_f1_s
        if block == "SSDA_Proto10":
            pl_lat_m, pl_lat_s, n_plat = (
                _agg_mean_std(grp["pseudo_label_latent16_f1"])
                if "pseudo_label_latent16_f1" in grp.columns
                else (None, None, 0)
            )
            pl_raw_m, pl_raw_s, n_praw = (
                _agg_mean_std(grp["pseudo_label_raw141_f1"])
                if "pseudo_label_raw141_f1" in grp.columns
                else (None, None, 0)
            )
            if n_plat > 0:
                row_dict["PseudoLabel_Latent16_F1"] = _fmt_mean_std(pl_lat_m, pl_lat_s)
                row_dict["PseudoLabel_Latent16_Mean"] = pl_lat_m
            if n_praw > 0:
                row_dict["PseudoLabel_Raw141_F1"] = _fmt_mean_std(pl_raw_m, pl_raw_s)
                row_dict["PseudoLabel_Raw141_Mean"] = pl_raw_m
        row_dict.update(
            {
                "Accuracy": _fmt_mean_std(acc_m, acc_s),
                "Accuracy_Mean": acc_m,
                "Accuracy_Std": acc_s,
                "Balanced_Accuracy": _fmt_mean_std(bal_m, bal_s),
                "Balanced_Accuracy_Mean": bal_m,
                "Balanced_Accuracy_Std": bal_s,
                "Macro_ROC_AUC": _fmt_mean_std(auc_m, auc_s) if n_auc > 0 else "N/A (inválido)",
                "ROC_AUC_Mean": auc_m,
                "ROC_AUC_Std": auc_s,
                "ROC_AUC_Valid_Seeds": n_auc,
            }
        )
        rows.append(row_dict)

    out = pd.DataFrame(rows).sort_values(
        ["_b_ord", "_t_ord", "_s_ord", "Modelo"]
    ).drop(columns=["_b_ord", "_t_ord", "_s_ord"]).reset_index(drop=True)
    return out


def build_protocol_sheet_df(
    df_all_metrics: pd.DataFrame,
    block_name: str,
    model_specs: List[Tuple[str, str]],
) -> pd.DataFrame:
    """
    Build a wide protocol sheet (`TL_LOCO`, `DA_20_80`, `DG_full_141`, `DG_invariant_126`)
    with `média ± std` and separate numeric `Mean` / `Std` columns per model.
    """
    sub = df_all_metrics[df_all_metrics["Protocolo"] == block_name]
    if len(sub) == 0:
        return pd.DataFrame()
    present_sources_set = set(sub["Origem"].dropna().astype(str).unique())
    active_sources = [s for s in EXPECTED_SOURCES if s in present_sources_set] or list(BASE_EXPECTED_SOURCES)
    targets = EXPECTED_TARGETS_BY_BLOCK[block_name]
    rows: List[Dict[str, Any]] = []
    has_loco_cols = (
        block_name == "DG_full_141"
        and "Macro_F1_LOCO_Folds" in sub.columns
        and sub["Macro_F1_LOCO_Folds"].notna().any()
    )

    for tgt in targets:
        for sc in active_sources:
            cell_sub = sub[(sub["Alvo"] == tgt) & (sub["Origem"] == sc)]
            row: Dict[str, Any] = {"Alvo": tgt, "Origem": sc}
            is_blocked = (
                block_name == "DG_full_141"
                and tgt == "PU"
                and len(cell_sub) == 0
            )
            if is_blocked:
                row["Status"] = "BLOCKED (PU em Volts vs m/s²)"
                for _, short_label in model_specs:
                    row[f"{short_label}_F1"] = "BLOCKED"
                    row[f"{short_label}_Mean"] = np.nan
                    row[f"{short_label}_Std"] = np.nan
                rows.append(row)
                continue
            if len(cell_sub) == 0:
                continue

            n_rounds_obs = (
                int(cell_sub["N_Seeds"].max())
                if "N_Seeds" in cell_sub.columns and len(cell_sub) > 0
                else 3
            )
            if n_rounds_obs == 3:
                row["Status"] = "OK (3 seeds)"
            elif n_rounds_obs == 1:
                row["Status"] = "OK (1 round)"
            else:
                row["Status"] = f"OK ({n_rounds_obs} rounds)"
            model_means: Dict[str, Optional[float]] = {}
            for raw_model, short_label in model_specs:
                m_row = cell_sub[cell_sub["Modelo"] == raw_model]
                if len(m_row) == 1:
                    r0 = m_row.iloc[0]
                    row[f"{short_label}_F1"] = r0["Macro_F1"]
                    row[f"{short_label}_Mean"] = r0["Macro_F1_Mean"]
                    row[f"{short_label}_Std"] = r0["Macro_F1_Std"]
                    if has_loco_cols:
                        row[f"{short_label}_LOCO_F1"] = r0.get("Macro_F1_LOCO_Folds", "N/A")
                        row[f"{short_label}_LOCO_Mean"] = r0.get("Macro_F1_LOCO_Mean", np.nan)
                    model_means[short_label] = r0["Macro_F1_Mean"]
                else:
                    row[f"{short_label}_F1"] = "N/A"
                    row[f"{short_label}_Mean"] = np.nan
                    row[f"{short_label}_Std"] = np.nan
                    if has_loco_cols:
                        row[f"{short_label}_LOCO_F1"] = "N/A"
                        row[f"{short_label}_LOCO_Mean"] = np.nan
                    model_means[short_label] = None

            if block_name == "TL_LOCO":
                ft_m = model_means.get("TabNet_FT")
                lp_m = model_means.get("TabNet_LP")
                sc_m = model_means.get("TabNet_Scratch")
                row["Transfer_Gap_FT_pp"] = (
                    round((ft_m - sc_m) * 100.0, 2)
                    if (ft_m is not None and sc_m is not None)
                    else np.nan
                )
                row["Transfer_Gap_LP_pp"] = (
                    round((lp_m - sc_m) * 100.0, 2)
                    if (lp_m is not None and sc_m is not None)
                    else np.nan
                )
            elif block_name == "SSDA_Proto10":
                pft_m = model_means.get("TabNet_ProtoFT")
                sc10_m = model_means.get("TabNet_10pctScratch")
                c100_m = model_means.get("TabNet_Centroid100")
                row["Gain_ProtoFT_vs_10pctScratch_pp"] = (
                    round((pft_m - sc10_m) * 100.0, 2)
                    if (pft_m is not None and sc10_m is not None)
                    else np.nan
                )
                row["Gain_Latent16_vs_Raw141_TabNet_pp"] = (
                    round((pft_m - c100_m) * 100.0, 2)
                    if (pft_m is not None and c100_m is not None)
                    else np.nan
                )
                ref_row = cell_sub.iloc[0]
                row["PseudoLabel_Latent16_F1"] = ref_row.get("PseudoLabel_Latent16_F1", "N/A")
                row["PseudoLabel_Raw141_F1"] = ref_row.get("PseudoLabel_Raw141_F1", "N/A")

            rows.append(row)

    return pd.DataFrame(rows)


SOURCE_INDEPENDENT_MODELS = {
    "RandomForest_TL_LOCO",
    "SVM_TL_LOCO",
    "LightGBM_TL_LOCO",
    "TabNet_TL_Scratch",
    "RandomForest_DA_TargetOnly20",
    "SVM_DA_TargetOnly20",
    "LightGBM_DA_TargetOnly20",
    "TabNet_DA_TargetOnly20_Scratch",
    "RF_SSDA_10pctOnly",
    "SVM_SSDA_10pctOnly",
    "LightGBM_SSDA_10pctOnly",
    "TabNet_SSDA_10pctOnly_Scratch",
    "RF_SSDA_Centroid100",
    "SVM_SSDA_Centroid100",
    "LightGBM_SSDA_Centroid100",
    "TabNet_SSDA_Centroid100_Scratch",
}


def _format_baseline_config_label(model_name: str, source_config: str) -> str:
    """Format RF/SVM/LGBM/Scratch config label, removing source prefixes on source-independent baselines."""
    m = str(model_name)
    if m in ("RandomForest_TL_LOCO", "SVM_TL_LOCO", "LightGBM_TL_LOCO", "TabNet_TL_Scratch"):
        return "Independente de Fonte (TL_LOCO)"
    if m in (
        "RandomForest_DA_TargetOnly20",
        "SVM_DA_TargetOnly20",
        "LightGBM_DA_TargetOnly20",
        "TabNet_DA_TargetOnly20_Scratch",
    ):
        return "Independente de Fonte (Target-Only 20%)"
    if m in (
        "RF_SSDA_10pctOnly",
        "SVM_SSDA_10pctOnly",
        "LightGBM_SSDA_10pctOnly",
        "TabNet_SSDA_10pctOnly_Scratch",
    ):
        return "Independente de Fonte (SSDA 10%-Only)"
    if m in (
        "RF_SSDA_Centroid100",
        "SVM_SSDA_Centroid100",
        "LightGBM_SSDA_Centroid100",
        "TabNet_SSDA_Centroid100_Scratch",
    ):
        return "Independente de Fonte (SSDA Centroid-141 100%)"
    variant = (
        m.replace("RandomForest_", "")
        .replace("RF_", "")
        .replace("SVM_", "")
        .replace("LightGBM_", "")
    )
    return f"{source_config} ({variant})"


def _format_global_model_label(model_name: str, source_config: str) -> str:
    """Format global winner label, avoiding misleading source prefixes on source-independent models."""
    m = str(model_name)
    if m in SOURCE_INDEPENDENT_MODELS:
        return f"{m} (Independente de Fonte)"
    return f"{m} ({source_config})"


def build_executive_summary_df(df_all_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Build `Resumo_Executivo`: best result per target and protocol (Macro-F1 mean ± std
    across 3 seeds), comparing pre-trained TabNet vs TabNet Scratch / RF / SVM / LightGBM
    and including both Transfer Gap columns (`FT - Scratch` and `max(FT, LP) - Scratch`).
    """
    rows: List[Dict[str, Any]] = []

    for block in BLOCK_ORDER:
        sub_b = df_all_metrics[df_all_metrics["Protocolo"] == block]
        if len(sub_b) == 0:
            continue
        for tgt in EXPECTED_TARGETS_BY_BLOCK[block]:
            sub_t = sub_b[sub_b["Alvo"] == tgt]
            if block == "DG_full_141" and tgt == "PU" and len(sub_t) == 0:
                rows.append(
                    {
                        "Protocolo": block,
                        "Alvo": tgt,
                        "Melhor_TabNet_Config": "BLOCKED (V vs m/s²)",
                        "Melhor_TabNet_F1": "BLOCKED",
                        "Melhor_TabNet_Mean": np.nan,
                        "TabNet_Scratch_F1": "—",
                        "Transfer_Gap_FT_minus_Scratch_pp": np.nan,
                        "Transfer_Gap_Melhor_TabNet_pp": np.nan,
                        "Melhor_RF_Config": "BLOCKED",
                        "Melhor_RF_F1": "BLOCKED",
                        "Melhor_RF_Mean": np.nan,
                        "Melhor_SVM_Config": "BLOCKED",
                        "Melhor_SVM_F1": "BLOCKED",
                        "Melhor_SVM_Mean": np.nan,
                        "Melhor_LGBM_Config": "BLOCKED",
                        "Melhor_LGBM_F1": "BLOCKED",
                        "Melhor_LGBM_Mean": np.nan,
                        "Melhor_Global_Modelo": "BLOCKED (usar DG_invariant_126)",
                        "Melhor_Global_F1": "BLOCKED",
                        "Melhor_Global_Mean": np.nan,
                    }
                )
                continue
            if len(sub_t) == 0:
                continue

            # TabNet transfer models (exclude Scratch when choosing best pre-trained TabNet)
            if block == "TL_LOCO":
                tn_transfer = sub_t[
                    sub_t["Modelo"].isin(["TabNet_TL_FineTuning", "TabNet_TL_LinearProbing"])
                ]
                tn_ft = sub_t[sub_t["Modelo"] == "TabNet_TL_FineTuning"]
                tn_scratch = sub_t[sub_t["Modelo"] == "TabNet_TL_Scratch"]
                best_tn = tn_transfer.loc[tn_transfer["Macro_F1_Mean"].idxmax()]
                best_ft = tn_ft.loc[tn_ft["Macro_F1_Mean"].idxmax()]
                scratch_match = tn_scratch[tn_scratch["Origem"] == best_ft["Origem"]]
                scratch_row = scratch_match.iloc[0] if len(scratch_match) > 0 else tn_scratch.iloc[0]
                scratch_str = str(scratch_row["Macro_F1"])
                scratch_mean = float(scratch_row["Macro_F1_Mean"])
                transfer_gap_ft_pp = round(
                    (float(best_ft["Macro_F1_Mean"]) - scratch_mean) * 100.0,
                    2,
                )
                transfer_gap_best_tn_pp = round(
                    (float(best_tn["Macro_F1_Mean"]) - scratch_mean) * 100.0,
                    2,
                )
                tn_tag = (
                    f"{best_tn['Origem']} (FT)"
                    if best_tn["Modelo"] == "TabNet_TL_FineTuning"
                    else f"{best_tn['Origem']} (LP)"
                )
            else:
                if block == "DA_20_80":
                    tn_pre = sub_t[sub_t["Modelo"] == "TabNet_DA_ExpandedHead"]
                    tn_sc = sub_t[
                        sub_t["Modelo"].isin(
                            ["TabNet_DA_TargetOnly20_Scratch", "TabNet_DA_SourcePlusTarget20_Scratch"]
                        )
                    ]
                elif block == "SSDA_Proto10":
                    tn_pre = sub_t[sub_t["Modelo"] == "TabNet_SSDA_Prototype_FT"]
                    tn_sc = sub_t[
                        sub_t["Modelo"].isin(
                            ["TabNet_SSDA_10pctOnly_Scratch", "TabNet_SSDA_Centroid100_Scratch"]
                        )
                    ]
                else:
                    tn_pre = sub_t[sub_t["Modelo"] == "TabNet_DG"]
                    tn_sc = sub_t[sub_t["Modelo"] == "TabNet_DG_Scratch_SourceOnly"]
                if len(tn_pre) == 0:
                    tn_pre = sub_t[sub_t["Modelo"].str.startswith("TabNet_")]
                best_tn = tn_pre.loc[tn_pre["Macro_F1_Mean"].idxmax()]
                tn_tag = f"{best_tn['Origem']}"
                if block == "SSDA_Proto10":
                    sc10_rows = sub_t[sub_t["Modelo"] == "TabNet_SSDA_10pctOnly_Scratch"]
                    if len(sc10_rows) > 0:
                        sc_row = sc10_rows.iloc[0]
                        scratch_str = f"{sc_row['Macro_F1']} (10%-Only)"
                        transfer_gap_ft_pp = round(
                            (float(best_tn["Macro_F1_Mean"]) - float(sc_row["Macro_F1_Mean"])) * 100.0,
                            2,
                        )
                        transfer_gap_best_tn_pp = transfer_gap_ft_pp
                    else:
                        scratch_str = "—"
                        transfer_gap_ft_pp = np.nan
                        transfer_gap_best_tn_pp = np.nan
                elif len(tn_sc) > 0:
                    best_sc = tn_sc.loc[tn_sc["Macro_F1_Mean"].idxmax()]
                    sc_lbl = _format_baseline_config_label(
                        str(best_sc["Modelo"]), str(best_sc["Origem"])
                    )
                    scratch_str = f"{best_sc['Macro_F1']} ({sc_lbl})"
                    transfer_gap_ft_pp = np.nan
                    transfer_gap_best_tn_pp = np.nan
                else:
                    scratch_str = "—"
                    transfer_gap_ft_pp = np.nan
                    transfer_gap_best_tn_pp = np.nan

            rf_sub = sub_t[sub_t["Modelo"].str.startswith(("RandomForest_", "RF_"))]
            if len(rf_sub) > 0:
                best_rf = rf_sub.loc[rf_sub["Macro_F1_Mean"].idxmax()]
                rf_cfg = _format_baseline_config_label(
                    str(best_rf["Modelo"]), str(best_rf["Origem"])
                )
                rf_f1 = best_rf["Macro_F1"]
                rf_mean = float(best_rf["Macro_F1_Mean"])
            else:
                rf_cfg, rf_f1, rf_mean = "—", "—", np.nan

            svm_sub = sub_t[sub_t["Modelo"].str.startswith("SVM_")]
            if len(svm_sub) > 0:
                best_svm = svm_sub.loc[svm_sub["Macro_F1_Mean"].idxmax()]
                svm_cfg = _format_baseline_config_label(
                    str(best_svm["Modelo"]), str(best_svm["Origem"])
                )
                svm_f1 = best_svm["Macro_F1"]
                svm_mean = float(best_svm["Macro_F1_Mean"])
            else:
                svm_cfg, svm_f1, svm_mean = "—", "—", np.nan

            lgbm_sub = sub_t[sub_t["Modelo"].str.startswith("LightGBM_")]
            if len(lgbm_sub) > 0:
                best_lgbm = lgbm_sub.loc[lgbm_sub["Macro_F1_Mean"].idxmax()]
                lgbm_cfg = _format_baseline_config_label(
                    str(best_lgbm["Modelo"]), str(best_lgbm["Origem"])
                )
                lgbm_f1 = best_lgbm["Macro_F1"]
                lgbm_mean = float(best_lgbm["Macro_F1_Mean"])
            else:
                lgbm_cfg = "—"
                lgbm_f1 = "—"
                lgbm_mean = np.nan

            best_global = sub_t.loc[sub_t["Macro_F1_Mean"].idxmax()]

            rows.append(
                {
                    "Protocolo": block,
                    "Alvo": tgt,
                    "Melhor_TabNet_Config": tn_tag,
                    "Melhor_TabNet_F1": best_tn["Macro_F1"],
                    "Melhor_TabNet_Mean": float(best_tn["Macro_F1_Mean"]),
                    "TabNet_Scratch_F1": scratch_str,
                    "Transfer_Gap_FT_minus_Scratch_pp": transfer_gap_ft_pp,
                    "Transfer_Gap_Melhor_TabNet_pp": transfer_gap_best_tn_pp,
                    "Melhor_RF_Config": rf_cfg,
                    "Melhor_RF_F1": rf_f1,
                    "Melhor_RF_Mean": rf_mean,
                    "Melhor_SVM_Config": svm_cfg,
                    "Melhor_SVM_F1": svm_f1,
                    "Melhor_SVM_Mean": svm_mean,
                    "Melhor_LGBM_Config": lgbm_cfg,
                    "Melhor_LGBM_F1": lgbm_f1,
                    "Melhor_LGBM_Mean": lgbm_mean,
                    "Melhor_Global_Modelo": _format_global_model_label(
                        str(best_global["Modelo"]), str(best_global["Origem"])
                    ),
                    "Melhor_Global_F1": best_global["Macro_F1"],
                    "Melhor_Global_Mean": float(best_global["Macro_F1_Mean"]),
                }
            )

    return pd.DataFrame(rows)


def build_s5_vs_s6_comparison_df(df_all_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Build direct side-by-side comparison `Comparativo_S5_vs_S6` across every
    `(Protocolo, Alvo, Modelo)` where `S5_All6` and/or `S6_All7` exist.
    """
    sub5 = df_all_metrics[df_all_metrics["Origem"] == "S5_All6"]
    sub6 = df_all_metrics[df_all_metrics["Origem"] == "S6_All7"]
    if len(sub5) == 0 and len(sub6) == 0:
        return pd.DataFrame()

    key_cols = ["Protocolo", "Alvo", "Modelo"]
    s5_map = {
        (str(r["Protocolo"]), str(r["Alvo"]), str(r["Modelo"])): r
        for _, r in sub5.iterrows()
    }
    s6_map = {
        (str(r["Protocolo"]), str(r["Alvo"]), str(r["Modelo"])): r
        for _, r in sub6.iterrows()
    }

    block_rank = {b: i for i, b in enumerate(BLOCK_ORDER)}
    target_rank = {t: i for i, t in enumerate(TARGET_ORDER)}
    all_keys = sorted(
        set(s5_map.keys()) | set(s6_map.keys()),
        key=lambda k: (block_rank.get(k[0], 99), target_rank.get(k[1], 99), k[2]),
    )

    rows: List[Dict[str, Any]] = []
    for k in all_keys:
        proto, tgt, model = k
        r5 = s5_map.get(k)
        r6 = s6_map.get(k)
        m5 = _safe_float(r5["Macro_F1_Mean"]) if r5 is not None else None
        m6 = _safe_float(r6["Macro_F1_Mean"]) if r6 is not None else None
        delta_pp = (
            round((m6 - m5) * 100.0, 2)
            if (m5 is not None and m6 is not None)
            else np.nan
        )
        winner = (
            "S6_All7"
            if (isinstance(delta_pp, float) and not math.isnan(delta_pp) and delta_pp > 0.0)
            else (
                "S5_All6"
                if (isinstance(delta_pp, float) and not math.isnan(delta_pp) and delta_pp < 0.0)
                else ("Empate" if (m5 is not None and m6 is not None) else "Parcial")
            )
        )
        rows.append(
            {
                "Protocolo": proto,
                "Alvo": tgt,
                "Modelo": model,
                "Tipo_Modelo": (
                    "Independente de Fonte"
                    if model in SOURCE_INDEPENDENT_MODELS
                    else "Com Fontes (S5 vs S6)"
                ),
                "S5_All6_F1": str(r5["Macro_F1"]) if r5 is not None else "N/A",
                "S5_All6_Mean": m5 if m5 is not None else np.nan,
                "S6_All7_F1": str(r6["Macro_F1"]) if r6 is not None else "N/A",
                "S6_All7_Mean": m6 if m6 is not None else np.nan,
                "Delta_S6_minus_S5_pp": delta_pp,
                "Melhor": winner,
            }
        )
    return pd.DataFrame(rows)


def build_legend_and_audit_df(audit: Dict[str, Any]) -> pd.DataFrame:
    """Build structured `Legenda_e_Auditoria` documentation table."""
    integrity_label = (
        "ÍNTEGRO (168/168)" if audit.get("all_168_jobs_intact") else "ATENÇÃO — VERIFICAR PENDÊNCIAS"
    )
    rows: List[Dict[str, str]] = [
        # 1. Configurações de origem S1-S4
        {
            "Secao": "1. Configurações de Origem (S1–S4)",
            "Item": "S1 — UORED",
            "Descricao": "Rolamentos UORED (42 kHz, m/s²). Cabeça supervisionada com 2 classes (Normal, Ball). Pré-treino auto-supervisionado inclui Class_Cage sem rótulo.",
        },
        {
            "Secao": "1. Configurações de Origem (S1–S4)",
            "Item": "S2 — HUST Bearing",
            "Descricao": "Rolamentos HUST Bearing (51,2 kHz, m/s²). Cabeça supervisionada com 5 classes harmonizadas (Normal, Ball, Inner, Outer, Inner & Outer). Pré-treino inclui Class_44 e Class_46 sem rótulo.",
        },
        {
            "Secao": "1. Configurações de Origem (S1–S4)",
            "Item": "S3 — MFPT",
            "Descricao": "Rolamentos MFPT harmonizados em 48,828 kHz (g, janelas de 1,0 s). Cabeça supervisionada com 2 classes (Inner, Outer); Class_23 (Normal) usada apenas para RMS_ref e pré-treino sem rótulo.",
        },
        {
            "Secao": "1. Configurações de Origem (S1–S6)",
            "Item": "S4 — UORED + HUST + MFPT",
            "Descricao": "Combinação das 3 fontes (5 classes harmonizadas). Balanceamento hierarchical_class_equalized equaliza o peso total de todas as 5 classes canônicas (corrigindo o peso 3,5× menor de Inner & Outer) e divide igualmente entre datasets dentro de cada classe.",
        },
        {
            "Secao": "1. Configurações de Origem (S1–S6)",
            "Item": "S5_All6 — 6 fontes de 1,0 s (sem UOC)",
            "Descricao": "Pré-treino auto-supervisionado do TabNetPretrainer com 6 bases estritas de 1,0 s: UORED, HUST, MFPT + pretrain-only (IMS [cap estratificado=1000], Mechanical_Gear, Electric_Motor). Cabeça supervisionada idêntica à S4 (UORED+HUST+MFPT).",
        },
        {
            "Secao": "1. Configurações de Origem (S1–S6)",
            "Item": "S6_All7 — 7 fontes (S5_All6 + UOC)",
            "Descricao": "Idêntica à S5_All6 adicionando UOC integral (936 janelas, pretrain-only, sem rótulos no pretrainer, RMS_ref por Class_35 Healthy = 0,045782 m/s²). Exceção documentada: janelas UOC têm 2.048 pontos a 20 kHz (0,1024 s).",
        },
        # 2. Baselines independentes de fonte vs modelos com fontes
        {
            "Secao": "2. Baselines Independentes de Fonte vs. Modelos com Fontes",
            "Item": "Independente de Fonte (TL_LOCO)",
            "Descricao": "TabNet_TL_Scratch, RandomForest_TL_LOCO, SVM_TL_LOCO e LightGBM_TL_LOCO treinam exclusivamente nas K−1 condições de treino do alvo (LOCO), sem usar dados das fontes. Repetem-se nas linhas de origem apenas para comparação pareada.",
        },
        {
            "Secao": "2. Baselines Independentes de Fonte vs. Modelos com Fontes",
            "Item": "Independente de Fonte (Target-Only 20%)",
            "Descricao": "RandomForest_DA_TargetOnly20, SVM_DA_TargetOnly20, LightGBM_DA_TargetOnly20 e TabNet_DA_TargetOnly20_Scratch treinam exclusivamente na partição de adaptação de 20% do alvo (sem fontes).",
        },
        {
            "Secao": "2. Baselines Independentes de Fonte vs. Modelos com Fontes",
            "Item": "TabNet Scratch (Com vs. Sem Pré-treino)",
            "Descricao": "TabNet_TL_Scratch, TabNet_DA_TargetOnly20_Scratch, TabNet_DA_SourcePlusTarget20_Scratch e TabNet_DG_Scratch_SourceOnly treinam do zero (sem TabNetPretrainer), permitindo medir diretamente o ganho do pré-treino auto-supervisionado.",
        },
        {
            "Secao": "2. Baselines Independentes de Fonte vs. Modelos com Fontes",
            "Item": "Modelos com Fontes (S1–S4)",
            "Descricao": "Em TL_LOCO: TabNet_TL_FineTuning (FT) e TabNet_TL_LinearProbing (LP) partem do encoder pré-treinado em S1–S4. Em DA_20_80: TabNet_DA_ExpandedHead (encoder congelado + cabeça expandida), RF_SourcePlusTarget20 e SVM_SourcePlusTarget20 utilizam S1–S4. Em DG: todos os modelos (TabNet_DG, RF_DG, SVM_DG) treinam 100% nas fontes S1–S4 (zero estatísticas do alvo).",
        },
        {
            "Secao": "2. Baselines Independentes de Fonte vs. Modelos com Fontes",
            "Item": "Transfer Gap (FT vs. Melhor TabNet)",
            "Descricao": "Transfer_Gap_FT_minus_Scratch_pp mede (Melhor FT − Scratch) × 100 em p.p.; Transfer_Gap_Melhor_TabNet_pp mede (max(FT, LP) − Scratch) × 100 em p.p., evidenciando ganhos de Linear Probing quando o encoder congelado supera o Fine-Tuning (como na CWRU_48k).",
        },
        # 3. Resumo de auditoria e aderência ao plano
        {
            "Secao": "3. Auditoria de Integridade e Aderência ao Plano",
            "Item": "Status Geral da Matriz",
            "Descricao": f"{integrity_label} — {audit['total_observed_unique_jobs']}/{audit['total_expected_jobs']} jobs auditados ({audit['completed_jobs']} concluídos + {audit['blocked_jobs']} bloqueios esperados no PU sob DG_full_141). Faltantes: {len(audit['missing_jobs'])}, extras: {len(audit['extra_jobs'])}, divergências de status: {len(audit['status_mismatches'])}.",
        },
        {
            "Secao": "3. Auditoria de Integridade e Aderência ao Plano",
            "Item": "Integridade Numérica e Paridade",
            "Descricao": f"NaNs inesperados no CSV: {audit['unexpected_csv_nans']} | em metrics.json: {len(audit['unexpected_metric_nans'])} | Paridade CSV vs. JSON: {'OK' if audit['csv_json_row_parity'] else 'DIVERGENTE'} ({audit['csv_rows']} linhas) | Seeds canônicas: 42, 123 e 2026.",
        },
        {
            "Secao": "3. Auditoria de Integridade e Aderência ao Plano",
            "Item": "Normalização e Zero Vazamento (DG / DA / TL)",
            "Descricao": "DG usa per_source_rms nas fontes (RMS_normal = 1,0) e RMS_global geométrico em m/s² no alvo (zero estatísticas do alvo); ablação DG_invariant_126 usa pretrainer dedicado de 126 entradas e desbloqueia PU (Volts). DA usa split 20%/80% por gravação (CWRU_12k Normal 2/6; CWRU_48k calibrado pelas 2 gravações normais de adaptação do CWRU_12k; PU com agrupamento SHA-256). Encoder 100% congelado (max_abs_diff = 0,0) em DG, DA e LP.",
        },
        {
            "Secao": "3. Auditoria de Integridade e Aderência ao Plano",
            "Item": "Agrupamentos LOCO Oficiais (TL)",
            "Descricao": "CWRU_12k: 4 folds nativos (0–3 HP); CWRU_48k: by_severity (3 folds: Sev_0.007, Sev_0.014, Sev_0.021; RMS externo CWRU_12k Normal); PU: 4 folds nativos (com proteção trim_single_remainder_sample); HUST_Gearbox: by_speed (6 folds: 20Hz–40Hz, VS_0_40_0 — divisão mais difícil); UOEMD: 16 folds nativos. Zero sobreposição de condições e gravações verificado.",
        },
        {
            "Secao": "4. Protocolo Aditivo SSDA_Proto10 (ssda_prototype_10pct)",
            "Item": "LOCO-SSDA (10% L + 90% U)",
            "Descricao": "Folds LOCO idênticos ao TL_LOCO. Em cada fold, K-1 condições dividem-se por recording_key em D_L (10% rotulados, min=1 rec/cls) e D_U (90% unlabeled, rótulos mascarados). RMS_ref calculado exclusivamente em D_L Normal (CWRU_48k via CWRU_12k externo); StandardScaler em X_L ∪ X_U; protótipos L2-normalizados (Cosseno) no encoder TabNet congelado (16-d) vs 141-d; Fine-Tuning completo em 100% (D_L + pseudo-D_U).",
        },
    ]
    return pd.DataFrame(rows)


def _style_legend_worksheet(ws: Any) -> None:
    """Apply clean executive styling to the `Legenda_e_Auditoria` worksheet."""
    nrows = ws.max_row
    ncols = ws.max_column
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ncols)}{nrows}"
    ws.row_dimensions[1].height = 28

    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = CELL_BORDER

    for r in range(2, nrows + 1):
        ws.row_dimensions[r].height = 42
        for c in range(1, ncols + 1):
            cell = ws.cell(row=r, column=c)
            cell.border = CELL_BORDER
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            if c == 1:
                cell.fill = SECTION_FILL
                cell.font = SECTION_FONT
            elif c == 2:
                cell.font = BOLD_FONT
            else:
                cell.font = BODY_FONT

    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 36
    ws.column_dimensions["C"].width = 105


def _append_sheet_footnotes(ws: Any, footnotes: List[str]) -> None:
    """Append styled merged footnote rows below the main table without altering auto_filter."""
    if not footnotes:
        return
    ncols = ws.max_column
    start_row = ws.max_row + 2
    for offset, note_text in enumerate(footnotes):
        r = start_row + offset
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
        cell = ws.cell(row=r, column=1, value=note_text)
        cell.fill = FOOTNOTE_FILL
        cell.font = FOOTNOTE_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        for c in range(1, ncols + 1):
            ws.cell(row=r, column=c).border = CELL_BORDER
        ws.row_dimensions[r].height = 28


def _style_worksheet(
    ws: Any,
    df: pd.DataFrame,
    highlight_best_target_col: Optional[str] = None,
    highlight_model_pairs: Optional[List[Tuple[str, str]]] = None,
    gap_cols: Optional[List[str]] = None,
    exec_best_highlight: bool = False,
) -> None:
    """Apply clean visual formatting, auto-width, frozen header, filters, and highlights."""
    nrows = ws.max_row
    ncols = ws.max_column

    # Freeze header & enable auto-filter
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ncols)}{nrows}"

    col_names = [ws.cell(row=1, column=c).value for c in range(1, ncols + 1)]
    col_idx_map = {str(name): idx for idx, name in enumerate(col_names, start=1)}

    # Header styling
    ws.row_dimensions[1].height = 28
    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = CELL_BORDER

    # Body base styling & number formats
    for r in range(2, nrows + 1):
        ws.row_dimensions[r].height = 20
        is_blocked_row = any(
            str(ws.cell(row=r, column=c).value or "").startswith("BLOCKED")
            for c in range(1, ncols + 1)
        )
        for c in range(1, ncols + 1):
            cell = ws.cell(row=r, column=c)
            col_name = str(col_names[c - 1])
            cell.border = CELL_BORDER
            if is_blocked_row:
                cell.fill = MUTED_FILL
                cell.font = MUTED_FONT
            else:
                cell.font = BOLD_FONT if c <= 2 else BODY_FONT

            if isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
                if "pp" in col_name:
                    cell.number_format = "+0.00;-0.00;0.00"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif col_name in (
                    "seed",
                    "N_Seeds",
                    "ROC_AUC_Valid_Seeds",
                    "n_pairs",
                    "n_nonzero",
                    "wins",
                    "ties",
                    "losses",
                ):
                    cell.number_format = "0"
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif "seconds" in col_name:
                    cell.number_format = "0.0"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    cell.number_format = "0.0000"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(
                    horizontal="left" if c <= 3 or "Config" in col_name or "Modelo" in col_name or "job_id" in col_name else "center",
                    vertical="center",
                )

    # Highlight Transfer Gap columns (red for negative transfer, green for positive transfer)
    for gcol in (gap_cols or []):
        if gcol in col_idx_map:
            c_idx = col_idx_map[gcol]
            for r in range(2, nrows + 1):
                cell = ws.cell(row=r, column=c_idx)
                val = cell.value
                if isinstance(val, (int, float)) and not math.isnan(val):
                    if val < 0:
                        cell.fill = RED_FILL
                        cell.font = RED_FONT
                    elif val > 0:
                        cell.fill = GREEN_FILL
                        cell.font = GREEN_FONT

    # Highlight best value per target in protocol tabs
    if highlight_best_target_col and highlight_model_pairs and highlight_best_target_col in col_idx_map:
        tgt_col_idx = col_idx_map[highlight_best_target_col]
        rows_by_tgt: Dict[str, List[int]] = {}
        for r in range(2, nrows + 1):
            t_val = str(ws.cell(row=r, column=tgt_col_idx).value)
            rows_by_tgt.setdefault(t_val, []).append(r)

        for t_val, r_list in rows_by_tgt.items():
            best_score = -1.0
            best_cells: List[Tuple[int, int, int]] = []
            for r in r_list:
                for f1_col, mean_col in highlight_model_pairs:
                    if mean_col in col_idx_map and f1_col in col_idx_map:
                        m_val = ws.cell(row=r, column=col_idx_map[mean_col]).value
                        if isinstance(m_val, (int, float)) and not math.isnan(m_val):
                            if m_val > best_score + 1e-12:
                                best_score = m_val
                                best_cells = [(r, col_idx_map[f1_col], col_idx_map[mean_col])]
                            elif abs(m_val - best_score) <= 1e-12:
                                best_cells.append((r, col_idx_map[f1_col], col_idx_map[mean_col]))
            for r, c_f1, c_mean in best_cells:
                ws.cell(row=r, column=c_f1).fill = GREEN_FILL
                ws.cell(row=r, column=c_f1).font = GREEN_FONT
                ws.cell(row=r, column=c_mean).fill = GREEN_FILL
                ws.cell(row=r, column=c_mean).font = GREEN_FONT

    # Highlight best family in Resumo_Executivo per row
    if exec_best_highlight:
        for r in range(2, nrows + 1):
            if "Melhor_Global_F1" in col_idx_map:
                c_g = ws.cell(row=r, column=col_idx_map["Melhor_Global_F1"])
                if str(c_g.value) != "BLOCKED":
                    c_g.fill = GREEN_FILL
                    c_g.font = GREEN_FONT
            candidates = [
                ("Melhor_TabNet_F1", "Melhor_TabNet_Mean"),
                ("Melhor_RF_F1", "Melhor_RF_Mean"),
                ("Melhor_SVM_F1", "Melhor_SVM_Mean"),
                ("Melhor_LGBM_F1", "Melhor_LGBM_Mean"),
            ]
            best_val = -1.0
            best_pair = None
            for f1_c, m_c in candidates:
                v = ws.cell(row=r, column=col_idx_map[m_c]).value
                if isinstance(v, (int, float)) and not math.isnan(v) and v > best_val:
                    best_val = v
                    best_pair = (f1_c, m_c)
            if best_pair is not None:
                c_f1 = ws.cell(row=r, column=col_idx_map[best_pair[0]])
                c_f1.fill = GREEN_FILL
                c_f1.font = GREEN_FONT

    # Auto-fit column widths
    for c in range(1, ncols + 1):
        col_letter = get_column_letter(c)
        max_len = 0
        for r in range(1, nrows + 1):
            v = ws.cell(row=r, column=c).value
            if v is None:
                continue
            s = f"{v:.4f}" if isinstance(v, float) else str(v)
            if len(s) > max_len:
                max_len = len(s)
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 42)


def write_markdown_summary(
    md_path: Path,
    audit: Dict[str, Any],
    df_exec: pd.DataFrame,
    df_tl: pd.DataFrame,
    df_da: pd.DataFrame,
    df_dg141: pd.DataFrame,
    df_dg126: pd.DataFrame,
    df_ssda: Optional[pd.DataFrame] = None,
) -> None:
    """Write a compact meeting-ready Markdown summary."""
    lines: List[str] = []
    lines.append("# Resumo de Reunião — Matriz Experimental DA / DG / TL (VibNet-1D)")
    lines.append("")
    lines.append(f"**Diretório de execução:** `{audit['run_dir']}`")
    lines.append("")
    lines.append("## 1. Auditoria de Integridade")
    lines.append("")
    lines.append(f"- **Jobs esperados:** `{audit['total_expected_jobs']}` (`156` concluídos + `12` bloqueados esperados no `PU` sob `DG full_141`).")
    lines.append(f"- **Jobs observados:** `{audit['total_observed_unique_jobs']}` (`{audit['completed_jobs']}` concluídos + `{audit['blocked_jobs']}` bloqueados).")
    lines.append(f"- **Jobs faltantes:** `{len(audit['missing_jobs'])}` | **Jobs extras:** `{len(audit['extra_jobs'])}` | **Divergências de status:** `{len(audit['status_mismatches'])}`.")
    lines.append(f"- **NaNs inesperados (CSV / metrics.json):** `{audit['unexpected_csv_nans']}` / `{len(audit['unexpected_metric_nans'])}`.")
    lines.append(f"- **Paridade CSV vs JSON:** `{'OK' if audit['csv_json_row_parity'] else 'DIVERGENTE'}` (`{audit['csv_rows']}` linhas).")
    if audit["stray_empty_job_dirs"]:
        lines.append(f"- **Diretórios vazios residuais em `jobs/` (não pertencentes à matriz):** `{', '.join(audit['stray_empty_job_dirs'])}`.")
    lines.append(f"- **Status geral de integridade:** **{'ÍNTEGRO (168/168)' if audit['all_168_jobs_intact'] else 'ATENÇÃO — VERIFICAR PENDÊNCIAS'}**.")
    lines.append("")

    lines.append("## 2. Resumo Executivo por Protocolo e Alvo (Macro-F1, média ± std nas 3 seeds)")
    lines.append("")
    lines.append(
        "| Protocolo | Alvo | Melhor TabNet | TabNet Scratch | Transfer Gap (FT - Scratch) | Transfer Gap (Melhor TabNet - Scratch) | Melhor RF | Melhor SVM | Melhor Global |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for _, r in df_exec.iterrows():
        gap_val = r["Transfer_Gap_FT_minus_Scratch_pp"]
        gap_str = (
            f"{gap_val:+.2f} p.p."
            if isinstance(gap_val, (int, float)) and not math.isnan(gap_val)
            else "—"
        )
        best_gap_val = r["Transfer_Gap_Melhor_TabNet_pp"]
        best_gap_str = (
            f"{best_gap_val:+.2f} p.p."
            if isinstance(best_gap_val, (int, float)) and not math.isnan(best_gap_val)
            else "—"
        )
        tn_cell = (
            f"{r['Melhor_TabNet_F1']} ({r['Melhor_TabNet_Config']})"
            if r["Melhor_TabNet_F1"] != "BLOCKED"
            else "BLOCKED"
        )
        rf_cell = (
            f"{r['Melhor_RF_F1']} ({r['Melhor_RF_Config']})"
            if r["Melhor_RF_F1"] != "BLOCKED"
            else "BLOCKED"
        )
        svm_cell = (
            f"{r['Melhor_SVM_F1']} ({r['Melhor_SVM_Config']})"
            if r["Melhor_SVM_F1"] != "BLOCKED"
            else "BLOCKED"
        )
        glob_cell = (
            f"**{r['Melhor_Global_F1']}** ({r['Melhor_Global_Modelo']})"
            if r["Melhor_Global_F1"] != "BLOCKED"
            else "BLOCKED"
        )
        lines.append(
            f"| `{r['Protocolo']}` | `{r['Alvo']}` | {tn_cell} | {r['TabNet_Scratch_F1']} | {gap_str} | {best_gap_str} | {rf_cell} | {svm_cell} | {glob_cell} |"
        )
    lines.append("")

    lines.append("## 3. Destaques Rápidos por Protocolo")
    lines.append("")
    # TL transfer gap highlights
    tl_exec = df_exec[df_exec["Protocolo"] == "TL_LOCO"]
    if len(tl_exec) > 0:
        pos_gaps = tl_exec[tl_exec["Transfer_Gap_FT_minus_Scratch_pp"] > 0]
        neg_gaps = tl_exec[tl_exec["Transfer_Gap_FT_minus_Scratch_pp"] < 0]
        pos_best_gaps = tl_exec[tl_exec["Transfer_Gap_Melhor_TabNet_pp"] > 0]
        lines.append(
            f"- **TL (LOCO):** Transfer Gap (`Fine-Tuning − Scratch`) positivo em **{len(pos_gaps)}/{len(tl_exec)}** alvos "
            f"({', '.join(f'`{r.Alvo}`: {r.Transfer_Gap_FT_minus_Scratch_pp:+.2f} p.p.' for _, r in pos_gaps.iterrows())})"
            + (
                f"; negativo em **{len(neg_gaps)}/{len(tl_exec)}** "
                f"({', '.join(f'`{r.Alvo}`: {r.Transfer_Gap_FT_minus_Scratch_pp:+.2f} p.p.' for _, r in neg_gaps.iterrows())})."
                if len(neg_gaps) > 0
                else "."
            )
            + f" Considerando o melhor TabNet (`max(FT, LP) − Scratch`), o Transfer Gap é positivo em **{len(pos_best_gaps)}/{len(tl_exec)}** alvos "
            f"({', '.join(f'`{r.Alvo}`: {r.Transfer_Gap_Melhor_TabNet_pp:+.2f} p.p. [{r.Melhor_TabNet_Config}]' for _, r in pos_best_gaps.iterrows())})."
        )

    ssda_exec = df_exec[df_exec["Protocolo"] == "SSDA_Proto10"]
    if len(ssda_exec) > 0:
        ssda_notes = [
            f"`{r['Alvo']}`: `TabNet_SSDA_Prototype_FT`={r['Melhor_TabNet_F1']} ({r['Melhor_TabNet_Config']}) vs `Scratch 10%`={r['TabNet_Scratch_F1']}"
            for _, r in ssda_exec.iterrows()
        ]
        lines.append(
            f"- **SSDA (`ssda_prototype_10pct` — 10% rotulados + 90% pseudo-rotulados sob LOCO):** {'; '.join(ssda_notes)}."
        )

    # DG 141 vs 126 comparison on CWRU_12k and CWRU_48k (when DG_invariant_126 is present)
    dg141_exec = df_exec[df_exec["Protocolo"] == "DG_full_141"]
    dg126_exec = df_exec[df_exec["Protocolo"] == "DG_invariant_126"]
    if len(dg126_exec) > 0:
        dg_notes = []
        for tgt in ("CWRU_12k", "CWRU_48k"):
            m141 = float(dg141_exec[dg141_exec["Alvo"] == tgt]["Melhor_TabNet_Mean"].iloc[0])
            m126 = float(dg126_exec[dg126_exec["Alvo"] == tgt]["Melhor_TabNet_Mean"].iloc[0])
            dg_notes.append(f"`{tgt}`: `141`={m141:.4f} vs `126`={m126:.4f} ({(m126 - m141)*100:+.2f} p.p.)")
        pu126 = dg126_exec[dg126_exec["Alvo"] == "PU"].iloc[0]
        lines.append(
            f"- **DG (`141` vs `126` invariantes à escala):** Melhor TabNet em {', '.join(dg_notes)}. "
            f"Em `PU`, a ablação `DG_invariant_126` obteve melhor TabNet = `{pu126['Melhor_TabNet_F1']}` ({pu126['Melhor_TabNet_Config']}) e melhor global = `{pu126['Melhor_Global_F1']}` ({pu126['Melhor_Global_Modelo']})."
        )
    elif len(dg141_exec) > 0:
        dg_notes = [
            f"`{r['Alvo']}`: TabNet={r['Melhor_TabNet_F1']} ({r['Melhor_TabNet_Config']}), Global={r['Melhor_Global_F1']} ({r['Melhor_Global_Modelo']})"
            for _, r in dg141_exec.iterrows()
        ]
        lines.append(f"- **DG (`full_141` com calibração saudável no `PU` e quebra por fold LOCO):** {'; '.join(dg_notes)}.")
    if len(df_da) > 0:
        lines.append(
            "- **DA (20% adaptação / 80% teste):** Resultados completos por fonte e comparação TabNet (cabeça expandida) vs. baselines (`Target-Only 20%` e `Source+Target 20%`) disponíveis na aba `DA` da planilha."
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def export_report(run_dir: Path, output_xlsx: Path, output_md: Path) -> Dict[str, Any]:
    df_raw, df_full, audit = audit_and_load_run(run_dir)
    df_all_metrics = build_all_metrics_table(df_full)
    df_exec = build_executive_summary_df(df_all_metrics)
    df_legend = build_legend_and_audit_df(audit)
    df_s5_vs_s6 = build_s5_vs_s6_comparison_df(df_all_metrics)

    tl_specs = [
        ("TabNet_TL_FineTuning", "TabNet_FT"),
        ("TabNet_TL_LinearProbing", "TabNet_LP"),
        ("TabNet_TL_Scratch", "TabNet_Scratch"),
        ("RandomForest_TL_LOCO", "RF_LOCO"),
        ("SVM_TL_LOCO", "SVM_LOCO"),
        ("LightGBM_TL_LOCO", "LGBM_LOCO"),
    ]
    da_specs = [
        ("TabNet_DA_ExpandedHead", "TabNet_DA"),
        ("TabNet_DA_TargetOnly20_Scratch", "TabNet_Scratch_T20"),
        ("TabNet_DA_SourcePlusTarget20_Scratch", "TabNet_Scratch_ST20"),
        ("RandomForest_DA_TargetOnly20", "RF_Target20"),
        ("RandomForest_DA_SourcePlusTarget20", "RF_SrcTgt20"),
        ("SVM_DA_TargetOnly20", "SVM_Target20"),
        ("SVM_DA_SourcePlusTarget20", "SVM_SrcTgt20"),
        ("LightGBM_DA_TargetOnly20", "LGBM_Target20"),
        ("LightGBM_DA_SourcePlusTarget20", "LGBM_SrcTgt20"),
    ]
    dg_specs = [
        ("TabNet_DG", "TabNet_DG"),
        ("TabNet_DG_Scratch_SourceOnly", "TabNet_DG_Scratch"),
        ("RandomForest_DG_SourceOnly", "RF_DG"),
        ("SVM_DG_SourceOnly", "SVM_DG"),
        ("LightGBM_DG_SourceOnly", "LGBM_DG"),
    ]

    ssda_specs = [
        ("TabNet_SSDA_Prototype_FT", "TabNet_ProtoFT"),
        ("TabNet_SSDA_10pctOnly_Scratch", "TabNet_10pctScratch"),
        ("TabNet_SSDA_Centroid100_Scratch", "TabNet_Centroid100"),
        ("RF_SSDA_10pctOnly", "RF_10pct"),
        ("RF_SSDA_Centroid100", "RF_Centroid100"),
        ("SVM_SSDA_10pctOnly", "SVM_10pct"),
        ("SVM_SSDA_Centroid100", "SVM_Centroid100"),
        ("LightGBM_SSDA_10pctOnly", "LGBM_10pct"),
        ("LightGBM_SSDA_Centroid100", "LGBM_Centroid100"),
    ]

    df_tl = build_protocol_sheet_df(df_all_metrics, "TL_LOCO", tl_specs)
    df_ssda = build_protocol_sheet_df(df_all_metrics, "SSDA_Proto10", ssda_specs)
    df_da = build_protocol_sheet_df(df_all_metrics, "DA_20_80", da_specs)
    df_dg141 = build_protocol_sheet_df(df_all_metrics, "DG_full_141", dg_specs)
    df_dg126 = build_protocol_sheet_df(df_all_metrics, "DG_invariant_126", dg_specs)

    df_raw_export = df_raw.drop(columns=["protocol_block"], errors="ignore")

    is_loco_da = (
        "da_split_mode" in df_full.columns
        and (df_full["da_split_mode"] == "loco_20pct").any()
    )
    da_sheet_name = "DA_LOCO" if is_loco_da else "DA_20_80"

    # Compute statistical tests if fold-level data or completed jobs exist
    df_stat_by_ds = pd.DataFrame()
    df_stat_global = pd.DataFrame()
    if (run_dir / "fold_level_results.csv").is_file() or (run_dir / "jobs").is_dir():
        try:
            from scripts.run_statistical_tests import run_statistical_analysis

            stat_res = run_statistical_analysis(
                fold_source=run_dir,
                out_dir=run_dir / "statistical_tests",
                metric="macro_f1",
                alpha=0.05,
            )
            df_stat_by_ds = stat_res.get("df_by_dataset", pd.DataFrame())
            df_stat_global = stat_res.get("df_global", pd.DataFrame())
        except Exception:
            df_stat_by_ds = pd.DataFrame()
            df_stat_global = pd.DataFrame()

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        df_exec.to_excel(writer, sheet_name="Resumo_Executivo", index=False)
        df_legend.to_excel(writer, sheet_name="Legenda_e_Auditoria", index=False)
        if len(df_s5_vs_s6) > 0:
            df_s5_vs_s6.to_excel(writer, sheet_name="Comparativo_S5_vs_S6", index=False)
        if len(df_tl) > 0:
            df_tl.to_excel(writer, sheet_name="TL_LOCO", index=False)
        if len(df_ssda) > 0:
            df_ssda.to_excel(writer, sheet_name="SSDA_Proto10", index=False)
        if len(df_da) > 0:
            df_da.to_excel(writer, sheet_name=da_sheet_name, index=False)
        if len(df_dg141) > 0:
            df_dg141.to_excel(writer, sheet_name="DG_full_141", index=False)
        if len(df_dg126) > 0:
            df_dg126.to_excel(writer, sheet_name="DG_invariant_126", index=False)
        if len(df_stat_by_ds) > 0:
            df_stat_by_ds.to_excel(writer, sheet_name="Testes_Estatisticos_Por_Dataset", index=False)
        if len(df_stat_global) > 0:
            df_stat_global.to_excel(writer, sheet_name="Testes_Estatisticos_Global", index=False)
        df_all_metrics.to_excel(writer, sheet_name="Todas_Metricas", index=False)
        df_raw_export.to_excel(writer, sheet_name="Dados_Brutos", index=False)

        wb = writer.book
        _style_worksheet(
            wb["Resumo_Executivo"],
            df_exec,
            gap_cols=["Transfer_Gap_FT_minus_Scratch_pp", "Transfer_Gap_Melhor_TabNet_pp"],
            exec_best_highlight=True,
        )
        _style_legend_worksheet(wb["Legenda_e_Auditoria"])
        if "Comparativo_S5_vs_S6" in wb.sheetnames:
            _style_worksheet(
                wb["Comparativo_S5_vs_S6"],
                df_s5_vs_s6,
                gap_cols=["Delta_S6_minus_S5_pp"],
            )
        if "TL_LOCO" in wb.sheetnames:
            _style_worksheet(
                wb["TL_LOCO"],
                df_tl,
                highlight_best_target_col="Alvo",
                highlight_model_pairs=[(f"{lbl}_F1", f"{lbl}_Mean") for _, lbl in tl_specs],
                gap_cols=["Transfer_Gap_FT_pp", "Transfer_Gap_LP_pp"],
            )
            _append_sheet_footnotes(
                wb["TL_LOCO"],
                [
                    "Nota 1 (Baselines independentes de fonte): TabNet_Scratch, RF_LOCO, SVM_LOCO e LGBM_LOCO treinam exclusivamente nos folds LOCO do alvo (sem usar dados de origem). Seus valores repetem-se nas linhas de origem apenas para comparação pareada direta com Fine-Tuning (FT) e Linear Probing (LP).",
                    "Nota 2 (Protocolos LOCO e Transfer Gap): CWRU_48k utiliza agrupamento by_severity (3 folds, RMS externo CWRU_12k Normal) e HUST_Gearbox utiliza by_speed (6 folds, divisão mais difícil). Transfer_Gap_FT_pp = (FT − Scratch) × 100 e Transfer_Gap_LP_pp = (LP − Scratch) × 100.",
                ],
            )
        if "SSDA_Proto10" in wb.sheetnames:
            _style_worksheet(
                wb["SSDA_Proto10"],
                df_ssda,
                highlight_best_target_col="Alvo",
                highlight_model_pairs=[(f"{lbl}_F1", f"{lbl}_Mean") for _, lbl in ssda_specs],
                gap_cols=["Gain_ProtoFT_vs_10pctScratch_pp", "Gain_Latent16_vs_Raw141_TabNet_pp"],
            )
            _append_sheet_footnotes(
                wb["SSDA_Proto10"],
                [
                    "Nota 1 (LOCO-SSDA Indutivo 10% L + 90% U): Folds LOCO idênticos ao TL_LOCO. Em cada fold, D_L (10% rotulado por gravação, min=1/classe) fornece RMS_ref (ou CWRU_12k Normal para CWRU_48k) e os centroides L2-normalizados (Cosseno); D_U (90%) tem rótulos verdadeiros ocultos em todo o treinamento.",
                    "Nota 2 (Ablações pareadas): TabNet_ProtoFT usa centroides no espaço latente 16-d do encoder pré-treinado; baselines *_10pct usam apenas D_L; baselines *_Centroid100 usam os mesmos centroides L2 nas 141 features padronizadas.",
                ],
            )
        if da_sheet_name in wb.sheetnames:
            _style_worksheet(
                wb[da_sheet_name],
                df_da,
                highlight_best_target_col="Alvo",
                highlight_model_pairs=[(f"{lbl}_F1", f"{lbl}_Mean") for _, lbl in da_specs],
            )
            _append_sheet_footnotes(
                wb[da_sheet_name],
                [
                    "Nota 1 (Baselines Target-Only vs. com fontes): RF_Target20, SVM_Target20, LGBM_Target20 e TabNet_Scratch_T20 são baselines independentes de fonte (treinados apenas nos 20% de adaptação do alvo). TabNet_DA (encoder congelado + cabeça expandida), TabNet_Scratch_ST20, RF_SrcTgt20, SVM_SrcTgt20 e LGBM_SrcTgt20 utilizam efetivamente as fontes.",
                    "Nota 2 (Zero vazamento por gravação): Em LOCO-DA, em cada fold LOCO testa-se em 100% da condição retida e amostra-se 20% das gravações das K-1 condições de treino para adaptação (CWRU_12k Normal min=2 gravações; CWRU_48k by_severity com RMS externo da CWRU_12k; PU com agrupamento SHA-256).",
                ],
            )
        if "DG_full_141" in wb.sheetnames:
            _style_worksheet(
                wb["DG_full_141"],
                df_dg141,
                highlight_best_target_col="Alvo",
                highlight_model_pairs=[(f"{lbl}_F1", f"{lbl}_Mean") for _, lbl in dg_specs],
            )
        if "DG_invariant_126" in wb.sheetnames:
            _style_worksheet(
                wb["DG_invariant_126"],
                df_dg126,
                highlight_best_target_col="Alvo",
                highlight_model_pairs=[(f"{lbl}_F1", f"{lbl}_Mean") for _, lbl in dg_specs],
            )
        if "Testes_Estatisticos_Por_Dataset" in wb.sheetnames:
            _style_worksheet(
                wb["Testes_Estatisticos_Por_Dataset"],
                df_stat_by_ds,
                gap_cols=["mean_diff_pp", "median_diff_pp"],
            )
        if "Testes_Estatisticos_Global" in wb.sheetnames:
            _style_worksheet(
                wb["Testes_Estatisticos_Global"],
                df_stat_global,
                gap_cols=["mean_diff_pp", "median_diff_pp"],
            )
        _style_worksheet(wb["Todas_Metricas"], df_all_metrics)
        _style_worksheet(wb["Dados_Brutos"], df_raw_export)

    write_markdown_summary(
        md_path=output_md,
        audit=audit,
        df_exec=df_exec,
        df_tl=df_tl,
        df_da=df_da,
        df_dg141=df_dg141,
        df_dg126=df_dg126,
        df_ssda=df_ssda,
    )
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audita e exporta o relatório Excel e Markdown da matriz DA/DG/TL do VibNet-1D."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help=f"Diretório da execução da matriz (default: {DEFAULT_RUN_DIR}).",
    )
    parser.add_argument(
        "--output-xlsx",
        type=Path,
        default=None,
        help="Caminho do arquivo Excel de saída (default: <run-dir>/relatorio_reuniao_da_dg_tl.xlsx).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Caminho do resumo Markdown de saída (default: <run-dir>/resumo_reuniao.md).",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    out_xlsx = (
        args.output_xlsx.expanduser().resolve()
        if args.output_xlsx is not None
        else run_dir / "relatorio_reuniao_da_dg_tl.xlsx"
    )
    out_md = (
        args.output_md.expanduser().resolve()
        if args.output_md is not None
        else run_dir / "resumo_reuniao.md"
    )

    audit = export_report(run_dir=run_dir, output_xlsx=out_xlsx, output_md=out_md)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"\n[OK] Planilha Excel gerada em: {out_xlsx}")
    print(f"[OK] Resumo Markdown gerado em: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

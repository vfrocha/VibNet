#!/usr/bin/env python3
"""
Report Exporter for the Definitive TabVibNet `paper_v2_all6_smote` Protocol
(`scripts/export_paper_v2_report.py`).

Reads `paper_v2_summary.csv`, `pretrain/COMPLETED.json`, and all `metrics.json`
artifacts under `dg/jobs/`, `da/jobs/`, and `tl/jobs/` to generate:
  1. Formatted Excel workbook (`<run-dir>/relatorio_paper_v2_all6_smote.xlsx`) with
     6 tabs:
       - `Resumo_Executivo`
       - `TL_LOCO`
       - `DA_SSDA_10_90`
       - `DG_8Classes`
       - `Todas_Metricas`
       - `Dados_Brutos`
  2. Markdown protocol & results summary (`<run-dir>/resumo_paper_v2.md`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

from src.experiments.run_paper_v2_all6_smote import consolidate_paper_v2_summary
from src.vibnet.evaluation.paper_v2_protocol import (
    DG_DA_TARGETS,
    TL_ALL_TARGETS,
)

DEFAULT_RUN_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10")

TL_MODEL_ORDER: Tuple[str, ...] = (
    "TabNet_TL_FullFineTuning",
    "TabNet_Scratch_VibData",
    "RandomForest_VibData",
    "SVM_VibData",
    "LightGBM_VibData",
)

BASELINE_MODELS: Tuple[str, ...] = (
    "TabNet_Scratch_VibData",
    "RandomForest_VibData",
    "SVM_VibData",
    "LightGBM_VibData",
)

CAP_JUSTIFICATION_TEXT = (
    "cap = 1.000 janelas por base (total = 6.000 janelas no pool All6_SMOTE): "
    "balanceia contribuição uniforme (16,67%) entre as 6 fontes heterogêneas de "
    "1,0 s no TabNetPretrainer sem dominância do IMS (3.972 janelas nativas -> "
    "subamostragem estratificada para 1.000) nem síntese excessiva via SMOTE nas "
    "fontes menores (ex.: MFPT = 78 -> oversampling moderado; Electric_Motor "
    "contém classe minoritária com 4 janelas permitindo SMOTE seguro k_neighbors=3)."
)

# Visual styles matching project conventions
HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=10, color="1F1F1F")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1F1F1F")
GREEN_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
GREEN_FONT = Font(name="Calibri", size=10, bold=True, color="274E13")
RED_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
RED_FONT = Font(name="Calibri", size=10, bold=True, color="9C0006")
MUTED_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
SECTION_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1F4E78")
FOOTNOTE_FILL = PatternFill(start_color="FFF9E6", end_color="FFF9E6", fill_type="solid")
FOOTNOTE_FONT = Font(name="Calibri", size=9, italic=True, color="404040")
THIN_SIDE = Side(style="thin", color="D9D9D9")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        out = float(val)
        return None if (math.isnan(out) or math.isinf(out)) else out
    except (TypeError, ValueError):
        return None


def _fmt_ms(mean_val: Optional[float], std_val: Optional[float], decimals: int = 4) -> str:
    m = _safe_float(mean_val)
    s = _safe_float(std_val)
    if m is None:
        return "N/A"
    if s is None:
        return f"{m:.{decimals}f}"
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def _auto_fit_columns(ws: Any, min_width: int = 10, max_width: int = 56) -> None:
    for col_cells in ws.columns:
        col_letter = get_column_letter(col_cells[0].column)
        best = min_width
        for cell in col_cells:
            val = "" if cell.value is None else str(cell.value)
            longest_line = max((len(line) for line in val.splitlines()), default=0)
            best = max(best, longest_line + 3)
        ws.column_dimensions[col_letter].width = min(best, max_width)


def _style_table_header(ws: Any, row_idx: int, col_count: int) -> None:
    for c in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = CELL_BORDER


def _style_body_cell(cell: Any, bold: bool = False, align: str = "center") -> None:
    cell.font = BOLD_FONT if bold else BODY_FONT
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=False)
    cell.border = CELL_BORDER


def load_paper_v2_artifacts(run_dir: Path) -> Dict[str, Any]:
    """
    Load `paper_v2_summary.csv` (regenerating it if missing), `pretrain/COMPLETED.json`,
    and every `metrics.json` under `dg/jobs/`, `da/jobs/`, `tl/jobs/`.
    """
    csv_path = run_dir / "paper_v2_summary.csv"
    if not csv_path.is_file():
        consolidate_paper_v2_summary(run_dir)

    df_summary = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()

    pretrain_path = run_dir / "pretrain" / "COMPLETED.json"
    pretrain_info: Dict[str, Any] = (
        json.loads(pretrain_path.read_text(encoding="utf-8"))
        if pretrain_path.is_file()
        else {}
    )

    metadata_path = run_dir / "run_metadata_paper_v2.json"
    metadata_info: Dict[str, Any] = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )

    dg_metrics: List[Dict[str, Any]] = []
    for p in sorted((run_dir / "dg" / "jobs").glob("*/metrics.json")):
        dg_metrics.append(json.loads(p.read_text(encoding="utf-8")))

    da_metrics: List[Dict[str, Any]] = []
    for p in sorted((run_dir / "da" / "jobs").glob("*/metrics.json")):
        da_metrics.append(json.loads(p.read_text(encoding="utf-8")))

    tl_metrics: List[Dict[str, Any]] = []
    tl_baseline_metrics: List[Dict[str, Any]] = []
    for p in sorted((run_dir / "tl" / "jobs").glob("*/metrics.json")):
        payload = json.loads(p.read_text(encoding="utf-8"))
        if payload.get("protocol") == "TL":
            tl_metrics.append(payload)
        elif payload.get("protocol") == "TL_BASELINES":
            tl_baseline_metrics.append(payload)

    return {
        "df_summary": df_summary,
        "pretrain": pretrain_info,
        "metadata": metadata_info,
        "dg_metrics": dg_metrics,
        "da_metrics": da_metrics,
        "tl_metrics": tl_metrics,
        "tl_baseline_metrics": tl_baseline_metrics,
    }


def _build_raw_rows(artifacts: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Flatten job summaries and individual LOCO fold metrics for `Dados_Brutos`."""
    rows: List[Dict[str, Any]] = []

    def _add_fold_records(
        protocol: str,
        model: str,
        target: str,
        job_id: str,
        seed: Any,
        folds: Sequence[Mapping[str, Any]],
        extra_fn=None,
    ) -> None:
        for idx, f in enumerate(folds):
            row = {
                "row_level": "fold",
                "job_id": job_id,
                "protocol": protocol,
                "model": model,
                "target": target,
                "seed": seed,
                "fold_id": f.get("fold_id") or f.get("test_condition") or f"fold_{idx}",
                "n_train_or_adapt": f.get("n_train") or f.get("n_adapt_10pct"),
                "n_test": f.get("n_test") or f.get("n_test_90pct") or f.get("n_samples"),
                "macro_f1": _safe_float(f.get("macro_f1")),
                "accuracy": _safe_float(f.get("accuracy")),
                "balanced_accuracy": _safe_float(f.get("balanced_accuracy")),
                "roc_auc_ovr": _safe_float(f.get("roc_auc_ovr")),
                "pseudo_label_accuracy": None,
                "pseudo_label_macro_f1": None,
                "out_of_target_rate": _safe_float(f.get("out_of_target_rate")),
                "rms_ref": _safe_float(f.get("rms_ref")),
                "elapsed_seconds": None,
            }
            if extra_fn is not None:
                extra_fn(row, idx, f)
            rows.append(row)

    for dg in artifacts["dg_metrics"]:
        s = dg.get("summary", {})
        rows.append(
            {
                "row_level": "job_summary",
                "job_id": dg.get("job_id"),
                "protocol": "DG_8Classes",
                "model": "TabNet_DG_ZeroShot",
                "target": dg.get("target"),
                "seed": dg.get("seed"),
                "fold_id": "MEAN_OVER_FOLDS",
                "n_train_or_adapt": None,
                "n_test": None,
                "macro_f1": _safe_float(s.get("macro_f1_mean")),
                "accuracy": _safe_float(s.get("accuracy_mean")),
                "balanced_accuracy": _safe_float(s.get("balanced_accuracy_mean")),
                "roc_auc_ovr": _safe_float(s.get("roc_auc_ovr_mean")),
                "pseudo_label_accuracy": None,
                "pseudo_label_macro_f1": None,
                "out_of_target_rate": _safe_float(s.get("out_of_target_rate_mean")),
                "rms_ref": _safe_float(dg.get("rms_ref_arithmetic_mean")),
                "elapsed_seconds": _safe_float(dg.get("elapsed_seconds")),
            }
        )
        _add_fold_records(
            protocol="DG_8Classes",
            model="TabNet_DG_ZeroShot",
            target=str(dg.get("target")),
            job_id=str(dg.get("job_id")),
            seed=dg.get("seed"),
            folds=dg.get("per_fold", []),
        )

    for da in artifacts["da_metrics"]:
        s = da.get("summary", {})
        pl = da.get("pseudo_label_audit", {})
        pl_folds = pl.get("per_fold", [])
        rows.append(
            {
                "row_level": "job_summary",
                "job_id": da.get("job_id"),
                "protocol": "DA_SSDA_10_90",
                "model": "TabNet_SSDA_Euclidean_FT",
                "target": da.get("target"),
                "seed": da.get("seed"),
                "fold_id": "MEAN_OVER_FOLDS",
                "n_train_or_adapt": None,
                "n_test": None,
                "macro_f1": _safe_float(s.get("macro_f1_mean")),
                "accuracy": _safe_float(s.get("accuracy_mean")),
                "balanced_accuracy": _safe_float(s.get("balanced_accuracy_mean")),
                "roc_auc_ovr": _safe_float(s.get("roc_auc_ovr_mean")),
                "pseudo_label_accuracy": _safe_float(pl.get("accuracy_mean")),
                "pseudo_label_macro_f1": _safe_float(pl.get("macro_f1_mean")),
                "out_of_target_rate": None,
                "rms_ref": None,
                "elapsed_seconds": _safe_float(da.get("elapsed_seconds")),
            }
        )

        def _attach_pl(row: Dict[str, Any], idx: int, _f: Mapping[str, Any]) -> None:
            if idx < len(pl_folds):
                row["pseudo_label_accuracy"] = _safe_float(
                    pl_folds[idx].get("pseudo_label_accuracy", pl_folds[idx].get("accuracy"))
                )
                row["pseudo_label_macro_f1"] = _safe_float(
                    pl_folds[idx].get("pseudo_label_macro_f1", pl_folds[idx].get("macro_f1"))
                )

        _add_fold_records(
            protocol="DA_SSDA_10_90",
            model="TabNet_SSDA_Euclidean_FT",
            target=str(da.get("target")),
            job_id=str(da.get("job_id")),
            seed=da.get("seed"),
            folds=da.get("per_fold", []),
            extra_fn=_attach_pl,
        )

    for tl in artifacts["tl_metrics"]:
        s = tl.get("summary", {})
        rows.append(
            {
                "row_level": "job_summary",
                "job_id": tl.get("job_id"),
                "protocol": "TL_LOCO",
                "model": tl.get("model_name", "TabNet_TL_FullFineTuning"),
                "target": tl.get("target"),
                "seed": tl.get("seed"),
                "fold_id": "MEAN_OVER_FOLDS",
                "n_train_or_adapt": None,
                "n_test": None,
                "macro_f1": _safe_float(s.get("macro_f1_mean")),
                "accuracy": _safe_float(s.get("accuracy_mean")),
                "balanced_accuracy": _safe_float(s.get("balanced_accuracy_mean")),
                "roc_auc_ovr": _safe_float(s.get("roc_auc_ovr_mean")),
                "pseudo_label_accuracy": None,
                "pseudo_label_macro_f1": None,
                "out_of_target_rate": None,
                "rms_ref": None,
                "elapsed_seconds": _safe_float(tl.get("elapsed_seconds")),
            }
        )
        _add_fold_records(
            protocol="TL_LOCO",
            model=str(tl.get("model_name", "TabNet_TL_FullFineTuning")),
            target=str(tl.get("target")),
            job_id=str(tl.get("job_id")),
            seed=tl.get("seed"),
            folds=tl.get("per_fold", []),
        )

    for b in artifacts["tl_baseline_metrics"]:
        models_map = b.get("models", {})
        for m_name, m_data in models_map.items():
            s = m_data.get("summary", {})
            rows.append(
                {
                    "row_level": "job_summary",
                    "job_id": f"{b.get('job_id')}__{m_name}",
                    "protocol": "TL_LOCO_BASELINE_VIBDATA",
                    "model": m_name,
                    "target": b.get("target"),
                    "seed": b.get("seed"),
                    "fold_id": "MEAN_OVER_FOLDS",
                    "n_train_or_adapt": None,
                    "n_test": None,
                    "macro_f1": _safe_float(s.get("macro_f1_mean")),
                    "accuracy": _safe_float(s.get("accuracy_mean")),
                    "balanced_accuracy": _safe_float(s.get("balanced_accuracy_mean")),
                    "roc_auc_ovr": _safe_float(s.get("roc_auc_ovr_mean")),
                    "pseudo_label_accuracy": None,
                    "pseudo_label_macro_f1": None,
                    "out_of_target_rate": None,
                    "rms_ref": None,
                    "elapsed_seconds": _safe_float(b.get("elapsed_seconds")),
                }
            )
            _add_fold_records(
                protocol="TL_LOCO_BASELINE_VIBDATA",
                model=m_name,
                target=str(b.get("target")),
                job_id=f"{b.get('job_id')}__{m_name}",
                seed=b.get("seed"),
                folds=m_data.get("per_fold", []),
            )

    return rows


def _write_resumo_executivo(ws: Any, artifacts: Mapping[str, Any]) -> None:
    ws.title = "Resumo_Executivo"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "TabVibNet — Relatório Consolidado do Protocolo paper_v2_all6_smote"
    ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="1F4E78")

    pre = artifacts["pretrain"]
    df_sum = artifacts["df_summary"]

    meta_rows = [
        ("Experimento", "paper_v2_all6_smote (1 round, seed=42)"),
        ("Pool de Pré-Treino", f"All6_SMOTE — total={pre.get('total_pretrain_windows', 'N/A')} janelas (dim={pre.get('input_dim', 141)})"),
        ("Justificativa do cap=1.000", CAP_JUSTIFICATION_TEXT),
        ("Conversão de Unidades Físicas", "Nenhuma (g -> m/s^2 estritamente proibida)"),
        ("Ordem no Sinal", "1) Detrend linear -> 2) Normalização RMS a partir da referência detrended"),
        ("Ordem Tabular", "1) StandardScaler (fit apenas em reais de treino) -> 2) SMOTE intra-dataset"),
        ("DA (SSDA 10/90)", "10% rotulados por aquisição (min=1/classe; PU SHA-256) + distância Euclidiana pura 16-d + PyTorch Full FT (5 classes)"),
        ("DG (8 Classes)", "Zero-shot com cabeça de 8 classes (HUST+UORED+MFPT -> CWRU_12k, CWRU_48k, PU) e RMS aritmético"),
        ("TL (LOCO Nativo)", "Full Fine-Tuning em 5 alvos nativos + 4 baselines VibData sem RMS extra"),
        ("Jobs Consolidados (linhas CSV)", int(len(df_sum)) if not df_sum.empty else 0),
    ]

    row_idx = 3
    for label, value in meta_rows:
        c1 = ws.cell(row=row_idx, column=1, value=label)
        c2 = ws.cell(row=row_idx, column=2, value=value)
        c1.fill = SECTION_FILL
        c1.font = SECTION_FONT
        c1.border = CELL_BORDER
        c2.font = BODY_FONT
        c2.border = CELL_BORDER
        c2.alignment = Alignment(wrap_text=True, vertical="center")
        row_idx += 1

    row_idx += 1
    ws.cell(row=row_idx, column=1, value="Auditoria do Pré-Treinamento All6_SMOTE").font = SECTION_FONT
    row_idx += 1
    pre_headers = [
        "Fonte",
        "Janelas Reais (Train)",
        "Janelas Após SMOTE/Cap",
        "SMOTE Aplicado?",
        "k_neighbors",
        "RMS_ref (detrended)",
    ]
    for col_i, h in enumerate(pre_headers, start=1):
        ws.cell(row=row_idx, column=col_i, value=h)
    _style_table_header(ws, row_idx, len(pre_headers))
    row_idx += 1

    smote_audit = pre.get("smote_audit", {})
    rms_refs = pre.get("rms_refs", {})
    sources_list = list(pre.get("sources", [])) or sorted(smote_audit.keys())
    for src in sources_list:
        sa = smote_audit.get(src, {})
        vals = [
            src,
            sa.get("n_real", "N/A"),
            sa.get("n_after", "N/A"),
            "Sim" if sa.get("applied") else "Não",
            sa.get("k_neighbors") if sa.get("k_neighbors") is not None else "-",
            round(float(rms_refs[src]), 6) if src in rms_refs else "N/A",
        ]
        for col_i, val in enumerate(vals, start=1):
            cell = ws.cell(row=row_idx, column=col_i, value=val)
            _style_body_cell(cell, bold=(col_i == 1), align="left" if col_i == 1 else "center")
        row_idx += 1

    row_idx += 1
    ws.cell(row=row_idx, column=1, value="Resumo Macro-F1 por Protocolo e Modelo").font = SECTION_FONT
    row_idx += 1
    sum_headers = ["Protocolo", "Modelo", "Alvos Avaliados", "Macro-F1 Médio Global", "Accuracy Médio Global"]
    for col_i, h in enumerate(sum_headers, start=1):
        ws.cell(row=row_idx, column=col_i, value=h)
    _style_table_header(ws, row_idx, len(sum_headers))
    row_idx += 1

    if not df_sum.empty:
        grouped = df_sum.groupby(["protocol", "model"], sort=False, dropna=False)
        for (proto, model), sub in grouped:
            f1_mean = _safe_float(sub["macro_f1_mean"].mean())
            acc_mean = _safe_float(sub["accuracy_mean"].mean())
            vals = [
                str(proto),
                str(model),
                int(sub["target"].nunique()),
                round(f1_mean, 4) if f1_mean is not None else "N/A",
                round(acc_mean, 4) if acc_mean is not None else "N/A",
            ]
            for col_i, val in enumerate(vals, start=1):
                cell = ws.cell(row=row_idx, column=col_i, value=val)
                _style_body_cell(cell, bold=(col_i in (1, 2)), align="left" if col_i <= 2 else "center")
            row_idx += 1

    _auto_fit_columns(ws, max_width=70)


def _write_tl_loco_sheet(ws: Any, artifacts: Mapping[str, Any]) -> None:
    ws.title = "TL_LOCO"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "TL LOCO (Classes Nativas) — TabNet Full Fine-Tuning vs 4 Baselines VibData"
    ws["A1"].font = Font(name="Calibri", size=13, bold=True, color="1F4E78")

    headers = [
        "Alvo",
        "Folds",
        "TabNet_TL_FullFineTuning (Macro-F1)",
        "TabNet_Scratch_VibData (Macro-F1)",
        "RandomForest_VibData (Macro-F1)",
        "SVM_VibData (Macro-F1)",
        "LightGBM_VibData (Macro-F1)",
        "Transfer_Gap_pp (FT - Scratch)",
        "Diff_Best_VibData_pp",
    ]
    for c_idx, h in enumerate(headers, start=1):
        ws.cell(row=3, column=c_idx, value=h)
    _style_table_header(ws, 3, len(headers))

    tl_by_tgt = {str(d["target"]): d for d in artifacts["tl_metrics"]}
    base_by_tgt = {str(d["target"]): d for d in artifacts["tl_baseline_metrics"]}

    ordered_targets = [t for t in TL_ALL_TARGETS if t in tl_by_tgt or t in base_by_tgt]
    for extra_t in sorted(set(tl_by_tgt.keys()) | set(base_by_tgt.keys())):
        if extra_t not in ordered_targets:
            ordered_targets.append(extra_t)

    r_idx = 4
    for tgt in ordered_targets:
        tl_d = tl_by_tgt.get(tgt, {})
        b_d = base_by_tgt.get(tgt, {}).get("models", {})

        tl_sum = tl_d.get("summary", {})
        n_folds = tl_sum.get("n_folds") or (
            b_d.get("RandomForest_VibData", {}).get("summary", {}).get("n_folds", "N/A")
        )
        ft_f1 = _safe_float(tl_sum.get("macro_f1_mean"))

        scratch_sum = b_d.get("TabNet_Scratch_VibData", {}).get("summary", {})
        rf_sum = b_d.get("RandomForest_VibData", {}).get("summary", {})
        svm_sum = b_d.get("SVM_VibData", {}).get("summary", {})
        lgb_sum = b_d.get("LightGBM_VibData", {}).get("summary", {})

        scratch_f1 = _safe_float(scratch_sum.get("macro_f1_mean"))
        base_f1s = [
            _safe_float(b_d.get(m, {}).get("summary", {}).get("macro_f1_mean"))
            for m in BASELINE_MODELS
        ]
        valid_base_f1s = [v for v in base_f1s if v is not None]

        gap_pp = (
            round((ft_f1 - scratch_f1) * 100.0, 2)
            if (ft_f1 is not None and scratch_f1 is not None)
            else None
        )
        best_diff_pp = (
            round((ft_f1 - max(valid_base_f1s)) * 100.0, 2)
            if (ft_f1 is not None and valid_base_f1s)
            else None
        )

        row_vals = [
            tgt,
            n_folds,
            _fmt_ms(tl_sum.get("macro_f1_mean"), tl_sum.get("macro_f1_std")),
            _fmt_ms(scratch_sum.get("macro_f1_mean"), scratch_sum.get("macro_f1_std")),
            _fmt_ms(rf_sum.get("macro_f1_mean"), rf_sum.get("macro_f1_std")),
            _fmt_ms(svm_sum.get("macro_f1_mean"), svm_sum.get("macro_f1_std")),
            _fmt_ms(lgb_sum.get("macro_f1_mean"), lgb_sum.get("macro_f1_std")),
            gap_pp if gap_pp is not None else "N/A",
            best_diff_pp if best_diff_pp is not None else "N/A",
        ]
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            _style_body_cell(cell, bold=(c_idx in (1, 3)), align="left" if c_idx == 1 else "center")
            if c_idx in (8, 9) and isinstance(val, (int, float)):
                if val >= 0:
                    cell.fill = GREEN_FILL
                    cell.font = GREEN_FONT
                else:
                    cell.fill = RED_FILL
                    cell.font = RED_FONT
        r_idx += 1

    note_row = r_idx + 1
    ws.cell(
        row=note_row,
        column=1,
        value="Nota: Baselines VibData (Scratch, RF, SVM, LightGBM) utilizam estritamente janelas detrended padrão do VibData sem normalização RMS adicional do VibNet.",
    ).font = FOOTNOTE_FONT
    ws.freeze_panes = "A4"
    _auto_fit_columns(ws)


def _write_da_ssda_sheet(ws: Any, artifacts: Mapping[str, Any]) -> None:
    ws.title = "DA_SSDA_10_90"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "DA SSDA 10/90 (5 Classes, Distância Euclidiana Pura 16-d + PyTorch Full FT)"
    ws["A1"].font = Font(name="Calibri", size=13, bold=True, color="1F4E78")

    headers = [
        "Alvo",
        "Agrupamento LOCO",
        "Folds",
        "Macro-F1 (90% Teste)",
        "Accuracy (90% Teste)",
        "Balanced Accuracy",
        "ROC-AUC OvR",
        "PseudoLabel_Accuracy",
        "PseudoLabel_Macro_F1",
    ]
    for c_idx, h in enumerate(headers, start=1):
        ws.cell(row=3, column=c_idx, value=h)
    _style_table_header(ws, 3, len(headers))

    da_by_tgt = {str(d["target"]): d for d in artifacts["da_metrics"]}
    ordered_targets = [t for t in DG_DA_TARGETS if t in da_by_tgt] + [
        t for t in sorted(da_by_tgt.keys()) if t not in DG_DA_TARGETS
    ]

    r_idx = 4
    for tgt in ordered_targets:
        d = da_by_tgt[tgt]
        s = d.get("summary", {})
        pl = d.get("pseudo_label_audit", {})
        vals = [
            tgt,
            d.get("loco_grouping_mode", "N/A"),
            s.get("n_folds", "N/A"),
            _fmt_ms(s.get("macro_f1_mean"), s.get("macro_f1_std")),
            _fmt_ms(s.get("accuracy_mean"), s.get("accuracy_std")),
            _fmt_ms(s.get("balanced_accuracy_mean"), s.get("balanced_accuracy_std")),
            _fmt_ms(s.get("roc_auc_ovr_mean"), s.get("roc_auc_ovr_std")),
            _fmt_ms(pl.get("accuracy_mean"), pl.get("accuracy_std")),
            _fmt_ms(pl.get("macro_f1_mean"), pl.get("macro_f1_std")),
        ]
        for c_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            _style_body_cell(cell, bold=(c_idx in (1, 4)), align="left" if c_idx <= 2 else "center")
        r_idx += 1

    ws.freeze_panes = "A4"
    _auto_fit_columns(ws)


def _write_dg_sheet(ws: Any, artifacts: Mapping[str, Any]) -> None:
    ws.title = "DG_8Classes"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "DG Zero-Shot (8 Classes, Cabeça HUST+UORED+MFPT, RMS Aritmético)"
    ws["A1"].font = Font(name="Calibri", size=13, bold=True, color="1F4E78")

    headers = [
        "Alvo",
        "Agrupamento LOCO",
        "Folds",
        "Macro-F1",
        "Accuracy",
        "Balanced Accuracy",
        "ROC-AUC OvR",
        "Out_of_Target_Rate",
        "RMS_ref (Aritmético)",
    ]
    for c_idx, h in enumerate(headers, start=1):
        ws.cell(row=3, column=c_idx, value=h)
    _style_table_header(ws, 3, len(headers))

    dg_by_tgt = {str(d["target"]): d for d in artifacts["dg_metrics"]}
    ordered_targets = [t for t in DG_DA_TARGETS if t in dg_by_tgt] + [
        t for t in sorted(dg_by_tgt.keys()) if t not in DG_DA_TARGETS
    ]

    r_idx = 4
    for tgt in ordered_targets:
        d = dg_by_tgt[tgt]
        s = d.get("summary", {})
        rms_val = _safe_float(d.get("rms_ref_arithmetic_mean"))
        vals = [
            tgt,
            d.get("loco_grouping_mode", "N/A"),
            s.get("n_folds", "N/A"),
            _fmt_ms(s.get("macro_f1_mean"), s.get("macro_f1_std")),
            _fmt_ms(s.get("accuracy_mean"), s.get("accuracy_std")),
            _fmt_ms(s.get("balanced_accuracy_mean"), s.get("balanced_accuracy_std")),
            _fmt_ms(s.get("roc_auc_ovr_mean"), s.get("roc_auc_ovr_std")),
            _fmt_ms(s.get("out_of_target_rate_mean"), s.get("out_of_target_rate_std")),
            round(rms_val, 6) if rms_val is not None else "N/A",
        ]
        for c_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            _style_body_cell(cell, bold=(c_idx in (1, 4)), align="left" if c_idx <= 2 else "center")
        r_idx += 1

    ws.freeze_panes = "A4"
    _auto_fit_columns(ws)


def _write_todas_metricas_sheet(ws: Any, artifacts: Mapping[str, Any]) -> None:
    ws.title = "Todas_Metricas"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Todas as Métricas Consolidadas (Média ± Desvio Padrão entre Folds + Colunas Numéricas)"
    ws["A1"].font = Font(name="Calibri", size=13, bold=True, color="1F4E78")

    headers = [
        "Protocolo",
        "Modelo",
        "Alvo",
        "Folds",
        "Macro-F1 (mean ± std)",
        "Accuracy (mean ± std)",
        "Balanced Accuracy (mean ± std)",
        "ROC-AUC OvR (mean ± std)",
        "macro_f1_mean",
        "macro_f1_std",
        "accuracy_mean",
        "accuracy_std",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "roc_auc_ovr_mean",
        "roc_auc_ovr_std",
    ]
    for c_idx, h in enumerate(headers, start=1):
        ws.cell(row=3, column=c_idx, value=h)
    _style_table_header(ws, 3, len(headers))

    df_sum = artifacts["df_summary"]
    r_idx = 4
    if not df_sum.empty:
        for _, row in df_sum.iterrows():
            vals = [
                row.get("protocol"),
                row.get("model"),
                row.get("target"),
                row.get("n_folds"),
                _fmt_ms(row.get("macro_f1_mean"), row.get("macro_f1_std")),
                _fmt_ms(row.get("accuracy_mean"), row.get("accuracy_std")),
                _fmt_ms(row.get("balanced_accuracy_mean"), row.get("balanced_accuracy_std")),
                _fmt_ms(row.get("roc_auc_ovr_mean"), row.get("roc_auc_ovr_std")),
                _safe_float(row.get("macro_f1_mean")),
                _safe_float(row.get("macro_f1_std")),
                _safe_float(row.get("accuracy_mean")),
                _safe_float(row.get("accuracy_std")),
                _safe_float(row.get("balanced_accuracy_mean")),
                _safe_float(row.get("balanced_accuracy_std")),
                _safe_float(row.get("roc_auc_ovr_mean")),
                _safe_float(row.get("roc_auc_ovr_std")),
            ]
            for c_idx, val in enumerate(vals, start=1):
                cell = ws.cell(row=r_idx, column=c_idx, value=val)
                _style_body_cell(cell, bold=(c_idx in (1, 2, 3)), align="left" if c_idx <= 3 else "center")
            r_idx += 1

    ws.freeze_panes = "A4"
    _auto_fit_columns(ws)


def _write_dados_brutos_sheet(ws: Any, raw_rows: Sequence[Mapping[str, Any]]) -> None:
    ws.title = "Dados_Brutos"
    ws.views.sheetView[0].showGridLines = True

    columns = [
        "row_level",
        "job_id",
        "protocol",
        "model",
        "target",
        "seed",
        "fold_id",
        "n_train_or_adapt",
        "n_test",
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "roc_auc_ovr",
        "pseudo_label_accuracy",
        "pseudo_label_macro_f1",
        "out_of_target_rate",
        "rms_ref",
        "elapsed_seconds",
    ]
    for c_idx, h in enumerate(columns, start=1):
        ws.cell(row=1, column=c_idx, value=h)
    _style_table_header(ws, 1, len(columns))

    for r_idx, row in enumerate(raw_rows, start=2):
        is_summary = row.get("row_level") == "job_summary"
        for c_idx, col_name in enumerate(columns, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=row.get(col_name))
            _style_body_cell(cell, bold=is_summary, align="left" if c_idx <= 7 else "center")
            if is_summary:
                cell.fill = MUTED_FILL

    last_row = max(1, len(raw_rows) + 1)
    last_col_letter = get_column_letter(len(columns))
    ws.auto_filter.ref = f"A1:{last_col_letter}{last_row}"
    ws.freeze_panes = "A2"
    _auto_fit_columns(ws)


def _render_markdown_summary(artifacts: Mapping[str, Any], run_dir: Path) -> str:
    pre = artifacts["pretrain"]
    lines: List[str] = [
        "# Resumo — TabVibNet (`paper_v2_all6_smote`)",
        "",
        f"- **Diretório:** `{run_dir}`",
        "- **Seed / Rounds:** `seed=42`, `1 round`",
        f"- **Pool de Pré-Treino:** `All6_SMOTE` ({pre.get('total_pretrain_windows', 'N/A')} janelas, `141` features)",
        "- **Conversão de Unidades Físicas:** `False` (nenhuma conversão `g -> m/s^2`)",
        "- **Ordem no Sinal:** `(1) Detrend linear -> (2) RMS_ref do sinal detrended`",
        "- **Ordem Tabular:** `(1) StandardScaler (fit apenas reais de treino) -> (2) SMOTE intra-dataset`",
        "",
        "## Justificativa do `cap = 1.000`",
        "",
        CAP_JUSTIFICATION_TEXT,
        "",
    ]

    if artifacts["dg_metrics"]:
        lines.extend(
            [
                "## DG Zero-Shot (8 Classes)",
                "",
                "| Alvo | Folds | Macro-F1 | Accuracy | Out-of-Target Rate |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for d in artifacts["dg_metrics"]:
            s = d.get("summary", {})
            lines.append(
                f"| {d['target']} | {s.get('n_folds', 'N/A')} | "
                f"{_fmt_ms(s.get('macro_f1_mean'), s.get('macro_f1_std'))} | "
                f"{_fmt_ms(s.get('accuracy_mean'), s.get('accuracy_std'))} | "
                f"{_fmt_ms(s.get('out_of_target_rate_mean'), s.get('out_of_target_rate_std'))} |"
            )
        lines.append("")

    if artifacts["da_metrics"]:
        lines.extend(
            [
                "## DA SSDA 10/90 (5 Classes, Euclidiana Pura 16-d + PyTorch Full FT)",
                "",
                "| Alvo | Folds | Macro-F1 (90% Teste) | Accuracy (90% Teste) | Pseudo-Label Acc | Pseudo-Label Macro-F1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for d in artifacts["da_metrics"]:
            s = d.get("summary", {})
            pl = d.get("pseudo_label_audit", {})
            lines.append(
                f"| {d['target']} | {s.get('n_folds', 'N/A')} | "
                f"{_fmt_ms(s.get('macro_f1_mean'), s.get('macro_f1_std'))} | "
                f"{_fmt_ms(s.get('accuracy_mean'), s.get('accuracy_std'))} | "
                f"{_fmt_ms(pl.get('accuracy_mean'), pl.get('accuracy_std'))} | "
                f"{_fmt_ms(pl.get('macro_f1_mean'), pl.get('macro_f1_std'))} |"
            )
        lines.append("")

    if artifacts["tl_metrics"] or artifacts["tl_baseline_metrics"]:
        lines.extend(
            [
                "## TL LOCO — TabNet Full Fine-Tuning vs Baselines VibData",
                "",
                "| Alvo | TabNet Full FT | TabNet Scratch (VibData) | RandomForest (VibData) | SVM (VibData) | LightGBM (VibData) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        tl_by_tgt = {str(d["target"]): d for d in artifacts["tl_metrics"]}
        base_by_tgt = {str(d["target"]): d for d in artifacts["tl_baseline_metrics"]}
        targets = [t for t in TL_ALL_TARGETS if t in tl_by_tgt or t in base_by_tgt]
        for tgt in targets:
            tl_s = tl_by_tgt.get(tgt, {}).get("summary", {})
            bm = base_by_tgt.get(tgt, {}).get("models", {})
            lines.append(
                f"| {tgt} | "
                f"{_fmt_ms(tl_s.get('macro_f1_mean'), tl_s.get('macro_f1_std'))} | "
                f"{_fmt_ms(bm.get('TabNet_Scratch_VibData', {}).get('summary', {}).get('macro_f1_mean'), bm.get('TabNet_Scratch_VibData', {}).get('summary', {}).get('macro_f1_std'))} | "
                f"{_fmt_ms(bm.get('RandomForest_VibData', {}).get('summary', {}).get('macro_f1_mean'), bm.get('RandomForest_VibData', {}).get('summary', {}).get('macro_f1_std'))} | "
                f"{_fmt_ms(bm.get('SVM_VibData', {}).get('summary', {}).get('macro_f1_mean'), bm.get('SVM_VibData', {}).get('summary', {}).get('macro_f1_std'))} | "
                f"{_fmt_ms(bm.get('LightGBM_VibData', {}).get('summary', {}).get('macro_f1_mean'), bm.get('LightGBM_VibData', {}).get('summary', {}).get('macro_f1_std'))} |"
            )
        lines.append("")

    return "\n".join(lines)


def export_paper_v2_report(
    run_dir: Path,
    out_xlsx: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Generate `<run_dir>/relatorio_paper_v2_all6_smote.xlsx` and `<run_dir>/resumo_paper_v2.md`.
    """
    artifacts = load_paper_v2_artifacts(run_dir)
    raw_rows = _build_raw_rows(artifacts)

    wb = openpyxl.Workbook()
    ws_exec = wb.active
    _write_resumo_executivo(ws_exec, artifacts)
    _write_tl_loco_sheet(wb.create_sheet(), artifacts)
    _write_da_ssda_sheet(wb.create_sheet(), artifacts)
    _write_dg_sheet(wb.create_sheet(), artifacts)
    _write_todas_metricas_sheet(wb.create_sheet(), artifacts)
    _write_dados_brutos_sheet(wb.create_sheet(), raw_rows)

    xlsx_path = out_xlsx if out_xlsx is not None else (run_dir / "relatorio_paper_v2_all6_smote.xlsx")
    md_path = out_md if out_md is not None else (run_dir / "resumo_paper_v2.md")
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    wb.save(str(xlsx_path))
    md_path.write_text(_render_markdown_summary(artifacts, run_dir), encoding="utf-8")
    return xlsx_path, md_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Excel & Markdown report for a completed paper_v2_all6_smote run."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Path to the run directory.",
    )
    parser.add_argument(
        "--out-xlsx",
        type=Path,
        default=None,
        help="Optional explicit output path for the .xlsx workbook.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional explicit output path for the .md summary.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir if args.run_dir.is_absolute() else (PROJECT_ROOT / args.run_dir)
    xlsx_path, md_path = export_paper_v2_report(
        run_dir=run_dir,
        out_xlsx=args.out_xlsx,
        out_md=args.out_md,
    )
    print(f"Planilha gerada: {xlsx_path}")
    print(f"Resumo MD gerado: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

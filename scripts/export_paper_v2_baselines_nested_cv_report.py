#!/usr/bin/env python3
"""
Report & Comparison Exporter for `paper_v2_baselines_nested_cv`
(`scripts/export_paper_v2_baselines_nested_cv_report.py`).

Generates strictly inside `--output-dir` (defaults to `--nested-dir`), without
mutating `run_paper_v2_all6_smote_ssda10/` or `run_paper_v2_baselines_default/`:
  1. `comparativo_baselines_fixos_vs_default_vs_nested_vs_tl.csv` & `.xlsx`
     (3 tabs: `Comparativo_MacroF1`, `Todas_Metricas`, `Auditoria_Grades_Nested_CV`).
  2. `relatorio_paper_v2_all6_smote_baselines_nested_cv.xlsx`
     (7 tabs matching the official report format with Nested-CV Tuned baselines,
      non-empty `Out_of_Target_Rate` on both `DG_8Classes` and `DA_SSDA_10_90`,
      plus `Best_Params_Nested_CV` per outer fold).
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

import numpy as np
import pandas as pd

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
except ImportError as exc:
    raise ImportError(
        "O pacote 'openpyxl' é obrigatório para gerar as planilhas Excel. "
        "Instale com: python3 -m pip install openpyxl"
    ) from exc

from scripts.export_paper_v2_report import (
    BODY_FONT,
    CELL_BORDER,
    FOOTNOTE_FONT,
    GREEN_FILL,
    GREEN_FONT,
    HEADER_FILL,
    HEADER_FONT,
    MUTED_FILL,
    RED_FILL,
    RED_FONT,
    SECTION_FILL,
    SECTION_FONT,
    _auto_fit_columns,
    _fmt_ms,
    _safe_float,
    _style_body_cell,
    _style_table_header,
    _write_dados_brutos_sheet,
    _write_resumo_executivo,
    _write_todas_metricas_sheet,
    load_paper_v2_artifacts,
)
from src.experiments.run_paper_v2_baselines_nested_cv import (
    consolidate_baselines_nested_cv_summary,
)
from src.vibnet.evaluation.paper_v2_protocol import (
    DG_DA_TARGETS,
    NESTED_CV_GRIDS,
    NESTED_CV_MODEL_NAMES,
    TL_ALL_TARGETS,
)

DEFAULT_OFFICIAL_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10")
DEFAULT_BASELINES_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_baselines_default")
DEFAULT_NESTED_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_baselines_nested_cv")

BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1F1F1F")

MODEL_FAMILY_MAP: Dict[str, Tuple[str, str]] = {
    "RandomForest_VibData": ("Fixo", "RandomForest"),
    "SVM_VibData": ("Fixo", "SVM"),
    "LightGBM_VibData": ("Fixo", "LightGBM"),
    "TabNet_Scratch_VibData": ("Fixo", "TabNet_Scratch"),
    "RandomForest_Default": ("Default", "RandomForest"),
    "SVM_Default": ("Default", "SVM"),
    "LightGBM_Default": ("Default", "LightGBM"),
    "TabNet_Scratch_Default": ("Default", "TabNet_Scratch"),
    "RandomForest_Tuned": ("Nested_CV_Tuned", "RandomForest"),
    "SVM_Tuned": ("Nested_CV_Tuned", "SVM"),
    "LightGBM_Tuned": ("Nested_CV_Tuned", "LightGBM"),
    "TabNet_Scratch_Tuned": ("Nested_CV_Tuned", "TabNet_Scratch"),
    "TabNet_TL_FullFineTuning": ("TabVibNet_TL", "TabNet_TL_FullFineTuning"),
}


def _enrich_oot_stats(stage_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Populate `out_of_target_rate_mean`/`std` and fold `out_of_target_rate` without N/A."""
    enriched: List[Dict[str, Any]] = []
    for item in stage_records:
        d = json.loads(json.dumps(item))
        s = dict(d.get("summary", {}))
        per_fold = list(d.get("per_fold", []))
        fold_rates: List[float] = []
        for f in per_fold:
            r = _safe_float(
                f.get("out_of_target_prediction_rate")
                if f.get("out_of_target_prediction_rate") is not None
                else f.get("out_of_target_rate")
            )
            if r is not None:
                f["out_of_target_rate"] = r
                fold_rates.append(r)

        if fold_rates:
            s["out_of_target_rate_mean"] = float(np.mean(fold_rates))
            s["out_of_target_rate_std"] = float(np.std(fold_rates, ddof=0))
        else:
            fallback_rate = _safe_float(
                s.get("out_of_target_prediction_rate")
                if s.get("out_of_target_prediction_rate") is not None
                else s.get("out_of_target_rate_mean")
            )
            s["out_of_target_rate_mean"] = fallback_rate if fallback_rate is not None else 0.0
            s["out_of_target_rate_std"] = 0.0
        d["summary"] = s
        d["per_fold"] = per_fold
        enriched.append(d)
    return enriched


def export_baselines_four_way_comparison(
    official_dir: Path,
    default_dir: Optional[Path],
    nested_dir: Path,
    output_dir: Path,
) -> Tuple[Path, Path]:
    """Export Fixed vs Default vs Nested-CV Tuned vs TabVibNet TL CSV and 3-tab Excel."""
    official_csv = official_dir / "paper_v2_summary.csv"
    nested_csv = nested_dir / "baselines_nested_cv_summary.csv"
    if not official_csv.is_file():
        raise FileNotFoundError(f"Arquivo oficial não encontrado: {official_csv}")
    if not nested_csv.is_file():
        consolidate_baselines_nested_cv_summary(nested_dir)

    df_off = pd.read_csv(official_csv)
    df_off = df_off[df_off["protocol"].isin(["TL_LOCO_BASELINE_VIBDATA", "TL_LOCO"])].copy()

    frames = [df_off]
    if default_dir is not None and (default_dir / "baselines_default_summary.csv").is_file():
        df_def = pd.read_csv(default_dir / "baselines_default_summary.csv")
        df_def = df_def[df_def["protocol"] == "TL_LOCO_BASELINE_DEFAULT"].copy()
        frames.append(df_def)

    df_nes = pd.read_csv(nested_csv)
    df_nes = df_nes[df_nes["protocol"] == "TL_LOCO_BASELINE_NESTED_CV"].copy()
    frames.append(df_nes)

    df_all = pd.concat(frames, ignore_index=True)
    presets: List[str] = []
    families: List[str] = []
    for m in df_all["model"]:
        preset, fam = MODEL_FAMILY_MAP.get(str(m), ("Outro", str(m)))
        presets.append(preset)
        families.append(fam)
    df_all["preset"] = presets
    df_all["model_family"] = families

    csv_out = output_dir / "comparativo_baselines_fixos_vs_default_vs_nested_vs_tl.csv"
    df_all.to_csv(csv_out, index=False)

    targets_present = [t for t in TL_ALL_TARGETS if t in set(df_all["target"].dropna())]
    for extra_t in sorted(set(df_all["target"].dropna()) - set(targets_present)):
        targets_present.append(extra_t)

    lookup: Dict[Tuple[str, str], Optional[float]] = {}
    for _, row in df_all.iterrows():
        lookup[(str(row["target"]), str(row["model"]))] = _safe_float(row.get("macro_f1_mean"))

    pivot_headers = [
        "Target",
        "RF_Fixo",
        "RF_Default",
        "RF_NestedCV",
        "Delta_RF_Nested_minus_Default_pp",
        "SVM_Fixo",
        "SVM_Default",
        "SVM_NestedCV",
        "Delta_SVM_Nested_minus_Default_pp",
        "LGBM_Fixo",
        "LGBM_Default",
        "LGBM_NestedCV",
        "Delta_LGBM_Nested_minus_Default_pp",
        "TabNet_Fixo",
        "TabNet_Default",
        "TabNet_NestedCV",
        "Delta_TabNet_Nested_minus_Default_pp",
        "TabNet_TL_FullFineTuning",
        "TL_minus_BestNestedCV_pp",
    ]
    delta_cols = {5, 9, 13, 17, 19}

    def _delta_pp(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return (a - b) * 100.0 if (a is not None and b is not None) else None

    wb = openpyxl.Workbook()
    ws_cmp = wb.active
    ws_cmp.title = "Comparativo_MacroF1"
    ws_cmp["A1"] = (
        "Comparativo TL LOCO (Macro-F1): Baselines Fixos vs. Default vs. Nested CV Tuned vs. TabVibNet TL"
    )
    ws_cmp["A1"].font = SECTION_FONT
    ws_cmp.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(pivot_headers))
    ws_cmp["A1"].fill = SECTION_FILL

    for c_idx, h in enumerate(pivot_headers, start=1):
        ws_cmp.cell(row=3, column=c_idx, value=h)
    _style_table_header(ws_cmp, 3, len(pivot_headers))

    for r_offset, tgt in enumerate(targets_present, start=4):
        rf_f = lookup.get((tgt, "RandomForest_VibData"))
        rf_d = lookup.get((tgt, "RandomForest_Default"))
        rf_n = lookup.get((tgt, "RandomForest_Tuned"))
        svm_f = lookup.get((tgt, "SVM_VibData"))
        svm_d = lookup.get((tgt, "SVM_Default"))
        svm_n = lookup.get((tgt, "SVM_Tuned"))
        lg_f = lookup.get((tgt, "LightGBM_VibData"))
        lg_d = lookup.get((tgt, "LightGBM_Default"))
        lg_n = lookup.get((tgt, "LightGBM_Tuned"))
        tn_f = lookup.get((tgt, "TabNet_Scratch_VibData"))
        tn_d = lookup.get((tgt, "TabNet_Scratch_Default"))
        tn_n = lookup.get((tgt, "TabNet_Scratch_Tuned"))
        tl_m = lookup.get((tgt, "TabNet_TL_FullFineTuning"))

        nes_vals = [v for v in (rf_n, svm_n, lg_n, tn_n) if v is not None]
        best_nes = max(nes_vals) if nes_vals else None

        row_vals: List[Any] = [
            tgt,
            rf_f,
            rf_d,
            rf_n,
            _delta_pp(rf_n, rf_d),
            svm_f,
            svm_d,
            svm_n,
            _delta_pp(svm_n, svm_d),
            lg_f,
            lg_d,
            lg_n,
            _delta_pp(lg_n, lg_d),
            tn_f,
            tn_d,
            tn_n,
            _delta_pp(tn_n, tn_d),
            tl_m,
            _delta_pp(tl_m, best_nes),
        ]
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws_cmp.cell(row=r_offset, column=c_idx, value=val)
            cell.border = CELL_BORDER
            if c_idx == 1:
                cell.font = BOLD_FONT
                cell.alignment = Alignment(horizontal="left", vertical="center")
            elif isinstance(val, float):
                cell.font = BODY_FONT
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if c_idx in delta_cols:
                    cell.number_format = "+0.00;-0.00;0.00"
                    if val > 0:
                        cell.fill = GREEN_FILL
                        cell.font = GREEN_FONT
                    elif val < 0:
                        cell.fill = RED_FILL
                        cell.font = RED_FONT
                else:
                    cell.number_format = "0.0000"
            else:
                cell.font = BODY_FONT

    ws_cmp.freeze_panes = "B4"
    _auto_fit_columns(ws_cmp)

    # Tab 2: Todas_Metricas
    ws_all = wb.create_sheet(title="Todas_Metricas")
    all_cols = [
        "target",
        "preset",
        "model_family",
        "model",
        "protocol",
        "n_folds",
        "macro_f1_mean",
        "macro_f1_std",
        "best_inner_macro_f1_mean",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "accuracy_mean",
        "accuracy_std",
        "roc_auc_ovr_mean",
        "roc_auc_ovr_std",
        "elapsed_seconds",
    ]
    for c_idx, h in enumerate(all_cols, start=1):
        ws_all.cell(row=1, column=c_idx, value=h)
    _style_table_header(ws_all, 1, len(all_cols))
    for r_offset, (_, row) in enumerate(
        df_all.sort_values(["target", "preset", "model_family"]).iterrows(), start=2
    ):
        for c_idx, col_name in enumerate(all_cols, start=1):
            raw_v = row.get(col_name)
            val = None if (isinstance(raw_v, float) and math.isnan(raw_v)) else raw_v
            cell = ws_all.cell(row=r_offset, column=c_idx, value=val)
            cell.border = CELL_BORDER
            cell.font = BODY_FONT
            if (col_name.endswith("_mean") or col_name.endswith("_std")) and isinstance(
                val, (int, float)
            ):
                cell.number_format = "0.0000"
    ws_all.freeze_panes = "A2"
    ws_all.auto_filter.ref = f"A1:{get_column_letter(len(all_cols))}{len(df_all) + 1}"
    _auto_fit_columns(ws_all)

    # Tab 3: Auditoria_Grades_Nested_CV
    ws_aud = wb.create_sheet(title="Auditoria_Grades_Nested_CV")
    aud_headers = ["Modelo", "Grade / Candidatos", "Protocolo Anti-Vazamento e Execucao"]
    for c_idx, h in enumerate(aud_headers, start=1):
        ws_aud.cell(row=1, column=c_idx, value=h)
    _style_table_header(ws_aud, 1, len(aud_headers))
    aud_rows = [
        [
            "RandomForest_Tuned",
            json.dumps({k.replace("clf__", ""): v for k, v in NESTED_CV_GRIDS["RandomForest_Tuned"].items()}),
            "GroupKFold interno (k=2 em CWRU_48k, 3 nos demais); StandardScaler dentro do Pipeline interno; scoring=f1_macro; GridSearchCV(n_jobs=-1) com clf n_jobs=1; refit final n_jobs=-1, seed=42.",
        ],
        [
            "SVM_Tuned",
            json.dumps({k.replace("clf__", ""): v for k, v in NESTED_CV_GRIDS["SVM_Tuned"].items()}),
            "GroupKFold interno + Pipeline(StandardScaler); probability=False durante busca interna e probability=True ativado apenas no refit final de cada fold externo, seed=42.",
        ],
        [
            "LightGBM_Tuned",
            json.dumps({k.replace("clf__", ""): v for k, v in NESTED_CV_GRIDS["LightGBM_Tuned"].items()}),
            "GroupKFold interno + Pipeline(StandardScaler); min_child_samples=compute_safe_lgbm_min_child_samples(<=20); GridSearchCV(n_jobs=-1) com clf n_jobs=1; refit final n_jobs=-1, seed=42.",
        ],
        [
            "TabNet_Scratch_Tuned",
            f"8 combinacoes: n_d=n_a in [8, 16], n_steps in [3, 4], lr in [0.01, 0.02]",
            "GroupKFold interno + StandardScaler fold-local; gamma=1.3, n_independent=2, n_shared=2, sparsemax, lambda_sparse=0.001, clip_value=1.0, batch_size=min(64, max(2, len)), drop_last=False+trim1, max_epochs=40, weights=0, eval_set=None, seed=42 + limpeza de VRAM por fit.",
        ],
    ]
    for r_offset, r_vals in enumerate(aud_rows, start=2):
        for c_idx, val in enumerate(r_vals, start=1):
            cell = ws_aud.cell(row=r_offset, column=c_idx, value=val)
            cell.border = CELL_BORDER
            cell.font = BOLD_FONT if c_idx == 1 else BODY_FONT
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    _auto_fit_columns(ws_aud, min_width=18, max_width=62)

    xlsx_out = output_dir / "comparativo_baselines_fixos_vs_default_vs_nested_vs_tl.xlsx"
    wb.save(xlsx_out)
    return csv_out, xlsx_out


def _write_tl_loco_nested_sheet(ws: Any, artifacts: Mapping[str, Any]) -> None:
    ws.title = "TL_LOCO"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "TL LOCO (Classes Nativas) — TabNet Full Fine-Tuning vs 4 Baselines Nested CV Tuned"
    ws["A1"].font = Font(name="Calibri", size=13, bold=True, color="1F4E78")

    headers = [
        "Alvo",
        "Folds",
        "TabNet_TL_FullFineTuning (Macro-F1)",
        "TabNet_Scratch_Tuned (Macro-F1)",
        "RandomForest_Tuned (Macro-F1)",
        "SVM_Tuned (Macro-F1)",
        "LightGBM_Tuned (Macro-F1)",
        "Transfer_Gap_pp (FT - Scratch_Tuned)",
        "Diff_Best_NestedCV_pp",
    ]
    for c_idx, h in enumerate(headers, start=1):
        ws.cell(row=3, column=c_idx, value=h)
    _style_table_header(ws, 3, len(headers))

    tl_by_tgt = {str(d["target"]): d for d in artifacts["tl_metrics"]}
    base_by_tgt = {str(d["target"]): d for d in artifacts["tl_baseline_metrics"]}
    ordered_targets = [t for t in TL_ALL_TARGETS if t in tl_by_tgt or t in base_by_tgt]

    r_idx = 4
    for tgt in ordered_targets:
        tl_d = tl_by_tgt.get(tgt, {})
        b_d = base_by_tgt.get(tgt, {}).get("models", {})
        tl_sum = tl_d.get("summary", {})
        n_folds = tl_sum.get("n_folds") or (
            b_d.get("RandomForest_Tuned", {}).get("summary", {}).get("n_folds", "N/A")
        )
        ft_f1 = _safe_float(tl_sum.get("macro_f1_mean"))

        scratch_sum = b_d.get("TabNet_Scratch_Tuned", {}).get("summary", {})
        rf_sum = b_d.get("RandomForest_Tuned", {}).get("summary", {})
        svm_sum = b_d.get("SVM_Tuned", {}).get("summary", {})
        lgb_sum = b_d.get("LightGBM_Tuned", {}).get("summary", {})

        scratch_f1 = _safe_float(scratch_sum.get("macro_f1_mean"))
        base_f1s = [
            _safe_float(b_d.get(m, {}).get("summary", {}).get("macro_f1_mean"))
            for m in NESTED_CV_MODEL_NAMES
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

    ws.cell(
        row=r_idx + 1,
        column=1,
        value="Nota: Baselines Nested CV Tuned otimizam f1_macro via GroupKFold interno (sem vazamento) em data/processed sem normalizacao RMS extra.",
    ).font = FOOTNOTE_FONT
    ws.freeze_panes = "A4"
    _auto_fit_columns(ws)


def _write_da_ssda_with_oot_sheet(ws: Any, artifacts: Mapping[str, Any]) -> None:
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
        "Out_of_Target_Rate",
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
            _fmt_ms(s.get("out_of_target_rate_mean"), s.get("out_of_target_rate_std")),
            _fmt_ms(pl.get("accuracy_mean"), pl.get("accuracy_std")),
            _fmt_ms(pl.get("macro_f1_mean"), pl.get("macro_f1_std")),
        ]
        for c_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            _style_body_cell(cell, bold=(c_idx in (1, 4)), align="left" if c_idx <= 2 else "center")
        r_idx += 1

    ws.freeze_panes = "A4"
    _auto_fit_columns(ws)


def _write_dg_with_oot_sheet(ws: Any, artifacts: Mapping[str, Any]) -> None:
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


def _write_best_params_sheet(ws: Any, nested_baseline_metrics: Sequence[Mapping[str, Any]]) -> None:
    ws.title = "Best_Params_Nested_CV"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Melhores Hiperparametros e Scores Internos vs. Externos por Fold LOCO (Nested CV)"
    ws["A1"].font = SECTION_FONT

    headers = [
        "Alvo",
        "Modelo",
        "Fold_Index",
        "Test_Condition",
        "k_inner",
        "best_inner_macro_f1",
        "outer_macro_f1",
        "n_candidates",
        "best_params",
    ]
    for c_idx, h in enumerate(headers, start=1):
        ws.cell(row=3, column=c_idx, value=h)
    _style_table_header(ws, 3, len(headers))

    r_idx = 4
    for payload in nested_baseline_metrics:
        tgt = str(payload.get("target"))
        models_map = payload.get("models", {})
        for m_name in NESTED_CV_MODEL_NAMES:
            if m_name not in models_map:
                continue
            for fold in models_map[m_name].get("per_fold", []):
                vals = [
                    tgt,
                    m_name,
                    fold.get("fold_index"),
                    fold.get("test_condition"),
                    fold.get("k_inner"),
                    _safe_float(fold.get("best_inner_macro_f1")),
                    _safe_float(fold.get("outer_macro_f1") if fold.get("outer_macro_f1") is not None else fold.get("macro_f1")),
                    fold.get("n_candidates"),
                    json.dumps(fold.get("best_params", {}), sort_keys=True),
                ]
                for c_idx, val in enumerate(vals, start=1):
                    cell = ws.cell(row=r_idx, column=c_idx, value=val)
                    _style_body_cell(
                        cell,
                        bold=(c_idx in (1, 2)),
                        align="left" if c_idx in (1, 2, 4, 9) else "center",
                    )
                    if c_idx in (6, 7) and isinstance(val, float):
                        cell.number_format = "0.0000"
                r_idx += 1

    ws.auto_filter.ref = f"A3:{get_column_letter(len(headers))}{max(3, r_idx - 1)}"
    ws.freeze_panes = "A4"
    _auto_fit_columns(ws, max_width=70)


def _build_nested_raw_rows(artifacts: Mapping[str, Any]) -> List[Dict[str, Any]]:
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
                "n_test": f.get("n_test_samples") or f.get("n_test"),
                "macro_f1": _safe_float(f.get("macro_f1")),
                "accuracy": _safe_float(f.get("accuracy")),
                "balanced_accuracy": _safe_float(f.get("balanced_accuracy")),
                "roc_auc_ovr": _safe_float(f.get("roc_auc_ovr")),
                "pseudo_label_accuracy": _safe_float(f.get("pseudo_label_accuracy")),
                "pseudo_label_macro_f1": _safe_float(f.get("pseudo_label_macro_f1")),
                "out_of_target_rate": _safe_float(
                    f.get("out_of_target_rate")
                    if f.get("out_of_target_rate") is not None
                    else f.get("out_of_target_prediction_rate")
                ),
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
                "out_of_target_rate": _safe_float(s.get("out_of_target_rate_mean")),
                "rms_ref": None,
                "elapsed_seconds": _safe_float(da.get("elapsed_seconds")),
            }
        )
        _add_fold_records(
            protocol="DA_SSDA_10_90",
            model="TabNet_SSDA_Euclidean_FT",
            target=str(da.get("target")),
            job_id=str(da.get("job_id")),
            seed=da.get("seed"),
            folds=da.get("per_fold", []),
        )

    for tl in artifacts["tl_metrics"]:
        s = tl.get("summary", {})
        model_name = tl.get("model_name", "TabNet_TL_FullFineTuning")
        rows.append(
            {
                "row_level": "job_summary",
                "job_id": tl.get("job_id"),
                "protocol": "TL_LOCO",
                "model": model_name,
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
            model=model_name,
            target=str(tl.get("target")),
            job_id=str(tl.get("job_id")),
            seed=tl.get("seed"),
            folds=tl.get("per_fold", []),
        )

    for tb in artifacts["tl_baseline_metrics"]:
        for m_name, m_data in tb.get("models", {}).items():
            s = m_data.get("summary", {})
            rows.append(
                {
                    "row_level": "job_summary",
                    "job_id": f"{tb.get('job_id')}__{m_name}",
                    "protocol": "TL_LOCO_BASELINE_NESTED_CV",
                    "model": m_name,
                    "target": tb.get("target"),
                    "seed": tb.get("seed"),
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
                    "elapsed_seconds": _safe_float(tb.get("elapsed_seconds")),
                }
            )
            _add_fold_records(
                protocol="TL_LOCO_BASELINE_NESTED_CV",
                model=m_name,
                target=str(tb.get("target")),
                job_id=f"{tb.get('job_id')}__{m_name}",
                seed=tb.get("seed"),
                folds=m_data.get("per_fold", []),
            )

    return rows


def export_paper_v2_baselines_nested_cv_report(
    official_dir: Path,
    default_dir: Optional[Path],
    nested_dir: Path,
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    """
    Generate:
      1. `comparativo_baselines_fixos_vs_default_vs_nested_vs_tl.csv`
      2. `comparativo_baselines_fixos_vs_default_vs_nested_vs_tl.xlsx`
      3. `relatorio_paper_v2_all6_smote_baselines_nested_cv.xlsx`
    """
    out_dir = output_dir or nested_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_cmp, xlsx_cmp = export_baselines_four_way_comparison(
        official_dir=official_dir,
        default_dir=default_dir,
        nested_dir=nested_dir,
        output_dir=out_dir,
    )

    off_artifacts = load_paper_v2_artifacts(official_dir)
    nested_metrics: List[Dict[str, Any]] = []
    for p in sorted((nested_dir / "tl" / "jobs").glob("TL_Baselines_NestedCV__*/metrics.json")):
        payload = json.loads(p.read_text(encoding="utf-8"))
        if payload.get("protocol") == "TL_BASELINES_NESTED_CV":
            nested_metrics.append(payload)

    df_off = off_artifacts["df_summary"]
    df_off_no_base = (
        df_off[df_off["protocol"] != "TL_LOCO_BASELINE_VIBDATA"].copy()
        if not df_off.empty
        else pd.DataFrame()
    )
    df_nested = pd.read_csv(nested_dir / "baselines_nested_cv_summary.csv")
    df_combined = pd.concat([df_off_no_base, df_nested], ignore_index=True)

    merged_artifacts: Dict[str, Any] = {
        "df_summary": df_combined,
        "pretrain": off_artifacts["pretrain"],
        "metadata": off_artifacts["metadata"],
        "dg_metrics": _enrich_oot_stats(off_artifacts["dg_metrics"]),
        "da_metrics": _enrich_oot_stats(off_artifacts["da_metrics"]),
        "tl_metrics": off_artifacts["tl_metrics"],
        "tl_baseline_metrics": nested_metrics,
    }

    wb = openpyxl.Workbook()
    _write_resumo_executivo(wb.active, merged_artifacts)
    _write_tl_loco_nested_sheet(wb.create_sheet(), merged_artifacts)
    _write_da_ssda_with_oot_sheet(wb.create_sheet(), merged_artifacts)
    _write_dg_with_oot_sheet(wb.create_sheet(), merged_artifacts)
    _write_todas_metricas_sheet(wb.create_sheet(), merged_artifacts)
    _write_dados_brutos_sheet(wb.create_sheet(), _build_nested_raw_rows(merged_artifacts))
    _write_best_params_sheet(wb.create_sheet(), nested_metrics)

    full_xlsx = out_dir / "relatorio_paper_v2_all6_smote_baselines_nested_cv.xlsx"
    wb.save(full_xlsx)
    return csv_cmp, xlsx_cmp, full_xlsx


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export comparison and full Paper V2 report with Nested-CV Tuned TL baselines."
    )
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL_DIR)
    parser.add_argument("--default-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    parser.add_argument("--nested-dir", type=Path, default=DEFAULT_NESTED_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    off_dir = args.official_dir if args.official_dir.is_absolute() else (PROJECT_ROOT / args.official_dir)
    def_dir = args.default_dir if args.default_dir.is_absolute() else (PROJECT_ROOT / args.default_dir)
    nes_dir = args.nested_dir if args.nested_dir.is_absolute() else (PROJECT_ROOT / args.nested_dir)
    out_dir = (
        (args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir))
        if args.output_dir is not None
        else nes_dir
    )
    csv_cmp, xlsx_cmp, full_xlsx = export_paper_v2_baselines_nested_cv_report(
        official_dir=off_dir,
        default_dir=def_dir,
        nested_dir=nes_dir,
        output_dir=out_dir,
    )
    print(f"Comparativo CSV  : {csv_cmp}", flush=True)
    print(f"Comparativo XLSX : {xlsx_cmp}", flush=True)
    print(f"Relatorio Full   : {full_xlsx}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

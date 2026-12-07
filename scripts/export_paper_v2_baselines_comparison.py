#!/usr/bin/env python3
"""
Comparative Exporter: Fixed Baselines vs. Library-Default Baselines vs. TabVibNet TL
(`scripts/export_paper_v2_baselines_comparison.py`).

Reads:
  - `<official-dir>/paper_v2_summary.csv` (`TL_LOCO_BASELINE_VIBDATA` + `TL_LOCO`)
  - `<default-dir>/baselines_default_summary.csv` (`TL_LOCO_BASELINE_DEFAULT`)

Writes strictly into `<output-dir>` (defaults to `<default-dir>`):
  - `comparativo_baselines_fixos_vs_default_vs_tl.csv`
  - `comparativo_baselines_fixos_vs_default_vs_tl.xlsx` (tabs:
      `Comparativo_MacroF1`, `Todas_Metricas`, `Auditoria_Hiperparametros`)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from src.vibnet.evaluation.paper_v2_protocol import TL_ALL_TARGETS

DEFAULT_OFFICIAL_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10")
DEFAULT_BASELINES_DIR = Path("results/da_dg_tl_matrix/run_paper_v2_baselines_default")

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=10, color="1F1F1F")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1F1F1F")
SECTION_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1F4E78")
GREEN_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
GREEN_FONT = Font(name="Calibri", size=10, bold=True, color="274E13")
RED_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
RED_FONT = Font(name="Calibri", size=10, bold=True, color="9C0006")
THIN_SIDE = Side(style="thin", color="D9D9D9")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)

MODEL_FAMILY_MAP: Dict[str, Tuple[str, str]] = {
    "RandomForest_VibData": ("Fixo", "RandomForest"),
    "SVM_VibData": ("Fixo", "SVM"),
    "LightGBM_VibData": ("Fixo", "LightGBM"),
    "TabNet_Scratch_VibData": ("Fixo", "TabNet_Scratch"),
    "RandomForest_Default": ("Default", "RandomForest"),
    "SVM_Default": ("Default", "SVM"),
    "LightGBM_Default": ("Default", "LightGBM"),
    "TabNet_Scratch_Default": ("Default", "TabNet_Scratch"),
    "TabNet_TL_FullFineTuning": ("TabVibNet_TL", "TabNet_TL_FullFineTuning"),
}


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        out = float(val)
        return None if (math.isnan(out) or math.isinf(out)) else out
    except (TypeError, ValueError):
        return None


def _auto_fit_columns(ws: Any, min_width: int = 12, max_width: int = 44) -> None:
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = "" if cell.value is None else str(cell.value)
            for line in val_str.splitlines() or [""]:
                max_len = max(max_len, len(line))
        ws.column_dimensions[col_letter].width = max(min_width, min(max_width, max_len + 3))


def _style_header_row(ws: Any, row_idx: int, n_cols: int) -> None:
    for c_idx in range(1, n_cols + 1):
        cell = ws.cell(row=row_idx, column=c_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = CELL_BORDER


def export_paper_v2_baselines_comparison(
    official_dir: Path,
    default_dir: Path,
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Generate CSV and 3-tab Excel comparing Fixed Baselines vs Default Baselines vs TabVibNet TL."""
    out_dir = output_dir or default_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    official_csv = official_dir / "paper_v2_summary.csv"
    default_csv = default_dir / "baselines_default_summary.csv"
    if not official_csv.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {official_csv}")
    if not default_csv.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {default_csv}")

    df_off = pd.read_csv(official_csv)
    df_off = df_off[df_off["protocol"].isin(["TL_LOCO_BASELINE_VIBDATA", "TL_LOCO"])].copy()
    df_def = pd.read_csv(default_csv)
    df_def = df_def[df_def["protocol"] == "TL_LOCO_BASELINE_DEFAULT"].copy()

    df_all = pd.concat([df_off, df_def], ignore_index=True)
    presets: List[str] = []
    families: List[str] = []
    for m in df_all["model"]:
        preset, fam = MODEL_FAMILY_MAP.get(str(m), ("Outro", str(m)))
        presets.append(preset)
        families.append(fam)
    df_all["preset"] = presets
    df_all["model_family"] = families

    csv_out = out_dir / "comparativo_baselines_fixos_vs_default_vs_tl.csv"
    df_all.to_csv(csv_out, index=False)

    # Build Comparativo_MacroF1 pivot across targets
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
        "Delta_RF_pp",
        "SVM_Fixo",
        "SVM_Default",
        "Delta_SVM_pp",
        "LGBM_Fixo",
        "LGBM_Default",
        "Delta_LGBM_pp",
        "TabNet_Scratch_Fixo",
        "TabNet_Scratch_Default",
        "Delta_TabNet_Scratch_pp",
        "TabNet_TL_FullFineTuning",
        "TL_minus_BestDefault_pp",
    ]
    pivot_rows: List[List[Any]] = []
    for tgt in targets_present:
        rf_f = lookup.get((tgt, "RandomForest_VibData"))
        rf_d = lookup.get((tgt, "RandomForest_Default"))
        svm_f = lookup.get((tgt, "SVM_VibData"))
        svm_d = lookup.get((tgt, "SVM_Default"))
        lg_f = lookup.get((tgt, "LightGBM_VibData"))
        lg_d = lookup.get((tgt, "LightGBM_Default"))
        tn_f = lookup.get((tgt, "TabNet_Scratch_VibData"))
        tn_d = lookup.get((tgt, "TabNet_Scratch_Default"))
        tl_m = lookup.get((tgt, "TabNet_TL_FullFineTuning"))

        def _delta_pp(a: Optional[float], b: Optional[float]) -> Optional[float]:
            return (a - b) * 100.0 if (a is not None and b is not None) else None

        def_vals = [v for v in (rf_d, svm_d, lg_d, tn_d) if v is not None]
        best_def = max(def_vals) if def_vals else None
        pivot_rows.append(
            [
                tgt,
                rf_f,
                rf_d,
                _delta_pp(rf_d, rf_f),
                svm_f,
                svm_d,
                _delta_pp(svm_d, svm_f),
                lg_f,
                lg_d,
                _delta_pp(lg_d, lg_f),
                tn_f,
                tn_d,
                _delta_pp(tn_d, tn_f),
                tl_m,
                _delta_pp(tl_m, best_def),
            ]
        )

    # Workbook
    wb = openpyxl.Workbook()
    ws_cmp = wb.active
    ws_cmp.title = "Comparativo_MacroF1"
    ws_cmp["A1"] = "Comparativo TL LOCO (Macro-F1): Baselines Fixos vs. Baselines Default vs. TabVibNet TL"
    ws_cmp["A1"].font = SECTION_FONT
    ws_cmp.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(pivot_headers))
    ws_cmp["A1"].fill = SECTION_FILL

    for c_idx, h in enumerate(pivot_headers, start=1):
        ws_cmp.cell(row=3, column=c_idx, value=h)
    _style_header_row(ws_cmp, 3, len(pivot_headers))

    delta_col_indices = {4, 7, 10, 13, 15}
    for r_offset, r_vals in enumerate(pivot_rows, start=4):
        for c_idx, val in enumerate(r_vals, start=1):
            cell = ws_cmp.cell(row=r_offset, column=c_idx, value=val)
            cell.border = CELL_BORDER
            if c_idx == 1:
                cell.font = BOLD_FONT
                cell.alignment = Alignment(horizontal="left", vertical="center")
            elif isinstance(val, float):
                cell.font = BODY_FONT
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if c_idx in delta_col_indices:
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
    _style_header_row(ws_all, 1, len(all_cols))
    for r_offset, (_, row) in enumerate(
        df_all.sort_values(["target", "preset", "model_family"]).iterrows(), start=2
    ):
        for c_idx, col_name in enumerate(all_cols, start=1):
            raw_v = row.get(col_name)
            val = None if (isinstance(raw_v, float) and math.isnan(raw_v)) else raw_v
            cell = ws_all.cell(row=r_offset, column=c_idx, value=val)
            cell.border = CELL_BORDER
            cell.font = BODY_FONT
            if col_name.endswith("_mean") or col_name.endswith("_std"):
                if isinstance(val, (int, float)):
                    cell.number_format = "0.0000"
    ws_all.freeze_panes = "A2"
    ws_all.auto_filter.ref = f"A1:{get_column_letter(len(all_cols))}{len(df_all) + 1}"
    _auto_fit_columns(ws_all)

    # Tab 3: Auditoria_Hiperparametros
    ws_aud = wb.create_sheet(title="Auditoria_Hiperparametros")
    aud_headers = [
        "Modelo",
        "Preset_Fixo (run_paper_v2_all6_smote_ssda10)",
        "Preset_Default (run_paper_v2_baselines_default)",
        "Ajustes_Obrigatorios_e_Observacoes",
    ]
    for c_idx, h in enumerate(aud_headers, start=1):
        ws_aud.cell(row=1, column=c_idx, value=h)
    _style_header_row(ws_aud, 1, len(aud_headers))

    aud_rows = [
        [
            "RandomForestClassifier",
            "n_estimators=300, class_weight='balanced', random_state=42, n_jobs=-1",
            "RandomForestClassifier(random_state=42, n_jobs=-1) [n_estimators=100, class_weight=None, criterion='gini', max_depth=None]",
            "100% defaults do scikit-learn exceto random_state=42 e n_jobs=-1.",
        ],
        [
            "SVC",
            "kernel='rbf', C=10.0, gamma='scale', probability=True, class_weight='balanced', random_state=42",
            "SVC(probability=True, random_state=42) [C=1.0, kernel='rbf', gamma='scale', class_weight=None]",
            "Unico parametro funcional alterado e probability=True (exigido para ROC-AUC).",
        ],
        [
            "LGBMClassifier",
            "n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=safe(20), subsample=0.8, colsample_bytree=0.8, class_weight='balanced', force_col_wise=True",
            "LGBMClassifier(random_state=42, n_jobs=-1, verbosity=-1) [n_estimators=100, learning_rate=0.1, num_leaves=31, min_child_samples=20, subsample=1.0, colsample_bytree=1.0, class_weight=None]",
            "min_child_samples=20 validado sem erro em todos os folds dos 5 alvos (menor treino: CWRU_48k = 392 amostras).",
        ],
        [
            "TabNetClassifier (Scratch)",
            "n_d=16, n_a=16, n_steps=4, gamma=1.3, lr=0.01, batch_size=64, virtual_batch_size=64, max_epochs=40, weights=1, eval_set=None",
            "TabNetClassifier(seed=42, verbose=0) [n_d=8, n_a=8, n_steps=3, gamma=1.3, lr=0.02, lambda_sparse=0.001, scheduler_fn=None, max_epochs=100, weights=0, eval_set=None]",
            "Ajustes minimos obrigatorios: batch_size=min(1024, max(2, len)), virtual_batch_size=min(128, batch_size), drop_last=False + trim_single_remainder_sample (evita loss=0.0 em folds < 1024 amostras e crash de BatchNorm1d com resto 1).",
        ],
    ]
    for r_offset, r_vals in enumerate(aud_rows, start=2):
        for c_idx, val in enumerate(r_vals, start=1):
            cell = ws_aud.cell(row=r_offset, column=c_idx, value=val)
            cell.border = CELL_BORDER
            cell.font = BOLD_FONT if c_idx == 1 else BODY_FONT
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    _auto_fit_columns(ws_aud, min_width=18, max_width=58)

    xlsx_out = out_dir / "comparativo_baselines_fixos_vs_default_vs_tl.xlsx"
    wb.save(xlsx_out)
    return csv_out, xlsx_out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export comparison between Fixed Baselines, Default Baselines, and TabVibNet TL."
    )
    parser.add_argument(
        "--official-dir",
        type=Path,
        default=DEFAULT_OFFICIAL_DIR,
        help="Official paper_v2 run directory containing paper_v2_summary.csv.",
    )
    parser.add_argument(
        "--default-dir",
        type=Path,
        default=DEFAULT_BASELINES_DIR,
        help="Default baselines run directory containing baselines_default_summary.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for comparison CSV/XLSX (defaults to --default-dir).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    off_dir = args.official_dir if args.official_dir.is_absolute() else (PROJECT_ROOT / args.official_dir)
    def_dir = args.default_dir if args.default_dir.is_absolute() else (PROJECT_ROOT / args.default_dir)
    out_dir = (
        (args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir))
        if args.output_dir is not None
        else def_dir
    )
    csv_out, xlsx_out = export_paper_v2_baselines_comparison(
        official_dir=off_dir,
        default_dir=def_dir,
        output_dir=out_dir,
    )
    print(f"Exportado CSV : {csv_out}", flush=True)
    print(f"Exportado XLSX: {xlsx_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

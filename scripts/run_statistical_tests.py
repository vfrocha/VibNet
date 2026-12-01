#!/usr/bin/env python3
"""
Paired Statistical Significance Analysis for VibNet-1D Multi-Round LOCO / SSDA / TL / DG.

Implements strictly non-parametric paired hypothesis testing on aligned fold evaluations
using `scipy.stats`, `numpy`, and `pandas` (zero external posthoc package dependency):
  - **Friedman test** (`scipy.stats.friedmanchisquare`) across $k >= 3$ models aligned
    by `(round_idx, fold_idx)` (per dataset) and `(target, round_idx, fold_idx)` (global).
  - **Exact Nemenyi Critical Difference (CD)** via `scipy.stats.studentized_range.ppf`:
    $CD = (q_alpha / sqrt(2)) * sqrt(k * (k + 1) / (6 * N))$.
  - **Paired two-sided Wilcoxon signed-rank test** with **Holm-Bonferroni** step-down
    multiplicity adjustment within each comparison family, **rank-biserial correlation $r$**,
    mean/median delta in percentage points (p.p.), and Win / Tie / Loss counts.
  - Safe handling of degenerate ties (all-zero differences) and optional deduplicated
    canonical-fold check when `fold_strategy == "coupled_loco"` has multiple rounds.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# 1. DATA LOADING & MODEL ALIGNMENT
# =============================================================================


def load_fold_level_dataframe(
    run_dir: Optional[Path] = None,
    input_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Load fold-level metrics either from `input_csv` or `run_dir/fold_level_results.csv`
    (falling back to read-only reconstruction from `run_dir/jobs/*/metrics.json`).
    """
    if input_csv is not None:
        df = pd.read_csv(input_csv)
        return _normalize_fold_df(df)

    if run_dir is None:
        raise ValueError("Provide either `run_dir` or `input_csv`.")

    r_dir = Path(run_dir).expanduser().resolve()
    csv_path = r_dir / "fold_level_results.csv"
    if csv_path.is_file():
        return _normalize_fold_df(pd.read_csv(csv_path))

    jobs_root = r_dir / "jobs"
    if not jobs_root.is_dir():
        raise FileNotFoundError(
            f"Neither '{csv_path}' nor '{jobs_root}' exists under '{r_dir}'."
        )

    rows: List[Dict[str, Any]] = []
    for job_dir in sorted(jobs_root.iterdir()):
        metrics_path = job_dir / "metrics.json"
        if not metrics_path.is_file():
            continue
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(payload.get("status", "")) != "COMPLETED":
            continue
        proto = str(payload.get("protocol", ""))
        f_mode = str(payload.get("feature_mode", "full_141"))
        sc = str(payload.get("source_config", ""))
        tgt = str(payload.get("target", ""))
        f_strat = str(payload.get("fold_strategy", "coupled_loco"))
        r_idx = payload.get("round_idx", 0)
        r_seed = payload.get("round_seed", payload.get("seed", 0))
        pt_seed = payload.get("pretrain_seed", r_seed)
        for m_name, m_data in sorted(payload.get("models", {}).items()):
            if not isinstance(m_data, dict):
                continue
            if isinstance(m_data.get("per_fold"), list):
                f_list = m_data["per_fold"]
            elif isinstance(m_data.get("loco_fold_breakdown"), dict) and isinstance(
                m_data["loco_fold_breakdown"].get("per_fold"), list
            ):
                f_list = m_data["loco_fold_breakdown"]["per_fold"]
            else:
                f_list = []
            for pos_idx, f_item in enumerate(f_list):
                if not isinstance(f_item, dict):
                    continue
                f_idx = f_item.get("fold_index", pos_idx)
                rows.append(
                    {
                        "job_id": job_dir.name,
                        "protocol": proto,
                        "feature_mode": f_mode,
                        "source_config": sc,
                        "target": tgt,
                        "fold_strategy": f_strat,
                        "round_idx": f_item.get("round_index", r_idx),
                        "round_seed": f_item.get("round_seed", r_seed),
                        "pretrain_seed": pt_seed,
                        "fold_idx": f_idx,
                        "fold_name": f_item.get("test_condition", f"fold_{f_idx}"),
                        "split_signature": f_item.get("split_signature", ""),
                        "model": m_name,
                        "macro_f1": f_item.get("macro_f1", np.nan),
                        "accuracy": f_item.get("accuracy", np.nan),
                        "balanced_accuracy": f_item.get(
                            "balanced_accuracy", f_item.get("recall_macro", np.nan)
                        ),
                        "roc_auc_ovr": f_item.get("roc_auc_ovr", np.nan),
                        "pseudo_label_macro_f1": f_item.get("pseudo_label_macro_f1", np.nan),
                    }
                )
    return _normalize_fold_df(pd.DataFrame(rows))


def _normalize_fold_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    if "feature_mode" not in out.columns:
        out["feature_mode"] = "full_141"
    out["feature_mode"] = out["feature_mode"].fillna("full_141").astype(str)
    if "fold_strategy" not in out.columns:
        out["fold_strategy"] = "coupled_loco"
    out["fold_strategy"] = out["fold_strategy"].fillna("coupled_loco").astype(str)
    if "round_idx" not in out.columns:
        out["round_idx"] = 0
    out["round_idx"] = pd.to_numeric(out["round_idx"], errors="coerce").fillna(0).astype(int)
    out["fold_idx"] = pd.to_numeric(out["fold_idx"], errors="coerce").fillna(0).astype(int)
    for num_col in ("macro_f1", "accuracy", "balanced_accuracy", "roc_auc_ovr"):
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    # Distinguish DG invariant_126 model rows so they never collide with full_141 TabNet_DG
    def _model_label(row: pd.Series) -> str:
        m = str(row["model"])
        if str(row["protocol"]) == "DG" and str(row["feature_mode"]) == "invariant_126":
            return f"{m}__inv126"
        return m

    out["model_label"] = out.apply(_model_label, axis=1)
    return out


# =============================================================================
# 2. CORE NON-PARAMETRIC TEST PRIMITIVES
# =============================================================================


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """
    Exact step-down Holm-Bonferroni correction preserving the input hypothesis order.
    """
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted_sorted: List[float] = []
    running_max = 0.0
    for rank_pos, (_, p_raw) in enumerate(indexed):
        val = min(1.0, (m - rank_pos) * p_raw)
        running_max = max(running_max, val)
        adjusted_sorted.append(running_max)
    out = [0.0] * m
    for sorted_idx, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = float(adjusted_sorted[sorted_idx])
    return out


def compute_exact_nemenyi_cd(n_models: int, n_blocks: int, alpha: float = 0.05) -> float:
    """
    Exact Nemenyi Critical Difference using `scipy.stats.studentized_range.ppf`:
      q_alpha = q_{alpha, k, inf} / sqrt(2)
      CD = q_alpha * sqrt(k * (k + 1) / (6 * N))
    """
    if int(n_models) < 2 or int(n_blocks) < 1:
        return float("nan")
    q_alpha = float(studentized_range.ppf(1.0 - float(alpha), int(n_models), np.inf) / math.sqrt(2.0))
    return float(q_alpha * math.sqrt((int(n_models) * (int(n_models) + 1)) / (6.0 * int(n_blocks))))


def compute_paired_wilcoxon_stats(
    x: Sequence[float],
    y: Sequence[float],
    tie_tol: float = 1e-12,
) -> Dict[str, Any]:
    """
    Paired two-sided Wilcoxon signed-rank test on arrays `(x, y)` (comparing `x - y`),
    plus rank-biserial correlation `r`, mean/median delta in percentage points (p.p.),
    and Win / Tie / Loss counts. Safely handles degenerate all-zero difference arrays.
    """
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    if arr_x.shape != arr_y.shape or arr_x.ndim != 1 or len(arr_x) == 0:
        raise ValueError("Paired inputs `x` and `y` must be 1-D non-empty arrays of identical length.")

    valid_mask = ~(np.isnan(arr_x) | np.isnan(arr_y))
    arr_x = arr_x[valid_mask]
    arr_y = arr_y[valid_mask]
    n_pairs = int(len(arr_x))
    if n_pairs == 0:
        raise ValueError("No valid non-NaN pairs available for Wilcoxon test.")

    diff = arr_x - arr_y
    mean_diff_pp = float(np.mean(diff) * 100.0)
    median_diff_pp = float(np.median(diff) * 100.0)
    wins = int(np.sum(diff > tie_tol))
    losses = int(np.sum(diff < -tie_tol))
    ties = int(n_pairs - wins - losses)

    nz_mask = np.abs(diff) > tie_tol
    n_nonzero = int(np.sum(nz_mask))
    if n_nonzero == 0:
        return {
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "mean_a": float(np.mean(arr_x)),
            "mean_b": float(np.mean(arr_y)),
            "mean_diff_pp": 0.0,
            "median_diff_pp": 0.0,
            "wins": 0,
            "ties": n_pairs,
            "losses": 0,
            "wilcoxon_stat": 0.0,
            "p_raw": 1.0,
            "rank_biserial_r": 0.0,
            "note": "all_zero_differences",
        }

    diff_nz = diff[nz_mask]
    abs_ranks = rankdata(np.abs(diff_nz), method="average")
    w_plus = float(np.sum(abs_ranks[diff_nz > 0]))
    w_minus = float(np.sum(abs_ranks[diff_nz < 0]))
    w_denom = w_plus + w_minus
    rank_biserial_r = float((w_plus - w_minus) / w_denom) if w_denom > 0.0 else 0.0

    res = wilcoxon(arr_x[nz_mask], arr_y[nz_mask], zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    stat_val = float(res.statistic)
    if math.isnan(p_val):
        p_val = 1.0

    return {
        "n_pairs": n_pairs,
        "n_nonzero": n_nonzero,
        "mean_a": float(np.mean(arr_x)),
        "mean_b": float(np.mean(arr_y)),
        "mean_diff_pp": mean_diff_pp,
        "median_diff_pp": median_diff_pp,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_stat": stat_val,
        "p_raw": p_val,
        "rank_biserial_r": rank_biserial_r,
        "note": "",
    }


def compute_friedman_and_nemenyi(
    pivot_df: pd.DataFrame,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Run Friedman omnibus test + mean ranks + exact Nemenyi Critical Difference (CD)
    on a complete block-by-model DataFrame (rows = blocks, columns = models).
    """
    clean = pivot_df.dropna(axis=0, how="any")
    n_blocks = int(clean.shape[0])
    models = list(clean.columns)
    n_models = len(models)

    if n_models < 2 or n_blocks < 2:
        return {
            "n_blocks": n_blocks,
            "n_models": n_models,
            "models": models,
            "friedman_chi2": float("nan"),
            "friedman_p": float("nan"),
            "nemenyi_cd": float("nan"),
            "mean_ranks": {},
            "note": "insufficient_blocks_or_models",
        }

    mat = clean.to_numpy(dtype=np.float64)
    rank_rows = np.vstack([rankdata(-mat[i], method="average") for i in range(n_blocks)])
    mean_ranks = {
        str(m): float(np.mean(rank_rows[:, j])) for j, m in enumerate(models)
    }

    cd = compute_exact_nemenyi_cd(n_models=n_models, n_blocks=n_blocks, alpha=alpha)

    if n_models < 3:
        return {
            "n_blocks": n_blocks,
            "n_models": n_models,
            "models": models,
            "friedman_chi2": float("nan"),
            "friedman_p": float("nan"),
            "nemenyi_cd": cd,
            "mean_ranks": mean_ranks,
            "note": "fewer_than_3_models_for_friedman",
        }

    try:
        stat, p_val = friedmanchisquare(*[mat[:, j] for j in range(n_models)])
        stat_f = float(stat)
        p_f = float(p_val)
        note = ""
        if math.isnan(stat_f) or math.isnan(p_f):
            stat_f = 0.0
            p_f = 1.0
            note = "constant_scores_across_models"
    except Exception:
        stat_f = 0.0
        p_f = 1.0
        note = "friedman_constant_or_degenerate"

    return {
        "n_blocks": n_blocks,
        "n_models": n_models,
        "models": [str(m) for m in models],
        "friedman_chi2": stat_f,
        "friedman_p": p_f,
        "nemenyi_cd": cd,
        "mean_ranks": mean_ranks,
        "note": note,
    }


# =============================================================================
# 3. PAIRWISE FAMILY EVALUATION & REPORT GENERATION
# =============================================================================


def _evaluate_focal_pairs(
    pivot_df: pd.DataFrame,
    focal_model: str,
    candidate_models: Sequence[str],
    family_name: str,
    context_meta: Mapping[str, Any],
    alpha: float = 0.05,
    nemenyi_cd: Optional[float] = None,
    mean_ranks: Optional[Mapping[str, float]] = None,
    friedman_chi2: Optional[float] = None,
    friedman_p: Optional[float] = None,
) -> List[Dict[str, Any]]:
    if focal_model not in pivot_df.columns:
        return []

    raw_rows: List[Dict[str, Any]] = []
    for comp in candidate_models:
        if comp == focal_model or comp not in pivot_df.columns:
            continue
        sub = pivot_df[[focal_model, comp]].dropna(axis=0, how="any")
        if sub.empty:
            continue
        w_res = compute_paired_wilcoxon_stats(sub[focal_model].to_numpy(), sub[comp].to_numpy())
        rank_a = mean_ranks.get(focal_model, float("nan")) if mean_ranks else float("nan")
        rank_b = mean_ranks.get(comp, float("nan")) if mean_ranks else float("nan")
        rank_diff = (rank_b - rank_a) if (not math.isnan(rank_a) and not math.isnan(rank_b)) else float("nan")
        nemenyi_sig = (
            bool(abs(rank_diff) > float(nemenyi_cd))
            if (nemenyi_cd is not None and not math.isnan(float(nemenyi_cd)) and not math.isnan(rank_diff))
            else False
        )
        raw_rows.append(
            {
                **context_meta,
                "comparison_family": family_name,
                "model_a": focal_model,
                "model_b": comp,
                **w_res,
                "rank_a": rank_a,
                "rank_b": rank_b,
                "nemenyi_cd": nemenyi_cd if nemenyi_cd is not None else float("nan"),
                "nemenyi_significant": nemenyi_sig,
                "friedman_chi2": friedman_chi2 if friedman_chi2 is not None else float("nan"),
                "friedman_p": friedman_p if friedman_p is not None else float("nan"),
            }
        )

    if not raw_rows:
        return []

    holm_vals = holm_bonferroni_adjust([r["p_raw"] for r in raw_rows])
    for row, p_h in zip(raw_rows, holm_vals):
        row["p_holm"] = float(p_h)
        row["significant_0_05"] = bool(float(p_h) < float(alpha))
    return raw_rows


def _analyze_pivot_block(
    pivot_df: pd.DataFrame,
    context_meta: Mapping[str, Any],
    alpha: float = 0.05,
    include_all_ssda_pairwise: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Analyze one aligned `(blocks x models)` matrix, returning:
      - `friedman_rows`: summary row(s) with Friedman chi2, p, Nemenyi CD, mean ranks
      - `pairwise_rows`: Wilcoxon + Holm rows for focal comparisons (+ all SSDA pairs)
    """
    fried_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []

    if pivot_df.empty or pivot_df.shape[1] < 2:
        return fried_rows, pair_rows

    all_cols = list(pivot_df.columns)
    fn_all = compute_friedman_and_nemenyi(pivot_df, alpha=alpha)
    if fn_all["n_blocks"] >= 2 and fn_all["n_models"] >= 2:
        sorted_ranks = sorted(fn_all["mean_ranks"].items(), key=lambda kv: kv[1])
        top_ranked = ", ".join(f"{m}={r:.2f}" for m, r in sorted_ranks[:5])
        fried_rows.append(
            {
                **context_meta,
                "family": "All_Available_Models",
                "n_blocks": fn_all["n_blocks"],
                "n_models": fn_all["n_models"],
                "friedman_chi2": fn_all["friedman_chi2"],
                "friedman_p": fn_all["friedman_p"],
                "significant_friedman_0_05": bool(
                    not math.isnan(fn_all["friedman_p"]) and fn_all["friedman_p"] < alpha
                ),
                "nemenyi_cd_0_05": fn_all["nemenyi_cd"],
                "top_mean_ranks": top_ranked,
                "all_mean_ranks_json": json.dumps(fn_all["mean_ranks"], ensure_ascii=False),
                "note": fn_all["note"],
            }
        )

    # Family 1: Focal TabNet_SSDA_Prototype_FT vs all other models (SSDA + TL + DG)
    pair_rows.extend(
        _evaluate_focal_pairs(
            pivot_df=pivot_df,
            focal_model="TabNet_SSDA_Prototype_FT",
            candidate_models=[c for c in all_cols if c != "TabNet_SSDA_Prototype_FT"],
            family_name="SSDA_Prototype_FT_vs_All",
            context_meta=context_meta,
            alpha=alpha,
            nemenyi_cd=fn_all["nemenyi_cd"],
            mean_ranks=fn_all["mean_ranks"],
            friedman_chi2=fn_all["friedman_chi2"],
            friedman_p=fn_all["friedman_p"],
        )
    )

    # Family 2: TL models comparison (TabNet_TL_FineTuning vs other TL models)
    tl_cols = [c for c in all_cols if "_TL_" in str(c)]
    if "TabNet_TL_FineTuning" in tl_cols and len(tl_cols) >= 2:
        fn_tl = compute_friedman_and_nemenyi(pivot_df[tl_cols], alpha=alpha)
        if fn_tl["n_blocks"] >= 2 and fn_tl["n_models"] >= 3:
            fried_rows.append(
                {
                    **context_meta,
                    "family": "TL_LOCO_Models",
                    "n_blocks": fn_tl["n_blocks"],
                    "n_models": fn_tl["n_models"],
                    "friedman_chi2": fn_tl["friedman_chi2"],
                    "friedman_p": fn_tl["friedman_p"],
                    "significant_friedman_0_05": bool(
                        not math.isnan(fn_tl["friedman_p"]) and fn_tl["friedman_p"] < alpha
                    ),
                    "nemenyi_cd_0_05": fn_tl["nemenyi_cd"],
                    "top_mean_ranks": ", ".join(
                        f"{m}={r:.2f}" for m, r in sorted(fn_tl["mean_ranks"].items(), key=lambda kv: kv[1])
                    ),
                    "all_mean_ranks_json": json.dumps(fn_tl["mean_ranks"], ensure_ascii=False),
                    "note": fn_tl["note"],
                }
            )
        pair_rows.extend(
            _evaluate_focal_pairs(
                pivot_df=pivot_df[tl_cols],
                focal_model="TabNet_TL_FineTuning",
                candidate_models=[c for c in tl_cols if c != "TabNet_TL_FineTuning"],
                family_name="TL_FineTuning_vs_TL_Models",
                context_meta=context_meta,
                alpha=alpha,
                nemenyi_cd=fn_tl["nemenyi_cd"],
                mean_ranks=fn_tl["mean_ranks"],
                friedman_chi2=fn_tl["friedman_chi2"],
                friedman_p=fn_tl["friedman_p"],
            )
        )

    # Family 3: SSDA internal comparison + optional all-pairwise SSDA
    ssda_cols = [c for c in all_cols if "_SSDA_" in str(c)]
    if len(ssda_cols) >= 2:
        fn_ssda = compute_friedman_and_nemenyi(pivot_df[ssda_cols], alpha=alpha)
        if fn_ssda["n_blocks"] >= 2 and fn_ssda["n_models"] >= 3:
            fried_rows.append(
                {
                    **context_meta,
                    "family": "SSDA_10pct_Models",
                    "n_blocks": fn_ssda["n_blocks"],
                    "n_models": fn_ssda["n_models"],
                    "friedman_chi2": fn_ssda["friedman_chi2"],
                    "friedman_p": fn_ssda["friedman_p"],
                    "significant_friedman_0_05": bool(
                        not math.isnan(fn_ssda["friedman_p"]) and fn_ssda["friedman_p"] < alpha
                    ),
                    "nemenyi_cd_0_05": fn_ssda["nemenyi_cd"],
                    "top_mean_ranks": ", ".join(
                        f"{m}={r:.2f}" for m, r in sorted(fn_ssda["mean_ranks"].items(), key=lambda kv: kv[1])
                    ),
                    "all_mean_ranks_json": json.dumps(fn_ssda["mean_ranks"], ensure_ascii=False),
                    "note": fn_ssda["note"],
                }
            )
        if include_all_ssda_pairwise and len(ssda_cols) >= 3:
            # All pairs excluding TabNet_SSDA_Prototype_FT vs SSDA already tested above? Keep clean family
            raw_ssda_pairs: List[Dict[str, Any]] = []
            for m_a, m_b in combinations(sorted(ssda_cols), 2):
                sub = pivot_df[[m_a, m_b]].dropna(axis=0, how="any")
                if sub.empty:
                    continue
                w_res = compute_paired_wilcoxon_stats(sub[m_a].to_numpy(), sub[m_b].to_numpy())
                r_a = fn_ssda["mean_ranks"].get(m_a, float("nan"))
                r_b = fn_ssda["mean_ranks"].get(m_b, float("nan"))
                n_cd = fn_ssda["nemenyi_cd"]
                raw_ssda_pairs.append(
                    {
                        **context_meta,
                        "comparison_family": "SSDA_All_Pairwise",
                        "model_a": m_a,
                        "model_b": m_b,
                        **w_res,
                        "rank_a": r_a,
                        "rank_b": r_b,
                        "nemenyi_cd": n_cd,
                        "nemenyi_significant": bool(
                            not math.isnan(n_cd) and not math.isnan(r_a) and not math.isnan(r_b) and abs(r_b - r_a) > n_cd
                        ),
                        "friedman_chi2": fn_ssda["friedman_chi2"],
                        "friedman_p": fn_ssda["friedman_p"],
                    }
                )
            if raw_ssda_pairs:
                for row, p_h in zip(raw_ssda_pairs, holm_bonferroni_adjust([r["p_raw"] for r in raw_ssda_pairs])):
                    row["p_holm"] = float(p_h)
                    row["significant_0_05"] = bool(float(p_h) < float(alpha))
                pair_rows.extend(raw_ssda_pairs)

    # Family 4: DG (full_141) comparison
    dg_cols = [c for c in all_cols if "_DG" in str(c) and not str(c).endswith("__inv126")]
    if "TabNet_DG" in dg_cols and len(dg_cols) >= 2:
        fn_dg = compute_friedman_and_nemenyi(pivot_df[dg_cols], alpha=alpha)
        if fn_dg["n_blocks"] >= 2 and fn_dg["n_models"] >= 3:
            fried_rows.append(
                {
                    **context_meta,
                    "family": "DG_full141_Models",
                    "n_blocks": fn_dg["n_blocks"],
                    "n_models": fn_dg["n_models"],
                    "friedman_chi2": fn_dg["friedman_chi2"],
                    "friedman_p": fn_dg["friedman_p"],
                    "significant_friedman_0_05": bool(
                        not math.isnan(fn_dg["friedman_p"]) and fn_dg["friedman_p"] < alpha
                    ),
                    "nemenyi_cd_0_05": fn_dg["nemenyi_cd"],
                    "top_mean_ranks": ", ".join(
                        f"{m}={r:.2f}" for m, r in sorted(fn_dg["mean_ranks"].items(), key=lambda kv: kv[1])
                    ),
                    "all_mean_ranks_json": json.dumps(fn_dg["mean_ranks"], ensure_ascii=False),
                    "note": fn_dg["note"],
                }
            )
        pair_rows.extend(
            _evaluate_focal_pairs(
                pivot_df=pivot_df[dg_cols],
                focal_model="TabNet_DG",
                candidate_models=[c for c in dg_cols if c != "TabNet_DG"],
                family_name="DG_TabNet_vs_DG_Models",
                context_meta=context_meta,
                alpha=alpha,
                nemenyi_cd=fn_dg["nemenyi_cd"],
                mean_ranks=fn_dg["mean_ranks"],
                friedman_chi2=fn_dg["friedman_chi2"],
                friedman_p=fn_dg["friedman_p"],
            )
        )

    return fried_rows, pair_rows


def run_statistical_analysis(
    fold_source: pd.DataFrame | Path,
    out_dir: Optional[Path] = None,
    metric: str = "macro_f1",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Execute full per-dataset and global non-parametric statistical analysis on aligned
    fold-level results. Optionally writes CSV & Markdown summaries to `out_dir`.
    """
    if isinstance(fold_source, pd.DataFrame):
        df = _normalize_fold_df(fold_source)
    else:
        p = Path(fold_source).expanduser().resolve()
        if p.is_file():
            df = load_fold_level_dataframe(input_csv=p)
        else:
            df = load_fold_level_dataframe(run_dir=p)

    if df.empty or metric not in df.columns:
        empty_res = {
            "df_by_dataset": pd.DataFrame(),
            "df_global": pd.DataFrame(),
            "df_friedman": pd.DataFrame(),
            "metric": metric,
            "alpha": float(alpha),
            "written_files": [],
        }
        return empty_res

    by_dataset_pairs: List[Dict[str, Any]] = []
    global_pairs: List[Dict[str, Any]] = []
    friedman_rows: List[Dict[str, Any]] = []

    for sc, sc_df in df.groupby("source_config", sort=True):
        # 1. Per-target aligned blocks: `(round_idx, fold_idx)` across all protocols & models
        for tgt, tgt_df in sc_df.groupby("target", sort=True):
            piv = (
                tgt_df.pivot_table(
                    index=["round_idx", "fold_idx"],
                    columns="model_label",
                    values=metric,
                    aggfunc="mean",
                )
                .sort_index()
            )
            f_strats = sorted(set(tgt_df["fold_strategy"].astype(str)))
            meta = {
                "scope": f"PER_DATASET::{tgt}",
                "source_config": str(sc),
                "target": str(tgt),
                "fold_strategy": "+".join(f_strats),
                "metric": metric,
                "methodological_note": "",
            }
            f_rows, p_rows = _analyze_pivot_block(piv, meta, alpha=alpha)
            friedman_rows.extend(f_rows)
            by_dataset_pairs.extend(p_rows)

        # 2. Global pooled across all targets present in `sc_df` (aligned on `(target, round_idx, fold_idx)`)
        piv_global = (
            sc_df.pivot_table(
                index=["target", "round_idx", "fold_idx"],
                columns="model_label",
                values=metric,
                aggfunc="mean",
            )
            .sort_index()
        )
        # Subset 2a: models available across ALL targets present (e.g. TL + SSDA across all 5 datasets)
        all_targets = sorted(sc_df["target"].unique())
        min_req_all = len(piv_global)
        cols_all_targets = [
            c for c in piv_global.columns if piv_global[c].notna().sum() == min_req_all
        ]
        f_strats_sc = sorted(set(sc_df["fold_strategy"].astype(str)))
        if len(cols_all_targets) >= 2 and min_req_all >= 2:
            meta_all = {
                "scope": f"GLOBAL_ALL{len(all_targets)}_TARGETS",
                "source_config": str(sc),
                "target": "+".join(all_targets),
                "fold_strategy": "+".join(f_strats_sc),
                "metric": metric,
                "methodological_note": "",
            }
            f_rows, p_rows = _analyze_pivot_block(
                piv_global[cols_all_targets], meta_all, alpha=alpha, include_all_ssda_pairwise=True
            )
            friedman_rows.extend(f_rows)
            global_pairs.extend(p_rows)

        # Subset 2b: Bearing targets with DG (e.g. CWRU_12k, CWRU_48k, PU) if DG models present
        dg_df = sc_df[sc_df["protocol"] == "DG"]
        if not dg_df.empty:
            dg_targets = sorted(dg_df["target"].unique())
            if len(dg_targets) >= 2 and len(dg_targets) < len(all_targets):
                sub_dg_sc = sc_df[sc_df["target"].isin(dg_targets)]
                piv_bearing = (
                    sub_dg_sc.pivot_table(
                        index=["target", "round_idx", "fold_idx"],
                        columns="model_label",
                        values=metric,
                        aggfunc="mean",
                    )
                    .sort_index()
                )
                n_b = len(piv_bearing)
                cols_bearing = [c for c in piv_bearing.columns if piv_bearing[c].notna().sum() == n_b]
                if len(cols_bearing) >= 2 and n_b >= 2:
                    meta_b = {
                        "scope": f"GLOBAL_BEARING{len(dg_targets)}_WITH_DG",
                        "source_config": str(sc),
                        "target": "+".join(dg_targets),
                        "fold_strategy": "+".join(f_strats_sc),
                        "metric": metric,
                        "methodological_note": "",
                    }
                    f_rows, p_rows = _analyze_pivot_block(
                        piv_bearing[cols_bearing], meta_b, alpha=alpha, include_all_ssda_pairwise=False
                    )
                    friedman_rows.extend(f_rows)
                    global_pairs.extend(p_rows)

        # Subset 2c: Auxiliary deduplicated canonical-fold check when coupled_loco has multiple rounds
        if "coupled_loco" in f_strats_sc and int(sc_df["round_idx"].nunique()) > 1:
            piv_dedup = (
                sc_df.groupby(["target", "fold_idx", "model_label"], as_index=False)[metric]
                .mean()
                .pivot_table(
                    index=["target", "fold_idx"],
                    columns="model_label",
                    values=metric,
                )
                .sort_index()
            )
            n_d = len(piv_dedup)
            cols_dedup = [c for c in piv_dedup.columns if piv_dedup[c].notna().sum() == n_d]
            if len(cols_dedup) >= 2 and n_d >= 2:
                meta_d = {
                    "scope": f"GLOBAL_ALL{len(all_targets)}_CANONICAL_FOLDS_DEDUP",
                    "source_config": str(sc),
                    "target": "+".join(all_targets),
                    "fold_strategy": "coupled_loco",
                    "metric": metric,
                    "methodological_note": (
                        "Auxiliary canonical-fold aggregation averaging repeated seeds per "
                        "(target, fold_idx) to guard against pseudoreplication under coupled_loco."
                    ),
                }
                f_rows, p_rows = _analyze_pivot_block(
                    piv_dedup[cols_dedup], meta_d, alpha=alpha, include_all_ssda_pairwise=False
                )
                friedman_rows.extend(f_rows)
                global_pairs.extend(p_rows)

    df_by_dataset = pd.DataFrame(by_dataset_pairs)
    df_global = pd.DataFrame(global_pairs)
    df_friedman = pd.DataFrame(friedman_rows)

    written_files: List[str] = []
    if out_dir is not None:
        out_p = Path(out_dir).expanduser().resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        for fname, frame in (
            ("statistical_tests_by_dataset.csv", df_by_dataset),
            ("statistical_tests_global.csv", df_global),
            ("friedman_nemenyi_summary.csv", df_friedman),
        ):
            target_f = out_p / fname
            tmp_f = target_f.with_suffix(".csv.tmp")
            frame.to_csv(tmp_f, index=False)
            tmp_f.replace(target_f)
            written_files.append(str(target_f))

        md_path = out_p / "statistical_tests_summary.md"
        _write_statistical_markdown(
            md_path=md_path,
            df_friedman=df_friedman,
            df_global=df_global,
            df_by_dataset=df_by_dataset,
            metric=metric,
            alpha=alpha,
        )
        written_files.append(str(md_path))

    return {
        "df_by_dataset": df_by_dataset,
        "df_global": df_global,
        "df_friedman": df_friedman,
        "metric": metric,
        "alpha": float(alpha),
        "written_files": written_files,
    }


def _write_statistical_markdown(
    md_path: Path,
    df_friedman: pd.DataFrame,
    df_global: pd.DataFrame,
    df_by_dataset: pd.DataFrame,
    metric: str,
    alpha: float,
) -> None:
    lines: List[str] = [
        f"# Análise Estatística Não-Paramétrica Pareada (`{metric}`, alpha={alpha})",
        "",
        "## 1. Testes Omnibus de Friedman e Distância Crítica de Nemenyi",
        "",
    ]
    if df_friedman.empty:
        lines.append("_Sem blocos pareados suficientes para Friedman._")
    else:
        lines.append("| Escopo | Família | N blocos | k modelos | chi2 | p-valor | CD Nemenyi | Top Ranks |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for _, r in df_friedman.iterrows():
            chi2_s = f"{r['friedman_chi2']:.3f}" if pd.notna(r["friedman_chi2"]) else "—"
            p_s = f"{r['friedman_p']:.4g}" if pd.notna(r["friedman_p"]) else "—"
            cd_s = f"{r['nemenyi_cd_0_05']:.4f}" if pd.notna(r["nemenyi_cd_0_05"]) else "—"
            lines.append(
                f"| {r['scope']} | {r['family']} | {int(r['n_blocks'])} | {int(r['n_models'])} | "
                f"{chi2_s} | {p_s} | {cd_s} | {r['top_mean_ranks']} |"
            )

    lines.extend(["", "## 2. Comparações Globais Pareadas (Wilcoxon + Holm-Bonferroni)", ""])
    if df_global.empty:
        lines.append("_Sem comparações globais disponíveis._")
    else:
        lines.append("| Escopo | Família | Modelo A | Modelo B | N | Delta Médio (p.p.) | r Rank-Bisserial | W/T/L | p_raw | p_holm | Sig |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        sub_g = df_global[df_global["comparison_family"] != "SSDA_All_Pairwise"]
        for _, r in sub_g.iterrows():
            wtl = f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}"
            sig = "SIM" if bool(r["significant_0_05"]) else "não"
            lines.append(
                f"| {r['scope']} | {r['comparison_family']} | {r['model_a']} | {r['model_b']} | "
                f"{int(r['n_pairs'])} | {r['mean_diff_pp']:+.2f} | {r['rank_biserial_r']:+.3f} | "
                f"{wtl} | {r['p_raw']:.4g} | {r['p_holm']:.4g} | {sig} |"
            )

    tmp_md = md_path.with_suffix(".md.tmp")
    tmp_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_md.replace(md_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Executa testes estatísticos não-paramétricos pareados sobre fold_level_results.csv."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Diretório de execução contendo `fold_level_results.csv` (ou `jobs/*/metrics.json`).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Caminho direto opcional para `fold_level_results.csv`.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Diretório de saída dos CSVs/Markdown (default: `<run-dir>/statistical_tests`).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="macro_f1",
        choices=["macro_f1", "accuracy", "balanced_accuracy", "roc_auc_ovr"],
        help="Métrica avaliada nos testes pareados (default: macro_f1).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Nível de significância para Nemenyi e Holm-Bonferroni (default: 0.05).",
    )
    args = parser.parse_args(argv)

    if args.input_csv is None and args.run_dir is None:
        parser.error("Informe --run-dir ou --input-csv.")

    out_dir = args.out_dir
    if out_dir is None:
        base_dir = args.run_dir if args.run_dir is not None else args.input_csv.parent
        out_dir = Path(base_dir).expanduser().resolve() / "statistical_tests"

    source = args.input_csv if args.input_csv is not None else args.run_dir
    res = run_statistical_analysis(
        fold_source=source,
        out_dir=out_dir,
        metric=args.metric,
        alpha=float(args.alpha),
    )
    print(
        json.dumps(
            {
                "metric": res["metric"],
                "alpha": res["alpha"],
                "n_by_dataset_rows": int(len(res["df_by_dataset"])),
                "n_global_rows": int(len(res["df_global"])),
                "n_friedman_rows": int(len(res["df_friedman"])),
                "written_files": res["written_files"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

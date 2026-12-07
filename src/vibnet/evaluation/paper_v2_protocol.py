"""
Self-contained implementation of the definitive TabVibNet `paper_v2_all6_smote` protocol
(`src.vibnet.evaluation.paper_v2_protocol`).

Key methodological guarantees (100% additive, zero changes to legacy modules/results):
  1. Single round (`seed=42`), `full_141` features, ZERO physical unit conversion
     (`g -> m/s^2` forbidden).
  2. Strict signal preprocessing order:
     `(1) linear detrend per window -> (2) RMS normalization from detrended reference`.
  3. Strict tabular scaling/oversampling order:
     `(1) fit StandardScaler on REAL training samples only -> (2) intra-dataset SMOTE`
     (never touching validation or test).
  4. `All6_SMOTE` pretraining pool (6 strict 1-second sources: `IMS` capped at 1,000 +
     5 datasets with intra-dataset SMOTE up to 1,000 each -> 6,000 windows total; `UOC` excluded).
  5. `DG` (8 classes, SMOTE train-only, Full Fine-Tuning, evaluated zero-shot using raw
     arithmetic mean of `HUST`, `UORED`, `MFPT` detrended `RMS_ref`, no `PU` block).
  6. `DA` (5 classes, intermediate Full Fine-Tuning saved; per-fold LOCO copy + 10%/90%
     recording-level split [SHA-256 grouped for PU]; `RMS_ref` from 10% labeled normals in
     `CWRU_12k`/`PU` and from 10% own fault windows in `CWRU_48k` [no `CWRU_12k`];
     16-d embeddings via `embedder + tabnet.encoder` in `.eval()`; pure Euclidean centroids
     WITHOUT L2 normalization; PyTorch Full Fine-Tuning preserving all 5 output logits).
  7. `TL` (5 targets, TabNet Full Fine-Tuning with `CWRU_48k` using its own train windows
     for `RMS_ref`) + 4 `vibdata` baselines (`RF`, `SVM`, `LightGBM`, `TabNet Scratch`)
     run ONLY in `TL` directly on `data/processed/<target>` WITHOUT VibNet RMS normalization.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

from src.vibnet.data.registry import get_dataset_spec
from src.vibnet.evaluation.balancing import trim_single_remainder_sample
from src.vibnet.evaluation.da_dg_tl_protocol import (
    WindowRecord,
    assert_zero_recording_overlap,
    audit_pseudo_labels,
    build_recording_key,
    compute_safe_lgbm_min_child_samples,
    create_loco_ssda_fold_splits,
    create_source_recording_split,
    load_dataset_window_records,
    map_to_harmonized_class,
    parse_window_filename,
)
from src.vibnet.evaluation.da_dg_tl_runner import (
    NativeTLRecord,
    _aggregate_loco_fold_metrics,
    _extract_141_features_checked,
    _is_normal_raw_class,
    atomic_write_json,
    build_tl_loco_folds,
    load_native_tl_dataset_records,
    resolve_tl_condition_group,
    resolve_unnormalized_dataset_root,
)
from src.vibnet.evaluation.metrics import compute_fold_metrics
from src.vibnet.preprocessing.signal_norm import (
    EPSILON_RMS,
    compute_reference_rms,
    detrend_linear_window,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

PRETRAIN_POOL_SOURCES: Tuple[str, ...] = (
    "IMS",
    "HUST",
    "UORED",
    "MFPT",
    "Mechanical_Gear",
    "Electric_Motor",
)
SUPERVISED_BEARING_SOURCES: Tuple[str, ...] = ("HUST", "UORED", "MFPT")
DG_DA_TARGETS: Tuple[str, ...] = ("CWRU_12k", "CWRU_48k", "PU")
TL_ALL_TARGETS: Tuple[str, ...] = ("CWRU_12k", "CWRU_48k", "PU", "HUST_Gearbox", "UOEMD")

DG_8_CLASSES: Tuple[str, ...] = (
    "Healthy",
    "Ball",
    "Inner Race",
    "Outer Race",
    "Cage",
    "Inner & Outer Race",
    "Inner Race & Ball",
    "Outer Race & Ball",
)
DG_8_CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(DG_8_CLASSES)}

DA_5_CLASSES: Tuple[str, ...] = (
    "Healthy",
    "Ball",
    "Inner Race",
    "Outer Race",
    "Inner & Outer Race",
)
DA_5_CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(DA_5_CLASSES)}
_HARM_TO_DA5_NAME: Dict[str, str] = {
    "Normal": "Healthy",
    "Ball": "Ball",
    "Inner": "Inner Race",
    "Outer": "Outer Race",
    "Inner & Outer": "Inner & Outer Race",
}
_HARM_TO_DG8_ID: Dict[str, int] = {
    "Normal": 0,
    "Ball": 1,
    "Inner": 2,
    "Outer": 3,
    "Inner & Outer": 5,
}


def map_to_dg_8_class(dataset: str, raw_class: str) -> Tuple[str, int]:
    """
    Map source (`UORED`, `HUST`, `MFPT`) and bearing target (`CWRU_12k`, `CWRU_48k`, `PU`)
    raw folder labels onto the exact 8-class DG vocabulary (`DG_8_CLASSES`, IDs `0..7`).
    """
    ds = "HUST" if dataset == "HUST_Bearing" else str(dataset)
    rc = raw_class if str(raw_class).startswith("Class_") else f"Class_{raw_class}"

    if ds == "UORED" and rc == "Class_Cage":
        return "Cage", 4
    if ds == "HUST" and rc == "Class_44":
        return "Inner Race & Ball", 6
    if ds == "HUST" and rc == "Class_46":
        return "Outer Race & Ball", 7

    harm_name, _ = map_to_harmonized_class(ds, rc, allow_mfpt_normal=(ds == "MFPT"))
    if harm_name is None or harm_name not in _HARM_TO_DG8_ID:
        raise ValueError(
            f"Cannot map ({dataset}, {raw_class}) to 8-class DG vocabulary (got {harm_name})."
        )
    cid = _HARM_TO_DG8_ID[harm_name]
    return DG_8_CLASSES[cid], cid


def map_to_da_5_class(dataset: str, raw_class: str) -> Tuple[Optional[str], Optional[int]]:
    """
    Map `UORED`, `HUST`, `MFPT`, `CWRU_12k`, `CWRU_48k`, and `PU` onto the filtered
    5-class DA vocabulary (`DA_5_CLASSES`, IDs `0..4`), excluding `Class_Cage`, `Class_44`,
    `Class_46`, and `MFPT/Class_23`.
    """
    harm_name, harm_id = map_to_harmonized_class(dataset, raw_class, allow_mfpt_normal=False)
    if harm_name is None or harm_id is None:
        return None, None
    return _HARM_TO_DA5_NAME[harm_name], int(harm_id)


def load_ims_stratified_cap_exact_1000(
    data_root: str | Path,
    seed: int = 42,
    max_windows: int = 1000,
    load_waveforms: bool = True,
) -> Tuple[List[WindowRecord], Optional[List[np.ndarray]]]:
    """
    Exact deterministic stratified cap for `IMS` (`500 Class_6` across all 6 conditions +
    `500` proportional fault windows across `Class_7..Class_12`, fixing `initial_rem_fault`
    so the sum is guaranteed to equal `max_windows == 1000`).
    """
    ds_dir = Path(data_root) / "IMS"
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"IMS dataset directory not found: {ds_dir}")

    all_files = sorted(ds_dir.rglob("*.npy"))
    if not all_files:
        raise ValueError(f"No .npy files found under {ds_dir}")

    if max_windows <= 0 or len(all_files) <= max_windows:
        selected_files = all_files
    else:
        normal_by_cond: Dict[str, List[Path]] = defaultdict(list)
        fault_by_stratum: Dict[Tuple[str, str], List[Path]] = defaultdict(list)
        for fp in all_files:
            rel = fp.relative_to(ds_dir).parts
            if len(rel) != 3:
                raise ValueError(f"Invalid directory nesting depth ({len(rel)} != 3) for '{fp}'.")
            cond_name, raw_cls, _ = rel
            if raw_cls == "Class_6":
                normal_by_cond[cond_name].append(fp)
            else:
                fault_by_stratum[(cond_name, raw_cls)].append(fp)

        total_fault_avail = sum(len(v) for v in fault_by_stratum.values())
        total_norm_avail = sum(len(v) for v in normal_by_cond.values())
        target_norm = min(total_norm_avail, max_windows // 2)
        target_fault = min(total_fault_avail, max_windows - target_norm)
        if target_norm + target_fault < max_windows:
            target_norm = min(total_norm_avail, max_windows - target_fault)

        selected_set: List[Path] = []
        norm_conds = sorted(normal_by_cond.keys())
        rem_norm = target_norm
        for idx_c, cond_name in enumerate(norm_conds):
            pool = sorted(normal_by_cond[cond_name])
            c_left = len(norm_conds) - idx_c
            quota = min(len(pool), int(round(rem_norm / float(max(c_left, 1)))))
            token = f"IMS_CAP_EXACT::{int(seed)}::{cond_name}::Class_6"
            rng = random.Random(int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16))
            shuffled = list(pool)
            rng.shuffle(shuffled)
            selected_set.extend(shuffled[:quota])
            rem_norm -= quota

        strata = sorted(fault_by_stratum.keys())
        if strata and target_fault > 0:
            quotas: Dict[Tuple[str, str], int] = {}
            floor_per_stratum = min(15, max(1, target_fault // (2 * len(strata))))
            allocated = 0
            for st in strata:
                q = min(len(fault_by_stratum[st]), floor_per_stratum)
                quotas[st] = q
                allocated += q
            initial_rem_fault = max(0, target_fault - allocated)
            rem_fault = initial_rem_fault
            if initial_rem_fault > 0:
                spare_total = sum(len(fault_by_stratum[st]) - quotas[st] for st in strata)
                if spare_total > 0:
                    fractional: List[Tuple[float, Tuple[str, str]]] = []
                    for st in strata:
                        spare = len(fault_by_stratum[st]) - quotas[st]
                        exact_add = (initial_rem_fault * spare) / float(spare_total)
                        int_add = min(spare, int(math.floor(exact_add)))
                        quotas[st] += int_add
                        rem_fault -= int_add
                        fractional.append((exact_add - int_add, st))
                    for _, st in sorted(fractional, key=lambda x: (-x[0], x[1])):
                        if rem_fault <= 0:
                            break
                        if quotas[st] < len(fault_by_stratum[st]):
                            quotas[st] += 1
                            rem_fault -= 1

            for st in strata:
                cond_name, raw_cls = st
                pool = sorted(fault_by_stratum[st])
                token = f"IMS_CAP_EXACT::{int(seed)}::{cond_name}::{raw_cls}"
                rng = random.Random(int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16))
                shuffled = list(pool)
                rng.shuffle(shuffled)
                selected_set.extend(shuffled[: quotas[st]])

        selected_files = sorted(selected_set)

    records: List[WindowRecord] = []
    waveforms: Optional[List[np.ndarray]] = [] if load_waveforms else None
    for fpath in selected_files:
        cond_name, raw_cls, fname = fpath.relative_to(ds_dir).parts
        rec_prefix, w_idx = parse_window_filename(fname)
        rec_key = build_recording_key("IMS", cond_name, raw_cls, rec_prefix)
        records.append(
            WindowRecord(
                sample_id=f"IMS/{cond_name}/{raw_cls}/{fname}",
                dataset="IMS",
                condition=cond_name,
                raw_class=raw_cls,
                harmonized_class=None,
                harmonized_class_id=None,
                recording_prefix=rec_prefix,
                recording_key=rec_key,
                window_index=w_idx,
                recording_sha256="",
            )
        )
        if waveforms is not None:
            arr = np.load(fpath, allow_pickle=False)
            waveforms.append(np.asarray(arr, dtype=np.float64).reshape(-1))

    return records, waveforms


def compute_waterfill_smote_targets(
    y_int: Sequence[int],
    target_total: int = 1000,
) -> Dict[int, int]:
    """
    Compute per-class integer counts summing to `target_total` while keeping every class
    `>= original_count` and filling the smallest classes first (waterfill equalization).
    """
    counts = Counter(int(c) for c in y_int)
    if not counts:
        raise ValueError("y_int cannot be empty.")
    cur_total = sum(counts.values())
    if cur_total > target_total:
        raise ValueError(
            f"Dataset already has {cur_total} windows > target_total={target_total}."
        )
    targets = {c: int(n) for c, n in counts.items()}
    remaining = int(target_total) - cur_total
    while remaining > 0:
        min_val = min(targets.values())
        smallest_classes = sorted(c for c, v in targets.items() if v == min_val)
        for c in smallest_classes:
            if remaining <= 0:
                break
            targets[c] += 1
            remaining -= 1
    assert sum(targets.values()) == int(target_total)
    assert all(targets[c] >= counts[c] for c in counts)
    return targets


def apply_safe_intra_dataset_smote(
    X_scaled: np.ndarray,
    y_int: Sequence[int],
    target_total: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Apply `SMOTE` strictly inside already-standardized training features (`StandardScaler`
    fitted beforehand on real training samples only):
      - `k_neighbors = min(5, min_class_count - 1)` to protect tiny classes such as
        `Electric_Motor/Class_Healthy` (`4` windows -> `k_neighbors = 3`).
      - When `target_total` is given (e.g., `1000` for `All6_SMOTE`), fills up to
        `target_total` via `compute_waterfill_smote_targets`.
      - When `target_total is None` (e.g., DG 8-class / DA 5-class source balancing),
        uses `sampling_strategy="not majority"` to equalize all training classes.
    """
    from imblearn.over_sampling import SMOTE

    X_arr = np.asarray(X_scaled, dtype=np.float32)
    y_arr = np.asarray(y_int, dtype=np.int64).reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] != len(y_arr) or len(y_arr) == 0:
        raise ValueError("X_scaled and y_int must be matching 2D/1D non-empty arrays.")

    counts_before = dict(sorted(Counter(y_arr.tolist()).items()))
    min_cnt = min(counts_before.values())
    if min_cnt < 2:
        raise ValueError(
            f"SMOTE requires at least 2 samples per class; found counts={counts_before}."
        )
    k_neighbors = min(5, min_cnt - 1)

    if target_total is not None:
        if len(y_arr) == int(target_total):
            return (
                X_arr.copy(),
                y_arr.copy(),
                {
                    "applied": False,
                    "reason": "already_at_target_total",
                    "k_neighbors": int(k_neighbors),
                    "counts_before": counts_before,
                    "counts_after": counts_before,
                    "n_before": int(len(y_arr)),
                    "n_after": int(len(y_arr)),
                },
            )
        strategy: Any = compute_waterfill_smote_targets(y_arr.tolist(), target_total=int(target_total))
    else:
        strategy = "not majority"

    smote = SMOTE(
        sampling_strategy=strategy,
        k_neighbors=int(k_neighbors),
        random_state=int(seed),
    )
    X_res, y_res = smote.fit_resample(X_arr, y_arr)
    counts_after = dict(sorted(Counter(y_res.tolist()).items()))
    return (
        np.asarray(X_res, dtype=np.float32),
        np.asarray(y_res, dtype=np.int64),
        {
            "applied": True,
            "k_neighbors": int(k_neighbors),
            "counts_before": counts_before,
            "counts_after": counts_after,
            "n_before": int(len(y_arr)),
            "n_after": int(len(y_res)),
        },
    )


def detrend_and_rms_normalize(
    waveforms: Sequence[np.ndarray],
    rms_ref: float,
) -> List[np.ndarray]:
    """Enforce VibNet order: (1) linear detrend per window -> (2) divide by detrended RMS_ref."""
    denom = max(float(rms_ref), EPSILON_RMS)
    out: List[np.ndarray] = []
    for w in waveforms:
        det = np.asarray(detrend_linear_window(w), dtype=np.float64)
        out.append((det / denom).astype(np.float32))
    return out


def compute_detrended_rms_ref(waveforms: Sequence[np.ndarray]) -> float:
    """Compute reference RMS strictly after linear detrending every reference window."""
    if not waveforms:
        raise ValueError("Cannot compute RMS_ref from an empty sequence of windows.")
    det = [np.asarray(detrend_linear_window(w), dtype=np.float64) for w in waveforms]
    return float(compute_reference_rms(det))


def _set_tabnet_gbn_virtual_batch_size(network: nn.Module, vbs: int) -> None:
    """Align every GhostBatchNorm `virtual_batch_size` to `bs` so no chunk ever has size 1."""
    for mod in network.modules():
        if hasattr(mod, "virtual_batch_size"):
            mod.virtual_batch_size = int(vbs)


def extract_tabnet_classifier_latent(
    clf_or_net: Any,
    X_scaled: np.ndarray,
    device: Any,
) -> np.ndarray:
    """
    Extract aggregated 16-d latent embeddings `Z = sum(steps_out, dim=0)` from a
    `TabNetClassifier` (or its `.network`) in `.eval()` mode (`embedder -> tabnet.encoder`).
    Confirmed identical to the input of `network.tabnet.final_mapping`.
    """
    net = clf_or_net.network if hasattr(clf_or_net, "network") else clf_or_net
    net.eval()
    net.embedder.eval()
    net.tabnet.encoder.eval()
    with torch.no_grad():
        x_t = torch.tensor(
            np.asarray(X_scaled, dtype=np.float32), dtype=torch.float32, device=device
        )
        embedded = net.embedder(x_t)
        steps_out, _ = net.tabnet.encoder(embedded)
        latent = torch.sum(torch.stack(steps_out, dim=0), dim=0)
        return latent.detach().cpu().numpy().astype(np.float32)


def compute_pure_euclidean_centroid_pseudo_labels(
    Z_labeled: np.ndarray,
    y_labeled: Sequence[int],
    Z_unlabeled: np.ndarray,
    expected_classes: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Compute class centroids exclusively from `(Z_labeled, y_labeled)` and assign each
    unlabeled embedding `z in Z_unlabeled` its nearest centroid using PURE Euclidean
    distance (WITHOUT L2 normalization). Never accesses hidden ground-truth `y_unlabeled`.
    """
    Z_L = np.asarray(Z_labeled, dtype=np.float64)
    y_L = np.asarray(y_labeled, dtype=np.int64).reshape(-1)
    Z_U = np.asarray(Z_unlabeled, dtype=np.float64)

    if Z_L.ndim != 2 or Z_U.ndim != 2 or Z_L.shape[1] != Z_U.shape[1]:
        raise ValueError(f"Mismatched latent shapes: Z_L={Z_L.shape}, Z_U={Z_U.shape}.")
    if Z_L.shape[0] != len(y_L) or len(y_L) == 0:
        raise ValueError("Z_labeled and y_labeled must have the same non-zero length.")

    classes_present = (
        sorted({int(c) for c in expected_classes if int(c) in set(y_L.tolist())})
        if expected_classes is not None
        else sorted({int(c) for c in y_L.tolist()})
    )
    if not classes_present:
        raise ValueError("No valid classes in y_labeled.")

    proto_list = [np.mean(Z_L[y_L == cid], axis=0) for cid in classes_present]
    prototypes = np.stack(proto_list, axis=0)
    class_arr = np.asarray(classes_present, dtype=np.int64)

    if len(Z_U) == 0:
        return {
            "y_pseudo": np.empty((0,), dtype=np.int64),
            "class_ids": tuple(classes_present),
            "prototypes": prototypes.astype(np.float32),
            "min_distances": np.empty((0,), dtype=np.float64),
            "predicted_counts_by_class": {int(c): 0 for c in classes_present},
            "metric_name": "pure_euclidean_no_l2_norm",
        }

    diffs = Z_U[:, None, :] - prototypes[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    nearest_cols = np.argmin(dists, axis=1)
    y_pseudo = class_arr[nearest_cols].astype(np.int64)
    min_distances = dists[np.arange(len(Z_U)), nearest_cols].astype(np.float64)
    counts = {int(c): int(np.sum(y_pseudo == int(c))) for c in classes_present}

    return {
        "y_pseudo": y_pseudo,
        "class_ids": tuple(classes_present),
        "prototypes": prototypes.astype(np.float32),
        "min_distances": min_distances,
        "predicted_counts_by_class": counts,
        "metric_name": "pure_euclidean_no_l2_norm",
    }


def _snapshot_module_params(mod: nn.Module) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in mod.state_dict().items()}


def finetune_copied_tabnet_network_pytorch(
    source_network: nn.Module,
    X_train_scaled: np.ndarray,
    y_train_canonical: Sequence[int],
    num_classes: int,
    seed: int,
    hp: Mapping[str, Any],
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Perform genuine Full Fine-Tuning (unfrozen encoder + linear head) on a clean
    `copy.deepcopy(source_network)` in pure PyTorch, strictly preserving the fixed
    `num_classes` output alignment (preventing `TabNetClassifier(..., warm_start=True)`
    from remapping partial target classes onto `0..K_present-1`).

    Uses the exact `TabNetClassifier` loss: `CrossEntropyLoss - lambda_sparse * M_loss`,
    balanced class weights computed exclusively from `y_train_canonical`, gradient
    clipping (`clip_value`), `virtual_batch_size = batch_size`, and
    `trim_single_remainder_sample` against `N % batch_size == 1`.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = copy.deepcopy(source_network).to(dev)
    if int(net.tabnet.final_mapping.out_features) != int(num_classes):
        raise AssertionError(
            f"Head out_features ({net.tabnet.final_mapping.out_features}) != expected {num_classes}."
        )

    for p in net.parameters():
        p.requires_grad = True

    enc_before = _snapshot_module_params(net.tabnet.encoder)
    head_before = _snapshot_module_params(net.tabnet.final_mapping)

    X_arr = np.asarray(X_train_scaled, dtype=np.float32)
    y_arr = np.asarray(y_train_canonical, dtype=np.int64).reshape(-1)
    bs = min(int(hp.get("batch_size", 64)), max(2, len(X_arr)))
    trimmed = False
    if len(X_arr) > bs and (len(X_arr) % bs == 1):
        X_t_list, y_t_list, trimmed = trim_single_remainder_sample(
            X_arr.tolist(), y_arr.tolist(), batch_size=bs, seed=int(seed)
        )
        X_fit = np.asarray(X_t_list, dtype=np.float32)
        y_fit = np.asarray(y_t_list, dtype=np.int64)
    else:
        X_fit = X_arr
        y_fit = y_arr

    _set_tabnet_gbn_virtual_batch_size(net, bs)

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    # Balanced class weights strictly over classes present in y_fit
    counts = np.bincount(y_fit, minlength=int(num_classes)).astype(np.float64)
    n_present = max(int(np.sum(counts > 0)), 1)
    cls_weights = np.where(
        counts > 0,
        float(len(y_fit)) / (float(n_present) * np.maximum(counts, 1.0)),
        0.0,
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cls_weights, dtype=torch.float32, device=dev)
    )
    lr = float(hp.get("lr_finetune", 0.01))
    lambda_sparse = float(hp.get("lambda_sparse", 0.001))
    clip_value = float(hp.get("clip_value", 1.0))
    max_epochs = int(hp.get("finetune_max_epochs", 40))
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    ds = TensorDataset(
        torch.tensor(X_fit, dtype=torch.float32),
        torch.tensor(y_fit, dtype=torch.long),
    )
    gen = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, generator=gen, drop_last=False)

    net.train()
    last_loss = 0.0
    for _ in range(max_epochs):
        for bx, by in loader:
            bx = bx.to(dev)
            by = by.to(dev)
            optimizer.zero_grad()
            logits, m_loss = net(bx)
            ce = criterion(logits, by)
            loss = ce - lambda_sparse * m_loss
            loss.backward()
            if clip_value > 0:
                clip_grad_norm_(net.parameters(), clip_value)
            optimizer.step()
            last_loss = float(loss.detach().cpu().item())

    net.eval()
    assert int(net.tabnet.final_mapping.out_features) == int(num_classes)

    enc_after = _snapshot_module_params(net.tabnet.encoder)
    head_after = _snapshot_module_params(net.tabnet.final_mapping)
    enc_diff = max(
        float(np.max(np.abs(enc_after[k] - enc_before[k])))
        for k in enc_before
        if enc_before[k].dtype.kind == "f"
    )
    head_diff = max(
        float(np.max(np.abs(head_after[k] - head_before[k])))
        for k in head_before
        if head_before[k].dtype.kind == "f"
    )

    info = {
        "n_train_before_trim": int(len(X_arr)),
        "n_train_after_trim": int(len(X_fit)),
        "trimmed_single_remainder": bool(trimmed),
        "batch_size": int(bs),
        "max_epochs": int(max_epochs),
        "lr": float(lr),
        "lambda_sparse": float(lambda_sparse),
        "clip_value": float(clip_value),
        "last_batch_loss": float(last_loss),
        "encoder_param_max_abs_diff": float(enc_diff),
        "head_param_max_abs_diff": float(head_diff),
        "head_out_features": int(net.tabnet.final_mapping.out_features),
    }
    return net, info


def predict_tabnet_network_pytorch(
    net: nn.Module,
    X_test_scaled: np.ndarray,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic `.eval()` inference on a PyTorch TabNet network."""
    dev = device or next(net.parameters()).device
    net.eval()
    with torch.no_grad():
        x_t = torch.tensor(
            np.asarray(X_test_scaled, dtype=np.float32), dtype=torch.float32, device=dev
        )
        logits, _ = net(x_t)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float64)
        preds = np.argmax(probs, axis=1).astype(np.int64)
    return preds, probs


def evaluate_fixed_head_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_proba: Optional[np.ndarray],
    num_head_classes: int,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """
    Evaluate predictions of a fixed `num_head_classes` classifier (`8` for DG, `5` for DA)
    over target samples whose classes may be a subset of `0..num_head_classes-1`:
      - Any prediction falling in a class absent from the target counts as a real error in
        `Accuracy`, `Balanced Accuracy`, and `Macro-F1` over `target_present_ids`.
      - Also records `out_of_target_prediction_count`, `out_of_target_prediction_rate`,
        and `roc_auc_ovr` (renormalized over `target_present_ids` with `roc_auc_valid`).
    """
    y_t = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if len(y_t) != len(y_p) or len(y_t) == 0:
        raise ValueError("y_true and y_pred must have equal non-zero length.")

    target_present_ids = sorted(int(c) for c in np.unique(y_t))
    active_union_ids = sorted(int(c) for c in (set(y_t.tolist()) | set(y_p.tolist())))
    out_of_target_mask = ~np.isin(y_p, target_present_ids)
    out_of_target_count = int(np.sum(out_of_target_mask))
    out_of_target_rate = float(out_of_target_count) / float(len(y_t))

    acc = float(accuracy_score(y_t, y_p))
    bal_acc = float(balanced_accuracy_score(y_t, y_p))
    macro_f1_present = float(
        f1_score(y_t, y_p, labels=target_present_ids, average="macro", zero_division=0)
    )
    macro_f1_union = float(
        f1_score(y_t, y_p, labels=active_union_ids, average="macro", zero_division=0)
    )

    roc_auc_val: Optional[float] = None
    roc_auc_valid = False
    roc_auc_raw_val: Optional[float] = None
    roc_auc_raw_valid = False
    if y_proba is not None and len(target_present_ids) >= 2:
        p_arr = np.asarray(y_proba, dtype=np.float64)
        if p_arr.shape == (len(y_t), int(num_head_classes)):
            sub_p = p_arr[:, target_present_ids]
            row_sums = np.sum(sub_p, axis=1, keepdims=True)
            if np.all(np.isfinite(sub_p)):
                sub_norm = np.where(
                    row_sums > 0.0,
                    sub_p / np.maximum(row_sums, 1e-12),
                    1.0 / float(len(target_present_ids)),
                )
                y_t_contig = np.searchsorted(target_present_ids, y_t)
                try:
                    if len(target_present_ids) == 2:
                        roc_auc_val = float(roc_auc_score(y_t_contig, sub_norm[:, 1]))
                    else:
                        roc_auc_val = float(
                            roc_auc_score(
                                y_t_contig, sub_norm, multi_class="ovr", average="macro"
                            )
                        )
                    roc_auc_valid = True
                except ValueError:
                    roc_auc_val = None
                    roc_auc_valid = False

                try:
                    raw_aucs = [
                        float(roc_auc_score((y_t == c).astype(np.int64), p_arr[:, c]))
                        for c in target_present_ids
                    ]
                    roc_auc_raw_val = float(np.mean(raw_aucs))
                    roc_auc_raw_valid = True
                except ValueError:
                    roc_auc_raw_val = None
                    roc_auc_raw_valid = False

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1_present,
        "macro_f1_including_phantom_classes": macro_f1_union,
        "roc_auc_ovr": roc_auc_val,
        "roc_auc_valid": bool(roc_auc_valid),
        "roc_auc_ovr_raw": roc_auc_raw_val,
        "roc_auc_ovr_raw_valid": bool(roc_auc_raw_valid),
        "target_present_classes": [class_names[c] for c in target_present_ids],
        "out_of_target_prediction_count": out_of_target_count,
        "out_of_target_prediction_rate": out_of_target_rate,
        "n_test_samples": int(len(y_t)),
    }


def _aggregate_eval_folds(fold_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ("accuracy", "balanced_accuracy", "macro_f1")
    agg: Dict[str, Any] = {"n_folds": len(fold_results)}
    for k in keys:
        vals = [float(f[k]) for f in fold_results]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals, ddof=0))
    auc_vals = [
        float(f["roc_auc_ovr"])
        for f in fold_results
        if f.get("roc_auc_valid") and f.get("roc_auc_ovr") is not None
    ]
    agg["roc_auc_ovr_mean"] = float(np.mean(auc_vals)) if auc_vals else None
    agg["roc_auc_ovr_std"] = float(np.std(auc_vals, ddof=0)) if auc_vals else None
    agg["roc_auc_valid_folds"] = len(auc_vals)
    auc_raw_vals = [
        float(f["roc_auc_ovr_raw"])
        for f in fold_results
        if f.get("roc_auc_ovr_raw_valid") and f.get("roc_auc_ovr_raw") is not None
    ]
    agg["roc_auc_ovr_raw_mean"] = float(np.mean(auc_raw_vals)) if auc_raw_vals else None
    agg["roc_auc_ovr_raw_std"] = float(np.std(auc_raw_vals, ddof=0)) if auc_raw_vals else None
    agg["roc_auc_ovr_raw_valid_folds"] = len(auc_raw_vals)
    agg["out_of_target_prediction_count"] = sum(
        int(f.get("out_of_target_prediction_count", 0)) for f in fold_results
    )
    n_test_tot = sum(int(f.get("n_test_samples", 0)) for f in fold_results)
    agg["n_test_samples"] = n_test_tot
    agg["out_of_target_prediction_rate"] = (
        float(agg["out_of_target_prediction_count"]) / float(n_test_tot)
        if n_test_tot > 0
        else 0.0
    )
    return agg


def _fit_supervised_tabnet_classifier(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    seed: int,
    hp: Mapping[str, Any],
    pretrainer: Optional[Any] = None,
    fixed_epochs: Optional[int] = None,
) -> Any:
    """
    Fit `TabNetClassifier` (optionally initialized from `pretrainer` via `from_unsupervised`),
    enforcing `virtual_batch_size = batch_size` and `trim_single_remainder_sample`.
    """
    from pytorch_tabnet.tab_model import TabNetClassifier

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    X_arr = np.asarray(X_train_scaled, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    bs = min(int(hp.get("batch_size", 64)), max(2, len(X_arr)))
    if len(X_arr) > bs and (len(X_arr) % bs == 1):
        idxs_rows = [[float(i)] for i in range(len(X_arr))]
        kept, _, _ = trim_single_remainder_sample(
            idxs_rows, y_arr.tolist(), batch_size=bs, seed=int(seed)
        )
        keep_idx = np.asarray([int(r[0]) for r in kept], dtype=np.int64)
        X_fit = X_arr[keep_idx]
        y_fit = y_arr[keep_idx]
    else:
        X_fit = X_arr
        y_fit = y_arr

    clf = TabNetClassifier(
        n_d=int(hp.get("n_d", 16)),
        n_a=int(hp.get("n_a", 16)),
        n_steps=int(hp.get("n_steps", 4)),
        gamma=float(hp.get("gamma", 1.3)),
        n_independent=int(hp.get("n_independent", 2)),
        n_shared=int(hp.get("n_shared", 2)),
        lambda_sparse=float(hp.get("lambda_sparse", 0.001)),
        clip_value=float(hp.get("clip_value", 1.0)),
        mask_type=str(hp.get("mask_type", "sparsemax")),
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": float(hp.get("lr_finetune", 0.01))},
        seed=int(seed),
        verbose=0,
    )
    fit_kwargs: Dict[str, Any] = {
        "X_train": X_fit,
        "y_train": y_fit,
        "batch_size": bs,
        "virtual_batch_size": bs,
        "drop_last": False,
        "weights": 1,
    }
    if X_val_scaled is not None and y_val is not None and len(X_val_scaled) > 0:
        fit_kwargs["eval_set"] = [
            (np.asarray(X_val_scaled, dtype=np.float32), np.asarray(y_val, dtype=np.int64))
        ]
        fit_kwargs["max_epochs"] = int(hp.get("finetune_max_epochs", 40))
        fit_kwargs["patience"] = int(hp.get("finetune_patience", 10))
    else:
        fit_kwargs["max_epochs"] = int(fixed_epochs or hp.get("finetune_max_epochs", 40))
        fit_kwargs["patience"] = 0

    if pretrainer is not None:
        fit_kwargs["from_unsupervised"] = pretrainer

    clf.fit(**fit_kwargs)
    return clf


class PaperV2Context:
    """In-memory waveform and source-feature cache for the `paper_v2_all6_smote` pipeline."""

    def __init__(
        self,
        run_dir: Path,
        config: Mapping[str, Any],
        project_root: Path = PROJECT_ROOT,
    ):
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.config = dict(config)
        self.project_root = Path(project_root)
        self.seed = int(self.config.get("seed", 42))
        self.hp = dict(self.config.get("tabnet_hyperparameters", {}))
        self._native_dedup_cache: Dict[str, Tuple[List[NativeTLRecord], List[np.ndarray]]] = {}
        self._vibdata_cache: Dict[str, Tuple[List[NativeTLRecord], List[np.ndarray]]] = {}
        self._source_pool_cache: Optional[Dict[str, Any]] = None

    def get_native_target(
        self, dataset_name: str, dedup_pu_sha256: bool = True
    ) -> Tuple[List[NativeTLRecord], List[np.ndarray]]:
        key = f"{dataset_name}::{dedup_pu_sha256}"
        if key not in self._native_dedup_cache:
            root = resolve_unnormalized_dataset_root(dataset_name, self.project_root)
            recs, waves = load_native_tl_dataset_records(
                dataset_name=dataset_name,
                data_root=root,
                load_waveforms=True,
                deduplicate_identical_recordings_by_sha256=(dedup_pu_sha256 and dataset_name == "PU"),
            )
            assert waves is not None
            self._native_dedup_cache[key] = (recs, waves)
        return self._native_dedup_cache[key]

    def get_vibdata_target(self, dataset_name: str) -> Tuple[List[NativeTLRecord], List[np.ndarray]]:
        """Load directly from `data/processed/<target>` (or `MFPT` harmonized) without RMS norm."""
        if dataset_name not in self._vibdata_cache:
            baselines_root = self.project_root / "data" / "processed"
            # MFPT in data/processed_tl/detrended preserves 1.0 s windows without RMS norm
            root = (
                self.project_root / "data" / "processed_tl" / "detrended"
                if dataset_name == "MFPT"
                else baselines_root
            )
            recs, waves = load_native_tl_dataset_records(
                dataset_name=dataset_name,
                data_root=root,
                load_waveforms=True,
                deduplicate_identical_recordings_by_sha256=(dataset_name == "PU"),
            )
            assert waves is not None
            self._vibdata_cache[dataset_name] = (recs, waves)
        return self._vibdata_cache[dataset_name]

    def prepare_source_pool_features(self) -> Dict[str, Any]:
        """
        Load all 6 pretraining sources (`IMS` capped at 1,000 + `HUST`, `UORED`, `MFPT`,
        `Mechanical_Gear`, `Electric_Motor`), perform leak-free 80/20 recording split
        for supervised bearing sources (`HUST`, `UORED`, `MFPT`), apply:
          `(1) detrend -> (2) per-source healthy RMS_ref (NO unit conversion) -> (3) 141 features`
        and fit `source_scaler` strictly on REAL training windows before SMOTE.
        """
        if self._source_pool_cache is not None:
            return self._source_pool_cache

        pre_cfg = self.config.get("pretraining", {})
        sources = tuple(pre_cfg.get("sources", PRETRAIN_POOL_SOURCES))
        cap_ims = int(pre_cfg.get("cap_per_dataset", 1000))
        healthy_map = dict(pre_cfg.get("healthy_class_by_source", {}))

        all_recs: List[WindowRecord] = []
        all_waves: List[np.ndarray] = []
        for s_name in sources:
            root = resolve_unnormalized_dataset_root(s_name, self.project_root)
            if s_name == "IMS":
                recs, waves = load_ims_stratified_cap_exact_1000(
                    data_root=root,
                    seed=self.seed,
                    max_windows=cap_ims,
                    load_waveforms=True,
                )
            else:
                recs, waves = load_dataset_window_records(
                    dataset_name=s_name,
                    data_root=root,
                    load_waveforms=True,
                    deduplicate_identical_recordings_by_sha256=False,
                )
            assert waves is not None
            all_recs.extend(recs)
            all_waves.extend(waves)

        parts, manifest = create_source_recording_split(
            records=all_recs,
            seed=self.seed,
            val_fraction=float(pre_cfg.get("val_fraction_for_supervised_sources", 0.20)),
            source_config_id="S5_All6",
            include_additional_unsupervised_for_pretraining=True,
        )

        pretrain_train_set = set(int(i) for i in parts["pretrain_train"])
        source_val_set = set(int(i) for i in parts["source_val"]) | set(
            int(i) for i in parts["pretrain_only_val"]
        )
        assert pretrain_train_set.isdisjoint(source_val_set)

        # Step 1 & 2: detrend -> healthy RMS_ref per source (strictly from train split, NO unit conversion)
        rms_refs: Dict[str, float] = {}
        X_all_141 = np.zeros((len(all_recs), 141), dtype=np.float32)

        for s_name in sources:
            ds_idxs = [i for i, r in enumerate(all_recs) if r.dataset == s_name]
            healthy_cls = healthy_map.get(s_name)
            healthy_train_waves = [
                all_waves[i]
                for i in ds_idxs
                if i in pretrain_train_set
                and (
                    (healthy_cls is not None and all_recs[i].raw_class == healthy_cls)
                    or _is_normal_raw_class(s_name, all_recs[i].raw_class)
                )
            ]
            if not healthy_train_waves:
                raise ValueError(f"Source '{s_name}' has 0 healthy training windows.")
            r_ref = compute_detrended_rms_ref(healthy_train_waves)
            rms_refs[s_name] = float(r_ref)
            norm_waves = detrend_and_rms_normalize(
                [all_waves[i] for i in ds_idxs], rms_ref=r_ref
            )
            X_all_141[ds_idxs] = _extract_141_features_checked(norm_waves, s_name)

        # Fit StandardScaler strictly on REAL training windows before any SMOTE
        pretrain_idxs = sorted(pretrain_train_set)
        source_scaler = StandardScaler()
        source_scaler.fit(X_all_141[pretrain_idxs])
        X_all_scaled = source_scaler.transform(X_all_141).astype(np.float32)

        self._source_pool_cache = {
            "sources": sources,
            "all_recs": all_recs,
            "parts": parts,
            "manifest": manifest,
            "rms_refs": rms_refs,
            "X_all_141": X_all_141,
            "X_all_scaled": X_all_scaled,
            "source_scaler": source_scaler,
        }
        return self._source_pool_cache

    def save_or_load_pretrainer(self) -> Tuple[Any, Dict[str, float], StandardScaler, Path]:
        pre_dir = self.run_dir / "pretrain"
        pt_zip = pre_dir / f"tabnet_pretrainer_All6_SMOTE_seed{self.seed}.zip"
        scaler_npz = pre_dir / "source_scaler.npz"
        rms_json = pre_dir / "source_rms_refs.json"
        if pt_zip.is_file() and scaler_npz.is_file() and rms_json.is_file():
            from pytorch_tabnet.pretraining import TabNetPretrainer

            pt = TabNetPretrainer()
            pt.load_model(str(pt_zip))
            rms_refs = json.loads(rms_json.read_text(encoding="utf-8"))["rms_refs"]
            sc_data = np.load(scaler_npz)
            scaler = StandardScaler()
            scaler.mean_ = sc_data["mean"]
            scaler.scale_ = sc_data["scale"]
            scaler.var_ = sc_data["var"]
            scaler.n_samples_seen_ = int(sc_data["n_samples_seen"][0])
            scaler.n_features_in_ = int(len(scaler.mean_))
            return pt, {k: float(v) for k, v in rms_refs.items()}, scaler, pt_zip

        raise FileNotFoundError(
            f"Pretrainer artifacts not found in {pre_dir}. Run stage 'pretrain' first."
        )


def run_stage_pretrain(ctx: PaperV2Context) -> Dict[str, Any]:
    """
    Stage 1 (`All6_SMOTE`): build the 6,000-window hybrid pool (1,000 `IMS` +
    intra-dataset SMOTE up to 1,000 for each of the other 5 standardized sources) and
    train the 100% unsupervised `TabNetPretrainer`.
    """
    from pytorch_tabnet.pretraining import TabNetPretrainer

    pre_dir = ctx.run_dir / "pretrain"
    sentinel = pre_dir / "COMPLETED.json"
    pt_stem = pre_dir / f"tabnet_pretrainer_All6_SMOTE_seed{ctx.seed}"
    pt_zip = Path(str(pt_stem) + ".zip")

    if sentinel.is_file() and pt_zip.is_file():
        return json.loads(sentinel.read_text(encoding="utf-8"))

    t0 = time.time()
    pre_dir.mkdir(parents=True, exist_ok=True)
    pool = ctx.prepare_source_pool_features()
    all_recs: List[WindowRecord] = pool["all_recs"]
    parts = pool["parts"]
    pretrain_train_set = set(int(i) for i in parts["pretrain_train"])
    X_all_scaled: np.ndarray = pool["X_all_scaled"]
    rms_refs: Dict[str, float] = pool["rms_refs"]
    scaler: StandardScaler = pool["source_scaler"]

    cap = int(ctx.config.get("pretraining", {}).get("cap_per_dataset", 1000))
    balanced_blocks: List[np.ndarray] = []
    smote_audit: Dict[str, Any] = {}

    for s_name in pool["sources"]:
        ds_train_idxs = [
            i for i in sorted(pretrain_train_set) if all_recs[i].dataset == s_name
        ]
        X_ds = X_all_scaled[ds_train_idxs]
        if s_name == "IMS":
            assert len(X_ds) == cap, f"Expected exact {cap} IMS windows, got {len(X_ds)}"
            balanced_blocks.append(X_ds)
            smote_audit[s_name] = {
                "applied": False,
                "policy": "stratified_undersampling_exact_cap",
                "n_before": int(len(X_ds)),
                "n_after": int(len(X_ds)),
            }
        else:
            raw_classes = sorted({all_recs[i].raw_class for i in ds_train_idxs})
            cls_to_id = {c: idx for idx, c in enumerate(raw_classes)}
            y_local = np.asarray([cls_to_id[all_recs[i].raw_class] for i in ds_train_idxs])
            X_bal, _, s_meta = apply_safe_intra_dataset_smote(
                X_scaled=X_ds,
                y_int=y_local,
                target_total=cap,
                seed=ctx.seed,
            )
            assert len(X_bal) == cap
            balanced_blocks.append(X_bal)
            smote_audit[s_name] = s_meta

    X_pretrain_6000 = np.vstack(balanced_blocks).astype(np.float32)
    assert X_pretrain_6000.shape == (len(pool["sources"]) * cap, 141)

    random.seed(ctx.seed)
    np.random.seed(ctx.seed)
    torch.manual_seed(ctx.seed)
    hp = ctx.hp
    bs = int(hp.get("batch_size", 64))
    pretrainer = TabNetPretrainer(
        n_d=int(hp.get("n_d", 16)),
        n_a=int(hp.get("n_a", 16)),
        n_steps=int(hp.get("n_steps", 4)),
        gamma=float(hp.get("gamma", 1.3)),
        n_independent=int(hp.get("n_independent", 2)),
        n_shared=int(hp.get("n_shared", 2)),
        mask_type=str(hp.get("mask_type", "sparsemax")),
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": float(hp.get("lr_pretrain", 0.02))},
        seed=ctx.seed,
        verbose=0,
    )
    pretrainer.fit(
        X_train=X_pretrain_6000,
        max_epochs=int(hp.get("pretrain_epochs", 30)),
        batch_size=bs,
        virtual_batch_size=bs,
        pretraining_ratio=0.5,
        drop_last=False,
    )
    pretrainer.save_model(str(pt_stem))

    np.savez(
        pre_dir / "source_scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        var=scaler.var_,
        n_samples_seen=np.asarray([scaler.n_samples_seen_], dtype=np.int64),
    )
    atomic_write_json(
        pre_dir / "source_rms_refs.json",
        {
            "physical_unit_conversion": False,
            "signal_order": "detrend_linear -> rms_ref",
            "rms_refs": rms_refs,
        },
    )
    elapsed = round(time.time() - t0, 3)
    payload = {
        "status": "COMPLETED",
        "stage": "pretrain",
        "pool_name": "All6_SMOTE",
        "sources": list(pool["sources"]),
        "total_pretrain_windows": int(X_pretrain_6000.shape[0]),
        "input_dim": int(X_pretrain_6000.shape[1]),
        "cap_per_dataset": int(cap),
        "smote_audit": smote_audit,
        "rms_refs": rms_refs,
        "pretrainer_zip": str(pt_zip),
        "elapsed_seconds": elapsed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(sentinel, payload)
    return payload


def run_stage_dg(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Stage 2 (`DG_8Classes`):
      - Trains an 8-class TabNet model (copied pretrained encoder + random 8-class head,
        Full Fine-Tuning) on `HUST`, `UORED`, `MFPT` balanced in train-only via SMOTE after
        `source_scaler` (early stopping strictly on `source_val`).
      - Evaluates zero-shot on `CWRU_12k`, `CWRU_48k` (`by_severity`), and `PU` using
        `detrend -> divide by raw arithmetic mean of the 3 source RMS_refs (NO unit conversion)`
        -> `141 features -> source_scaler.transform`.
    """
    pretrainer, rms_refs, scaler, pt_zip = ctx.save_or_load_pretrainer()
    pool = ctx.prepare_source_pool_features()
    all_recs: List[WindowRecord] = pool["all_recs"]
    parts = pool["parts"]
    X_all_scaled: np.ndarray = pool["X_all_scaled"]

    dg_cfg = ctx.config.get("dg", {})
    dg_sources = set(dg_cfg.get("sources", SUPERVISED_BEARING_SOURCES))
    train_pool_idxs = [
        i for i in sorted(parts["pretrain_train"]) if all_recs[i].dataset in dg_sources
    ]
    val_pool_idxs = [
        i
        for i in sorted(set(parts["source_val"]) | set(parts["pretrain_only_val"]))
        if all_recs[i].dataset in dg_sources
    ]
    assert set(train_pool_idxs).isdisjoint(set(val_pool_idxs))

    y_tr_raw = np.asarray(
        [map_to_dg_8_class(all_recs[i].dataset, all_recs[i].raw_class)[1] for i in train_pool_idxs],
        dtype=np.int64,
    )
    y_val = np.asarray(
        [map_to_dg_8_class(all_recs[i].dataset, all_recs[i].raw_class)[1] for i in val_pool_idxs],
        dtype=np.int64,
    )
    X_tr_bal, y_tr_bal, smote_dg = apply_safe_intra_dataset_smote(
        X_scaled=X_all_scaled[train_pool_idxs],
        y_int=y_tr_raw,
        target_total=None,
        seed=ctx.seed,
    )

    dg_dir = ctx.run_dir / "dg"
    dg_dir.mkdir(parents=True, exist_ok=True)
    dg_stem = dg_dir / f"dg_8class_model_seed{ctx.seed}"
    dg_zip = Path(str(dg_stem) + ".zip")
    from pytorch_tabnet.tab_model import TabNetClassifier

    if dg_zip.is_file():
        dg_clf = TabNetClassifier()
        dg_clf.load_model(str(dg_zip))
    else:
        dg_clf = _fit_supervised_tabnet_classifier(
            X_train_scaled=X_tr_bal,
            y_train=y_tr_bal,
            X_val_scaled=X_all_scaled[val_pool_idxs],
            y_val=y_val,
            seed=ctx.seed,
            hp=ctx.hp,
            pretrainer=pretrainer,
        )
        dg_clf.save_model(str(dg_stem))

    assert int(dg_clf.network.tabnet.final_mapping.out_features) == 8

    # Raw arithmetic mean of the 3 source detrended RMS_refs (NO g -> m/s^2 conversion!)
    rms_ref_dg_arith = float(
        np.mean([float(rms_refs["HUST"]), float(rms_refs["UORED"]), float(rms_refs["MFPT"])])
    )
    grouping_map = dict(dg_cfg.get("target_loco_grouping", {}))
    active_targets = list(targets) if targets else list(dg_cfg.get("targets", DG_DA_TARGETS))

    results: List[Dict[str, Any]] = []
    for tgt in active_targets:
        job_id = f"DG_8Classes__{tgt}__seed{ctx.seed}"
        job_dir = dg_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_native_target(tgt, dedup_pu_sha256=True)
        norm_waves = detrend_and_rms_normalize(tgt_waves, rms_ref=rms_ref_dg_arith)
        X_tgt_141 = _extract_141_features_checked(norm_waves, tgt)
        X_tgt_scaled = scaler.transform(X_tgt_141).astype(np.float32)
        y_tgt_all = np.asarray(
            [map_to_dg_8_class(tgt, r.raw_class)[1] for r in tgt_recs], dtype=np.int64
        )

        # Zero-shot evaluation once, sliced across the target's official LOCO folds
        preds_all, probs_all = predict_tabnet_network_pytorch(
            dg_clf.network, X_tgt_scaled, device=dg_clf.device
        )
        g_mode = str(
            grouping_map.get(tgt, "by_severity" if tgt == "CWRU_48k" else "native_condition")
        )
        folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
        sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

        per_fold: List[Dict[str, Any]] = []
        for fold in sel_folds:
            te_idx = list(fold.test_indices)
            fm = evaluate_fixed_head_predictions(
                y_true=y_tgt_all[te_idx],
                y_pred=preds_all[te_idx],
                y_proba=probs_all[te_idx],
                num_head_classes=8,
                class_names=DG_8_CLASSES,
            )
            fm["fold_index"] = int(fold.fold_index)
            fm["test_condition"] = fold.test_condition
            per_fold.append(fm)

        summary = _aggregate_eval_folds(per_fold)
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "DG",
            "source_pool": "All6_SMOTE",
            "supervised_sources": sorted(dg_sources),
            "target": tgt,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "num_classes": 8,
            "classes": list(DG_8_CLASSES),
            "physical_unit_conversion": False,
            "rms_ref_arithmetic_mean": rms_ref_dg_arith,
            "source_rms_refs_used": {s: float(rms_refs[s]) for s in SUPERVISED_BEARING_SOURCES},
            "source_smote_audit": smote_dg,
            "shared_pretrainer_zip": str(pt_zip),
            "dg_model_zip": str(dg_zip),
            "elapsed_seconds": elapsed,
            "summary": summary,
            "per_fold": per_fold,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "DG",
                "target": tgt,
                "seed": ctx.seed,
                "macro_f1_mean": float(summary["macro_f1_mean"]),
                "accuracy_mean": float(summary["accuracy_mean"]),
                "balanced_accuracy_mean": float(summary["balanced_accuracy_mean"]),
                "roc_auc_ovr_mean": summary["roc_auc_ovr_mean"],
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results



def _fit_default_tabnet_scratch_classifier(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    max_epochs: int = 100,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Fit `TabNetClassifier` (Scratch) using `pytorch-tabnet==4.1.0` library defaults
    (`n_d=8`, `n_a=8`, `n_steps=3`, `gamma=1.3`, `lr=0.02`, `lambda_sparse=0.001`,
    `scheduler_fn=None`, `max_epochs=100`, `weights=0`, `eval_set=None`), applying only
    the minimal batch-size adjustments required on small LOCO folds so `drop_last=True`
    and `batch_size=1024` never produce zero gradient updates.
    """
    from pytorch_tabnet.tab_model import TabNetClassifier

    X_arr = np.asarray(X_train_scaled, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    bs = min(1024, max(2, len(X_arr)))
    vbs = min(128, bs)
    trimmed = False
    if len(X_arr) > bs and (len(X_arr) % bs == 1):
        X_t_list, y_t_list, trimmed = trim_single_remainder_sample(
            X_arr.tolist(), y_arr.tolist(), batch_size=bs, seed=int(seed)
        )
        X_fit = np.asarray(X_t_list, dtype=np.float32)
        y_fit = np.asarray(y_t_list, dtype=np.int64)
    else:
        X_fit = X_arr
        y_fit = y_arr

    clf = TabNetClassifier(seed=int(seed), verbose=0)
    clf.fit(
        X_train=X_fit,
        y_train=y_fit,
        max_epochs=int(max_epochs),
        batch_size=int(bs),
        virtual_batch_size=int(vbs),
        drop_last=False,
        weights=0,
    )
    raw_history = getattr(clf.history, "history", {})
    loss_hist = list(raw_history.get("loss", [])) if isinstance(raw_history, dict) else []
    audit = {
        "batch_size": int(bs),
        "virtual_batch_size": int(vbs),
        "max_epochs": int(max_epochs),
        "n_train_before_trim": int(len(X_arr)),
        "n_train_after_trim": int(len(X_fit)),
        "trimmed_single_remainder": bool(trimmed),
        "n_epochs_recorded": int(len(loss_hist)),
        "last_train_loss": float(loss_hist[-1]) if loss_hist else 0.0,
    }
    return clf, audit


def run_stage_tl_baselines_default(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
    tabnet_max_epochs: int = 100,
) -> List[Dict[str, Any]]:
    """
    Additive TL baseline runner (`TL_BASELINES_DEFAULT`) using library default
    hyperparameters for `RandomForestClassifier`, `SVC` (with `probability=True`),
    `LGBMClassifier`, and `TabNetClassifier` (Scratch, with minimal fold-size guards),
    evaluated on the exact same `data/processed` LOCO splits as `run_stage_tl_baselines`.
    """
    from lightgbm import LGBMClassifier

    tl_cfg = ctx.config.get("tl", {})
    grouping_map = dict(tl_cfg.get("target_loco_grouping", {}))
    active_targets = list(targets) if targets else list(tl_cfg.get("targets", TL_ALL_TARGETS))
    tl_dir = ctx.run_dir / "tl"
    results: List[Dict[str, Any]] = []

    hyperparameters_audit = {
        "RandomForest_Default": {
            "library": "scikit-learn",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1},
            "defaults": {
                "n_estimators": 100,
                "class_weight": None,
                "criterion": "gini",
                "max_depth": None,
                "max_features": "sqrt",
            },
        },
        "SVM_Default": {
            "library": "scikit-learn",
            "explicit": {"probability": True, "random_state": int(ctx.seed)},
            "defaults": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None},
        },
        "LightGBM_Default": {
            "library": "lightgbm",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1, "verbosity": -1},
            "defaults": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "num_leaves": 31,
                "min_child_samples": 20,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "class_weight": None,
            },
        },
        "TabNet_Scratch_Default": {
            "library": "pytorch-tabnet",
            "explicit_constructor": {"seed": int(ctx.seed), "verbose": 0},
            "defaults_constructor": {
                "n_d": 8,
                "n_a": 8,
                "n_steps": 3,
                "gamma": 1.3,
                "n_independent": 2,
                "n_shared": 2,
                "lambda_sparse": 0.001,
                "mask_type": "sparsemax",
                "lr": 0.02,
                "scheduler_fn": None,
            },
            "minimal_fold_adjustments": {
                "batch_size": "min(1024, max(2, len(X_train)))",
                "virtual_batch_size": "min(128, batch_size)",
                "drop_last": False,
                "trim_single_remainder_sample": True,
                "eval_set": None,
                "weights": 0,
                "max_epochs": int(tabnet_max_epochs),
            },
        },
    }

    for tgt in active_targets:
        job_id = f"TL_Baselines_Default__{tgt}__seed{ctx.seed}"
        job_dir = tl_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_vibdata_target(tgt)
        native_classes = sorted({r.raw_class for r in tgt_recs})
        cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
        expected_ids = list(range(len(native_classes)))
        y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

        # Standard vibdata preprocessing (NO VibNet RMS normalization!)
        X_all_raw = _extract_141_features_checked(tgt_waves, tgt)

        g_mode = str(
            grouping_map.get(
                tgt,
                "by_severity"
                if tgt == "CWRU_48k"
                else ("by_speed" if tgt == "HUST_Gearbox" else "native_condition"),
            )
        )
        folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
        sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

        model_names = (
            "RandomForest_Default",
            "SVM_Default",
            "LightGBM_Default",
            "TabNet_Scratch_Default",
        )
        per_model_folds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
        tabnet_fit_audit: List[Dict[str, Any]] = []

        for fold in sel_folds:
            tr_idx = list(fold.train_indices)
            te_idx = list(fold.test_indices)
            y_tr = y_all[tr_idx]
            y_te = y_all[te_idx]

            fold_scaler = StandardScaler()
            X_tr_scaled = fold_scaler.fit_transform(X_all_raw[tr_idx]).astype(np.float32)
            X_te_scaled = fold_scaler.transform(X_all_raw[te_idx]).astype(np.float32)

            # 1. RandomForest (defaults)
            rf = RandomForestClassifier(random_state=ctx.seed, n_jobs=-1)
            rf.fit(X_tr_scaled, y_tr)
            rf_pred = np.asarray(rf.predict(X_te_scaled), dtype=np.int64)
            rf_prob = np.asarray(rf.predict_proba(X_te_scaled), dtype=np.float64)
            rf_fm = evaluate_fixed_head_predictions(
                y_te, rf_pred, rf_prob, len(expected_ids), native_classes
            )
            rf_fm["test_condition"] = fold.test_condition
            per_model_folds["RandomForest_Default"].append(rf_fm)

            # 2. SVM (defaults + probability=True)
            svm = SVC(probability=True, random_state=ctx.seed)
            svm.fit(X_tr_scaled, y_tr)
            svm_pred = np.asarray(svm.predict(X_te_scaled), dtype=np.int64)
            svm_prob = np.asarray(svm.predict_proba(X_te_scaled), dtype=np.float64)
            svm_fm = evaluate_fixed_head_predictions(
                y_te, svm_pred, svm_prob, len(expected_ids), native_classes
            )
            svm_fm["test_condition"] = fold.test_condition
            per_model_folds["SVM_Default"].append(svm_fm)

            # 3. LightGBM (defaults)
            lgbm = LGBMClassifier(random_state=ctx.seed, n_jobs=-1, verbosity=-1)
            lgbm.fit(X_tr_scaled, y_tr)
            lg_pred = np.asarray(lgbm.predict(X_te_scaled), dtype=np.int64)
            lg_prob = np.asarray(lgbm.predict_proba(X_te_scaled), dtype=np.float64)
            lg_fm = evaluate_fixed_head_predictions(
                y_te, lg_pred, lg_prob, len(expected_ids), native_classes
            )
            lg_fm["test_condition"] = fold.test_condition
            per_model_folds["LightGBM_Default"].append(lg_fm)

            # 4. TabNet Scratch (defaults + minimal fold-size guards)
            tn_clf, tn_audit = _fit_default_tabnet_scratch_classifier(
                X_train_scaled=X_tr_scaled,
                y_train=y_tr,
                seed=ctx.seed,
                max_epochs=int(tabnet_max_epochs),
            )
            tn_audit["fold_index"] = int(fold.fold_index)
            tn_audit["test_condition"] = fold.test_condition
            tabnet_fit_audit.append(tn_audit)
            tn_pred = np.asarray(tn_clf.predict(X_te_scaled), dtype=np.int64)
            tn_prob = np.asarray(tn_clf.predict_proba(X_te_scaled), dtype=np.float64)
            tn_fm = evaluate_fixed_head_predictions(
                y_te, tn_pred, tn_prob, len(expected_ids), native_classes
            )
            tn_fm["test_condition"] = fold.test_condition
            per_model_folds["TabNet_Scratch_Default"].append(tn_fm)

        models_summary = {
            m_name: {
                "summary": _aggregate_eval_folds(folds_list),
                "per_fold": folds_list,
            }
            for m_name, folds_list in per_model_folds.items()
        }
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "TL_BASELINES_DEFAULT",
            "baseline_preset": "library_defaults",
            "rms_norm_applied": False,
            "preprocessing_scope": "vibdata_default_only_no_vibnet_rms",
            "target": tgt,
            "target_native_classes": native_classes,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "hyperparameters_audit": hyperparameters_audit,
            "tabnet_fit_audit": tabnet_fit_audit,
            "elapsed_seconds": elapsed,
            "models": models_summary,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "TL_BASELINES_DEFAULT",
                "baseline_preset": "library_defaults",
                "rms_norm_applied": False,
                "target": tgt,
                "seed": ctx.seed,
                "models_macro_f1": {
                    m_name: float(m_data["summary"]["macro_f1_mean"])
                    for m_name, m_data in models_summary.items()
                },
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results


def run_stage_da(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Stage 3 (`DA_SSDA_10_90`):
      - Intermediate model: 5-class TabNet Full Fine-Tuning on `HUST`, `UORED`, `MFPT`
        (filtered to 5 classes, SMOTE on train-only after `source_scaler`).
      - Per-fold LOCO: copies intermediate network cleanly, samples 10% recordings per
        class (`min_recordings_per_class=1`, SHA-256 grouped on `PU`), detrends -> computes
        `RMS_ref` exclusively on 10% normals (`CWRU_12k`/`PU`) or 10% own fault windows
        (`CWRU_48k`, NO `CWRU_12k`), normalizes 100% of fold windows -> extracts 141 features
        -> fits `fold_scaler` on `10% + 90%` -> extracts 16-d embeddings in `.eval()` ->
        assigns pure Euclidean centroids (NO L2 norm) -> Full Fine-Tuning in pure PyTorch
        preserving all 5 logits -> evaluates on held-out test fold.
    """
    pretrainer, _, _, pt_zip = ctx.save_or_load_pretrainer()
    pool = ctx.prepare_source_pool_features()
    all_recs: List[WindowRecord] = pool["all_recs"]
    parts = pool["parts"]
    X_all_scaled: np.ndarray = pool["X_all_scaled"]

    da_cfg = ctx.config.get("da", {})
    da_sources = set(da_cfg.get("sources", SUPERVISED_BEARING_SOURCES))
    tr_idxs = [i for i in sorted(parts["source_train"]) if all_recs[i].dataset in da_sources]
    val_idxs = [i for i in sorted(parts["source_val"]) if all_recs[i].dataset in da_sources]
    assert set(tr_idxs).isdisjoint(set(val_idxs))

    tr_mapped = [map_to_da_5_class(all_recs[i].dataset, all_recs[i].raw_class) for i in tr_idxs]
    val_mapped = [map_to_da_5_class(all_recs[i].dataset, all_recs[i].raw_class) for i in val_idxs]
    assert all(m[1] is not None for m in tr_mapped)
    assert all(m[1] is not None for m in val_mapped)

    y_tr_5 = np.asarray([int(m[1]) for m in tr_mapped], dtype=np.int64)  # type: ignore[arg-type]
    y_val_5 = np.asarray([int(m[1]) for m in val_mapped], dtype=np.int64)  # type: ignore[arg-type]

    X_tr_bal, y_tr_bal, smote_da = apply_safe_intra_dataset_smote(
        X_scaled=X_all_scaled[tr_idxs],
        y_int=y_tr_5,
        target_total=None,
        seed=ctx.seed,
    )

    da_dir = ctx.run_dir / "da"
    da_dir.mkdir(parents=True, exist_ok=True)
    da_stem = da_dir / f"da_5class_intermediate_seed{ctx.seed}"
    da_zip = Path(str(da_stem) + ".zip")
    from pytorch_tabnet.tab_model import TabNetClassifier

    if da_zip.is_file():
        inter_clf = TabNetClassifier()
        inter_clf.load_model(str(da_zip))
    else:
        inter_clf = _fit_supervised_tabnet_classifier(
            X_train_scaled=X_tr_bal,
            y_train=y_tr_bal,
            X_val_scaled=X_all_scaled[val_idxs],
            y_val=y_val_5,
            seed=ctx.seed,
            hp=ctx.hp,
            pretrainer=pretrainer,
        )
        inter_clf.save_model(str(da_stem))

    assert int(inter_clf.network.tabnet.final_mapping.out_features) == 5
    inter_net_snapshot = _snapshot_module_params(inter_clf.network)

    grouping_map = dict(da_cfg.get("target_loco_grouping", {}))
    labeled_frac = float(da_cfg.get("labeled_fraction_per_class", 0.10))
    min_rec = int(da_cfg.get("min_recordings_per_class", 1))
    adapt_hp = {**ctx.hp, **dict(da_cfg.get("adaptation_hyperparameters", {}))}
    if "lr" in adapt_hp:
        adapt_hp["lr_finetune"] = adapt_hp["lr"]
    if "max_epochs" in adapt_hp:
        adapt_hp["finetune_max_epochs"] = adapt_hp["max_epochs"]

    active_targets = list(targets) if targets else list(da_cfg.get("targets", DG_DA_TARGETS))
    results: List[Dict[str, Any]] = []

    for tgt in active_targets:
        job_id = f"DA_SSDA10__{tgt}__seed{ctx.seed}"
        job_dir = da_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_native_target(tgt, dedup_pu_sha256=True)
        # Attach DA 5-class IDs explicitly
        y_tgt_5 = np.asarray(
            [int(map_to_da_5_class(tgt, r.raw_class)[1]) for r in tgt_recs],  # type: ignore[arg-type]
            dtype=np.int64,
        )
        g_mode = str(
            grouping_map.get(tgt, "by_severity" if tgt == "CWRU_48k" else "native_condition")
        )
        cond_groups = [
            resolve_tl_condition_group(tgt, r.condition, grouping_mode=g_mode)
            for r in tgt_recs
        ]
        all_folds = create_loco_ssda_fold_splits(
            records=tgt_recs,
            seed=ctx.seed,
            condition_group_labels=cond_groups,
            labeled_fraction=labeled_frac,
            min_recordings_per_class=min_rec,
            label_attr="raw_class",
        )
        sel_folds = (
            all_folds[: int(max_loco_folds)] if max_loco_folds is not None else all_folds
        )

        per_fold: List[Dict[str, Any]] = []
        fold_manifests: List[Dict[str, Any]] = []
        pl_auds: List[Dict[str, Any]] = []

        for fold in sel_folds:
            l_idxs = list(fold.labeled_indices)
            u_idxs = list(fold.unlabeled_indices)
            te_idxs = list(fold.test_indices)
            assert set(l_idxs).isdisjoint(set(u_idxs))
            assert set(l_idxs).isdisjoint(set(te_idxs))
            assert set(u_idxs).isdisjoint(set(te_idxs))

            # Clean copy per fold from intermediate 5-class network
            fold_base_net = copy.deepcopy(inter_clf.network).to(inter_clf.device)

            # Leak-free RMS_ref from D_L ONLY (normal for CWRU_12k/PU; own D_L for CWRU_48k)
            if tgt == "CWRU_48k":
                rms_indices = l_idxs
                rms_mode = "fold_labeled_10pct_own_fault_windows_no_cwru12k"
            else:
                rms_indices = [
                    i for i in l_idxs if _is_normal_raw_class(tgt, tgt_recs[i].raw_class)
                ]
                rms_mode = "fold_labeled_10pct_normal_only"
            if not rms_indices:
                raise ValueError(
                    f"DA target '{tgt}' fold '{fold.test_condition}' has 0 RMS reference windows in D_L."
                )
            assert set(rms_indices).issubset(set(l_idxs))
            assert set(rms_indices).isdisjoint(set(u_idxs))
            assert set(rms_indices).isdisjoint(set(te_idxs))

            rms_ref = compute_detrended_rms_ref([tgt_waves[i] for i in rms_indices])
            l_waves = detrend_and_rms_normalize([tgt_waves[i] for i in l_idxs], rms_ref=rms_ref)
            u_waves = detrend_and_rms_normalize([tgt_waves[i] for i in u_idxs], rms_ref=rms_ref)
            te_waves = detrend_and_rms_normalize([tgt_waves[i] for i in te_idxs], rms_ref=rms_ref)

            X_L_raw = _extract_141_features_checked(l_waves, tgt)
            X_U_raw = _extract_141_features_checked(u_waves, tgt)
            X_te_raw = _extract_141_features_checked(te_waves, tgt)

            # StandardScaler fitted strictly on fold training set (10% + 90%), never X_test
            X_train100_raw = np.vstack([X_L_raw, X_U_raw])
            fold_scaler = StandardScaler()
            fold_scaler.fit(X_train100_raw)
            X_L_scaled = fold_scaler.transform(X_L_raw).astype(np.float32)
            X_U_scaled = fold_scaler.transform(X_U_raw).astype(np.float32)
            X_te_scaled = fold_scaler.transform(X_te_raw).astype(np.float32)
            X_100_scaled = np.vstack([X_L_scaled, X_U_scaled]).astype(np.float32)

            # Extract 16-d embeddings via intermediate encoder in eval()
            Z_L = extract_tabnet_classifier_latent(fold_base_net, X_L_scaled, device=inter_clf.device)
            Z_U = extract_tabnet_classifier_latent(fold_base_net, X_U_scaled, device=inter_clf.device)
            assert Z_L.shape == (len(X_L_scaled), 16)

            y_L = y_tgt_5[l_idxs]
            y_U_hidden = y_tgt_5[u_idxs]
            y_te = y_tgt_5[te_idxs]

            pl_res = compute_pure_euclidean_centroid_pseudo_labels(
                Z_labeled=Z_L,
                y_labeled=y_L,
                Z_unlabeled=Z_U,
            )
            pl_aud = audit_pseudo_labels(
                y_true_unlabeled=y_U_hidden,
                y_pseudo_unlabeled=pl_res["y_pseudo"],
                expected_classes=sorted(set(y_L.tolist()) | set(y_U_hidden.tolist())),
            )
            pl_aud["fold_index"] = int(fold.fold_index)
            pl_aud["test_condition"] = fold.test_condition
            pl_auds.append(pl_aud)

            # Pure PyTorch Full Fine-Tuning on 100% train (D_L + pseudo-D_U) preserving 5 logits
            y_100 = np.concatenate([y_L, pl_res["y_pseudo"]], axis=0)
            adapted_net, ft_info = finetune_copied_tabnet_network_pytorch(
                source_network=fold_base_net,
                X_train_scaled=X_100_scaled,
                y_train_canonical=y_100,
                num_classes=5,
                seed=ctx.seed + int(fold.fold_index),
                hp=adapt_hp,
                device=inter_clf.device,
            )
            assert ft_info["head_out_features"] == 5

            preds_te, probs_te = predict_tabnet_network_pytorch(
                adapted_net, X_te_scaled, device=inter_clf.device
            )
            fm = evaluate_fixed_head_predictions(
                y_true=y_te,
                y_pred=preds_te,
                y_proba=probs_te,
                num_head_classes=5,
                class_names=DA_5_CLASSES,
            )
            fm["fold_index"] = int(fold.fold_index)
            fm["test_condition"] = fold.test_condition
            fm["pseudo_label_accuracy"] = pl_aud["pseudo_label_accuracy"]
            fm["pseudo_label_macro_f1"] = pl_aud["pseudo_label_macro_f1"]
            per_fold.append(fm)

            fold_manifests.append(
                {
                    "fold_index": int(fold.fold_index),
                    "test_condition": fold.test_condition,
                    "split_signature": fold.split_signature,
                    "n_labeled_recordings": len(fold.labeled_recording_keys),
                    "n_unlabeled_recordings": len(fold.unlabeled_recording_keys),
                    "n_test_recordings": len(fold.test_recording_keys),
                    "n_labeled_windows": len(l_idxs),
                    "n_unlabeled_windows": len(u_idxs),
                    "n_test_windows": len(te_idxs),
                    "rms_ref": float(rms_ref),
                    "rms_mode": rms_mode,
                    "n_rms_reference_windows": len(rms_indices),
                    "pseudo_label_accuracy": pl_aud["pseudo_label_accuracy"],
                    "pseudo_label_macro_f1": pl_aud["pseudo_label_macro_f1"],
                    "finetune_info": ft_info,
                }
            )

        # Verify shared intermediate 5-class model was NEVER mutated across folds
        inter_after = _snapshot_module_params(inter_clf.network)
        max_mut = max(
            float(np.max(np.abs(inter_after[k] - inter_net_snapshot[k])))
            for k in inter_net_snapshot
        )
        assert max_mut == 0.0, f"Intermediate 5-class network mutated: {max_mut}"

        summary = _aggregate_eval_folds(per_fold)
        pl_acc_vals = [float(a["pseudo_label_accuracy"]) for a in pl_auds]
        pl_f1_vals = [float(a["pseudo_label_macro_f1"]) for a in pl_auds]
        pl_summary = {
            "metric_name": "pure_euclidean_no_l2_norm",
            "n_folds": len(pl_auds),
            "accuracy_mean": float(np.mean(pl_acc_vals)),
            "accuracy_std": float(np.std(pl_acc_vals, ddof=0)),
            "macro_f1_mean": float(np.mean(pl_f1_vals)),
            "macro_f1_std": float(np.std(pl_f1_vals, ddof=0)),
            "per_fold": pl_auds,
        }

        atomic_write_json(job_dir / "loco_da_10_90_manifest.json", fold_manifests)
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "DA",
            "da_mode": "ssda_10_90_pure_euclidean_ft",
            "source_pool": "All6_SMOTE",
            "supervised_sources": sorted(da_sources),
            "target": tgt,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "num_classes": 5,
            "classes": list(DA_5_CLASSES),
            "source_smote_audit": smote_da,
            "shared_pretrainer_zip": str(pt_zip),
            "da_intermediate_zip": str(da_zip),
            "pseudo_label_audit": pl_summary,
            "elapsed_seconds": elapsed,
            "summary": summary,
            "per_fold": per_fold,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "DA",
                "target": tgt,
                "seed": ctx.seed,
                "macro_f1_mean": float(summary["macro_f1_mean"]),
                "accuracy_mean": float(summary["accuracy_mean"]),
                "balanced_accuracy_mean": float(summary["balanced_accuracy_mean"]),
                "roc_auc_ovr_mean": summary["roc_auc_ovr_mean"],
                "pseudo_label_accuracy_mean": pl_summary["accuracy_mean"],
                "pseudo_label_macro_f1_mean": pl_summary["macro_f1_mean"],
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results



def _fit_default_tabnet_scratch_classifier(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    max_epochs: int = 100,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Fit `TabNetClassifier` (Scratch) using `pytorch-tabnet==4.1.0` library defaults
    (`n_d=8`, `n_a=8`, `n_steps=3`, `gamma=1.3`, `lr=0.02`, `lambda_sparse=0.001`,
    `scheduler_fn=None`, `max_epochs=100`, `weights=0`, `eval_set=None`), applying only
    the minimal batch-size adjustments required on small LOCO folds so `drop_last=True`
    and `batch_size=1024` never produce zero gradient updates.
    """
    from pytorch_tabnet.tab_model import TabNetClassifier

    X_arr = np.asarray(X_train_scaled, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    bs = min(1024, max(2, len(X_arr)))
    vbs = min(128, bs)
    trimmed = False
    if len(X_arr) > bs and (len(X_arr) % bs == 1):
        X_t_list, y_t_list, trimmed = trim_single_remainder_sample(
            X_arr.tolist(), y_arr.tolist(), batch_size=bs, seed=int(seed)
        )
        X_fit = np.asarray(X_t_list, dtype=np.float32)
        y_fit = np.asarray(y_t_list, dtype=np.int64)
    else:
        X_fit = X_arr
        y_fit = y_arr

    clf = TabNetClassifier(seed=int(seed), verbose=0)
    clf.fit(
        X_train=X_fit,
        y_train=y_fit,
        max_epochs=int(max_epochs),
        batch_size=int(bs),
        virtual_batch_size=int(vbs),
        drop_last=False,
        weights=0,
    )
    raw_history = getattr(clf.history, "history", {})
    loss_hist = list(raw_history.get("loss", [])) if isinstance(raw_history, dict) else []
    audit = {
        "batch_size": int(bs),
        "virtual_batch_size": int(vbs),
        "max_epochs": int(max_epochs),
        "n_train_before_trim": int(len(X_arr)),
        "n_train_after_trim": int(len(X_fit)),
        "trimmed_single_remainder": bool(trimmed),
        "n_epochs_recorded": int(len(loss_hist)),
        "last_train_loss": float(loss_hist[-1]) if loss_hist else 0.0,
    }
    return clf, audit


def run_stage_tl_baselines_default(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
    tabnet_max_epochs: int = 100,
) -> List[Dict[str, Any]]:
    """
    Additive TL baseline runner (`TL_BASELINES_DEFAULT`) using library default
    hyperparameters for `RandomForestClassifier`, `SVC` (with `probability=True`),
    `LGBMClassifier`, and `TabNetClassifier` (Scratch, with minimal fold-size guards),
    evaluated on the exact same `data/processed` LOCO splits as `run_stage_tl_baselines`.
    """
    from lightgbm import LGBMClassifier

    tl_cfg = ctx.config.get("tl", {})
    grouping_map = dict(tl_cfg.get("target_loco_grouping", {}))
    active_targets = list(targets) if targets else list(tl_cfg.get("targets", TL_ALL_TARGETS))
    tl_dir = ctx.run_dir / "tl"
    results: List[Dict[str, Any]] = []

    hyperparameters_audit = {
        "RandomForest_Default": {
            "library": "scikit-learn",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1},
            "defaults": {
                "n_estimators": 100,
                "class_weight": None,
                "criterion": "gini",
                "max_depth": None,
                "max_features": "sqrt",
            },
        },
        "SVM_Default": {
            "library": "scikit-learn",
            "explicit": {"probability": True, "random_state": int(ctx.seed)},
            "defaults": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None},
        },
        "LightGBM_Default": {
            "library": "lightgbm",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1, "verbosity": -1},
            "defaults": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "num_leaves": 31,
                "min_child_samples": 20,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "class_weight": None,
            },
        },
        "TabNet_Scratch_Default": {
            "library": "pytorch-tabnet",
            "explicit_constructor": {"seed": int(ctx.seed), "verbose": 0},
            "defaults_constructor": {
                "n_d": 8,
                "n_a": 8,
                "n_steps": 3,
                "gamma": 1.3,
                "n_independent": 2,
                "n_shared": 2,
                "lambda_sparse": 0.001,
                "mask_type": "sparsemax",
                "lr": 0.02,
                "scheduler_fn": None,
            },
            "minimal_fold_adjustments": {
                "batch_size": "min(1024, max(2, len(X_train)))",
                "virtual_batch_size": "min(128, batch_size)",
                "drop_last": False,
                "trim_single_remainder_sample": True,
                "eval_set": None,
                "weights": 0,
                "max_epochs": int(tabnet_max_epochs),
            },
        },
    }

    for tgt in active_targets:
        job_id = f"TL_Baselines_Default__{tgt}__seed{ctx.seed}"
        job_dir = tl_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_vibdata_target(tgt)
        native_classes = sorted({r.raw_class for r in tgt_recs})
        cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
        expected_ids = list(range(len(native_classes)))
        y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

        # Standard vibdata preprocessing (NO VibNet RMS normalization!)
        X_all_raw = _extract_141_features_checked(tgt_waves, tgt)

        g_mode = str(
            grouping_map.get(
                tgt,
                "by_severity"
                if tgt == "CWRU_48k"
                else ("by_speed" if tgt == "HUST_Gearbox" else "native_condition"),
            )
        )
        folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
        sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

        model_names = (
            "RandomForest_Default",
            "SVM_Default",
            "LightGBM_Default",
            "TabNet_Scratch_Default",
        )
        per_model_folds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
        tabnet_fit_audit: List[Dict[str, Any]] = []

        for fold in sel_folds:
            tr_idx = list(fold.train_indices)
            te_idx = list(fold.test_indices)
            y_tr = y_all[tr_idx]
            y_te = y_all[te_idx]

            fold_scaler = StandardScaler()
            X_tr_scaled = fold_scaler.fit_transform(X_all_raw[tr_idx]).astype(np.float32)
            X_te_scaled = fold_scaler.transform(X_all_raw[te_idx]).astype(np.float32)

            # 1. RandomForest (defaults)
            rf = RandomForestClassifier(random_state=ctx.seed, n_jobs=-1)
            rf.fit(X_tr_scaled, y_tr)
            rf_pred = np.asarray(rf.predict(X_te_scaled), dtype=np.int64)
            rf_prob = np.asarray(rf.predict_proba(X_te_scaled), dtype=np.float64)
            rf_fm = evaluate_fixed_head_predictions(
                y_te, rf_pred, rf_prob, len(expected_ids), native_classes
            )
            rf_fm["test_condition"] = fold.test_condition
            per_model_folds["RandomForest_Default"].append(rf_fm)

            # 2. SVM (defaults + probability=True)
            svm = SVC(probability=True, random_state=ctx.seed)
            svm.fit(X_tr_scaled, y_tr)
            svm_pred = np.asarray(svm.predict(X_te_scaled), dtype=np.int64)
            svm_prob = np.asarray(svm.predict_proba(X_te_scaled), dtype=np.float64)
            svm_fm = evaluate_fixed_head_predictions(
                y_te, svm_pred, svm_prob, len(expected_ids), native_classes
            )
            svm_fm["test_condition"] = fold.test_condition
            per_model_folds["SVM_Default"].append(svm_fm)

            # 3. LightGBM (defaults)
            lgbm = LGBMClassifier(random_state=ctx.seed, n_jobs=-1, verbosity=-1)
            lgbm.fit(X_tr_scaled, y_tr)
            lg_pred = np.asarray(lgbm.predict(X_te_scaled), dtype=np.int64)
            lg_prob = np.asarray(lgbm.predict_proba(X_te_scaled), dtype=np.float64)
            lg_fm = evaluate_fixed_head_predictions(
                y_te, lg_pred, lg_prob, len(expected_ids), native_classes
            )
            lg_fm["test_condition"] = fold.test_condition
            per_model_folds["LightGBM_Default"].append(lg_fm)

            # 4. TabNet Scratch (defaults + minimal fold-size guards)
            tn_clf, tn_audit = _fit_default_tabnet_scratch_classifier(
                X_train_scaled=X_tr_scaled,
                y_train=y_tr,
                seed=ctx.seed,
                max_epochs=int(tabnet_max_epochs),
            )
            tn_audit["fold_index"] = int(fold.fold_index)
            tn_audit["test_condition"] = fold.test_condition
            tabnet_fit_audit.append(tn_audit)
            tn_pred = np.asarray(tn_clf.predict(X_te_scaled), dtype=np.int64)
            tn_prob = np.asarray(tn_clf.predict_proba(X_te_scaled), dtype=np.float64)
            tn_fm = evaluate_fixed_head_predictions(
                y_te, tn_pred, tn_prob, len(expected_ids), native_classes
            )
            tn_fm["test_condition"] = fold.test_condition
            per_model_folds["TabNet_Scratch_Default"].append(tn_fm)

        models_summary = {
            m_name: {
                "summary": _aggregate_eval_folds(folds_list),
                "per_fold": folds_list,
            }
            for m_name, folds_list in per_model_folds.items()
        }
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "TL_BASELINES_DEFAULT",
            "baseline_preset": "library_defaults",
            "rms_norm_applied": False,
            "preprocessing_scope": "vibdata_default_only_no_vibnet_rms",
            "target": tgt,
            "target_native_classes": native_classes,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "hyperparameters_audit": hyperparameters_audit,
            "tabnet_fit_audit": tabnet_fit_audit,
            "elapsed_seconds": elapsed,
            "models": models_summary,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "TL_BASELINES_DEFAULT",
                "baseline_preset": "library_defaults",
                "rms_norm_applied": False,
                "target": tgt,
                "seed": ctx.seed,
                "models_macro_f1": {
                    m_name: float(m_data["summary"]["macro_f1_mean"])
                    for m_name, m_data in models_summary.items()
                },
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results


def _build_native_tl_base_network_from_pretrainer(
    pretrainer: Any,
    num_classes: int,
    seed: int,
    hp: Mapping[str, Any],
) -> nn.Module:
    """Create a reproducible base `TabNet` (`pretrained encoder + random native head`)."""
    from pytorch_tabnet.tab_model import TabNetClassifier

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    bs = int(hp.get("batch_size", 64))
    clf = TabNetClassifier(
        n_d=int(hp.get("n_d", 16)),
        n_a=int(hp.get("n_a", 16)),
        n_steps=int(hp.get("n_steps", 4)),
        gamma=float(hp.get("gamma", 1.3)),
        n_independent=int(hp.get("n_independent", 2)),
        n_shared=int(hp.get("n_shared", 2)),
        lambda_sparse=float(hp.get("lambda_sparse", 0.001)),
        clip_value=float(hp.get("clip_value", 1.0)),
        mask_type=str(hp.get("mask_type", "sparsemax")),
        seed=int(seed),
        verbose=0,
    )
    clf.input_dim = int(pretrainer.network.input_dim)
    clf.output_dim = int(num_classes)
    clf.batch_size = bs
    clf.virtual_batch_size = bs
    clf._set_network()
    clf.load_weights_from_unsupervised(pretrainer)
    return clf.network


def run_stage_tl(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Stage 4 (`TL_TabNet_FT`): Full Fine-Tuning on the 5 official TL targets:
      - Saves clean per-target base model (`pretrained encoder + random native head`),
        copying it freshly on each LOCO fold.
      - Signal order: `detrend -> RMS_ref -> divide -> 141 features -> StandardScaler (train-only)`.
      - `CWRU_48k` (`by_severity`): computes `RMS_ref` from ALL own training windows (NO `CWRU_12k`).
    """
    pretrainer, _, _, pt_zip = ctx.save_or_load_pretrainer()
    tl_cfg = ctx.config.get("tl", {})
    grouping_map = dict(tl_cfg.get("target_loco_grouping", {}))
    active_targets = list(targets) if targets else list(tl_cfg.get("targets", TL_ALL_TARGETS))

    tl_dir = ctx.run_dir / "tl"
    base_dir = tl_dir / "base_models"
    base_dir.mkdir(parents=True, exist_ok=True)
    device = getattr(
        pretrainer, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    pt_snap = _snapshot_module_params(pretrainer.network)

    results: List[Dict[str, Any]] = []
    for tgt in active_targets:
        job_id = f"TL_TabNet_FT__{tgt}__seed{ctx.seed}"
        job_dir = tl_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_native_target(tgt, dedup_pu_sha256=True)
        native_classes = sorted({r.raw_class for r in tgt_recs})
        cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
        y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

        g_mode = str(
            grouping_map.get(
                tgt,
                "by_severity"
                if tgt == "CWRU_48k"
                else ("by_speed" if tgt == "HUST_Gearbox" else "native_condition"),
            )
        )
        folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
        sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

        base_net = _build_native_tl_base_network_from_pretrainer(
            pretrainer=pretrainer,
            num_classes=len(native_classes),
            seed=ctx.seed,
            hp=ctx.hp,
        )
        base_pt_path = base_dir / f"tl_base_{tgt}_seed{ctx.seed}.pt"
        torch.save(base_net.state_dict(), base_pt_path)

        per_fold: List[Dict[str, Any]] = []
        fold_manifests: List[Dict[str, Any]] = []

        for fold in sel_folds:
            tr_idx = list(fold.train_indices)
            te_idx = list(fold.test_indices)
            assert set(tr_idx).isdisjoint(set(te_idx))

            if tgt == "CWRU_48k":
                rms_indices = tr_idx
                rms_mode = "target_loco_train_all_own_windows_no_cwru12k"
            else:
                rms_indices = [
                    i for i in tr_idx if _is_normal_raw_class(tgt, tgt_recs[i].raw_class)
                ]
                rms_mode = "target_loco_train_normal_only"
            if not rms_indices:
                raise ValueError(
                    f"TL target '{tgt}' fold '{fold.test_condition}' has 0 RMS reference windows."
                )
            assert set(rms_indices).issubset(set(tr_idx))
            assert set(rms_indices).isdisjoint(set(te_idx))

            rms_ref = compute_detrended_rms_ref([tgt_waves[i] for i in rms_indices])
            tr_waves = detrend_and_rms_normalize([tgt_waves[i] for i in tr_idx], rms_ref=rms_ref)
            te_waves = detrend_and_rms_normalize([tgt_waves[i] for i in te_idx], rms_ref=rms_ref)

            X_tr_raw = _extract_141_features_checked(tr_waves, tgt)
            X_te_raw = _extract_141_features_checked(te_waves, tgt)

            fold_scaler = StandardScaler()
            X_tr_scaled = fold_scaler.fit_transform(X_tr_raw).astype(np.float32)
            X_te_scaled = fold_scaler.transform(X_te_raw).astype(np.float32)

            ft_net, ft_info = finetune_copied_tabnet_network_pytorch(
                source_network=base_net,
                X_train_scaled=X_tr_scaled,
                y_train_canonical=y_all[tr_idx],
                num_classes=len(native_classes),
                seed=ctx.seed + int(fold.fold_index),
                hp=ctx.hp,
                device=device,
            )
            preds_te, probs_te = predict_tabnet_network_pytorch(
                ft_net, X_te_scaled, device=device
            )
            fm = evaluate_fixed_head_predictions(
                y_true=y_all[te_idx],
                y_pred=preds_te,
                y_proba=probs_te,
                num_head_classes=len(native_classes),
                class_names=native_classes,
            )
            fm["fold_index"] = int(fold.fold_index)
            fm["test_condition"] = fold.test_condition
            per_fold.append(fm)

            fold_manifests.append(
                {
                    "fold_index": int(fold.fold_index),
                    "test_condition": fold.test_condition,
                    "n_train_windows": len(tr_idx),
                    "n_test_windows": len(te_idx),
                    "rms_ref": float(rms_ref),
                    "rms_mode": rms_mode,
                    "n_rms_reference_windows": len(rms_indices),
                    "finetune_info": ft_info,
                }
            )

        pt_after = _snapshot_module_params(pretrainer.network)
        assert (
            max(float(np.max(np.abs(pt_after[k] - pt_snap[k]))) for k in pt_snap) == 0.0
        ), "Pretrainer weights mutated during TL!"

        summary = _aggregate_eval_folds(per_fold)
        atomic_write_json(job_dir / "loco_tl_manifest.json", fold_manifests)
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "TL",
            "model_name": "TabNet_TL_FullFineTuning",
            "source_pool": "All6_SMOTE",
            "target": tgt,
            "target_native_classes": native_classes,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "base_model_path": str(base_pt_path),
            "shared_pretrainer_zip": str(pt_zip),
            "elapsed_seconds": elapsed,
            "summary": summary,
            "per_fold": per_fold,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "TL",
                "model_name": "TabNet_TL_FullFineTuning",
                "target": tgt,
                "seed": ctx.seed,
                "macro_f1_mean": float(summary["macro_f1_mean"]),
                "accuracy_mean": float(summary["accuracy_mean"]),
                "balanced_accuracy_mean": float(summary["balanced_accuracy_mean"]),
                "roc_auc_ovr_mean": summary["roc_auc_ovr_mean"],
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results



def _fit_default_tabnet_scratch_classifier(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    max_epochs: int = 100,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Fit `TabNetClassifier` (Scratch) using `pytorch-tabnet==4.1.0` library defaults
    (`n_d=8`, `n_a=8`, `n_steps=3`, `gamma=1.3`, `lr=0.02`, `lambda_sparse=0.001`,
    `scheduler_fn=None`, `max_epochs=100`, `weights=0`, `eval_set=None`), applying only
    the minimal batch-size adjustments required on small LOCO folds so `drop_last=True`
    and `batch_size=1024` never produce zero gradient updates.
    """
    from pytorch_tabnet.tab_model import TabNetClassifier

    X_arr = np.asarray(X_train_scaled, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    bs = min(1024, max(2, len(X_arr)))
    vbs = min(128, bs)
    trimmed = False
    if len(X_arr) > bs and (len(X_arr) % bs == 1):
        X_t_list, y_t_list, trimmed = trim_single_remainder_sample(
            X_arr.tolist(), y_arr.tolist(), batch_size=bs, seed=int(seed)
        )
        X_fit = np.asarray(X_t_list, dtype=np.float32)
        y_fit = np.asarray(y_t_list, dtype=np.int64)
    else:
        X_fit = X_arr
        y_fit = y_arr

    clf = TabNetClassifier(seed=int(seed), verbose=0)
    clf.fit(
        X_train=X_fit,
        y_train=y_fit,
        max_epochs=int(max_epochs),
        batch_size=int(bs),
        virtual_batch_size=int(vbs),
        drop_last=False,
        weights=0,
    )
    raw_history = getattr(clf.history, "history", {})
    loss_hist = list(raw_history.get("loss", [])) if isinstance(raw_history, dict) else []
    audit = {
        "batch_size": int(bs),
        "virtual_batch_size": int(vbs),
        "max_epochs": int(max_epochs),
        "n_train_before_trim": int(len(X_arr)),
        "n_train_after_trim": int(len(X_fit)),
        "trimmed_single_remainder": bool(trimmed),
        "n_epochs_recorded": int(len(loss_hist)),
        "last_train_loss": float(loss_hist[-1]) if loss_hist else 0.0,
    }
    return clf, audit


def run_stage_tl_baselines_default(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
    tabnet_max_epochs: int = 100,
) -> List[Dict[str, Any]]:
    """
    Additive TL baseline runner (`TL_BASELINES_DEFAULT`) using library default
    hyperparameters for `RandomForestClassifier`, `SVC` (with `probability=True`),
    `LGBMClassifier`, and `TabNetClassifier` (Scratch, with minimal fold-size guards),
    evaluated on the exact same `data/processed` LOCO splits as `run_stage_tl_baselines`.
    """
    from lightgbm import LGBMClassifier

    tl_cfg = ctx.config.get("tl", {})
    grouping_map = dict(tl_cfg.get("target_loco_grouping", {}))
    active_targets = list(targets) if targets else list(tl_cfg.get("targets", TL_ALL_TARGETS))
    tl_dir = ctx.run_dir / "tl"
    results: List[Dict[str, Any]] = []

    hyperparameters_audit = {
        "RandomForest_Default": {
            "library": "scikit-learn",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1},
            "defaults": {
                "n_estimators": 100,
                "class_weight": None,
                "criterion": "gini",
                "max_depth": None,
                "max_features": "sqrt",
            },
        },
        "SVM_Default": {
            "library": "scikit-learn",
            "explicit": {"probability": True, "random_state": int(ctx.seed)},
            "defaults": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None},
        },
        "LightGBM_Default": {
            "library": "lightgbm",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1, "verbosity": -1},
            "defaults": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "num_leaves": 31,
                "min_child_samples": 20,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "class_weight": None,
            },
        },
        "TabNet_Scratch_Default": {
            "library": "pytorch-tabnet",
            "explicit_constructor": {"seed": int(ctx.seed), "verbose": 0},
            "defaults_constructor": {
                "n_d": 8,
                "n_a": 8,
                "n_steps": 3,
                "gamma": 1.3,
                "n_independent": 2,
                "n_shared": 2,
                "lambda_sparse": 0.001,
                "mask_type": "sparsemax",
                "lr": 0.02,
                "scheduler_fn": None,
            },
            "minimal_fold_adjustments": {
                "batch_size": "min(1024, max(2, len(X_train)))",
                "virtual_batch_size": "min(128, batch_size)",
                "drop_last": False,
                "trim_single_remainder_sample": True,
                "eval_set": None,
                "weights": 0,
                "max_epochs": int(tabnet_max_epochs),
            },
        },
    }

    for tgt in active_targets:
        job_id = f"TL_Baselines_Default__{tgt}__seed{ctx.seed}"
        job_dir = tl_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_vibdata_target(tgt)
        native_classes = sorted({r.raw_class for r in tgt_recs})
        cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
        expected_ids = list(range(len(native_classes)))
        y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

        # Standard vibdata preprocessing (NO VibNet RMS normalization!)
        X_all_raw = _extract_141_features_checked(tgt_waves, tgt)

        g_mode = str(
            grouping_map.get(
                tgt,
                "by_severity"
                if tgt == "CWRU_48k"
                else ("by_speed" if tgt == "HUST_Gearbox" else "native_condition"),
            )
        )
        folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
        sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

        model_names = (
            "RandomForest_Default",
            "SVM_Default",
            "LightGBM_Default",
            "TabNet_Scratch_Default",
        )
        per_model_folds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
        tabnet_fit_audit: List[Dict[str, Any]] = []

        for fold in sel_folds:
            tr_idx = list(fold.train_indices)
            te_idx = list(fold.test_indices)
            y_tr = y_all[tr_idx]
            y_te = y_all[te_idx]

            fold_scaler = StandardScaler()
            X_tr_scaled = fold_scaler.fit_transform(X_all_raw[tr_idx]).astype(np.float32)
            X_te_scaled = fold_scaler.transform(X_all_raw[te_idx]).astype(np.float32)

            # 1. RandomForest (defaults)
            rf = RandomForestClassifier(random_state=ctx.seed, n_jobs=-1)
            rf.fit(X_tr_scaled, y_tr)
            rf_pred = np.asarray(rf.predict(X_te_scaled), dtype=np.int64)
            rf_prob = np.asarray(rf.predict_proba(X_te_scaled), dtype=np.float64)
            rf_fm = evaluate_fixed_head_predictions(
                y_te, rf_pred, rf_prob, len(expected_ids), native_classes
            )
            rf_fm["test_condition"] = fold.test_condition
            per_model_folds["RandomForest_Default"].append(rf_fm)

            # 2. SVM (defaults + probability=True)
            svm = SVC(probability=True, random_state=ctx.seed)
            svm.fit(X_tr_scaled, y_tr)
            svm_pred = np.asarray(svm.predict(X_te_scaled), dtype=np.int64)
            svm_prob = np.asarray(svm.predict_proba(X_te_scaled), dtype=np.float64)
            svm_fm = evaluate_fixed_head_predictions(
                y_te, svm_pred, svm_prob, len(expected_ids), native_classes
            )
            svm_fm["test_condition"] = fold.test_condition
            per_model_folds["SVM_Default"].append(svm_fm)

            # 3. LightGBM (defaults)
            lgbm = LGBMClassifier(random_state=ctx.seed, n_jobs=-1, verbosity=-1)
            lgbm.fit(X_tr_scaled, y_tr)
            lg_pred = np.asarray(lgbm.predict(X_te_scaled), dtype=np.int64)
            lg_prob = np.asarray(lgbm.predict_proba(X_te_scaled), dtype=np.float64)
            lg_fm = evaluate_fixed_head_predictions(
                y_te, lg_pred, lg_prob, len(expected_ids), native_classes
            )
            lg_fm["test_condition"] = fold.test_condition
            per_model_folds["LightGBM_Default"].append(lg_fm)

            # 4. TabNet Scratch (defaults + minimal fold-size guards)
            tn_clf, tn_audit = _fit_default_tabnet_scratch_classifier(
                X_train_scaled=X_tr_scaled,
                y_train=y_tr,
                seed=ctx.seed,
                max_epochs=int(tabnet_max_epochs),
            )
            tn_audit["fold_index"] = int(fold.fold_index)
            tn_audit["test_condition"] = fold.test_condition
            tabnet_fit_audit.append(tn_audit)
            tn_pred = np.asarray(tn_clf.predict(X_te_scaled), dtype=np.int64)
            tn_prob = np.asarray(tn_clf.predict_proba(X_te_scaled), dtype=np.float64)
            tn_fm = evaluate_fixed_head_predictions(
                y_te, tn_pred, tn_prob, len(expected_ids), native_classes
            )
            tn_fm["test_condition"] = fold.test_condition
            per_model_folds["TabNet_Scratch_Default"].append(tn_fm)

        models_summary = {
            m_name: {
                "summary": _aggregate_eval_folds(folds_list),
                "per_fold": folds_list,
            }
            for m_name, folds_list in per_model_folds.items()
        }
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "TL_BASELINES_DEFAULT",
            "baseline_preset": "library_defaults",
            "rms_norm_applied": False,
            "preprocessing_scope": "vibdata_default_only_no_vibnet_rms",
            "target": tgt,
            "target_native_classes": native_classes,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "hyperparameters_audit": hyperparameters_audit,
            "tabnet_fit_audit": tabnet_fit_audit,
            "elapsed_seconds": elapsed,
            "models": models_summary,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "TL_BASELINES_DEFAULT",
                "baseline_preset": "library_defaults",
                "rms_norm_applied": False,
                "target": tgt,
                "seed": ctx.seed,
                "models_macro_f1": {
                    m_name: float(m_data["summary"]["macro_f1_mean"])
                    for m_name, m_data in models_summary.items()
                },
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results


def run_stage_tl_baselines(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Stage 5 (`TL_Baselines_VibData`, ONLY in TL):
      Runs `RandomForest`, `SVM`, `LightGBM`, and `TabNet_Scratch` on all 5 TL targets
      directly on `data/processed/<target>` WITHOUT VibNet RMS normalization (`rms_norm_applied=False`),
      fitting `StandardScaler` strictly on the LOCO training folds.
    """
    tl_cfg = ctx.config.get("tl", {})
    grouping_map = dict(tl_cfg.get("target_loco_grouping", {}))
    active_targets = list(targets) if targets else list(tl_cfg.get("targets", TL_ALL_TARGETS))
    tl_dir = ctx.run_dir / "tl"
    results: List[Dict[str, Any]] = []

    for tgt in active_targets:
        job_id = f"TL_Baselines_VibData__{tgt}__seed{ctx.seed}"
        job_dir = tl_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_vibdata_target(tgt)
        native_classes = sorted({r.raw_class for r in tgt_recs})
        cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
        expected_ids = list(range(len(native_classes)))
        y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

        # Standard vibdata preprocessing (NO VibNet RMS normalization!)
        X_all_raw = _extract_141_features_checked(tgt_waves, tgt)

        g_mode = str(
            grouping_map.get(
                tgt,
                "by_severity"
                if tgt == "CWRU_48k"
                else ("by_speed" if tgt == "HUST_Gearbox" else "native_condition"),
            )
        )
        folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
        sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

        model_names = (
            "RandomForest_VibData",
            "SVM_VibData",
            "LightGBM_VibData",
            "TabNet_Scratch_VibData",
        )
        per_model_folds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}

        for fold in sel_folds:
            tr_idx = list(fold.train_indices)
            te_idx = list(fold.test_indices)
            y_tr = y_all[tr_idx]
            y_te = y_all[te_idx]

            fold_scaler = StandardScaler()
            X_tr_scaled = fold_scaler.fit_transform(X_all_raw[tr_idx]).astype(np.float32)
            X_te_scaled = fold_scaler.transform(X_all_raw[te_idx]).astype(np.float32)

            # 1. RandomForest
            rf = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=ctx.seed,
                n_jobs=-1,
            )
            rf.fit(X_tr_scaled, y_tr)
            rf_pred = np.asarray(rf.predict(X_te_scaled), dtype=np.int64)
            rf_prob = np.asarray(rf.predict_proba(X_te_scaled), dtype=np.float64)
            rf_fm = evaluate_fixed_head_predictions(
                y_te, rf_pred, rf_prob, len(expected_ids), native_classes
            )
            rf_fm["test_condition"] = fold.test_condition
            per_model_folds["RandomForest_VibData"].append(rf_fm)

            # 2. SVM (RBF)
            svm = SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=ctx.seed,
            )
            svm.fit(X_tr_scaled, y_tr)
            svm_pred = np.asarray(svm.predict(X_te_scaled), dtype=np.int64)
            svm_prob = np.asarray(svm.predict_proba(X_te_scaled), dtype=np.float64)
            svm_fm = evaluate_fixed_head_predictions(
                y_te, svm_pred, svm_prob, len(expected_ids), native_classes
            )
            svm_fm["test_condition"] = fold.test_condition
            per_model_folds["SVM_VibData"].append(svm_fm)

            # 3. LightGBM
            from lightgbm import LGBMClassifier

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
                random_state=ctx.seed,
                n_jobs=-1,
                verbosity=-1,
                force_col_wise=True,
            )
            lgbm.fit(X_tr_scaled, y_tr)
            lg_pred = np.asarray(lgbm.predict(X_te_scaled), dtype=np.int64)
            lg_prob = np.asarray(lgbm.predict_proba(X_te_scaled), dtype=np.float64)
            lg_fm = evaluate_fixed_head_predictions(
                y_te, lg_pred, lg_prob, len(expected_ids), native_classes
            )
            lg_fm["test_condition"] = fold.test_condition
            per_model_folds["LightGBM_VibData"].append(lg_fm)

            # 4. TabNet Scratch (NO from_unsupervised, NO VibNet RMS norm)
            tn_clf = _fit_supervised_tabnet_classifier(
                X_train_scaled=X_tr_scaled,
                y_train=y_tr,
                X_val_scaled=None,
                y_val=None,
                seed=ctx.seed,
                hp=ctx.hp,
                pretrainer=None,
                fixed_epochs=int(ctx.hp.get("finetune_max_epochs", 40)),
            )
            tn_pred = np.asarray(tn_clf.predict(X_te_scaled), dtype=np.int64)
            tn_prob = np.asarray(tn_clf.predict_proba(X_te_scaled), dtype=np.float64)
            tn_fm = evaluate_fixed_head_predictions(
                y_te, tn_pred, tn_prob, len(expected_ids), native_classes
            )
            tn_fm["test_condition"] = fold.test_condition
            per_model_folds["TabNet_Scratch_VibData"].append(tn_fm)

        models_summary = {
            m_name: {
                "summary": _aggregate_eval_folds(folds_list),
                "per_fold": folds_list,
            }
            for m_name, folds_list in per_model_folds.items()
        }
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "TL_BASELINES",
            "rms_norm_applied": False,
            "preprocessing_scope": "vibdata_default_only_no_vibnet_rms",
            "target": tgt,
            "target_native_classes": native_classes,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "elapsed_seconds": elapsed,
            "models": models_summary,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "TL_BASELINES",
                "rms_norm_applied": False,
                "target": tgt,
                "seed": ctx.seed,
                "models_macro_f1": {
                    m_name: float(m_data["summary"]["macro_f1_mean"])
                    for m_name, m_data in models_summary.items()
                },
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results


def _fit_default_tabnet_scratch_classifier(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    max_epochs: int = 100,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Fit `TabNetClassifier` (Scratch) using `pytorch-tabnet==4.1.0` library defaults
    (`n_d=8`, `n_a=8`, `n_steps=3`, `gamma=1.3`, `lr=0.02`, `lambda_sparse=0.001`,
    `scheduler_fn=None`, `max_epochs=100`, `weights=0`, `eval_set=None`), applying only
    the minimal batch-size adjustments required on small LOCO folds so `drop_last=True`
    and `batch_size=1024` never produce zero gradient updates.
    """
    from pytorch_tabnet.tab_model import TabNetClassifier

    X_arr = np.asarray(X_train_scaled, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    bs = min(1024, max(2, len(X_arr)))
    vbs = min(128, bs)
    trimmed = False
    if len(X_arr) > bs and (len(X_arr) % bs == 1):
        X_t_list, y_t_list, trimmed = trim_single_remainder_sample(
            X_arr.tolist(), y_arr.tolist(), batch_size=bs, seed=int(seed)
        )
        X_fit = np.asarray(X_t_list, dtype=np.float32)
        y_fit = np.asarray(y_t_list, dtype=np.int64)
    else:
        X_fit = X_arr
        y_fit = y_arr

    clf = TabNetClassifier(seed=int(seed), verbose=0)
    clf.fit(
        X_train=X_fit,
        y_train=y_fit,
        max_epochs=int(max_epochs),
        batch_size=int(bs),
        virtual_batch_size=int(vbs),
        drop_last=False,
        weights=0,
    )
    raw_history = getattr(clf.history, "history", {})
    loss_hist = list(raw_history.get("loss", [])) if isinstance(raw_history, dict) else []
    audit = {
        "batch_size": int(bs),
        "virtual_batch_size": int(vbs),
        "max_epochs": int(max_epochs),
        "n_train_before_trim": int(len(X_arr)),
        "n_train_after_trim": int(len(X_fit)),
        "trimmed_single_remainder": bool(trimmed),
        "n_epochs_recorded": int(len(loss_hist)),
        "last_train_loss": float(loss_hist[-1]) if loss_hist else 0.0,
    }
    return clf, audit


def run_stage_tl_baselines_default(
    ctx: PaperV2Context,
    targets: Optional[Sequence[str]] = None,
    max_loco_folds: Optional[int] = None,
    tabnet_max_epochs: int = 100,
) -> List[Dict[str, Any]]:
    """
    Additive TL baseline runner (`TL_BASELINES_DEFAULT`) using library default
    hyperparameters for `RandomForestClassifier`, `SVC` (with `probability=True`),
    `LGBMClassifier`, and `TabNetClassifier` (Scratch, with minimal fold-size guards),
    evaluated on the exact same `data/processed` LOCO splits as `run_stage_tl_baselines`.
    """
    from lightgbm import LGBMClassifier

    tl_cfg = ctx.config.get("tl", {})
    grouping_map = dict(tl_cfg.get("target_loco_grouping", {}))
    active_targets = list(targets) if targets else list(tl_cfg.get("targets", TL_ALL_TARGETS))
    tl_dir = ctx.run_dir / "tl"
    results: List[Dict[str, Any]] = []

    hyperparameters_audit = {
        "RandomForest_Default": {
            "library": "scikit-learn",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1},
            "defaults": {
                "n_estimators": 100,
                "class_weight": None,
                "criterion": "gini",
                "max_depth": None,
                "max_features": "sqrt",
            },
        },
        "SVM_Default": {
            "library": "scikit-learn",
            "explicit": {"probability": True, "random_state": int(ctx.seed)},
            "defaults": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None},
        },
        "LightGBM_Default": {
            "library": "lightgbm",
            "explicit": {"random_state": int(ctx.seed), "n_jobs": -1, "verbosity": -1},
            "defaults": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "num_leaves": 31,
                "min_child_samples": 20,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "class_weight": None,
            },
        },
        "TabNet_Scratch_Default": {
            "library": "pytorch-tabnet",
            "explicit_constructor": {"seed": int(ctx.seed), "verbose": 0},
            "defaults_constructor": {
                "n_d": 8,
                "n_a": 8,
                "n_steps": 3,
                "gamma": 1.3,
                "n_independent": 2,
                "n_shared": 2,
                "lambda_sparse": 0.001,
                "mask_type": "sparsemax",
                "lr": 0.02,
                "scheduler_fn": None,
            },
            "minimal_fold_adjustments": {
                "batch_size": "min(1024, max(2, len(X_train)))",
                "virtual_batch_size": "min(128, batch_size)",
                "drop_last": False,
                "trim_single_remainder_sample": True,
                "eval_set": None,
                "weights": 0,
                "max_epochs": int(tabnet_max_epochs),
            },
        },
    }

    for tgt in active_targets:
        job_id = f"TL_Baselines_Default__{tgt}__seed{ctx.seed}"
        job_dir = tl_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            results.append(json.loads((job_dir / "metrics.json").read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        tgt_recs, tgt_waves = ctx.get_vibdata_target(tgt)
        native_classes = sorted({r.raw_class for r in tgt_recs})
        cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
        expected_ids = list(range(len(native_classes)))
        y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

        # Standard vibdata preprocessing (NO VibNet RMS normalization!)
        X_all_raw = _extract_141_features_checked(tgt_waves, tgt)

        g_mode = str(
            grouping_map.get(
                tgt,
                "by_severity"
                if tgt == "CWRU_48k"
                else ("by_speed" if tgt == "HUST_Gearbox" else "native_condition"),
            )
        )
        folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
        sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

        model_names = (
            "RandomForest_Default",
            "SVM_Default",
            "LightGBM_Default",
            "TabNet_Scratch_Default",
        )
        per_model_folds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
        tabnet_fit_audit: List[Dict[str, Any]] = []

        for fold in sel_folds:
            tr_idx = list(fold.train_indices)
            te_idx = list(fold.test_indices)
            y_tr = y_all[tr_idx]
            y_te = y_all[te_idx]

            fold_scaler = StandardScaler()
            X_tr_scaled = fold_scaler.fit_transform(X_all_raw[tr_idx]).astype(np.float32)
            X_te_scaled = fold_scaler.transform(X_all_raw[te_idx]).astype(np.float32)

            # 1. RandomForest (defaults)
            rf = RandomForestClassifier(random_state=ctx.seed, n_jobs=-1)
            rf.fit(X_tr_scaled, y_tr)
            rf_pred = np.asarray(rf.predict(X_te_scaled), dtype=np.int64)
            rf_prob = np.asarray(rf.predict_proba(X_te_scaled), dtype=np.float64)
            rf_fm = evaluate_fixed_head_predictions(
                y_te, rf_pred, rf_prob, len(expected_ids), native_classes
            )
            rf_fm["test_condition"] = fold.test_condition
            per_model_folds["RandomForest_Default"].append(rf_fm)

            # 2. SVM (defaults + probability=True)
            svm = SVC(probability=True, random_state=ctx.seed)
            svm.fit(X_tr_scaled, y_tr)
            svm_pred = np.asarray(svm.predict(X_te_scaled), dtype=np.int64)
            svm_prob = np.asarray(svm.predict_proba(X_te_scaled), dtype=np.float64)
            svm_fm = evaluate_fixed_head_predictions(
                y_te, svm_pred, svm_prob, len(expected_ids), native_classes
            )
            svm_fm["test_condition"] = fold.test_condition
            per_model_folds["SVM_Default"].append(svm_fm)

            # 3. LightGBM (defaults)
            lgbm = LGBMClassifier(random_state=ctx.seed, n_jobs=-1, verbosity=-1)
            lgbm.fit(X_tr_scaled, y_tr)
            lg_pred = np.asarray(lgbm.predict(X_te_scaled), dtype=np.int64)
            lg_prob = np.asarray(lgbm.predict_proba(X_te_scaled), dtype=np.float64)
            lg_fm = evaluate_fixed_head_predictions(
                y_te, lg_pred, lg_prob, len(expected_ids), native_classes
            )
            lg_fm["test_condition"] = fold.test_condition
            per_model_folds["LightGBM_Default"].append(lg_fm)

            # 4. TabNet Scratch (defaults + minimal fold-size guards)
            tn_clf, tn_audit = _fit_default_tabnet_scratch_classifier(
                X_train_scaled=X_tr_scaled,
                y_train=y_tr,
                seed=ctx.seed,
                max_epochs=int(tabnet_max_epochs),
            )
            tn_audit["fold_index"] = int(fold.fold_index)
            tn_audit["test_condition"] = fold.test_condition
            tabnet_fit_audit.append(tn_audit)
            tn_pred = np.asarray(tn_clf.predict(X_te_scaled), dtype=np.int64)
            tn_prob = np.asarray(tn_clf.predict_proba(X_te_scaled), dtype=np.float64)
            tn_fm = evaluate_fixed_head_predictions(
                y_te, tn_pred, tn_prob, len(expected_ids), native_classes
            )
            tn_fm["test_condition"] = fold.test_condition
            per_model_folds["TabNet_Scratch_Default"].append(tn_fm)

        models_summary = {
            m_name: {
                "summary": _aggregate_eval_folds(folds_list),
                "per_fold": folds_list,
            }
            for m_name, folds_list in per_model_folds.items()
        }
        elapsed = round(time.time() - t0, 3)
        payload = {
            "status": "COMPLETED",
            "job_id": job_id,
            "protocol": "TL_BASELINES_DEFAULT",
            "baseline_preset": "library_defaults",
            "rms_norm_applied": False,
            "preprocessing_scope": "vibdata_default_only_no_vibnet_rms",
            "target": tgt,
            "target_native_classes": native_classes,
            "loco_grouping_mode": g_mode,
            "seed": ctx.seed,
            "hyperparameters_audit": hyperparameters_audit,
            "tabnet_fit_audit": tabnet_fit_audit,
            "elapsed_seconds": elapsed,
            "models": models_summary,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "metrics.json", payload)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "protocol": "TL_BASELINES_DEFAULT",
                "baseline_preset": "library_defaults",
                "rms_norm_applied": False,
                "target": tgt,
                "seed": ctx.seed,
                "models_macro_f1": {
                    m_name: float(m_data["summary"]["macro_f1_mean"])
                    for m_name, m_data in models_summary.items()
                },
                "elapsed_seconds": elapsed,
                "timestamp_utc": payload["timestamp_utc"],
            },
        )
        results.append(payload)

    return results

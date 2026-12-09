#!/usr/bin/env python3
"""
Unified, Wave-Based, Resumable Time-Domain Benchmark Runner
(`experiments/time_domain/run_time_benchmark.py`).

Implements Waves 1, 2, and 3 for VibNet-1D with 100% LOCO fold, split, seed,
and metric parity against TabVibNet (`src/vibnet/evaluation/`):
  - Wave 1: TL sweep (`scratch`, `multihead_lp`, `multihead_ft`) across architectures,
    normalizations, and resamplings over all 33 canonical LOCO folds.
  - Wave 2: Full evaluation (`DG` 8-class zero-shot with absent-class = error,
    `SSDA` 10/90 recording split with latent centroid pseudo-labeling via `.encode(x)`,
    and `TL` LP/FT across 5 targets) comparing `mae_1d`, `contrastive_1d`, and
    `multihead_sup`.
  - Wave 3: Multi-seed (`42, 123, 2026`) execution exporting `fold_level_results.csv`
    compatible with `scripts/run_statistical_tests.py`.
"""

from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vibnet.data.registry import get_dataset_spec, load_yaml_config
from src.vibnet.evaluation.balancing import compute_balanced_class_weights
from src.vibnet.evaluation.da_dg_tl_protocol import (
    WindowRecord,
    audit_pseudo_labels,
    create_da_recording_split,
    create_loco_ssda_fold_splits,
    load_dataset_window_records,
)
from src.vibnet.evaluation.da_dg_tl_runner import (
    NativeTLRecord,
    _is_normal_raw_class,
    atomic_write_json,
    build_tl_loco_folds,
    load_native_tl_dataset_records,
    resolve_unnormalized_dataset_root,
)
from src.vibnet.evaluation.metrics import compute_fold_metrics
from src.vibnet.evaluation.paper_v2_protocol import (
    DA_5_CLASSES,
    DG_8_CLASSES,
    DG_DA_TARGETS,
    SUPERVISED_BEARING_SOURCES,
    TL_ALL_TARGETS,
    compute_pure_euclidean_centroid_pseudo_labels,
    evaluate_fixed_head_predictions,
    map_to_da_5_class,
    map_to_dg_8_class,
)
from src.vibnet.evaluation.provenance import collect_run_provenance, write_run_metadata
from src.vibnet.signal.models import (
    TimeDomainClassifier,
    build_1d_backbone,
)
from src.vibnet.signal.preprocessing import (
    SignalPreprocessor,
    resolve_fold_rms_preprocessor,
)
from src.vibnet.signal.pretraining import (
    S5_ALL6_SOURCES,
    get_or_train_pretrained_backbone,
    load_s5_all6_time_domain_pool,
)

DEFAULT_CONFIG_PATH = Path("configs/time_domain/benchmark_1d.yaml")


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _resolve_device(device: Optional[torch.device | str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _parse_str_tokens(raw_values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw_values:
        return None
    out: List[str] = []
    for item in raw_values:
        for tok in str(item).split(","):
            clean = tok.strip()
            if clean and clean not in out:
                out.append(clean)
    return out or None


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    n = int(len(X))
    if shuffle and n < 2:
        raise ValueError(f"Training requires at least 2 samples, got {n}.")
    eff_bs = min(max(2, int(batch_size)), max(2, n)) if shuffle else max(1, int(batch_size))
    drop_last = shuffle and (n > eff_bs) and (n % eff_bs == 1)
    return DataLoader(
        TensorDataset(
            torch.from_numpy(np.asarray(X, dtype=np.float32)),
            torch.from_numpy(np.asarray(y, dtype=np.int64)),
        ),
        batch_size=eff_bs,
        shuffle=shuffle,
        drop_last=drop_last,
    )


def _train_classifier_epochs(
    model: TimeDomainClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Train `TimeDomainClassifier` with balanced CE loss and optional source_val selection."""
    _seed_everything(seed)
    model.to(device)
    train_loader = _make_loader(X_train, y_train, batch_size=batch_size, shuffle=True)

    w_map = compute_balanced_class_weights(np.asarray(y_train, dtype=np.int64).tolist())
    w_vec = torch.tensor(
        [w_map.get(c, 1.0) for c in range(int(num_classes))],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=w_vec)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )

    best_val_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0

    for ep in range(int(epochs)):
        model.train()
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if X_val is not None and y_val is not None and len(X_val) > 0:
            preds_val, _ = _predict_classifier(model, X_val, batch_size=max(batch_size, 128), device=device)
            val_f1 = float(f1_score(y_val, preds_val, average="macro", zero_division=0))
            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_epoch = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    return {
        "epochs": int(epochs),
        "best_epoch": int(best_epoch) if best_state is not None else int(epochs),
        "best_val_macro_f1": float(best_val_f1) if best_state is not None else None,
    }


def _predict_classifier(
    model: TimeDomainClassifier,
    X: np.ndarray,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    dev = _resolve_device(device)
    model.to(dev)
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(X, dtype=np.float32))),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
    )
    logits_list: List[torch.Tensor] = []
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(dev, non_blocking=True)
            logits_list.append(model(bx).cpu())
    logits = torch.cat(logits_list, dim=0)
    probs = torch.softmax(logits, dim=1).numpy().astype(np.float64)
    preds = np.argmax(probs, axis=1).astype(np.int64)
    return preds, probs


def _extract_embeddings(
    model: TimeDomainClassifier,
    X: np.ndarray,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    dev = _resolve_device(device)
    model.to(dev)
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(X, dtype=np.float32))),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
    )
    z_list: List[torch.Tensor] = []
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(dev, non_blocking=True)
            z_list.append(model.encode(bx).cpu())
    return torch.cat(z_list, dim=0).numpy().astype(np.float32)


def _aggregate_fold_metrics(per_fold: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"n_folds": len(per_fold)}
    for key in ("macro_f1", "accuracy", "balanced_accuracy"):
        vals = [float(f[key]) for f in per_fold if f.get(key) is not None]
        summary[f"{key}_mean"] = float(np.mean(vals)) if vals else None
        summary[f"{key}_std"] = float(np.std(vals, ddof=0)) if vals else None
    auc_vals = [
        float(f["roc_auc_ovr"])
        for f in per_fold
        if f.get("roc_auc_valid") and f.get("roc_auc_ovr") is not None
    ]
    summary["roc_auc_ovr_mean"] = float(np.mean(auc_vals)) if auc_vals else None
    summary["roc_auc_ovr_std"] = float(np.std(auc_vals, ddof=0)) if auc_vals else None
    summary["roc_auc_valid_folds"] = len(auc_vals)

    pl_accs = [float(f["pseudo_label_accuracy"]) for f in per_fold if f.get("pseudo_label_accuracy") is not None]
    pl_f1s = [float(f["pseudo_label_macro_f1"]) for f in per_fold if f.get("pseudo_label_macro_f1") is not None]
    summary["pseudo_label_accuracy_mean"] = float(np.mean(pl_accs)) if pl_accs else None
    summary["pseudo_label_macro_f1_mean"] = float(np.mean(pl_f1s)) if pl_f1s else None
    oot_rates = [float(f["out_of_target_prediction_rate"]) for f in per_fold if f.get("out_of_target_prediction_rate") is not None]
    summary["out_of_target_rate_mean"] = float(np.mean(oot_rates)) if oot_rates else None
    return summary


# =============================================================================
# Context & Data Loading
# =============================================================================


class TimeBenchmarkContext:
    """Holds config, output/cache paths, and cached datasets/pretrainers."""

    def __init__(
        self,
        config: Mapping[str, Any],
        run_dir: Path,
        cache_dir: Path,
        project_root: Path = PROJECT_ROOT,
        device: Optional[torch.device | str] = None,
        max_windows_per_source: Optional[int] = None,
    ) -> None:
        self.config = dict(config)
        self.run_dir = Path(run_dir)
        self.cache_dir = Path(cache_dir)
        self.project_root = Path(project_root)
        self.device = _resolve_device(device)
        self.max_windows_per_source = max_windows_per_source

        self.data_cfg = dict(self.config.get("data", {}))
        self.train_cfg = dict(self.config.get("training", {}))
        self.grouping_map = dict(self.data_cfg.get("target_loco_grouping", {}))
        self.cwru48k_rms_policy = str(
            self.data_cfg.get("cwru48k_rms_policy", "external_cwru12k_train_normal")
        )

        self._native_cache: Dict[str, Tuple[List[NativeTLRecord], List[np.ndarray]]] = {}
        self._cwru12k_ext_ref_cache: Optional[Tuple[List[np.ndarray], Tuple[str, ...], Tuple[str, ...]]] = None
        self._source_pool_cache: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}

    def get_native_target(self, dataset_name: str) -> Tuple[List[NativeTLRecord], List[np.ndarray]]:
        if dataset_name not in self._native_cache:
            root = resolve_unnormalized_dataset_root(dataset_name, self.project_root)
            recs, waves = load_native_tl_dataset_records(
                dataset_name=dataset_name,
                data_root=root,
                load_waveforms=True,
                deduplicate_identical_recordings_by_sha256=(dataset_name == "PU"),
            )
            assert waves is not None
            self._native_cache[dataset_name] = (recs, waves)
        return self._native_cache[dataset_name]

    def get_cwru12k_external_normal_ref(
        self, seed: int = 42
    ) -> Tuple[List[np.ndarray], Tuple[str, ...], Tuple[str, ...]]:
        """
        Return `CWRU_12k` Normal (`Class_0`) adaptation-split waveforms and recording
        keys (with eval-split recording keys marked forbidden) for leak-free external
        `CWRU_48k` RMS calibration.
        """
        if self._cwru12k_ext_ref_cache is not None:
            return self._cwru12k_ext_ref_cache

        root = resolve_unnormalized_dataset_root("CWRU_12k", self.project_root)
        recs, waves = load_dataset_window_records(
            dataset_name="CWRU_12k",
            data_root=root,
            load_waveforms=True,
            deduplicate_identical_recordings_by_sha256=False,
        )
        assert waves is not None
        parts, _ = create_da_recording_split(
            records=recs,
            seed=seed,
            adapt_fraction=0.20,
        )
        adapt_norm_idxs = [
            i for i in parts["adapt"] if _is_normal_raw_class("CWRU_12k", recs[i].raw_class)
        ]
        if not adapt_norm_idxs:
            adapt_norm_idxs = [
                i for i, r in enumerate(recs) if _is_normal_raw_class("CWRU_12k", r.raw_class)
            ]
        ext_waves = [waves[i] for i in adapt_norm_idxs]
        ext_keys = tuple(sorted({recs[i].recording_key for i in adapt_norm_idxs}))
        forb_keys = tuple(sorted({recs[i].recording_key for i in parts["test"]}))
        self._cwru12k_ext_ref_cache = (ext_waves, ext_keys, forb_keys)
        return self._cwru12k_ext_ref_cache

    def get_source_pool(
        self,
        norm_mode: str,
        resample_mode: str,
        target_len: int,
        seed: int,
    ) -> Dict[str, Any]:
        key = (str(norm_mode), str(resample_mode), int(target_len), int(seed))
        if key not in self._source_pool_cache:
            self._source_pool_cache[key] = load_s5_all6_time_domain_pool(
                project_root=self.project_root,
                norm_mode=norm_mode,
                resample_mode=resample_mode,
                target_len=target_len,
                seed=seed,
                cap_ims=int(self.data_cfg.get("cap_ims_pretrain", 1000)),
                val_fraction=float(self.data_cfg.get("val_fraction_sources", 0.20)),
                healthy_class_by_source=self.data_cfg.get("healthy_class_by_source"),
                max_windows_per_source=self.max_windows_per_source,
            )
        return self._source_pool_cache[key]

    def get_pretrained_backbone(
        self,
        arch_name: str,
        norm_mode: str,
        resample_mode: str,
        target_len: int,
        pretrain_mode: str,
        seed: int,
    ) -> Tuple[Any, Dict[str, Any], Path]:
        in_channels = 2 if norm_mode == "dual_channel" else 1
        latent_dim = int(self.train_cfg.get("latent_dim", 256))
        return get_or_train_pretrained_backbone(
            cache_dir=self.cache_dir,
            arch_name=arch_name,
            in_channels=in_channels,
            latent_dim=latent_dim,
            norm_mode=norm_mode,
            resample_mode=resample_mode,
            target_len=target_len,
            pretrain_mode=pretrain_mode,
            seed=seed,
            pool_loader_fn=lambda: self.get_source_pool(
                norm_mode=norm_mode,
                resample_mode=resample_mode,
                target_len=target_len,
                seed=seed,
            ),
            epochs=int(self.train_cfg.get("pretrain_epochs", 30)),
            batch_size=int(self.train_cfg.get("batch_size", 64)),
            lr=float(self.train_cfg.get("lr_pretrain", 1e-3)),
            weight_decay=float(self.train_cfg.get("weight_decay", 1e-4)),
            block_size=int(self.train_cfg.get("mae_block_size", 64)),
            mask_ratio=float(self.train_cfg.get("mae_mask_ratio", 0.5)),
            temperature=float(self.train_cfg.get("contrastive_temperature", 0.2)),
            device=self.device,
        )


# =============================================================================
# Protocol Job Runners (TL, DG, SSDA)
# =============================================================================


def _resolve_grouping(ctx: TimeBenchmarkContext, tgt: str) -> str:
    return str(
        ctx.grouping_map.get(
            tgt,
            "by_severity"
            if tgt == "CWRU_48k"
            else ("by_speed" if tgt == "HUST_Gearbox" else "native_condition"),
        )
    )


def _compute_split_signature(fold_obj: Any) -> str:
    payload = {
        "fold_index": int(fold_obj.fold_index),
        "test_condition": str(fold_obj.test_condition),
        "test_indices": [int(i) for i in fold_obj.test_indices],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def run_tl_job(
    ctx: TimeBenchmarkContext,
    job_spec: Mapping[str, Any],
    max_loco_folds: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one TL job (`scratch`, `tl_lp`, `tl_ft`, `multihead_lp`, `multihead_ft`)."""
    t0 = time.time()
    arch = str(job_spec["arch"])
    norm_mode = str(job_spec["norm_mode"])
    resample_mode = str(job_spec["resample_mode"])
    target_len = int(job_spec["target_len"])
    pretrain_mode = str(job_spec["pretrain_mode"])
    mode = str(job_spec["mode"])
    tgt = str(job_spec["target"])
    seed = int(job_spec["seed"])
    in_channels = 2 if norm_mode == "dual_channel" else 1
    latent_dim = int(ctx.train_cfg.get("latent_dim", 256))
    batch_size = int(ctx.train_cfg.get("batch_size", 64))
    weight_decay = float(ctx.train_cfg.get("weight_decay", 1e-4))
    dropout = float(ctx.train_cfg.get("dropout", 0.2))

    pretrained_state: Optional[Dict[str, torch.Tensor]] = None
    if mode != "scratch":
        pt_backbone, _, _ = ctx.get_pretrained_backbone(
            arch_name=arch,
            norm_mode=norm_mode,
            resample_mode=resample_mode,
            target_len=target_len,
            pretrain_mode=pretrain_mode,
            seed=seed,
        )
        pretrained_state = {k: v.detach().cpu().clone() for k, v in pt_backbone.state_dict().items()}

    tgt_recs, tgt_waves = ctx.get_native_target(tgt)
    native_classes = sorted({r.raw_class for r in tgt_recs})
    cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
    y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)
    expected_classes = list(range(len(native_classes)))

    g_mode = _resolve_grouping(ctx, tgt)
    folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
    sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

    ext_waves: Optional[List[np.ndarray]] = None
    ext_keys: Optional[Tuple[str, ...]] = None
    forb_keys: Optional[Tuple[str, ...]] = None
    if tgt == "CWRU_48k" and ctx.cwru48k_rms_policy == "external_cwru12k_train_normal":
        ext_waves, ext_keys, forb_keys = ctx.get_cwru12k_external_normal_ref(seed=seed)

    is_lp = mode.endswith("_lp")
    if mode == "scratch":
        epochs = int(ctx.train_cfg.get("scratch_epochs", 30))
        lr = float(ctx.train_cfg.get("lr_scratch", 1e-3))
    elif is_lp:
        epochs = int(ctx.train_cfg.get("linear_probe_epochs", 25))
        lr = float(ctx.train_cfg.get("lr_linear_probe", 1e-3))
    else:
        epochs = int(ctx.train_cfg.get("finetune_epochs", 30))
        lr = float(ctx.train_cfg.get("lr_finetune", 5e-4))

    per_fold: List[Dict[str, Any]] = []
    for fold in sel_folds:
        tr_idx = list(fold.train_indices)
        te_idx = list(fold.test_indices)
        prep = resolve_fold_rms_preprocessor(
            target_name=tgt,
            records=tgt_recs,
            waveforms=tgt_waves,
            train_indices=tr_idx,
            test_indices=te_idx,
            target_len=target_len,
            resample_mode=resample_mode,
            norm_mode=norm_mode,
            cwru48k_rms_policy=ctx.cwru48k_rms_policy,
            external_cwru12k_normal_waveforms=ext_waves,
            external_cwru12k_keys=ext_keys,
            forbidden_cwru12k_keys=forb_keys,
        )
        X_tr = prep.transform([tgt_waves[i] for i in tr_idx])
        X_te = prep.transform([tgt_waves[i] for i in te_idx])
        y_tr = y_all[tr_idx]
        y_te = y_all[te_idx]

        backbone = build_1d_backbone(arch_name=arch, in_channels=in_channels, latent_dim=latent_dim)
        if pretrained_state is not None:
            backbone.load_state_dict(copy.deepcopy(pretrained_state))
        clf = TimeDomainClassifier(backbone=backbone, num_classes=len(native_classes), dropout=dropout)
        if is_lp:
            clf.freeze_backbone()

        _train_classifier_epochs(
            model=clf,
            X_train=X_tr,
            y_train=y_tr,
            num_classes=len(native_classes),
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            device=ctx.device,
        )
        preds, probs = _predict_classifier(clf, X_te, batch_size=max(batch_size, 128), device=ctx.device)
        fm = compute_fold_metrics(
            y_true=y_te.tolist(),
            y_pred=preds.tolist(),
            y_proba=probs.tolist(),
            expected_classes=expected_classes,
        )
        bal_acc = float(balanced_accuracy_score(y_te, preds))
        per_fold.append(
            {
                "fold_index": int(fold.fold_index),
                "test_condition": str(fold.test_condition),
                "split_signature": _compute_split_signature(fold),
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "rms_ref": prep.rms_ref_,
                "calibration_mode": prep.calibration_mode_,
                "accuracy": float(fm.accuracy),
                "macro_f1": float(fm.macro_f1),
                "balanced_accuracy": bal_acc,
                "roc_auc_ovr": fm.roc_auc_ovr,
                "roc_auc_valid": bool(fm.roc_auc_valid),
            }
        )

    return {
        "status": "COMPLETED",
        **job_spec,
        "protocol": "TL",
        "loco_grouping_mode": g_mode,
        "summary": _aggregate_fold_metrics(per_fold),
        "per_fold": per_fold,
        "elapsed_seconds": round(time.time() - t0, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _build_supervised_source_splits(
    pool: Mapping[str, Any],
    supervised_sources: Sequence[str],
    label_mapper: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_tr_list: List[np.ndarray] = []
    y_tr_list: List[np.ndarray] = []
    X_va_list: List[np.ndarray] = []
    y_va_list: List[np.ndarray] = []

    all_recs: List[WindowRecord] = pool["all_recs"]
    parts = pool["parts"]
    train_set = set(int(i) for i in parts["pretrain_train"])
    val_set = set(int(i) for i in parts["source_val"]) | set(
        int(i) for i in parts["pretrain_only_val"]
    )
    sup_set = set(supervised_sources)

    # Re-index local records inside X_train_by_domain / X_val_by_domain directly
    for s_name in sorted(sup_set):
        ds_idxs = [i for i, r in enumerate(all_recs) if r.dataset == s_name]
        ds_tr_idxs = [i for i in ds_idxs if i in train_set]
        ds_va_idxs = [i for i in ds_idxs if i in val_set]

        X_tr_dom = pool["X_train_by_domain"][s_name]
        X_va_dom = pool["X_val_by_domain"][s_name]

        tr_labels: List[int] = []
        tr_keep: List[int] = []
        for pos, g_idx in enumerate(ds_tr_idxs):
            _, cid = label_mapper(s_name, all_recs[g_idx].raw_class)
            if cid is not None:
                tr_labels.append(int(cid))
                tr_keep.append(pos)

        va_labels: List[int] = []
        va_keep: List[int] = []
        for pos, g_idx in enumerate(ds_va_idxs):
            _, cid = label_mapper(s_name, all_recs[g_idx].raw_class)
            if cid is not None:
                va_labels.append(int(cid))
                va_keep.append(pos)

        if tr_keep:
            X_tr_list.append(X_tr_dom[tr_keep])
            y_tr_list.append(np.asarray(tr_labels, dtype=np.int64))
        if va_keep:
            X_va_list.append(X_va_dom[va_keep])
            y_va_list.append(np.asarray(va_labels, dtype=np.int64))

    return (
        np.concatenate(X_tr_list, axis=0),
        np.concatenate(y_tr_list, axis=0),
        np.concatenate(X_va_list, axis=0),
        np.concatenate(y_va_list, axis=0),
    )


def run_dg_job(
    ctx: TimeBenchmarkContext,
    job_spec: Mapping[str, Any],
    max_loco_folds: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one DG 8-class zero-shot job (absent class = real error)."""
    t0 = time.time()
    arch = str(job_spec["arch"])
    norm_mode = str(job_spec["norm_mode"])
    resample_mode = str(job_spec["resample_mode"])
    target_len = int(job_spec["target_len"])
    pretrain_mode = str(job_spec["pretrain_mode"])
    tgt = str(job_spec["target"])
    seed = int(job_spec["seed"])
    in_channels = 2 if norm_mode == "dual_channel" else 1
    latent_dim = int(ctx.train_cfg.get("latent_dim", 256))
    batch_size = int(ctx.train_cfg.get("batch_size", 64))
    weight_decay = float(ctx.train_cfg.get("weight_decay", 1e-4))
    dropout = float(ctx.train_cfg.get("dropout", 0.2))

    pt_backbone, _, _ = ctx.get_pretrained_backbone(
        arch_name=arch,
        norm_mode=norm_mode,
        resample_mode=resample_mode,
        target_len=target_len,
        pretrain_mode=pretrain_mode,
        seed=seed,
    )
    pool = ctx.get_source_pool(
        norm_mode=norm_mode, resample_mode=resample_mode, target_len=target_len, seed=seed
    )
    sup_sources = tuple(ctx.data_cfg.get("supervised_bearing_sources", SUPERVISED_BEARING_SOURCES))
    X_tr_src, y_tr_src, X_va_src, y_va_src = _build_supervised_source_splits(
        pool, sup_sources, map_to_dg_8_class
    )

    backbone = build_1d_backbone(arch_name=arch, in_channels=in_channels, latent_dim=latent_dim)
    backbone.load_state_dict({k: v.detach().cpu().clone() for k, v in pt_backbone.state_dict().items()})
    dg_model = TimeDomainClassifier(backbone=backbone, num_classes=len(DG_8_CLASSES), dropout=dropout)

    _train_classifier_epochs(
        model=dg_model,
        X_train=X_tr_src,
        y_train=y_tr_src,
        num_classes=len(DG_8_CLASSES),
        epochs=int(ctx.train_cfg.get("dg_epochs", 30)),
        batch_size=batch_size,
        lr=float(ctx.train_cfg.get("lr_finetune", 5e-4)),
        weight_decay=weight_decay,
        seed=seed,
        device=ctx.device,
        X_val=X_va_src,
        y_val=y_va_src,
    )

    # Zero-shot target preprocessing using source RMS_ref mean only (zero target data touched)
    rms_refs = pool["rms_refs"]
    dg_rms_ref = float(np.mean([float(rms_refs[s]) for s in sup_sources]))
    tgt_recs, tgt_waves = ctx.get_native_target(tgt)
    prep = SignalPreprocessor(
        target_len=target_len, resample_mode=resample_mode, norm_mode=norm_mode
    )
    prep.fit(train_waveforms=[], fixed_rms_ref=dg_rms_ref)
    X_tgt = prep.transform(tgt_waves)
    y_tgt_all = np.asarray(
        [map_to_dg_8_class(tgt, r.raw_class)[1] for r in tgt_recs], dtype=np.int64
    )

    preds_all, probs_all = _predict_classifier(
        dg_model, X_tgt, batch_size=max(batch_size, 128), device=ctx.device
    )
    g_mode = _resolve_grouping(ctx, tgt)
    folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)
    sel_folds = folds[: int(max_loco_folds)] if max_loco_folds is not None else folds

    per_fold: List[Dict[str, Any]] = []
    for fold in sel_folds:
        te_idx = list(fold.test_indices)
        fm = evaluate_fixed_head_predictions(
            y_true=y_tgt_all[te_idx],
            y_pred=preds_all[te_idx],
            y_proba=probs_all[te_idx],
            num_head_classes=len(DG_8_CLASSES),
            class_names=DG_8_CLASSES,
        )
        fm["fold_index"] = int(fold.fold_index)
        fm["test_condition"] = str(fold.test_condition)
        fm["split_signature"] = _compute_split_signature(fold)
        fm["rms_ref"] = prep.rms_ref_
        per_fold.append(fm)

    return {
        "status": "COMPLETED",
        **job_spec,
        "protocol": "DG",
        "loco_grouping_mode": g_mode,
        "rms_ref_arithmetic_mean": dg_rms_ref,
        "summary": _aggregate_fold_metrics(per_fold),
        "per_fold": per_fold,
        "elapsed_seconds": round(time.time() - t0, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def run_ssda_job(
    ctx: TimeBenchmarkContext,
    job_spec: Mapping[str, Any],
    max_loco_folds: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one SSDA 10/90 job using latent centroid pseudo-labels via `.encode(x)`."""
    t0 = time.time()
    arch = str(job_spec["arch"])
    norm_mode = str(job_spec["norm_mode"])
    resample_mode = str(job_spec["resample_mode"])
    target_len = int(job_spec["target_len"])
    pretrain_mode = str(job_spec["pretrain_mode"])
    tgt = str(job_spec["target"])
    seed = int(job_spec["seed"])
    in_channels = 2 if norm_mode == "dual_channel" else 1
    latent_dim = int(ctx.train_cfg.get("latent_dim", 256))
    batch_size = int(ctx.train_cfg.get("batch_size", 64))
    weight_decay = float(ctx.train_cfg.get("weight_decay", 1e-4))
    dropout = float(ctx.train_cfg.get("dropout", 0.2))

    pt_backbone, _, _ = ctx.get_pretrained_backbone(
        arch_name=arch,
        norm_mode=norm_mode,
        resample_mode=resample_mode,
        target_len=target_len,
        pretrain_mode=pretrain_mode,
        seed=seed,
    )
    pool = ctx.get_source_pool(
        norm_mode=norm_mode, resample_mode=resample_mode, target_len=target_len, seed=seed
    )
    sup_sources = tuple(ctx.data_cfg.get("supervised_bearing_sources", SUPERVISED_BEARING_SOURCES))
    X_tr_src, y_tr_src, X_va_src, y_va_src = _build_supervised_source_splits(
        pool, sup_sources, map_to_da_5_class
    )

    inter_backbone = build_1d_backbone(arch_name=arch, in_channels=in_channels, latent_dim=latent_dim)
    inter_backbone.load_state_dict({k: v.detach().cpu().clone() for k, v in pt_backbone.state_dict().items()})
    inter_model = TimeDomainClassifier(
        backbone=inter_backbone, num_classes=len(DA_5_CLASSES), dropout=dropout
    )
    _train_classifier_epochs(
        model=inter_model,
        X_train=X_tr_src,
        y_train=y_tr_src,
        num_classes=len(DA_5_CLASSES),
        epochs=int(ctx.train_cfg.get("da_intermediate_epochs", 30)),
        batch_size=batch_size,
        lr=float(ctx.train_cfg.get("lr_finetune", 5e-4)),
        weight_decay=weight_decay,
        seed=seed,
        device=ctx.device,
        X_val=X_va_src,
        y_val=y_va_src,
    )
    inter_state = {k: v.detach().cpu().clone() for k, v in inter_model.state_dict().items()}

    tgt_recs, tgt_waves = ctx.get_native_target(tgt)
    g_mode = _resolve_grouping(ctx, tgt)
    folds = build_tl_loco_folds(tgt_recs, tgt, grouping_mode=g_mode)

    # Filter records to DA 5-class vocabulary while preserving exact LOCO conditions
    da_recs: List[NativeTLRecord] = []
    da_waves: List[np.ndarray] = []
    da_y: List[int] = []
    for r, w in zip(tgt_recs, tgt_waves):
        _, cid = map_to_da_5_class(tgt, r.raw_class)
        if cid is not None:
            da_recs.append(r)
            da_waves.append(w)
            da_y.append(int(cid))
    y_da_arr = np.asarray(da_y, dtype=np.int64)

    # Build condition groups matching build_tl_loco_folds
    from src.vibnet.evaluation.da_dg_tl_runner import resolve_tl_condition_group

    cond_groups = [
        resolve_tl_condition_group(tgt, r.condition, grouping_mode=g_mode) for r in da_recs
    ]
    ssda_folds = create_loco_ssda_fold_splits(
        records=da_recs,
        seed=seed,
        condition_group_labels=cond_groups,
        labeled_fraction=float(ctx.train_cfg.get("ssda_labeled_fraction", 0.10)),
        min_recordings_per_class=int(ctx.train_cfg.get("ssda_min_recordings_per_class", 1)),
        label_attr="raw_class",
    )
    sel_folds = ssda_folds[: int(max_loco_folds)] if max_loco_folds is not None else ssda_folds

    ext_waves: Optional[List[np.ndarray]] = None
    ext_keys: Optional[Tuple[str, ...]] = None
    forb_keys: Optional[Tuple[str, ...]] = None
    if tgt == "CWRU_48k" and ctx.cwru48k_rms_policy == "external_cwru12k_train_normal":
        ext_waves, ext_keys, forb_keys = ctx.get_cwru12k_external_normal_ref(seed=seed)

    per_fold: List[Dict[str, Any]] = []
    for fold in sel_folds:
        l_idx = list(fold.labeled_indices)
        u_idx = list(fold.unlabeled_indices)
        te_idx = list(fold.test_indices)
        assert set(l_idx).isdisjoint(set(u_idx))
        assert set(l_idx).isdisjoint(set(te_idx))
        assert set(u_idx).isdisjoint(set(te_idx))

        # Fit RMS_ref strictly on labeled D_L normal windows (zero D_U / test label leakage)
        prep = resolve_fold_rms_preprocessor(
            target_name=tgt,
            records=da_recs,
            waveforms=da_waves,
            train_indices=l_idx,
            test_indices=te_idx,
            target_len=target_len,
            resample_mode=resample_mode,
            norm_mode=norm_mode,
            cwru48k_rms_policy=ctx.cwru48k_rms_policy,
            external_cwru12k_normal_waveforms=ext_waves,
            external_cwru12k_keys=ext_keys,
            forbidden_cwru12k_keys=forb_keys,
        )
        X_L = prep.transform([da_waves[i] for i in l_idx])
        y_L = y_da_arr[l_idx]
        X_U = prep.transform([da_waves[i] for i in u_idx])
        y_U_hidden = y_da_arr[u_idx]
        X_te = prep.transform([da_waves[i] for i in te_idx])
        y_te = y_da_arr[te_idx]

        fold_backbone = build_1d_backbone(arch_name=arch, in_channels=in_channels, latent_dim=latent_dim)
        fold_model = TimeDomainClassifier(
            backbone=fold_backbone, num_classes=len(DA_5_CLASSES), dropout=dropout
        )
        fold_model.load_state_dict(copy.deepcopy(inter_state))

        # Extract latent embeddings via .encode(x) without touching y_U_hidden
        Z_L = _extract_embeddings(fold_model, X_L, batch_size=max(batch_size, 128), device=ctx.device)
        Z_U = _extract_embeddings(fold_model, X_U, batch_size=max(batch_size, 128), device=ctx.device)
        pl_res = compute_pure_euclidean_centroid_pseudo_labels(
            Z_labeled=Z_L,
            y_labeled=y_L,
            Z_unlabeled=Z_U,
        )
        y_pseudo = pl_res["y_pseudo"]
        pl_audit = audit_pseudo_labels(y_U_hidden, y_pseudo) if len(X_U) > 0 else {
            "pseudo_label_accuracy": None,
            "pseudo_label_macro_f1": None,
        }

        X_adapt = np.concatenate([X_L, X_U], axis=0) if len(X_U) > 0 else X_L
        y_adapt = np.concatenate([y_L, y_pseudo], axis=0) if len(X_U) > 0 else y_L

        _train_classifier_epochs(
            model=fold_model,
            X_train=X_adapt,
            y_train=y_adapt,
            num_classes=len(DA_5_CLASSES),
            epochs=int(ctx.train_cfg.get("ssda_epochs", 30)),
            batch_size=batch_size,
            lr=float(ctx.train_cfg.get("lr_finetune", 5e-4)),
            weight_decay=weight_decay,
            seed=seed,
            device=ctx.device,
        )
        preds, probs = _predict_classifier(
            fold_model, X_te, batch_size=max(batch_size, 128), device=ctx.device
        )
        fm = evaluate_fixed_head_predictions(
            y_true=y_te,
            y_pred=preds,
            y_proba=probs,
            num_head_classes=len(DA_5_CLASSES),
            class_names=DA_5_CLASSES,
        )
        fm["fold_index"] = int(fold.fold_index)
        fm["test_condition"] = str(fold.test_condition)
        fm["split_signature"] = str(fold.split_signature)
        fm["n_labeled"] = int(len(X_L))
        fm["n_unlabeled"] = int(len(X_U))
        fm["rms_ref"] = prep.rms_ref_
        fm["pseudo_label_accuracy"] = pl_audit.get("pseudo_label_accuracy")
        fm["pseudo_label_macro_f1"] = pl_audit.get("pseudo_label_macro_f1")
        per_fold.append(fm)

    return {
        "status": "COMPLETED",
        **job_spec,
        "protocol": "SSDA",
        "loco_grouping_mode": g_mode,
        "summary": _aggregate_fold_metrics(per_fold),
        "per_fold": per_fold,
        "elapsed_seconds": round(time.time() - t0, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


# =============================================================================
# Wave Planning, Incremental Checkpointing & Statistical CSV Export
# =============================================================================


def _expected_grouped_folds(target: str, grouping_map: Mapping[str, str]) -> int:
    """Return canonical LOCO fold count honoring grouped condition policies."""
    g_mode = str(
        grouping_map.get(
            target,
            "by_severity"
            if target == "CWRU_48k"
            else ("by_speed" if target == "HUST_Gearbox" else "native_condition"),
        )
    )
    if target == "CWRU_48k" and g_mode == "by_severity":
        return 3
    if target == "HUST_Gearbox" and g_mode == "by_speed":
        return 6
    if target == "HUST_Gearbox" and g_mode == "by_load":
        return 5
    return int(get_dataset_spec(target).num_conditions)


def build_wave_execution_plan(
    config: Mapping[str, Any],
    wave: int,
    run_dir: Path,
    seeds: Optional[Sequence[int]] = None,
    targets: Optional[Sequence[str]] = None,
    architectures: Optional[Sequence[str]] = None,
    norm_modes: Optional[Sequence[str]] = None,
    resample_modes: Optional[Sequence[str]] = None,
    pretrain_modes: Optional[Sequence[str]] = None,
    protocols: Optional[Sequence[str]] = None,
    target_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Build deterministic execution plan & on-disk resume status for Wave 1, 2, or 3."""
    if int(wave) not in (1, 2, 3):
        raise ValueError(f"Invalid wave={wave}. Expected 1, 2, or 3.")

    data_cfg = dict(config.get("data", {}))
    grouping_map = dict(data_cfg.get("target_loco_grouping", {}))
    eff_target_len = int(target_len or data_cfg.get("target_len", 6144))
    tl_targets_cfg = list(data_cfg.get("tl_targets", TL_ALL_TARGETS))
    dg_da_targets_cfg = list(data_cfg.get("dg_da_targets", DG_DA_TARGETS))
    tgt_filter = set(targets) if targets is not None else None

    wave_key = f"wave{int(wave)}"
    w_cfg = dict(config.get(wave_key, {}))
    eff_seeds = [int(s) for s in (seeds if seeds is not None else w_cfg.get("default_seeds", [42]))]
    eff_archs = list(architectures if architectures is not None else w_cfg.get("architectures", []))

    planned_jobs: List[Dict[str, Any]] = []
    if int(wave) == 1:
        eff_norms = list(norm_modes if norm_modes is not None else w_cfg.get("norm_modes", ["detrended_rms"]))
        eff_resamples = list(resample_modes if resample_modes is not None else w_cfg.get("resample_modes", ["poly"]))
        eff_modes = list(protocols if protocols is not None else w_cfg.get("modes", ["scratch", "multihead_lp", "multihead_ft"]))
        eff_tl_targets = [t for t in tl_targets_cfg if tgt_filter is None or t in tgt_filter]

        for r_idx, seed in enumerate(eff_seeds):
            for arch in eff_archs:
                for n_mode in eff_norms:
                    for r_mode in eff_resamples:
                        for mode in eff_modes:
                            pt_mode = "none" if mode == "scratch" else "multihead_sup"
                            for tgt in eff_tl_targets:
                                n_folds = _expected_grouped_folds(tgt, grouping_map)
                                job_id = (
                                    f"W1__{mode}__{arch}__{n_mode}__{r_mode}"
                                    f"_L{eff_target_len}__{tgt}__seed{seed}"
                                )
                                sentinel = run_dir / "jobs" / job_id / "COMPLETED.json"
                                planned_jobs.append(
                                    {
                                        "job_id": job_id,
                                        "wave": 1,
                                        "protocol": "TL",
                                        "mode": mode,
                                        "arch": arch,
                                        "norm_mode": n_mode,
                                        "resample_mode": r_mode,
                                        "target_len": eff_target_len,
                                        "pretrain_mode": pt_mode,
                                        "target": tgt,
                                        "seed": seed,
                                        "round_idx": r_idx,
                                        "expected_folds": n_folds,
                                        "completed_on_disk": bool(sentinel.is_file()),
                                    }
                                )
    else:
        eff_norms = list(norm_modes if norm_modes is not None else [w_cfg.get("norm_mode", "dual_channel")])
        eff_resamples = list(resample_modes if resample_modes is not None else [w_cfg.get("resample_mode", "poly")])
        eff_pretrains = list(pretrain_modes if pretrain_modes is not None else w_cfg.get("pretrain_modes", ["mae_1d", "contrastive_1d", "multihead_sup"]))
        eff_protos = list(protocols if protocols is not None else w_cfg.get("protocols", ["dg", "ssda", "tl_lp", "tl_ft"]))

        for r_idx, seed in enumerate(eff_seeds):
            for arch in eff_archs:
                for n_mode in eff_norms:
                    for r_mode in eff_resamples:
                        for pt_mode in eff_pretrains:
                            for proto in eff_protos:
                                base_tgts = dg_da_targets_cfg if proto in ("dg", "ssda") else tl_targets_cfg
                                eff_tgts = [t for t in base_tgts if tgt_filter is None or t in tgt_filter]
                                for tgt in eff_tgts:
                                    n_folds = _expected_grouped_folds(tgt, grouping_map)
                                    job_id = (
                                        f"W{int(wave)}__{proto}__{pt_mode}__{arch}__{n_mode}"
                                        f"__{r_mode}_L{eff_target_len}__{tgt}__seed{seed}"
                                    )
                                    sentinel = run_dir / "jobs" / job_id / "COMPLETED.json"
                                    planned_jobs.append(
                                        {
                                            "job_id": job_id,
                                            "wave": int(wave),
                                            "protocol": "DG" if proto == "dg" else ("SSDA" if proto == "ssda" else "TL"),
                                            "mode": proto,
                                            "arch": arch,
                                            "norm_mode": n_mode,
                                            "resample_mode": r_mode,
                                            "target_len": eff_target_len,
                                            "pretrain_mode": pt_mode,
                                            "target": tgt,
                                            "seed": seed,
                                            "round_idx": r_idx,
                                            "expected_folds": n_folds,
                                            "completed_on_disk": bool(sentinel.is_file()),
                                        }
                                    )

    completed_count = sum(1 for j in planned_jobs if j["completed_on_disk"])
    return {
        "experiment_id": str(config.get("experiment_id", "vibnet_1d_time_benchmark")),
        "wave": int(wave),
        "run_dir": str(run_dir),
        "target_len": eff_target_len,
        "seeds": eff_seeds,
        "total_planned_jobs": len(planned_jobs),
        "completed_jobs": completed_count,
        "pending_jobs": len(planned_jobs) - completed_count,
        "jobs": planned_jobs,
    }


def consolidate_benchmark_outputs(run_dir: Path) -> Dict[str, Any]:
    """Scan all completed `jobs/*/metrics.json` and write incremental CSVs/JSON."""
    jobs_root = run_dir / "jobs"
    fold_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    if jobs_root.is_dir():
        for job_dir in sorted(jobs_root.iterdir()):
            metrics_path = job_dir / "metrics.json"
            if not metrics_path.is_file():
                continue
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            if payload.get("status") != "COMPLETED":
                continue

            arch = str(payload.get("arch", ""))
            norm_mode = str(payload.get("norm_mode", ""))
            resample_mode = str(payload.get("resample_mode", ""))
            target_len = int(payload.get("target_len", 6144))
            pretrain_mode = str(payload.get("pretrain_mode", ""))
            mode = str(payload.get("mode", ""))
            proto = str(payload.get("protocol", ""))
            model_name = (
                f"{arch}__{mode}"
                if pretrain_mode in ("", "none")
                else f"{arch}__{pretrain_mode}__{mode}"
            )
            feature_mode = f"time_1d_{norm_mode}_{resample_mode}_L{target_len}"
            summ = payload.get("summary", {})

            summary_rows.append(
                {
                    "job_id": payload["job_id"],
                    "wave": payload.get("wave"),
                    "protocol": proto,
                    "mode": mode,
                    "model": model_name,
                    "arch": arch,
                    "norm_mode": norm_mode,
                    "resample_mode": resample_mode,
                    "target_len": target_len,
                    "pretrain_mode": pretrain_mode,
                    "target": payload.get("target"),
                    "seed": payload.get("seed"),
                    "n_folds": summ.get("n_folds"),
                    "macro_f1_mean": summ.get("macro_f1_mean"),
                    "macro_f1_std": summ.get("macro_f1_std"),
                    "balanced_accuracy_mean": summ.get("balanced_accuracy_mean"),
                    "balanced_accuracy_std": summ.get("balanced_accuracy_std"),
                    "accuracy_mean": summ.get("accuracy_mean"),
                    "accuracy_std": summ.get("accuracy_std"),
                    "roc_auc_ovr_mean": summ.get("roc_auc_ovr_mean"),
                    "roc_auc_ovr_std": summ.get("roc_auc_ovr_std"),
                    "pseudo_label_accuracy_mean": summ.get("pseudo_label_accuracy_mean"),
                    "pseudo_label_macro_f1_mean": summ.get("pseudo_label_macro_f1_mean"),
                    "out_of_target_rate_mean": summ.get("out_of_target_rate_mean"),
                    "elapsed_seconds": payload.get("elapsed_seconds"),
                }
            )

            for f_item in payload.get("per_fold", []):
                fold_rows.append(
                    {
                        "job_id": payload["job_id"],
                        "protocol": proto,
                        "feature_mode": feature_mode,
                        "source_config": "S5_All6" if pretrain_mode != "none" else "Target_Only",
                        "target": payload.get("target"),
                        "fold_strategy": "coupled_loco",
                        "round_idx": payload.get("round_idx", 0),
                        "round_seed": payload.get("seed"),
                        "pretrain_seed": payload.get("seed"),
                        "fold_idx": f_item.get("fold_index"),
                        "fold_name": f_item.get("test_condition"),
                        "split_signature": f_item.get("split_signature", ""),
                        "model": model_name,
                        "wave": payload.get("wave"),
                        "arch": arch,
                        "norm_mode": norm_mode,
                        "resample_mode": resample_mode,
                        "target_len": target_len,
                        "pretrain_mode": pretrain_mode,
                        "mode": mode,
                        "macro_f1": f_item.get("macro_f1"),
                        "accuracy": f_item.get("accuracy"),
                        "balanced_accuracy": f_item.get("balanced_accuracy"),
                        "roc_auc_ovr": f_item.get("roc_auc_ovr"),
                        "roc_auc_valid": f_item.get("roc_auc_valid"),
                        "pseudo_label_accuracy": f_item.get("pseudo_label_accuracy"),
                        "pseudo_label_macro_f1": f_item.get("pseudo_label_macro_f1"),
                        "out_of_target_rate": f_item.get("out_of_target_prediction_rate"),
                    }
                )

    fold_fields = [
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
        "wave",
        "arch",
        "norm_mode",
        "resample_mode",
        "target_len",
        "pretrain_mode",
        "mode",
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "roc_auc_ovr",
        "roc_auc_valid",
        "pseudo_label_accuracy",
        "pseudo_label_macro_f1",
        "out_of_target_rate",
    ]
    summary_fields = [
        "job_id",
        "wave",
        "protocol",
        "mode",
        "model",
        "arch",
        "norm_mode",
        "resample_mode",
        "target_len",
        "pretrain_mode",
        "target",
        "seed",
        "n_folds",
        "macro_f1_mean",
        "macro_f1_std",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "accuracy_mean",
        "accuracy_std",
        "roc_auc_ovr_mean",
        "roc_auc_ovr_std",
        "pseudo_label_accuracy_mean",
        "pseudo_label_macro_f1_mean",
        "out_of_target_rate_mean",
        "elapsed_seconds",
    ]

    def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k) for k in fields})
        tmp.replace(path)

    run_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(run_dir / "fold_level_results.csv", fold_fields, fold_rows)
    _write_csv(run_dir / "summary_results.csv", summary_fields, summary_rows)
    payload_out = {
        "n_jobs": len(summary_rows),
        "n_fold_rows": len(fold_rows),
        "results": summary_rows,
    }
    atomic_write_json(run_dir / "summary_results.json", payload_out)
    return payload_out


def execute_wave_benchmark(
    config: Mapping[str, Any],
    wave: int,
    run_dir: Path,
    cache_dir: Path,
    project_root: Path = PROJECT_ROOT,
    seeds: Optional[Sequence[int]] = None,
    targets: Optional[Sequence[str]] = None,
    architectures: Optional[Sequence[str]] = None,
    norm_modes: Optional[Sequence[str]] = None,
    resample_modes: Optional[Sequence[str]] = None,
    pretrain_modes: Optional[Sequence[str]] = None,
    protocols: Optional[Sequence[str]] = None,
    target_len: Optional[int] = None,
    max_loco_folds: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    max_windows_per_source: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute all pending jobs in the wave plan with incremental checkpointing."""
    plan = build_wave_execution_plan(
        config=config,
        wave=wave,
        run_dir=run_dir,
        seeds=seeds,
        targets=targets,
        architectures=architectures,
        norm_modes=norm_modes,
        resample_modes=resample_modes,
        pretrain_modes=pretrain_modes,
        protocols=protocols,
        target_len=target_len,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ctx = TimeBenchmarkContext(
        config=config,
        run_dir=run_dir,
        cache_dir=cache_dir,
        project_root=project_root,
        device=device,
        max_windows_per_source=max_windows_per_source,
    )

    for idx, job in enumerate(plan["jobs"], start=1):
        job_id = str(job["job_id"])
        job_dir = run_dir / "jobs" / job_id
        sentinel = job_dir / "COMPLETED.json"
        if sentinel.is_file():
            continue

        job_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[Wave {wave} | {idx}/{len(plan['jobs'])}] Running {job_id}...",
            flush=True,
        )
        proto = str(job["protocol"])
        if proto == "DG":
            result = run_dg_job(ctx, job, max_loco_folds=max_loco_folds)
        elif proto == "SSDA":
            result = run_ssda_job(ctx, job, max_loco_folds=max_loco_folds)
        else:
            result = run_tl_job(ctx, job, max_loco_folds=max_loco_folds)

        atomic_write_json(job_dir / "metrics.json", result)
        atomic_write_json(
            sentinel,
            {
                "status": "COMPLETED",
                "job_id": job_id,
                "elapsed_seconds": result.get("elapsed_seconds"),
                "timestamp_utc": result.get("timestamp_utc"),
            },
        )
        consolidate_benchmark_outputs(run_dir)

    return consolidate_benchmark_outputs(run_dir)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VibNet-1D Unified Wave-Based Time-Domain Benchmark Runner."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: configs/time_domain/benchmark_1d.yaml).",
    )
    parser.add_argument(
        "--wave",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Benchmark wave to run (1=TL sweep, 2=DG+SSDA+TL pretraining comparison, 3=multi-seed).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override seeds (e.g., --seeds 42 123 2026).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target dataset filter (e.g., CWRU_12k PU).",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=None,
        help="Optional 1D architecture filter.",
    )
    parser.add_argument(
        "--norm-modes",
        nargs="+",
        default=None,
        help="Optional normalization mode filter.",
    )
    parser.add_argument(
        "--resample-modes",
        nargs="+",
        default=None,
        help="Optional resampling mode filter.",
    )
    parser.add_argument(
        "--pretrain-modes",
        nargs="+",
        default=None,
        help="Optional pretraining strategy filter (Wave 2/3).",
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=None,
        help="Optional mode/protocol filter.",
    )
    parser.add_argument(
        "--target-len",
        type=int,
        default=None,
        help="Override target resampled window length (2048, 4096, 6144).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output/resume directory (defaults to config['output_dir']/wave<N>).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Pretrained backbone cache directory (defaults to config['cache_dir']).",
    )
    parser.add_argument(
        "--max-loco-folds",
        type=int,
        default=None,
        help="Optional cap on LOCO folds per target for smoke runs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print wave plan + provenance without training.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg_path = args.config if args.config.is_absolute() else (PROJECT_ROOT / args.config)
    config = load_yaml_config(cfg_path)

    base_out = Path(config.get("output_dir", "results/time_domain/benchmark_1d"))
    run_dir_raw = args.output_dir if args.output_dir is not None else (base_out / f"wave{int(args.wave)}")
    run_dir = run_dir_raw if run_dir_raw.is_absolute() else (PROJECT_ROOT / run_dir_raw)

    cache_raw = args.cache_dir if args.cache_dir is not None else Path(
        config.get("cache_dir", "results/time_domain/pretrain_cache")
    )
    cache_dir = cache_raw if cache_raw.is_absolute() else (PROJECT_ROOT / cache_raw)

    targets = _parse_str_tokens(args.targets)
    architectures = _parse_str_tokens(args.architectures)
    norm_modes = _parse_str_tokens(args.norm_modes)
    resample_modes = _parse_str_tokens(args.resample_modes)
    pretrain_modes = _parse_str_tokens(args.pretrain_modes)
    protocols = _parse_str_tokens(args.protocols)

    plan = build_wave_execution_plan(
        config=config,
        wave=args.wave,
        run_dir=run_dir,
        seeds=args.seeds,
        targets=targets,
        architectures=architectures,
        norm_modes=norm_modes,
        resample_modes=resample_modes,
        pretrain_modes=pretrain_modes,
        protocols=protocols,
        target_len=args.target_len,
    )

    provenance = collect_run_provenance(
        project_root=PROJECT_ROOT,
        script_paths=[
            Path("experiments/time_domain/run_time_benchmark.py"),
            Path("src/vibnet/signal/preprocessing.py"),
            Path("src/vibnet/signal/models.py"),
            Path("src/vibnet/signal/pretraining.py"),
            cfg_path,
        ],
        seeds=plan["seeds"],
        extra_config={
            "wave": int(args.wave),
            "target_len": plan["target_len"],
            "total_planned_jobs": plan["total_planned_jobs"],
            "config": config,
        },
    )

    if args.dry_run:
        print(json.dumps({"plan": plan, "provenance": provenance}, indent=2, ensure_ascii=False))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(run_dir, provenance, filename=f"run_metadata_wave{int(args.wave)}.json")

    summary = execute_wave_benchmark(
        config=config,
        wave=args.wave,
        run_dir=run_dir,
        cache_dir=cache_dir,
        project_root=PROJECT_ROOT,
        seeds=args.seeds,
        targets=targets,
        architectures=architectures,
        norm_modes=norm_modes,
        resample_modes=resample_modes,
        pretrain_modes=pretrain_modes,
        protocols=protocols,
        target_len=args.target_len,
        max_loco_folds=args.max_loco_folds,
    )
    print(
        f"Wave {args.wave} completed: {summary['n_jobs']} jobs, "
        f"{summary['n_fold_rows']} fold rows -> {run_dir / 'fold_level_results.csv'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

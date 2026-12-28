"""
Explicit Domain Adaptation & Test-Time Adaptation primitives for VibNet-1D
(`src.vibnet.signal.adaptation`).

Provides strictly leak-free adaptation routines:
  - Test-Time Adaptation for Zero-Shot DG (never uses test labels):
      * `adabn_adapt_and_predict`: resets and recalibrates BatchNorm1d running stats
        on the target test batch in a clean copy of the source model.
      * `tent_adapt_and_predict`: minimizes Shannon prediction entropy over affine
        normalization parameters (BatchNorm1d / InstanceNorm1d) on the target test batch.
  - Explicit feature-distribution alignment + confidence-thresholded pseudo-labeling
    for SSDA (10% labeled + 90% unlabeled, never accessing `y_U_hidden`):
      * `coral_loss`: second-order covariance alignment loss.
      * `mmd_rbf_loss`: multi-kernel RBF Maximum Mean Discrepancy (MMD^2).
      * `generate_confidence_pseudo_labels`: combines latent Euclidean centroids with
        softmax confidence thresholding (plus safe top-k fallback).
      * `train_ssda_with_alignment`: joint optimization of labeled CE, pseudo-labeled CE,
        and CORAL/MMD alignment between source embeddings and target training pool.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.vibnet.evaluation.balancing import compute_balanced_class_weights
from src.vibnet.evaluation.paper_v2_protocol import (
    compute_pure_euclidean_centroid_pseudo_labels,
)

SUPPORTED_ALIGN_METHODS: Tuple[str, ...] = ("coral", "mmd")


def _resolve_device(device: Optional[torch.device | str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _shannon_entropy_from_logits(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    log_probs = torch.log(probs.clamp(min=float(eps)))
    return -(probs * log_probs).sum(dim=1).mean()


def _predict_logits_eval(
    model: nn.Module,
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
            logits_list.append(model(bx).detach().cpu())
    logits = torch.cat(logits_list, dim=0)
    probs = torch.softmax(logits, dim=1).numpy().astype(np.float64)
    preds = np.argmax(probs, axis=1).astype(np.int64)
    return preds, probs


def _extract_embeddings_eval(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    dev = _resolve_device(device)
    model.to(dev)
    model.eval()
    if len(X) == 0:
        latent_dim = getattr(getattr(model, "backbone", model), "latent_dim", 256)
        return np.empty((0, int(latent_dim)), dtype=np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(X, dtype=np.float32))),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
    )
    z_list: List[torch.Tensor] = []
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(dev, non_blocking=True)
            z_list.append(model.encode(bx).detach().cpu())  # type: ignore[attr-defined]
    return torch.cat(z_list, dim=0).numpy().astype(np.float32)


def _mean_entropy_np(probs: np.ndarray, eps: float = 1e-8) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), float(eps), 1.0)
    return float(-np.mean(np.sum(p * np.log(p), axis=1)))


# =============================================================================
# 1. Test-Time Adaptation for Zero-Shot DG (AdaBN / TENT)
# =============================================================================


def adabn_adapt_and_predict(
    model: nn.Module,
    X_test: np.ndarray,
    batch_size: int = 128,
    device: Optional[torch.device | str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Adaptive Batch Normalization (AdaBN) test-time adaptation without test labels.

    Copies `model`, resets running mean/variance of all `nn.BatchNorm1d` layers,
    sets only BN layers to `.train()` mode (keeping dropout and all other layers in
    `.eval()`), passes unlabeled `X_test` mini-batches forward under `no_grad()`
    (skipping trailing size-1 batches), and returns `(preds, probs, info)`.
    """
    dev = _resolve_device(device)
    adapted = copy.deepcopy(model).to(dev)
    adapted.eval()

    bn_layers: List[nn.BatchNorm1d] = []
    for mod in adapted.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.reset_running_stats()
            mod.train()
            bn_layers.append(mod)

    X_arr = np.asarray(X_test, dtype=np.float32)
    n_updated_batches = 0
    if bn_layers and len(X_arr) >= 2:
        # Use cumulative moving average (`momentum=None`) during AdaBN pass for exact target stats
        old_momenta = [m.momentum for m in bn_layers]
        for m in bn_layers:
            m.momentum = None
        eff_bs = max(2, min(int(batch_size), len(X_arr)))
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_arr)),
            batch_size=eff_bs,
            shuffle=False,
            drop_last=False,
        )
        with torch.no_grad():
            for (bx,) in loader:
                if bx.shape[0] < 2:
                    continue
                bx = bx.to(dev, non_blocking=True)
                _ = adapted(bx)
                n_updated_batches += 1
        for m, old_m in zip(bn_layers, old_momenta):
            m.momentum = old_m

    preds, probs = _predict_logits_eval(
        adapted, X_arr, batch_size=max(1, int(batch_size)), device=dev
    )
    info = {
        "tta_method": "adabn",
        "n_bn_layers_adapted": int(len(bn_layers)),
        "n_updated_batches": int(n_updated_batches),
        "n_test_samples": int(len(X_arr)),
        "final_mean_entropy": _mean_entropy_np(probs) if len(probs) > 0 else None,
    }
    return preds, probs, info


def tent_adapt_and_predict(
    model: nn.Module,
    X_test: np.ndarray,
    steps: int = 3,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: Optional[torch.device | str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Test-Time Entropy Minimization (TENT) without test labels.

    Copies `model`, freezes every parameter except affine `weight`/`bias` of
    `nn.BatchNorm1d` and `nn.InstanceNorm1d` layers, and performs `steps` epochs
    of Adam optimization minimizing Shannon prediction entropy on unlabeled `X_test`.
    """
    dev = _resolve_device(device)
    adapted = copy.deepcopy(model).to(dev)
    X_arr = np.asarray(X_test, dtype=np.float32)

    _, init_probs = _predict_logits_eval(
        adapted, X_arr, batch_size=max(1, int(batch_size)), device=dev
    )
    init_entropy = _mean_entropy_np(init_probs) if len(init_probs) > 0 else None

    for p in adapted.parameters():
        p.requires_grad = False

    adapted.eval()
    norm_params: List[nn.Parameter] = []
    n_norm_layers = 0
    for mod in adapted.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.InstanceNorm1d)):
            if isinstance(mod, nn.BatchNorm1d):
                mod.train()
            if getattr(mod, "affine", False):
                if mod.weight is not None:
                    mod.weight.requires_grad = True
                    norm_params.append(mod.weight)
                if mod.bias is not None:
                    mod.bias.requires_grad = True
                    norm_params.append(mod.bias)
                n_norm_layers += 1

    executed_steps = 0
    if norm_params and len(X_arr) >= 2 and int(steps) > 0:
        optimizer = torch.optim.Adam(norm_params, lr=float(lr))
        eff_bs = max(2, min(int(batch_size), len(X_arr)))
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_arr)),
            batch_size=eff_bs,
            shuffle=False,
            drop_last=False,
        )
        for _ in range(int(steps)):
            for (bx,) in loader:
                if bx.shape[0] < 2:
                    continue
                bx = bx.to(dev, non_blocking=True)
                optimizer.zero_grad()
                logits = adapted(bx)
                loss = _shannon_entropy_from_logits(logits)
                loss.backward()
                optimizer.step()
            executed_steps += 1

    preds, probs = _predict_logits_eval(
        adapted, X_arr, batch_size=max(1, int(batch_size)), device=dev
    )
    info = {
        "tta_method": "tent",
        "steps": int(executed_steps),
        "lr": float(lr),
        "n_norm_layers_adapted": int(n_norm_layers),
        "n_adapted_params": int(sum(p.numel() for p in norm_params)),
        "n_test_samples": int(len(X_arr)),
        "initial_mean_entropy": init_entropy,
        "final_mean_entropy": _mean_entropy_np(probs) if len(probs) > 0 else None,
    }
    return preds, probs, info


# =============================================================================
# 2. Explicit Feature Alignment Losses (CORAL / MMD)
# =============================================================================


def coral_loss(
    source_feat: torch.Tensor,
    target_feat: torch.Tensor,
) -> torch.Tensor:
    """
    Deep CORAL second-order covariance alignment loss:
        `||C_S - C_T||_F^2 / (4 * d^2)`
    Requires batch size >= 2 on both domains; returns 0 tensor otherwise.
    """
    if source_feat.ndim != 2 or target_feat.ndim != 2:
        raise ValueError("coral_loss expects 2D feature tensors (B, D).")
    ns, d = source_feat.shape
    nt, dt = target_feat.shape
    if d != dt:
        raise ValueError(f"Feature dimension mismatch in coral_loss: {d} vs {dt}.")
    if ns < 2 or nt < 2:
        return source_feat.new_tensor(0.0)

    src_c = source_feat - source_feat.mean(dim=0, keepdim=True)
    tgt_c = target_feat - target_feat.mean(dim=0, keepdim=True)
    cov_s = (src_c.T @ src_c) / float(ns - 1)
    cov_t = (tgt_c.T @ tgt_c) / float(nt - 1)
    diff = cov_s - cov_t
    return torch.sum(diff * diff) / float(4.0 * d * d)


def mmd_rbf_loss(
    source_feat: torch.Tensor,
    target_feat: torch.Tensor,
    sigmas: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
) -> torch.Tensor:
    """
    Multi-kernel RBF Maximum Mean Discrepancy (MMD^2) with adaptive median-distance
    bandwidth scaling for numerical stability across embedding scales.
    """
    if source_feat.ndim != 2 or target_feat.ndim != 2:
        raise ValueError("mmd_rbf_loss expects 2D feature tensors (B, D).")
    ns, d = source_feat.shape
    nt, dt = target_feat.shape
    if d != dt:
        raise ValueError(f"Feature dimension mismatch in mmd_rbf_loss: {d} vs {dt}.")
    if ns < 2 or nt < 2:
        return source_feat.new_tensor(0.0)

    dist_ss = torch.cdist(source_feat, source_feat, p=2).pow(2)
    dist_tt = torch.cdist(target_feat, target_feat, p=2).pow(2)
    dist_st = torch.cdist(source_feat, target_feat, p=2).pow(2)

    with torch.no_grad():
        all_d = torch.cat([dist_ss.reshape(-1), dist_tt.reshape(-1), dist_st.reshape(-1)])
        pos_d = all_d[all_d > 0]
        base_var = torch.median(pos_d).clamp(min=1e-4) if pos_d.numel() > 0 else dist_st.new_tensor(1.0)

    k_ss = torch.zeros_like(dist_ss)
    k_tt = torch.zeros_like(dist_tt)
    k_st = torch.zeros_like(dist_st)
    for mult in sigmas:
        gamma = 1.0 / (2.0 * base_var * float(mult) * float(mult))
        k_ss = k_ss + torch.exp(-gamma * dist_ss)
        k_tt = k_tt + torch.exp(-gamma * dist_tt)
        k_st = k_st + torch.exp(-gamma * dist_st)

    # Biased V-statistic MMD^2 is guaranteed non-negative and stable for small mini-batches
    mmd = k_ss.mean() + k_tt.mean() - 2.0 * k_st.mean()
    return torch.clamp(mmd, min=0.0)


# =============================================================================
# 3. Confidence-Thresholded Pseudo-Labeling & Aligned SSDA Training
# =============================================================================


def generate_confidence_pseudo_labels(
    model: nn.Module,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    conf_threshold: float = 0.70,
    min_keep_ratio: float = 0.20,
    batch_size: int = 128,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """
    Generate pseudo-labels for `X_unlabeled` combining pure Euclidean centroids in
    `.encode(x)` space with softmax confidence filtering from `model`.

    Never accesses hidden ground-truth `y_unlabeled`.
    If fewer than `min_keep_ratio` samples clear `conf_threshold` (common under severe
    domain shift such as CWRU_48k), falls back safely to the top-`min_keep_ratio`
    highest-confidence unlabeled samples.
    """
    dev = _resolve_device(device)
    if len(X_unlabeled) == 0:
        return {
            "y_pseudo_all": np.empty((0,), dtype=np.int64),
            "selected_mask": np.empty((0,), dtype=bool),
            "selected_indices": np.empty((0,), dtype=np.int64),
            "y_pseudo_selected": np.empty((0,), dtype=np.int64),
            "max_probs": np.empty((0,), dtype=np.float64),
            "accepted_rate": 0.0,
            "used_fallback_topk": False,
            "conf_threshold": float(conf_threshold),
        }

    Z_L = _extract_embeddings_eval(model, X_labeled, batch_size=batch_size, device=dev)
    Z_U = _extract_embeddings_eval(model, X_unlabeled, batch_size=batch_size, device=dev)
    centroid_res = compute_pure_euclidean_centroid_pseudo_labels(
        Z_labeled=Z_L,
        y_labeled=y_labeled,
        Z_unlabeled=Z_U,
    )
    y_centroid = np.asarray(centroid_res["y_pseudo"], dtype=np.int64)

    _, probs_U = _predict_logits_eval(model, X_unlabeled, batch_size=batch_size, device=dev)
    max_probs = np.max(probs_U, axis=1).astype(np.float64)
    softmax_preds = np.argmax(probs_U, axis=1).astype(np.int64)

    # Use softmax prediction when confident; centroid prediction otherwise for full audit
    mask = max_probs >= float(conf_threshold)
    used_fallback = False
    min_keep = max(1, int(round(len(X_unlabeled) * float(min_keep_ratio))))
    if int(np.sum(mask)) < min_keep:
        used_fallback = True
        top_idx = np.argsort(-max_probs)[: min(min_keep, len(X_unlabeled))]
        mask = np.zeros(len(X_unlabeled), dtype=bool)
        mask[top_idx] = True

    y_pseudo_all = np.where(mask, softmax_preds, y_centroid).astype(np.int64)
    sel_idx = np.flatnonzero(mask).astype(np.int64)

    return {
        "y_pseudo_all": y_pseudo_all,
        "selected_mask": mask,
        "selected_indices": sel_idx,
        "y_pseudo_selected": y_pseudo_all[sel_idx],
        "max_probs": max_probs,
        "accepted_rate": float(np.mean(mask)),
        "used_fallback_topk": bool(used_fallback),
        "conf_threshold": float(conf_threshold),
    }


def train_ssda_with_alignment(
    model: nn.Module,
    X_source: np.ndarray,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    y_unlabeled_pseudo: np.ndarray,
    unlabeled_mask: np.ndarray,
    num_classes: int = 5,
    align_method: str = "coral",
    align_weight: float = 0.5,
    pseudo_weight: float = 0.5,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """
    Train SSDA model with explicit distribution alignment (`coral` or `mmd`) between
    source bearing embeddings and the target training pool (`X_labeled U X_unlabeled`),
    supervised CE on `(X_labeled, y_labeled)`, and confidence-filtered pseudo-label CE.
    """
    method = str(align_method).strip().lower()
    if method not in SUPPORTED_ALIGN_METHODS:
        raise ValueError(
            f"Unsupported align_method='{align_method}'. Expected one of {SUPPORTED_ALIGN_METHODS}."
        )
    align_fn = coral_loss if method == "coral" else mmd_rbf_loss

    _seed_everything(seed)
    dev = _resolve_device(device)
    model.to(dev)

    X_L_arr = np.asarray(X_labeled, dtype=np.float32)
    y_L_arr = np.asarray(y_labeled, dtype=np.int64)
    X_S_arr = np.asarray(X_source, dtype=np.float32)

    mask_arr = np.asarray(unlabeled_mask, dtype=bool)
    X_U_all = np.asarray(X_unlabeled, dtype=np.float32)
    X_U_sel = X_U_all[mask_arr] if len(X_U_all) > 0 and mask_arr.any() else np.empty((0,) + X_L_arr.shape[1:], dtype=np.float32)
    y_U_sel = np.asarray(y_unlabeled_pseudo, dtype=np.int64)[mask_arr] if len(X_U_all) > 0 and mask_arr.any() else np.empty((0,), dtype=np.int64)

    X_tgt_pool = np.concatenate([X_L_arr, X_U_all], axis=0) if len(X_U_all) > 0 else X_L_arr

    def _safe_loader(tensors: Tuple[torch.Tensor, ...], bs: int) -> Optional[DataLoader]:
        n = int(tensors[0].shape[0])
        if n < 2:
            return None
        eff_bs = max(2, min(int(bs), n))
        drop_last = (n > eff_bs) and (n % eff_bs == 1)
        return DataLoader(
            TensorDataset(*tensors), batch_size=eff_bs, shuffle=True, drop_last=drop_last
        )

    l_loader = _safe_loader((torch.from_numpy(X_L_arr), torch.from_numpy(y_L_arr)), batch_size)
    s_loader = _safe_loader((torch.from_numpy(X_S_arr),), batch_size)
    t_loader = _safe_loader((torch.from_numpy(X_tgt_pool),), batch_size)
    u_loader = (
        _safe_loader((torch.from_numpy(X_U_sel), torch.from_numpy(y_U_sel)), batch_size)
        if len(X_U_sel) >= 2
        else None
    )

    if l_loader is None:
        raise ValueError(f"SSDA labeled set requires >= 2 windows, got {len(X_L_arr)}.")

    w_map = compute_balanced_class_weights(y_L_arr.tolist())
    w_vec = torch.tensor(
        [w_map.get(c, 1.0) for c in range(int(num_classes))],
        dtype=torch.float32,
        device=dev,
    )
    ce_labeled = nn.CrossEntropyLoss(weight=w_vec)
    ce_pseudo = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )

    n_steps_per_epoch = max(
        len(l_loader),
        len(u_loader) if u_loader is not None else 1,
    )
    last_sup_loss = 0.0
    last_pl_loss = 0.0
    last_align_loss = 0.0

    for _ in range(int(epochs)):
        model.train()
        l_iter = iter(l_loader)
        s_iter = iter(s_loader) if s_loader is not None else None
        t_iter = iter(t_loader) if t_loader is not None else None
        u_iter = iter(u_loader) if u_loader is not None else None

        for _step in range(n_steps_per_epoch):
            try:
                bx_l, by_l = next(l_iter)
            except StopIteration:
                l_iter = iter(l_loader)
                bx_l, by_l = next(l_iter)
            bx_l = bx_l.to(dev, non_blocking=True)
            by_l = by_l.to(dev, non_blocking=True)

            optimizer.zero_grad()
            loss_sup = ce_labeled(model(bx_l), by_l)
            total_loss = loss_sup
            last_sup_loss = float(loss_sup.detach().item())

            if u_iter is not None and float(pseudo_weight) > 0.0:
                try:
                    bx_u, by_u = next(u_iter)
                except StopIteration:
                    u_iter = iter(u_loader)  # type: ignore[arg-type]
                    bx_u, by_u = next(u_iter)
                bx_u = bx_u.to(dev, non_blocking=True)
                by_u = by_u.to(dev, non_blocking=True)
                loss_pl = ce_pseudo(model(bx_u), by_u)
                total_loss = total_loss + float(pseudo_weight) * loss_pl
                last_pl_loss = float(loss_pl.detach().item())

            if (
                s_iter is not None
                and t_iter is not None
                and float(align_weight) > 0.0
                and hasattr(model, "encode")
            ):
                try:
                    (bx_s,) = next(s_iter)
                except StopIteration:
                    s_iter = iter(s_loader)  # type: ignore[arg-type]
                    (bx_s,) = next(s_iter)
                try:
                    (bx_t,) = next(t_iter)
                except StopIteration:
                    t_iter = iter(t_loader)  # type: ignore[arg-type]
                    (bx_t,) = next(t_iter)
                bx_s = bx_s.to(dev, non_blocking=True)
                bx_t = bx_t.to(dev, non_blocking=True)
                z_s = model.encode(bx_s)  # type: ignore[attr-defined]
                z_t = model.encode(bx_t)  # type: ignore[attr-defined]
                loss_al = align_fn(z_s, z_t)
                total_loss = total_loss + float(align_weight) * loss_al
                last_align_loss = float(loss_al.detach().item())

            total_loss.backward()
            optimizer.step()
        scheduler.step()

    return {
        "align_method": method,
        "align_weight": float(align_weight),
        "pseudo_weight": float(pseudo_weight),
        "epochs": int(epochs),
        "n_labeled": int(len(X_L_arr)),
        "n_unlabeled_selected": int(len(X_U_sel)),
        "last_sup_loss": last_sup_loss,
        "last_pseudo_loss": last_pl_loss,
        "last_align_loss": last_align_loss,
    }


__all__ = [
    "SUPPORTED_ALIGN_METHODS",
    "adabn_adapt_and_predict",
    "coral_loss",
    "generate_confidence_pseudo_labels",
    "mmd_rbf_loss",
    "tent_adapt_and_predict",
    "train_ssda_with_alignment",
]

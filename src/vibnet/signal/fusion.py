"""
Hybrid 1D + Tabular (141-feature) multimodal fusion for VibNet
(`src.vibnet.signal.fusion`).

Aligns VibNet-1D time-domain windows 1-to-1 with TabVibNet 141-dimensional
statistical features via `(sample_id, recording_key)` checks, and provides:
  - `load_or_extract_tabular_141`: deterministic disk cache with alignment guards.
  - `TabularMLP141`: `141 -> 128 -> 128 -> num_classes` MLP classifier.
  - `GatedMultimodalFusionNet`: two-branch network (1D backbone + tabular MLP)
    fused via a sigmoid Gated Multimodal Unit (GMU) before classification.
  - `fit_predict_late_fusion_fold`: blends probabilities from the 1D model and a
    leak-free tabular classifier (`lgbm` or `mlp`).
  - `fit_predict_gated_fusion_fold`: trains and evaluates `GatedMultimodalFusionNet`
    strictly per LOCO fold with `StandardScaler` fitted only on training features.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.vibnet.evaluation.balancing import compute_balanced_class_weights
from src.vibnet.evaluation.da_dg_tl_protocol import compute_safe_lgbm_min_child_samples
from src.vibnet.signal.models import TimeDomainBackbone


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


def verify_recording_key_alignment(
    records_1d: Sequence[Any],
    tab_sample_ids: Sequence[str],
    tab_recording_keys: Sequence[str],
) -> None:
    """
    Assert exact 1-to-1 sample and `recording_key` alignment between 1D signal
    records and cached tabular 141-feature rows.
    """
    n_1d = len(records_1d)
    if len(tab_sample_ids) != n_1d or len(tab_recording_keys) != n_1d:
        raise ValueError(
            f"Alignment length mismatch: 1D={n_1d}, tab_sample_ids={len(tab_sample_ids)}, "
            f"tab_recording_keys={len(tab_recording_keys)}."
        )
    for idx, (rec, s_id, r_key) in enumerate(zip(records_1d, tab_sample_ids, tab_recording_keys)):
        expected_sid = str(getattr(rec, "sample_id", ""))
        expected_rk = str(getattr(rec, "recording_key", ""))
        if str(s_id) != expected_sid:
            raise ValueError(
                f"sample_id mismatch at row {idx}: 1D='{expected_sid}' vs tab='{s_id}'."
            )
        if str(r_key) != expected_rk:
            raise ValueError(
                f"recording_key mismatch at row {idx}: 1D='{expected_rk}' vs tab='{r_key}'."
            )


def load_or_extract_tabular_141(
    dataset_name: str,
    records: Sequence[Any],
    waveforms: Sequence[np.ndarray],
    cache_dir: Path,
    extractor_fn: Optional[Callable[[Sequence[np.ndarray], str], np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load cached 141-feature matrix for `dataset_name` if sample IDs and recording keys
    match 1-to-1; otherwise extract via `extractor_fn` (defaulting to
    `_extract_141_features_checked`) and save atomically as `.npz`.
    """
    c_dir = Path(cache_dir)
    cache_path = c_dir / f"{dataset_name}_141.npz"
    sample_ids = [str(getattr(r, "sample_id", f"{dataset_name}_{i}")) for i, r in enumerate(records)]
    recording_keys = [str(getattr(r, "recording_key", "")) for r in records]

    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        cached_sids = [str(x) for x in data["sample_ids"].tolist()]
        cached_rks = [str(x) for x in data["recording_keys"].tolist()]
        if cached_sids == sample_ids and cached_rks == recording_keys:
            X_tab = np.asarray(data["X_141"], dtype=np.float32)
            verify_recording_key_alignment(records, cached_sids, cached_rks)
            return X_tab, {"cache_hit": True, "cache_path": str(cache_path), "shape": list(X_tab.shape)}

    if extractor_fn is None:
        from src.vibnet.evaluation.da_dg_tl_runner import _extract_141_features_checked

        extractor_fn = _extract_141_features_checked

    X_tab = np.asarray(extractor_fn(waveforms, dataset_name), dtype=np.float32)
    if X_tab.ndim != 2 or X_tab.shape[0] != len(records):
        raise ValueError(
            f"Extracted tabular feature shape {X_tab.shape} does not match len(records)={len(records)}."
        )
    X_tab = np.nan_to_num(X_tab, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    verify_recording_key_alignment(records, sample_ids, recording_keys)

    c_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".npz.tmp")
    with tmp_path.open("wb") as fh:
        np.savez(
            fh,
            X_141=X_tab,
            sample_ids=np.asarray(sample_ids, dtype=str),
            recording_keys=np.asarray(recording_keys, dtype=str),
        )
    tmp_path.replace(cache_path)
    return X_tab, {"cache_hit": False, "cache_path": str(cache_path), "shape": list(X_tab.shape)}


class TabularMLP141(nn.Module):
    """Tabular MLP baseline (`141 -> 128 -> 128 -> num_classes`) with LayerNorm."""

    def __init__(
        self,
        in_dim: int = 141,
        hidden_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
        )
        self.fc = nn.Linear(int(hidden_dim), int(num_classes))

    def encode(self, x_tab: torch.Tensor) -> torch.Tensor:
        return self.net(x_tab)

    def forward(self, x_tab: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode(x_tab))


class GatedMultimodalFusionNet(nn.Module):
    """
    Two-branch Cross-Modal Gated Fusion network (Gated Multimodal Unit):
      - Branch 1D: `backbone_1d.encode(x_1d)` (`latent_dim`) -> `Linear -> LayerNorm -> tanh` (`h_1d`).
      - Branch Tabular: `141 -> 128 (LayerNorm + ReLU + Dropout) -> 128 -> tanh` (`h_tab`).
      - Gate: `g = sigmoid(W_g [h_1d || h_tab])` -> `h_fused = g * h_1d + (1 - g) * h_tab`.
      - Classifier: `Dropout -> Linear(fusion_dim, num_classes)`.
    """

    def __init__(
        self,
        backbone_1d: TimeDomainBackbone,
        tab_dim: int = 141,
        fusion_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_1d = backbone_1d
        self.tab_dim = int(tab_dim)
        self.fusion_dim = int(fusion_dim)

        self.proj_1d = nn.Sequential(
            nn.Linear(backbone_1d.latent_dim, self.fusion_dim),
            nn.LayerNorm(self.fusion_dim),
        )
        self.tab_encoder = nn.Sequential(
            nn.Linear(self.tab_dim, self.fusion_dim),
            nn.LayerNorm(self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.fusion_dim, self.fusion_dim),
            nn.LayerNorm(self.fusion_dim),
        )
        self.gate_layer = nn.Linear(self.fusion_dim * 2, self.fusion_dim)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self.fusion_dim, int(num_classes))

    def _compute_fusion(
        self, x_1d: torch.Tensor, x_tab: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_1d = self.backbone_1d.encode(x_1d)
        h_1d = torch.tanh(self.proj_1d(z_1d))
        h_tab = torch.tanh(self.tab_encoder(x_tab))
        gate = torch.sigmoid(self.gate_layer(torch.cat([h_1d, h_tab], dim=1)))
        fused = gate * h_1d + (1.0 - gate) * h_tab
        return fused, gate

    def encode(self, x_1d: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        fused, _ = self._compute_fusion(x_1d, x_tab)
        return fused

    def get_gate_values(self, x_1d: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        _, gate = self._compute_fusion(x_1d, x_tab)
        return gate

    def forward(self, x_1d: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        fused, _ = self._compute_fusion(x_1d, x_tab)
        return self.classifier(self.dropout(fused))


def _fit_predict_tabular_mlp(
    X_tr_scaled: np.ndarray,
    y_tr: np.ndarray,
    X_te_scaled: np.ndarray,
    num_classes: int,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.2,
    seed: int = 42,
    device: Optional[torch.device | str] = None,
) -> np.ndarray:
    _seed_everything(seed)
    dev = _resolve_device(device)
    model = TabularMLP141(
        in_dim=int(X_tr_scaled.shape[1]),
        hidden_dim=128,
        num_classes=int(num_classes),
        dropout=dropout,
    ).to(dev)

    n = len(X_tr_scaled)
    eff_bs = max(2, min(int(batch_size), n))
    drop_last = (n > eff_bs) and (n % eff_bs == 1)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(np.asarray(X_tr_scaled, dtype=np.float32)),
            torch.from_numpy(np.asarray(y_tr, dtype=np.int64)),
        ),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=drop_last,
    )
    w_map = compute_balanced_class_weights(np.asarray(y_tr, dtype=np.int64).tolist())
    w_vec = torch.tensor(
        [w_map.get(c, 1.0) for c in range(int(num_classes))],
        dtype=torch.float32,
        device=dev,
    )
    criterion = nn.CrossEntropyLoss(weight=w_vec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

    for _ in range(int(epochs)):
        model.train()
        for bx, by in loader:
            bx = bx.to(dev, non_blocking=True)
            by = by.to(dev, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(np.asarray(X_te_scaled, dtype=np.float32)).to(dev)
        probs = torch.softmax(model(xt), dim=1).detach().cpu().numpy().astype(np.float64)
    return probs


def _fit_predict_tabular_lgbm(
    X_tr_scaled: np.ndarray,
    y_tr: np.ndarray,
    X_te_scaled: np.ndarray,
    num_classes: int,
    seed: int = 42,
) -> np.ndarray:
    from lightgbm import LGBMClassifier

    min_cs = compute_safe_lgbm_min_child_samples(len(X_tr_scaled), num_classes)
    clf = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        min_child_samples=min_cs,
        class_weight=None,
        random_state=int(seed),
        n_jobs=-1,
        verbosity=-1,
    )
    clf.fit(X_tr_scaled, y_tr)
    raw_probs = np.asarray(clf.predict_proba(X_te_scaled), dtype=np.float64)
    if raw_probs.shape[1] == int(num_classes):
        return raw_probs
    # Safely expand columns if a class was absent from training fold
    full_probs = np.zeros((len(X_te_scaled), int(num_classes)), dtype=np.float64)
    for col_i, cls_id in enumerate(clf.classes_):
        full_probs[:, int(cls_id)] = raw_probs[:, col_i]
    return full_probs


def fit_predict_late_fusion_fold(
    probs_1d_test: np.ndarray,
    X_tab_train: np.ndarray,
    y_train: np.ndarray,
    X_tab_test: np.ndarray,
    num_classes: int,
    tab_model: str = "lgbm",
    alpha: float = 0.5,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.2,
    seed: int = 42,
    device: Optional[torch.device | str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Leak-free Late Fusion combining `probs_1d_test` with probabilities from a
    tabular classifier (`lgbm` or `mlp`) whose `StandardScaler` is fitted strictly
    on `X_tab_train`.
    """
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(np.asarray(X_tab_train, dtype=np.float32)).astype(np.float32)
    X_te_sc = scaler.transform(np.asarray(X_tab_test, dtype=np.float32)).astype(np.float32)

    tm = str(tab_model).strip().lower()
    if tm == "lgbm":
        probs_tab = _fit_predict_tabular_lgbm(X_tr_sc, y_train, X_te_sc, num_classes, seed=seed)
    elif tm == "mlp":
        probs_tab = _fit_predict_tabular_mlp(
            X_tr_sc,
            y_train,
            X_te_sc,
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            seed=seed,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported tab_model='{tab_model}'. Expected 'lgbm' or 'mlp'.")

    a = float(alpha)
    fused_probs = a * np.asarray(probs_1d_test, dtype=np.float64) + (1.0 - a) * probs_tab
    row_sums = np.sum(fused_probs, axis=1, keepdims=True)
    fused_probs = np.where(row_sums > 0, fused_probs / np.maximum(row_sums, 1e-12), 1.0 / float(num_classes))
    preds = np.argmax(fused_probs, axis=1).astype(np.int64)
    info = {
        "fusion_type": f"late_fusion_{tm}",
        "tab_model": tm,
        "alpha_1d": a,
        "tab_dim": int(X_tab_train.shape[1]),
    }
    return preds, fused_probs, info


def fit_predict_gated_fusion_fold(
    backbone_1d: TimeDomainBackbone,
    X_1d_train: np.ndarray,
    X_tab_train: np.ndarray,
    y_train: np.ndarray,
    X_1d_test: np.ndarray,
    X_tab_test: np.ndarray,
    num_classes: int,
    fusion_dim: int = 128,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.2,
    seed: int = 42,
    device: Optional[torch.device | str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Leak-free Cross-Modal Gated Fusion training and evaluation on a single LOCO fold.
    `StandardScaler` for the 141 tabular features is fitted strictly on `X_tab_train`.
    """
    _seed_everything(seed)
    dev = _resolve_device(device)

    scaler = StandardScaler()
    X_tr_tab = scaler.fit_transform(np.asarray(X_tab_train, dtype=np.float32)).astype(np.float32)
    X_te_tab = scaler.transform(np.asarray(X_tab_test, dtype=np.float32)).astype(np.float32)
    X_tr_1d = np.asarray(X_1d_train, dtype=np.float32)
    X_te_1d = np.asarray(X_1d_test, dtype=np.float32)
    y_tr = np.asarray(y_train, dtype=np.int64)

    model = GatedMultimodalFusionNet(
        backbone_1d=backbone_1d,
        tab_dim=int(X_tr_tab.shape[1]),
        fusion_dim=int(fusion_dim),
        num_classes=int(num_classes),
        dropout=float(dropout),
    ).to(dev)

    n = len(X_tr_1d)
    eff_bs = max(2, min(int(batch_size), n))
    drop_last = (n > eff_bs) and (n % eff_bs == 1)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr_1d),
            torch.from_numpy(X_tr_tab),
            torch.from_numpy(y_tr),
        ),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=drop_last,
    )
    w_map = compute_balanced_class_weights(y_tr.tolist())
    w_vec = torch.tensor(
        [w_map.get(c, 1.0) for c in range(int(num_classes))],
        dtype=torch.float32,
        device=dev,
    )
    criterion = nn.CrossEntropyLoss(weight=w_vec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

    for _ in range(int(epochs)):
        model.train()
        for b1d, btab, by in train_loader:
            b1d = b1d.to(dev, non_blocking=True)
            btab = btab.to(dev, non_blocking=True)
            by = by.to(dev, non_blocking=True)
            optimizer.zero_grad()
            logits = model(b1d, btab)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te_1d), torch.from_numpy(X_te_tab)),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
    )
    logits_list: List[torch.Tensor] = []
    gates_list: List[torch.Tensor] = []
    with torch.no_grad():
        for b1d, btab in test_loader:
            b1d = b1d.to(dev, non_blocking=True)
            btab = btab.to(dev, non_blocking=True)
            fused, gate = model._compute_fusion(b1d, btab)
            logits_list.append(model.classifier(fused).detach().cpu())
            gates_list.append(gate.detach().cpu())

    logits = torch.cat(logits_list, dim=0)
    probs = torch.softmax(logits, dim=1).numpy().astype(np.float64)
    preds = np.argmax(probs, axis=1).astype(np.int64)
    mean_gate_1d = float(torch.cat(gates_list, dim=0).mean().item()) if gates_list else 0.5
    info = {
        "fusion_type": "gated_multimodal_fusion",
        "fusion_dim": int(fusion_dim),
        "tab_dim": int(X_tr_tab.shape[1]),
        "epochs": int(epochs),
        "mean_gate_1d": mean_gate_1d,
    }
    return preds, probs, info


__all__ = [
    "GatedMultimodalFusionNet",
    "TabularMLP141",
    "fit_predict_gated_fusion_fold",
    "fit_predict_late_fusion_fold",
    "load_or_extract_tabular_141",
    "verify_recording_key_alignment",
]

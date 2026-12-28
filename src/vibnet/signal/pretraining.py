"""
Source-pool (`S5_All6`) pretraining strategies and disk caching for VibNet-1D
(`src.vibnet.signal.pretraining`).

Loads the 6 canonical 1-second source datasets (`UORED`, `HUST`, `MFPT`, `IMS`,
`Mechanical_Gear`, `Electric_Motor`, strictly excluding `UOC`) with leak-free
validation isolation (`source_val` / `pretrain_only_val`), and implements three
pretraining paradigms with deterministic disk caching by
`(arch, norm_mode, resample_mode, pretrain_mode, seed)`:
  - `mae_1d`: Masked Autoencoder masking contiguous 64-sample blocks (ratio 0.5).
  - `contrastive_1d`: SimCLR NT-Xent using physical vibration augmentations
    (circular time-shift, Gaussian jitter, amplitude scaling, frequency masking).
  - `multihead_sup`: Simultaneous supervised multi-head pretraining across all 6 sources.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.vibnet.evaluation.balancing import compute_balanced_class_weights
from src.vibnet.evaluation.da_dg_tl_protocol import (
    WindowRecord,
    create_source_recording_split,
    load_dataset_window_records,
)
from src.vibnet.evaluation.da_dg_tl_runner import (
    _is_normal_raw_class,
    atomic_write_json,
    resolve_unnormalized_dataset_root,
)
from src.vibnet.evaluation.paper_v2_protocol import load_ims_stratified_cap_exact_1000
from src.vibnet.signal.models import (
    MAE1DDecoder,
    MultiHeadTimeModel,
    ProjectionHead,
    TimeDomainBackbone,
    build_1d_backbone,
)
from src.vibnet.signal.preprocessing import (
    SignalPreprocessor,
    compute_healthy_rms_ref,
    get_norm_mode_in_channels,
)

S5_ALL6_SOURCES: Tuple[str, ...] = (
    "UORED",
    "HUST",
    "MFPT",
    "IMS",
    "Mechanical_Gear",
    "Electric_Motor",
)
SUPPORTED_PRETRAIN_MODES: Tuple[str, ...] = (
    "mae_1d",
    "contrastive_1d",
    "multihead_sup",
)


def _seed_torch_and_numpy(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _resolve_device(device: Optional[torch.device | str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_batchnorm_safe_loader(
    tensors: Tuple[torch.Tensor, ...],
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    n = int(tensors[0].shape[0])
    if n < 2:
        raise ValueError(f"BatchNorm1d training requires at least 2 samples, got {n}.")
    eff_bs = min(max(2, int(batch_size)), n)
    drop_last = shuffle and (n > eff_bs) and (n % eff_bs == 1)
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=eff_bs,
        shuffle=shuffle,
        drop_last=drop_last,
    )


def load_s5_all6_time_domain_pool(
    project_root: Path,
    norm_mode: str = "detrended_rms",
    resample_mode: str = "poly",
    target_len: int = 6144,
    seed: int = 42,
    cap_ims: int = 1000,
    val_fraction: float = 0.20,
    healthy_class_by_source: Optional[Mapping[str, str]] = None,
    max_windows_per_source: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Load the `S5_All6` 1-second source pool (strictly excluding `UOC`), apply
    recording-level train/val splitting, fit `SignalPreprocessor` per source strictly
    on `pretrain_train` healthy windows, and return `(N, C, L)` tensors.
    """
    sources = S5_ALL6_SOURCES
    if "UOC" in sources:  # pragma: no cover - defensive invariant
        raise ValueError("UOC must never be included in S5_All6.")

    healthy_map = dict(healthy_class_by_source or {})
    all_recs: List[WindowRecord] = []
    all_waves: List[np.ndarray] = []

    for s_name in sources:
        root = resolve_unnormalized_dataset_root(s_name, Path(project_root))
        if s_name == "IMS":
            recs, waves = load_ims_stratified_cap_exact_1000(
                data_root=root,
                seed=seed,
                max_windows=cap_ims if max_windows_per_source is None else min(cap_ims, int(max_windows_per_source)),
                load_waveforms=True,
            )
        else:
            recs, waves = load_dataset_window_records(
                dataset_name=s_name,
                data_root=root,
                load_waveforms=True,
                deduplicate_identical_recordings_by_sha256=False,
            )
            if max_windows_per_source is not None and len(recs) > int(max_windows_per_source):
                from collections import defaultdict

                by_cls: Dict[str, List[int]] = defaultdict(list)
                for idx_r, r_obj in enumerate(recs):
                    by_cls[str(r_obj.raw_class)].append(idx_r)
                sel_idxs: List[int] = []
                cls_keys = sorted(by_cls.keys())
                pos = 0
                while len(sel_idxs) < int(max_windows_per_source):
                    added = False
                    for ck in cls_keys:
                        if pos < len(by_cls[ck]):
                            sel_idxs.append(by_cls[ck][pos])
                            added = True
                            if len(sel_idxs) >= int(max_windows_per_source):
                                break
                    if not added:
                        break
                    pos += 1
                sel_idxs.sort()
                recs = [recs[i] for i in sel_idxs]
                waves = [waves[i] for i in sel_idxs]
        assert waves is not None
        all_recs.extend(recs)
        all_waves.extend(waves)

    parts, manifest = create_source_recording_split(
        records=all_recs,
        seed=seed,
        val_fraction=float(val_fraction),
        source_config_id="S5_All6",
        include_additional_unsupervised_for_pretraining=True,
    )

    pretrain_train_set = set(int(i) for i in parts["pretrain_train"])
    val_set = set(int(i) for i in parts["source_val"]) | set(
        int(i) for i in parts["pretrain_only_val"]
    )
    if pretrain_train_set & val_set:
        raise ValueError("Source train and validation splits overlap in S5_All6!")

    rms_refs: Dict[str, float] = {}
    X_train_by_domain: Dict[str, np.ndarray] = {}
    y_train_by_domain: Dict[str, np.ndarray] = {}
    X_val_by_domain: Dict[str, np.ndarray] = {}
    y_val_by_domain: Dict[str, np.ndarray] = {}
    domain_num_classes: Dict[str, int] = {}

    X_train_blocks: List[np.ndarray] = []
    X_val_blocks: List[np.ndarray] = []
    in_channels = get_norm_mode_in_channels(norm_mode)

    for s_name in sources:
        ds_idxs = [i for i, r in enumerate(all_recs) if r.dataset == s_name]
        ds_train_idxs = [i for i in ds_idxs if i in pretrain_train_set]
        ds_val_idxs = [i for i in ds_idxs if i in val_set]

        healthy_cls = healthy_map.get(s_name)
        healthy_train_waves = [
            all_waves[i]
            for i in ds_train_idxs
            if (
                (healthy_cls is not None and all_recs[i].raw_class == healthy_cls)
                or _is_normal_raw_class(s_name, all_recs[i].raw_class)
            )
        ]
        if not healthy_train_waves:
            raise ValueError(f"Source '{s_name}' has 0 healthy training windows in pretrain_train.")
        rms_ref = compute_healthy_rms_ref(healthy_train_waves)
        rms_refs[s_name] = float(rms_ref)

        prep = SignalPreprocessor(
            target_len=target_len,
            resample_mode=resample_mode,
            norm_mode=norm_mode,
        )
        prep.fit(
            train_waveforms=[all_waves[i] for i in ds_train_idxs],
            fixed_rms_ref=rms_ref if norm_mode in ("detrended_rms", "dual_channel") else None,
        )

        X_tr = prep.transform([all_waves[i] for i in ds_train_idxs])
        X_va = prep.transform([all_waves[i] for i in ds_val_idxs])

        raw_classes = sorted({all_recs[i].raw_class for i in ds_idxs})
        cls_to_id = {c: idx for idx, c in enumerate(raw_classes)}
        y_tr = np.asarray([cls_to_id[all_recs[i].raw_class] for i in ds_train_idxs], dtype=np.int64)
        y_va = np.asarray([cls_to_id[all_recs[i].raw_class] for i in ds_val_idxs], dtype=np.int64)

        domain_num_classes[s_name] = len(raw_classes)
        X_train_by_domain[s_name] = X_tr
        y_train_by_domain[s_name] = y_tr
        X_val_by_domain[s_name] = X_va
        y_val_by_domain[s_name] = y_va

        if len(X_tr) > 0:
            X_train_blocks.append(X_tr)
        if len(X_va) > 0:
            X_val_blocks.append(X_va)

    X_train = (
        np.concatenate(X_train_blocks, axis=0).astype(np.float32)
        if X_train_blocks
        else np.empty((0, in_channels, target_len), dtype=np.float32)
    )
    X_val = (
        np.concatenate(X_val_blocks, axis=0).astype(np.float32)
        if X_val_blocks
        else np.empty((0, in_channels, target_len), dtype=np.float32)
    )

    return {
        "sources": sources,
        "all_recs": all_recs,
        "all_waves": all_waves,
        "parts": parts,
        "manifest": manifest,
        "rms_refs": rms_refs,
        "in_channels": in_channels,
        "target_len": int(target_len),
        "X_train": X_train,
        "X_val": X_val,
        "X_train_by_domain": X_train_by_domain,
        "y_train_by_domain": y_train_by_domain,
        "X_val_by_domain": X_val_by_domain,
        "y_val_by_domain": y_val_by_domain,
        "domain_num_classes": domain_num_classes,
    }


# =============================================================================
# Physical Vibration Augmentations & SSL Primitives
# =============================================================================


def circular_time_shift(
    x: torch.Tensor,
    max_shift_ratio: float = 0.5,
) -> torch.Tensor:
    """Apply random per-sample circular roll along the temporal axis."""
    bsz, _, length = x.shape
    max_shift = max(1, int(round(length * float(max_shift_ratio))))
    shifts = torch.randint(-max_shift, max_shift + 1, (bsz,), device=x.device)
    out = x.clone()
    for i in range(bsz):
        s = int(shifts[i].item())
        if s != 0:
            out[i] = torch.roll(x[i], shifts=s, dims=-1)
    return out


def gaussian_jitter(
    x: torch.Tensor,
    sigma_range: Tuple[float, float] = (0.01, 0.05),
) -> torch.Tensor:
    """Add per-sample zero-mean Gaussian noise scaled by channel standard deviation."""
    bsz, ch, _ = x.shape
    sigmas = torch.empty((bsz, ch, 1), device=x.device, dtype=x.dtype).uniform_(
        float(sigma_range[0]), float(sigma_range[1])
    )
    ch_std = x.std(dim=-1, keepdim=True).clamp(min=1e-6)
    noise = torch.randn_like(x) * sigmas * ch_std
    return x + noise


def amplitude_scaling(
    x: torch.Tensor,
    scale_range: Tuple[float, float] = (0.8, 1.2),
) -> torch.Tensor:
    """Apply random multiplicative amplitude gain per sample."""
    bsz = x.shape[0]
    scales = torch.empty((bsz, 1, 1), device=x.device, dtype=x.dtype).uniform_(
        float(scale_range[0]), float(scale_range[1])
    )
    return x * scales


def random_frequency_masking(
    x: torch.Tensor,
    max_band_ratio: float = 0.15,
    n_masks: int = 2,
) -> torch.Tensor:
    """Zero contiguous frequency bands in the RFFT spectrum and invert back to time."""
    bsz, _, length = x.shape
    spec = torch.fft.rfft(x, dim=-1)
    n_freq = spec.shape[-1]
    max_width = max(1, int(round(n_freq * float(max_band_ratio))))
    for i in range(bsz):
        for _ in range(int(n_masks)):
            width = int(torch.randint(1, max_width + 1, (1,), device=x.device).item())
            start = int(
                torch.randint(0, max(1, n_freq - width + 1), (1,), device=x.device).item()
            )
            spec[i, :, start : start + width] = 0.0
    return torch.fft.irfft(spec, n=length, dim=-1).to(dtype=x.dtype)


def apply_vibration_augmentations(x: torch.Tensor) -> torch.Tensor:
    """Stochastically compose the 4 physical vibration augmentations on `(B, C, L)`."""
    aug = x
    if float(torch.rand(1).item()) < 0.8:
        aug = circular_time_shift(aug)
    if float(torch.rand(1).item()) < 0.8:
        aug = gaussian_jitter(aug)
    if float(torch.rand(1).item()) < 0.8:
        aug = amplitude_scaling(aug)
    if float(torch.rand(1).item()) < 0.6:
        aug = random_frequency_masking(aug)
    return aug


def create_contiguous_block_mask(
    batch_size: int,
    length: int,
    block_size: int = 64,
    mask_ratio: float = 0.5,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Create a boolean mask `(B, 1, L)` (`True` = masked) composed of contiguous blocks
    of `block_size` samples covering approximately `mask_ratio` of the signal.
    """
    bsz = int(batch_size)
    seq_len = int(length)
    blk = max(1, min(int(block_size), seq_len))
    n_blocks = max(1, seq_len // blk)
    n_mask_blocks = max(1, min(n_blocks, int(round(n_blocks * float(mask_ratio)))))

    mask = torch.zeros((bsz, 1, seq_len), dtype=torch.bool, device=device)
    for b in range(bsz):
        chosen = torch.randperm(n_blocks, device=device)[:n_mask_blocks]
        for blk_idx in chosen.tolist():
            start = blk_idx * blk
            end = min(seq_len, start + blk)
            mask[b, 0, start:end] = True
    return mask


def nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Symmetric SimCLR NT-Xent loss over two augmented views `(B, D)`."""
    bsz = z1.shape[0]
    if bsz < 2:
        raise ValueError(f"NT-Xent requires batch_size >= 2, got {bsz}.")
    z1_n = F.normalize(z1, dim=1)
    z2_n = F.normalize(z2, dim=1)
    reps = torch.cat([z1_n, z2_n], dim=0)  # (2B, D)
    logits = torch.matmul(reps, reps.T) / float(temperature)
    diag_mask = torch.eye(2 * bsz, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(diag_mask, -1e9)
    targets = torch.cat(
        [
            torch.arange(bsz, 2 * bsz, device=logits.device),
            torch.arange(0, bsz, device=logits.device),
        ],
        dim=0,
    )
    return F.cross_entropy(logits, targets)


# =============================================================================
# 3 Pretraining Modes
# =============================================================================


def pretrain_mae_1d(
    backbone: TimeDomainBackbone,
    X_train: np.ndarray,
    target_len: int = 6144,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    block_size: int = 64,
    mask_ratio: float = 0.5,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """Pretrain `backbone` as a 1D Masked Autoencoder reconstructing masked 64-sample blocks."""
    _seed_torch_and_numpy(seed)
    dev = _resolve_device(device)
    X_arr = np.asarray(X_train, dtype=np.float32)
    loader = _make_batchnorm_safe_loader(
        (torch.from_numpy(X_arr),), batch_size=batch_size, shuffle=True
    )

    backbone.to(dev)
    decoder = MAE1DDecoder(
        latent_dim=backbone.latent_dim,
        out_channels=backbone.in_channels,
        target_len=int(target_len),
    ).to(dev)

    params = list(backbone.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )

    history: List[float] = []
    t0 = time.time()
    for _ in range(int(epochs)):
        backbone.train()
        decoder.train()
        total_loss = 0.0
        n_batches = 0
        for (bx,) in loader:
            bx = bx.to(dev, non_blocking=True)
            mask = create_contiguous_block_mask(
                batch_size=bx.shape[0],
                length=bx.shape[-1],
                block_size=block_size,
                mask_ratio=mask_ratio,
                device=dev,
            ).expand_as(bx)
            masked_x = bx.masked_fill(mask, 0.0)

            optimizer.zero_grad()
            z = backbone.encode(masked_x)
            recon = decoder(z)
            # Reconstruction loss focused on masked blocks (plus tiny unmasked anchor)
            masked_mse = F.mse_loss(recon[mask], bx[mask])
            full_mse = F.mse_loss(recon, bx)
            loss = 0.9 * masked_mse + 0.1 * full_mse
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        history.append(total_loss / max(1, n_batches))

    return {
        "pretrain_mode": "mae_1d",
        "epochs": int(epochs),
        "final_loss": float(history[-1]) if history else float("nan"),
        "loss_history": history,
        "block_size": int(block_size),
        "mask_ratio": float(mask_ratio),
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def pretrain_contrastive_1d(
    backbone: TimeDomainBackbone,
    X_train: np.ndarray,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    temperature: float = 0.2,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """Pretrain `backbone` via SimCLR NT-Xent with physical vibration augmentations."""
    _seed_torch_and_numpy(seed)
    dev = _resolve_device(device)
    X_arr = np.asarray(X_train, dtype=np.float32)
    loader = _make_batchnorm_safe_loader(
        (torch.from_numpy(X_arr),), batch_size=batch_size, shuffle=True
    )

    backbone.to(dev)
    proj_head = ProjectionHead(latent_dim=backbone.latent_dim).to(dev)
    params = list(backbone.parameters()) + list(proj_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )

    history: List[float] = []
    t0 = time.time()
    for _ in range(int(epochs)):
        backbone.train()
        proj_head.train()
        total_loss = 0.0
        n_batches = 0
        for (bx,) in loader:
            bx = bx.to(dev, non_blocking=True)
            v1 = apply_vibration_augmentations(bx)
            v2 = apply_vibration_augmentations(bx)

            optimizer.zero_grad()
            z1 = proj_head(backbone.encode(v1))
            z2 = proj_head(backbone.encode(v2))
            loss = nt_xent_loss(z1, z2, temperature=temperature)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        history.append(total_loss / max(1, n_batches))

    return {
        "pretrain_mode": "contrastive_1d",
        "epochs": int(epochs),
        "final_loss": float(history[-1]) if history else float("nan"),
        "loss_history": history,
        "temperature": float(temperature),
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def pretrain_multihead_sup(
    backbone: TimeDomainBackbone,
    X_train_by_domain: Mapping[str, np.ndarray],
    y_train_by_domain: Mapping[str, np.ndarray],
    domain_num_classes: Mapping[str, int],
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """
    Simultaneous supervised multi-head pretraining across all active source domains
    using each domain's native fault vocabulary.
    """
    _seed_torch_and_numpy(seed)
    dev = _resolve_device(device)
    backbone.to(dev)
    multi_model = MultiHeadTimeModel(
        backbone=backbone,
        domain_num_classes=domain_num_classes,
    ).to(dev)

    loaders: Dict[str, DataLoader] = {}
    criteria: Dict[str, nn.Module] = {}
    for dom in sorted(domain_num_classes.keys()):
        X_dom = np.asarray(X_train_by_domain[dom], dtype=np.float32)
        y_dom = np.asarray(y_train_by_domain[dom], dtype=np.int64)
        loaders[dom] = _make_batchnorm_safe_loader(
            (torch.from_numpy(X_dom), torch.from_numpy(y_dom)),
            batch_size=batch_size,
            shuffle=True,
        )
        w_map = compute_balanced_class_weights(y_dom.tolist())
        n_cls = int(domain_num_classes[dom])
        w_vec = torch.tensor(
            [w_map.get(c, 1.0) for c in range(n_cls)], dtype=torch.float32, device=dev
        )
        criteria[dom] = nn.CrossEntropyLoss(weight=w_vec)

    optimizer = torch.optim.AdamW(
        multi_model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )

    domains = sorted(loaders.keys())
    max_steps = max(len(loaders[d]) for d in domains)
    history: List[float] = []
    t0 = time.time()

    for _ in range(int(epochs)):
        multi_model.train()
        iters = {d: iter(loaders[d]) for d in domains}
        epoch_loss = 0.0
        step_count = 0
        for _step in range(max_steps):
            optimizer.zero_grad()
            step_losses: List[torch.Tensor] = []
            for dom in domains:
                try:
                    bx, by = next(iters[dom])
                except StopIteration:
                    iters[dom] = iter(loaders[dom])
                    bx, by = next(iters[dom])
                bx = bx.to(dev, non_blocking=True)
                by = by.to(dev, non_blocking=True)
                logits = multi_model(bx, dom)
                step_losses.append(criteria[dom](logits, by))
            loss = torch.stack(step_losses).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            step_count += 1
        scheduler.step()
        history.append(epoch_loss / max(1, step_count))

    return {
        "pretrain_mode": "multihead_sup",
        "sources": domains,
        "epochs": int(epochs),
        "final_loss": float(history[-1]) if history else float("nan"),
        "loss_history": history,
        "elapsed_seconds": round(time.time() - t0, 3),
    }


# =============================================================================
# Disk Cache Manager
# =============================================================================


def build_pretrain_cache_key(
    arch_name: str,
    norm_mode: str,
    resample_mode: str,
    pretrain_mode: str,
    seed: int,
    target_len: int = 6144,
    norm_layer: str = "batch",
) -> str:
    """
    Build deterministic cache directory key for pretrained 1D backbones.
    Preserves exact Wave 1-3 keys when `norm_layer == "batch"`.
    """
    nl = str(norm_layer).strip().lower()
    if nl == "batch":
        return (
            f"{arch_name}__{norm_mode}__{resample_mode}_L{int(target_len)}"
            f"__{pretrain_mode}__seed{int(seed)}"
        )
    return (
        f"{arch_name}__norm_{nl}__{norm_mode}__{resample_mode}_L{int(target_len)}"
        f"__{pretrain_mode}__seed{int(seed)}"
    )


def get_or_train_pretrained_backbone(
    cache_dir: Path,
    arch_name: str,
    in_channels: int,
    latent_dim: int,
    norm_mode: str,
    resample_mode: str,
    target_len: int,
    pretrain_mode: str,
    seed: int,
    pool_loader_fn: Callable[[], Dict[str, Any]],
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    block_size: int = 64,
    mask_ratio: float = 0.5,
    temperature: float = 0.2,
    device: Optional[torch.device | str] = None,
    norm_layer: str = "batch",
) -> Tuple[TimeDomainBackbone, Dict[str, Any], Path]:
    """
    Load cached pretrained backbone weights for `(arch, norm_layer, norm_mode,
    resample_mode, pretrain_mode, seed)` if available on disk; otherwise train on
    `S5_All6` and save atomically (`backbone.pt` + `metadata.json`).
    """
    if pretrain_mode not in SUPPORTED_PRETRAIN_MODES:
        raise ValueError(
            f"Unsupported pretrain_mode='{pretrain_mode}'. "
            f"Expected one of {SUPPORTED_PRETRAIN_MODES}."
        )

    cache_key = build_pretrain_cache_key(
        arch_name=arch_name,
        norm_mode=norm_mode,
        resample_mode=resample_mode,
        pretrain_mode=pretrain_mode,
        seed=seed,
        target_len=target_len,
        norm_layer=norm_layer,
    )
    entry_dir = Path(cache_dir) / cache_key
    ckpt_path = entry_dir / "backbone.pt"
    meta_path = entry_dir / "metadata.json"

    dev = _resolve_device(device)
    backbone = build_1d_backbone(
        arch_name=arch_name,
        in_channels=in_channels,
        latent_dim=latent_dim,
        norm_layer=norm_layer,
    )

    if ckpt_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        state = torch.load(ckpt_path, map_location=dev)
        backbone.load_state_dict(state)
        backbone.to(dev)
        meta["cache_hit"] = True
        return backbone, meta, ckpt_path

    pool = pool_loader_fn()
    if pretrain_mode == "mae_1d":
        train_stats = pretrain_mae_1d(
            backbone=backbone,
            X_train=pool["X_train"],
            target_len=target_len,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            block_size=block_size,
            mask_ratio=mask_ratio,
            device=dev,
        )
    elif pretrain_mode == "contrastive_1d":
        train_stats = pretrain_contrastive_1d(
            backbone=backbone,
            X_train=pool["X_train"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            temperature=temperature,
            device=dev,
        )
    else:
        train_stats = pretrain_multihead_sup(
            backbone=backbone,
            X_train_by_domain=pool["X_train_by_domain"],
            y_train_by_domain=pool["y_train_by_domain"],
            domain_num_classes=pool["domain_num_classes"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            device=dev,
        )

    entry_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = entry_dir / "backbone.pt.tmp"
    torch.save(backbone.state_dict(), tmp_ckpt)
    tmp_ckpt.replace(ckpt_path)

    metadata: Dict[str, Any] = {
        "cache_key": cache_key,
        "cache_hit": False,
        "arch_name": arch_name,
        "norm_layer": str(norm_layer).strip().lower(),
        "in_channels": int(in_channels),
        "latent_dim": int(latent_dim),
        "norm_mode": norm_mode,
        "resample_mode": resample_mode,
        "target_len": int(target_len),
        "pretrain_mode": pretrain_mode,
        "seed": int(seed),
        "sources": list(pool.get("sources", S5_ALL6_SOURCES)),
        "rms_refs": dict(pool.get("rms_refs", {})),
        "n_pretrain_train_windows": int(len(pool["X_train"])),
        "n_pretrain_val_windows": int(len(pool["X_val"])),
        "train_stats": train_stats,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(meta_path, metadata)
    return backbone, metadata, ckpt_path


__all__ = [
    "S5_ALL6_SOURCES",
    "SUPPORTED_PRETRAIN_MODES",
    "amplitude_scaling",
    "apply_vibration_augmentations",
    "build_pretrain_cache_key",
    "circular_time_shift",
    "create_contiguous_block_mask",
    "gaussian_jitter",
    "get_or_train_pretrained_backbone",
    "load_s5_all6_time_domain_pool",
    "nt_xent_loss",
    "pretrain_contrastive_1d",
    "pretrain_mae_1d",
    "pretrain_multihead_sup",
    "random_frequency_masking",
]

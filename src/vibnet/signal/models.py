"""
Unified 1D time-domain neural backbone factory and modular heads
(`src.vibnet.signal.models`).

Exposes `build_1d_backbone(arch_name, in_channels, latent_dim=256, norm_layer='batch')`
with a shared `.encode(x)` embedding interface (`(B, C, L) -> (B, latent_dim)`) across
six complementary 1D architectures:
  - `resnet18_1d`: Standard 1D ResNet-18 (`kernel_size=7` stem).
  - `wdcnn_resnet1d`: Wide-kernel first conv (`kernel_size=64, stride=16`) + 1D residual blocks.
  - `multiscale_resnet1d`: Residual blocks with parallel `kernel_size=(3, 7, 15)` branches.
  - `cnn1d_bigru`: 1D Conv stem + 2-layer BiGRU + temporal attention pooling.
  - `sincnet_1d`: Learnable band-pass Sinc filters + rectification/pooling envelope demodulation + residual 1D stages.
  - `tcn_se_1d`: Dilated residual TCN blocks (`d = [1, 2, 4, 8, 16, 32]`) with Squeeze-and-Excitation.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_1D_ARCHITECTURES: Tuple[str, ...] = (
    "resnet18_1d",
    "wdcnn_resnet1d",
    "multiscale_resnet1d",
    "cnn1d_bigru",
    "sincnet_1d",
    "tcn_se_1d",
)
SUPPORTED_NORM_LAYERS: Tuple[str, ...] = ("batch", "instance")


def make_norm_1d(num_channels: int, norm_layer: str = "batch") -> nn.Module:
    """Instantiate a 1D normalization layer (`batch` or affine `instance`)."""
    key = str(norm_layer).strip().lower()
    if key == "batch":
        return nn.BatchNorm1d(int(num_channels))
    if key == "instance":
        return nn.InstanceNorm1d(
            int(num_channels), affine=True, track_running_stats=False
        )
    raise ValueError(
        f"Unsupported norm_layer='{norm_layer}'. Expected one of {SUPPORTED_NORM_LAYERS}."
    )


class TimeDomainBackbone(nn.Module):
    """Base contract for all 1D time-domain encoders exposing `.encode(x)`."""

    def __init__(
        self,
        arch_name: str,
        in_channels: int,
        latent_dim: int = 256,
        norm_layer: str = "batch",
    ) -> None:
        super().__init__()
        if int(in_channels) <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}.")
        if int(latent_dim) <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
        n_key = str(norm_layer).strip().lower()
        if n_key not in SUPPORTED_NORM_LAYERS:
            raise ValueError(
                f"Unsupported norm_layer='{norm_layer}'. Expected one of {SUPPORTED_NORM_LAYERS}."
            )
        self.arch_name = str(arch_name)
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.norm_layer = n_key

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            if self.in_channels != 1:
                raise ValueError(
                    f"Backbone '{self.arch_name}' expects {self.in_channels} channels, "
                    f"received 2D tensor of shape {tuple(x.shape)}."
                )
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(
                f"Expected 2D or 3D tensor (B, C, L), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Backbone '{self.arch_name}' expects {self.in_channels} input channel(s), "
                f"got {x.shape[1]}."
            )
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


class NormBasicBlock1D(nn.Module):
    """
    1D residual basic block with configurable `norm_layer` (`batch` | `instance`).
    Uses identical parameter names (`conv1`, `bn1`, `conv2`, `bn2`, `downsample`)
    as `BasicBlock1D` so cached Wave 1-3 checkpoints load without key remapping.
    """

    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_layer: str = "batch",
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = make_norm_1d(out_channels, norm_layer=norm_layer)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = make_norm_1d(out_channels, norm_layer=norm_layer)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


def _make_residual_stage(
    block_cls: type[nn.Module],
    in_planes: int,
    out_channels: int,
    num_blocks: int,
    stride: int,
    norm_layer: str = "batch",
) -> Tuple[nn.Sequential, int]:
    downsample: Optional[nn.Module] = None
    if stride != 1 or in_planes != out_channels:
        downsample = nn.Sequential(
            nn.Conv1d(in_planes, out_channels, kernel_size=1, stride=stride, bias=False),
            make_norm_1d(out_channels, norm_layer=norm_layer),
        )
    layers = [
        block_cls(
            in_planes,
            out_channels,
            stride=stride,
            downsample=downsample,
            norm_layer=norm_layer,
        )
    ]
    cur_planes = out_channels
    for _ in range(1, num_blocks):
        layers.append(block_cls(cur_planes, out_channels, stride=1, norm_layer=norm_layer))
    return nn.Sequential(*layers), cur_planes


class _ResidualStageEncoder1D(TimeDomainBackbone):
    """Shared residual-backbone skeleton parameterized by stem, block type, and norm."""

    def __init__(
        self,
        arch_name: str,
        in_channels: int,
        latent_dim: int,
        stem: nn.Module,
        block_cls: type[nn.Module],
        stage_channels: Sequence[int] = (64, 128, 256, 512),
        norm_layer: str = "batch",
    ) -> None:
        super().__init__(
            arch_name=arch_name,
            in_channels=in_channels,
            latent_dim=latent_dim,
            norm_layer=norm_layer,
        )
        self.stem = stem
        cur_planes = int(stage_channels[0])
        self.layer1, cur_planes = _make_residual_stage(
            block_cls, cur_planes, stage_channels[0], num_blocks=2, stride=1, norm_layer=self.norm_layer
        )
        self.layer2, cur_planes = _make_residual_stage(
            block_cls, cur_planes, stage_channels[1], num_blocks=2, stride=2, norm_layer=self.norm_layer
        )
        self.layer3, cur_planes = _make_residual_stage(
            block_cls, cur_planes, stage_channels[2], num_blocks=2, stride=2, norm_layer=self.norm_layer
        )
        self.layer4, cur_planes = _make_residual_stage(
            block_cls, cur_planes, stage_channels[3], num_blocks=2, stride=2, norm_layer=self.norm_layer
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(cur_planes, latent_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self._prepare_input(x)
        h = self.stem(h)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.pool(h).flatten(1)
        return self.proj(h)


class ResNet18Backbone1D(_ResidualStageEncoder1D):
    """Standard 1D ResNet-18 (`kernel_size=7` stem) projecting to `latent_dim`."""

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 256,
        norm_layer: str = "batch",
    ) -> None:
        stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            make_norm_1d(64, norm_layer=norm_layer),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        super().__init__(
            arch_name="resnet18_1d",
            in_channels=in_channels,
            latent_dim=latent_dim,
            stem=stem,
            block_cls=NormBasicBlock1D,
            norm_layer=norm_layer,
        )


class WDCNNResNetBackbone1D(_ResidualStageEncoder1D):
    """WDCNN wide-kernel first layer (`kernel_size=64, stride=16`) + 1D ResNet stages."""

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 256,
        norm_layer: str = "batch",
    ) -> None:
        stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=64, stride=16, padding=24, bias=False),
            make_norm_1d(64, norm_layer=norm_layer),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        super().__init__(
            arch_name="wdcnn_resnet1d",
            in_channels=in_channels,
            latent_dim=latent_dim,
            stem=stem,
            block_cls=NormBasicBlock1D,
            norm_layer=norm_layer,
        )


class MultiScaleResBlock1D(nn.Module):
    """1D residual block with parallel multi-scale branches (`kernel_size=3, 7, 15`)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        kernels: Tuple[int, int, int] = (3, 7, 15),
        norm_layer: str = "batch",
    ) -> None:
        super().__init__()
        branch_ch = max(16, out_channels // len(kernels))
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        in_channels,
                        branch_ch,
                        kernel_size=k,
                        stride=stride,
                        padding=k // 2,
                        bias=False,
                    ),
                    make_norm_1d(branch_ch, norm_layer=norm_layer),
                    nn.ReLU(inplace=True),
                )
                for k in kernels
            ]
        )
        concat_ch = branch_ch * len(kernels)
        self.fuse = nn.Sequential(
            nn.Conv1d(concat_ch, out_channels, kernel_size=1, bias=False),
            make_norm_1d(out_channels, norm_layer=norm_layer),
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = make_norm_1d(out_channels, norm_layer=norm_layer)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        multi = torch.cat([b(x) for b in self.branches], dim=1)
        out = self.relu(self.fuse(multi))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class MultiScaleResNetBackbone1D(_ResidualStageEncoder1D):
    """Multi-scale 1D ResNet capturing fine and broad temporal patterns (`k=3, 7, 15`)."""

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 256,
        norm_layer: str = "batch",
    ) -> None:
        stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            make_norm_1d(64, norm_layer=norm_layer),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        super().__init__(
            arch_name="multiscale_resnet1d",
            in_channels=in_channels,
            latent_dim=latent_dim,
            stem=stem,
            block_cls=MultiScaleResBlock1D,
            norm_layer=norm_layer,
        )


class TemporalAttentionPool(nn.Module):
    """Additive temporal attention pooling over sequence `(B, T, D) -> (B, D)`."""

    def __init__(self, dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(torch.tanh(self.proj(seq))), dim=1)
        return torch.sum(weights * seq, dim=1)


class CNN1DBiGRUBackbone(TimeDomainBackbone):
    """1D Conv feature extractor followed by 2-layer BiGRU and temporal attention pooling."""

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 256,
        gru_hidden: int = 128,
        norm_layer: str = "batch",
    ) -> None:
        super().__init__(
            arch_name="cnn1d_bigru",
            in_channels=in_channels,
            latent_dim=latent_dim,
            norm_layer=norm_layer,
        )
        self.conv_stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            make_norm_1d(64, norm_layer=self.norm_layer),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
            make_norm_1d(128, norm_layer=self.norm_layer),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            make_norm_1d(128, norm_layer=self.norm_layer),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.attn_pool = TemporalAttentionPool(gru_hidden * 2)
        self.proj = nn.Linear(gru_hidden * 2, latent_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self._prepare_input(x)
        h = self.conv_stem(h)  # (B, 128, T)
        seq = h.transpose(1, 2).contiguous()  # (B, T, 128)
        self.gru.flatten_parameters()
        gru_out, _ = self.gru(seq)  # (B, T, 2 * gru_hidden)
        pooled = self.attn_pool(gru_out)
        return self.proj(pooled)


class SincConv1d(nn.Module):
    """
    Learnable band-pass Sinc filterbank operating on normalized frequencies `(0, 0.5)`.

    Each filter parameterizes a lower cutoff `f1` and bandwidth `bw` with Hamming
    windowing and L2 energy normalization, enabling physics-grounded demodulation
    when followed by full-wave rectification (`abs`) and smooth average pooling.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 32,
        kernel_size: int = 129,
        min_low_freq: float = 0.005,
        min_band_freq: float = 0.01,
    ) -> None:
        super().__init__()
        if int(kernel_size) % 2 == 0:
            raise ValueError(f"SincConv1d requires odd kernel_size, got {kernel_size}.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.min_low_freq = float(min_low_freq)
        self.min_band_freq = float(min_band_freq)

        # Initialize cutoffs evenly across normalized frequency band [0.01, 0.45]
        low_init = torch.linspace(0.01, 0.40, self.out_channels)
        band_init = torch.full((self.out_channels,), 0.04)
        self.low_freq_ = nn.Parameter(low_init)
        self.band_freq_ = nn.Parameter(band_init)

        half = (self.kernel_size - 1) // 2
        t = torch.arange(-half, half + 1, dtype=torch.float32)
        window = torch.hamming_window(self.kernel_size, periodic=False, dtype=torch.float32)
        self.register_buffer("t_grid", t)
        self.register_buffer("window", window)

    def _build_filters(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = self.t_grid.to(device=device, dtype=dtype).unsqueeze(0)  # (1, K)
        win = self.window.to(device=device, dtype=dtype).unsqueeze(0)  # (1, K)

        f_low = torch.clamp(self.low_freq_.abs(), min=self.min_low_freq, max=0.45)
        max_band = torch.clamp(0.495 - f_low, min=self.min_band_freq)
        bw = torch.clamp(self.band_freq_.abs(), min=self.min_band_freq)
        bw = torch.minimum(bw, max_band)
        f_high = f_low + bw

        f1 = f_low.unsqueeze(1)  # (F, 1)
        f2 = f_high.unsqueeze(1)  # (F, 1)
        # torch.sinc(u) = sin(pi * u) / (pi * u) -> 2*f*sinc(2*f*t) = sin(2*pi*f*t)/(pi*t)
        h = (2.0 * f2 * torch.sinc(2.0 * f2 * t) - 2.0 * f1 * torch.sinc(2.0 * f1 * t)) * win
        norm = torch.linalg.norm(h, dim=1, keepdim=True).clamp(min=1e-8)
        h = h / norm  # (F, K)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply the same physical Sinc filterbank independently to each input channel
        filters = self._build_filters(x.device, x.dtype)  # (F, K)
        weight = filters.unsqueeze(1).repeat(self.in_channels, 1, 1)  # (C*F, 1, K)
        return F.conv1d(
            x,
            weight,
            bias=None,
            stride=1,
            padding=self.kernel_size // 2,
            groups=self.in_channels,
        )


class SincNetBackbone1D(_ResidualStageEncoder1D):
    """
    Learnable Sinc filterbank front-end with envelope demodulation (`abs` + `AvgPool1d`)
    followed by 4 standard 1D residual stages.
    """

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 256,
        norm_layer: str = "batch",
        num_filters: int = 32,
        sinc_kernel_size: int = 129,
    ) -> None:
        stem = nn.Sequential(
            SincConv1d(
                in_channels=in_channels,
                out_channels=num_filters,
                kernel_size=sinc_kernel_size,
            ),
            AbsActivation(),
            nn.AvgPool1d(kernel_size=8, stride=4, padding=2),
            nn.Conv1d(in_channels * num_filters, 64, kernel_size=1, bias=False),
            make_norm_1d(64, norm_layer=norm_layer),
            nn.ReLU(inplace=True),
        )
        super().__init__(
            arch_name="sincnet_1d",
            in_channels=in_channels,
            latent_dim=latent_dim,
            stem=stem,
            block_cls=NormBasicBlock1D,
            norm_layer=norm_layer,
        )


class AbsActivation(nn.Module):
    """Full-wave rectification module (`|x|`) for envelope demodulation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.abs(x)


class SqueezeExcitation1D(nn.Module):
    """1D Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, int(channels) // int(reduction))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(int(channels), hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, int(channels)),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.pool(x).flatten(1)
        w = self.fc(s).unsqueeze(-1)
        return x * w


class DilatedSEResBlock1D(nn.Module):
    """Dilated residual TCN block with Squeeze-and-Excitation channel recalibration."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
        kernel_size: int = 5,
        dropout: float = 0.1,
        norm_layer: str = "batch",
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        pad = ((int(kernel_size) - 1) * int(dilation)) // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            bias=False,
        )
        self.norm1 = make_norm_1d(out_channels, norm_layer=norm_layer)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            bias=False,
        )
        self.norm2 = make_norm_1d(out_channels, norm_layer=norm_layer)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.se = SqueezeExcitation1D(out_channels, reduction=se_reduction)
        self.relu = nn.ReLU(inplace=True)
        self.downsample: Optional[nn.Module] = None
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                make_norm_1d(out_channels, norm_layer=norm_layer),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.drop(self.relu(self.norm1(self.conv1(x))))
        out = self.norm2(self.conv2(out))
        out = self.se(out)
        return self.relu(out + identity)


class TCNSEBackbone1D(TimeDomainBackbone):
    """
    Dilated Temporal Convolutional Network with Squeeze-and-Excitation blocks
    across exact dilation schedule `d = [1, 2, 4, 8, 16, 32]`.
    """

    DEFAULT_DILATIONS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    DEFAULT_CHANNELS: Tuple[int, ...] = (64, 64, 128, 128, 256, 256)

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 256,
        norm_layer: str = "batch",
        dilations: Sequence[int] = DEFAULT_DILATIONS,
        block_channels: Sequence[int] = DEFAULT_CHANNELS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            arch_name="tcn_se_1d",
            in_channels=in_channels,
            latent_dim=latent_dim,
            norm_layer=norm_layer,
        )
        if len(dilations) != len(block_channels):
            raise ValueError("dilations and block_channels must have equal length.")
        self.dilations = tuple(int(d) for d in dilations)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            make_norm_1d(64, norm_layer=self.norm_layer),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        blocks = []
        cur_ch = 64
        for out_ch, dil in zip(block_channels, self.dilations):
            blocks.append(
                DilatedSEResBlock1D(
                    in_channels=cur_ch,
                    out_channels=int(out_ch),
                    dilation=dil,
                    kernel_size=5,
                    dropout=dropout,
                    norm_layer=self.norm_layer,
                )
            )
            cur_ch = int(out_ch)
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(cur_ch, latent_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self._prepare_input(x)
        h = self.stem(h)
        h = self.blocks(h)
        h = self.pool(h).flatten(1)
        return self.proj(h)


class ClassificationHead(nn.Module):
    """Modular classification head over latent representations `(B, latent_dim)`."""

    def __init__(self, latent_dim: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(int(latent_dim), int(num_classes))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(z))


class TimeDomainClassifier(nn.Module):
    """Single-head classifier wrapping any `TimeDomainBackbone`."""

    def __init__(
        self,
        backbone: TimeDomainBackbone,
        num_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = ClassificationHead(
            latent_dim=backbone.latent_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.encode(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone.encode(x))

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True


class MultiHeadTimeModel(nn.Module):
    """Shared 1D backbone with independent classification heads per domain."""

    def __init__(
        self,
        backbone: TimeDomainBackbone,
        domain_num_classes: Mapping[str, int],
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not domain_num_classes:
            raise ValueError("domain_num_classes cannot be empty.")
        self.backbone = backbone
        self.heads = nn.ModuleDict(
            {
                str(domain): ClassificationHead(
                    latent_dim=backbone.latent_dim,
                    num_classes=int(n_cls),
                    dropout=dropout,
                )
                for domain, n_cls in domain_num_classes.items()
            }
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.encode(x)

    def forward(self, x: torch.Tensor, domain_name: str) -> torch.Tensor:
        if domain_name not in self.heads:
            raise KeyError(
                f"Unknown domain '{domain_name}'. Available: {sorted(self.heads.keys())}."
            )
        return self.heads[domain_name](self.backbone.encode(x))

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True


class ProjectionHead(nn.Module):
    """2-layer contrastive projection head used during `contrastive_1d` pretraining."""

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MAE1DDecoder(nn.Module):
    """Lightweight 1D signal decoder reconstructing `(B, C, L)` from `(B, latent_dim)`."""

    def __init__(
        self,
        latent_dim: int = 256,
        out_channels: int = 1,
        target_len: int = 6144,
        base_steps: int = 64,
    ) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.target_len = int(target_len)
        self.base_steps = int(base_steps)

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * self.base_steps),
            nn.ReLU(inplace=True),
        )
        self.deconv = nn.Sequential(
            nn.Upsample(scale_factor=4, mode="linear", align_corners=False),
            nn.Conv1d(128, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=4, mode="linear", align_corners=False),
            nn.Conv1d(64, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=4, mode="linear", align_corners=False),
            nn.Conv1d(32, self.out_channels, kernel_size=7, padding=3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.shape[0], 128, self.base_steps)
        rec = self.deconv(h)
        if rec.shape[-1] != self.target_len:
            rec = F.interpolate(rec, size=self.target_len, mode="linear", align_corners=False)
        return rec


_BACKBONE_REGISTRY: Dict[str, type[TimeDomainBackbone]] = {
    "resnet18_1d": ResNet18Backbone1D,
    "wdcnn_resnet1d": WDCNNResNetBackbone1D,
    "multiscale_resnet1d": MultiScaleResNetBackbone1D,
    "cnn1d_bigru": CNN1DBiGRUBackbone,
    "sincnet_1d": SincNetBackbone1D,
    "tcn_se_1d": TCNSEBackbone1D,
}


def build_1d_backbone(
    arch_name: str,
    in_channels: int = 1,
    latent_dim: int = 256,
    norm_layer: str = "batch",
) -> TimeDomainBackbone:
    """Instantiate one of the 6 supported 1D time-domain backbones."""
    key = str(arch_name).strip().lower()
    if key not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown 1D backbone '{arch_name}'. "
            f"Supported architectures: {SUPPORTED_1D_ARCHITECTURES}."
        )
    return _BACKBONE_REGISTRY[key](
        in_channels=int(in_channels),
        latent_dim=int(latent_dim),
        norm_layer=norm_layer,
    )


__all__ = [
    "AbsActivation",
    "CNN1DBiGRUBackbone",
    "ClassificationHead",
    "DilatedSEResBlock1D",
    "MAE1DDecoder",
    "MultiHeadTimeModel",
    "MultiScaleResBlock1D",
    "MultiScaleResNetBackbone1D",
    "NormBasicBlock1D",
    "ProjectionHead",
    "ResNet18Backbone1D",
    "SUPPORTED_1D_ARCHITECTURES",
    "SUPPORTED_NORM_LAYERS",
    "SincConv1d",
    "SincNetBackbone1D",
    "SqueezeExcitation1D",
    "TCNSEBackbone1D",
    "TemporalAttentionPool",
    "TimeDomainBackbone",
    "TimeDomainClassifier",
    "WDCNNResNetBackbone1D",
    "build_1d_backbone",
    "make_norm_1d",
]

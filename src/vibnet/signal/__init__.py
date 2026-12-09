"""
Time-domain signal contracts, preprocessing, backbones, and pretraining
(`src.vibnet.signal`).

Preserves pure-stdlib importability of `src.vibnet.signal.contracts` while
exposing the full PyTorch/NumPy/SciPy 1D pipeline (`preprocessing`, `models`,
`pretraining`) whenever scientific/DL dependencies are available.
"""

from src.vibnet.signal.contracts import (
    DEFAULT_WINDOW_CHANNELS,
    DEFAULT_WINDOW_LENGTH,
    TimeDomainDatasetSpec,
    TimeDomainLOCOAdapter,
    TimeDomainWindowBatch,
    verify_tabular_signal_loco_alignment,
)

__all__ = [
    "DEFAULT_WINDOW_CHANNELS",
    "DEFAULT_WINDOW_LENGTH",
    "TimeDomainDatasetSpec",
    "TimeDomainLOCOAdapter",
    "TimeDomainWindowBatch",
    "verify_tabular_signal_loco_alignment",
]

try:
    from src.vibnet.signal.preprocessing import (
        EPSILON_ZSCORE,
        SUPPORTED_CWRU48K_RMS_POLICIES,
        SUPPORTED_NORM_MODES,
        SUPPORTED_RESAMPLE_MODES,
        SUPPORTED_TARGET_LENGTHS,
        SignalPreprocessor,
        compute_healthy_rms_ref,
        detrend_1d_numpy,
        normalize_window_zscore_1d,
        resample_1d_window,
        resolve_fold_rms_preprocessor,
    )

    __all__.extend(
        [
            "EPSILON_ZSCORE",
            "SUPPORTED_CWRU48K_RMS_POLICIES",
            "SUPPORTED_NORM_MODES",
            "SUPPORTED_RESAMPLE_MODES",
            "SUPPORTED_TARGET_LENGTHS",
            "SignalPreprocessor",
            "compute_healthy_rms_ref",
            "detrend_1d_numpy",
            "normalize_window_zscore_1d",
            "resample_1d_window",
            "resolve_fold_rms_preprocessor",
        ]
    )
except ImportError:  # pragma: no cover - stdlib-only environment fallback
    pass

try:
    from src.vibnet.signal.models import (
        CNN1DBiGRUBackbone,
        ClassificationHead,
        MAE1DDecoder,
        MultiHeadTimeModel,
        MultiScaleResBlock1D,
        MultiScaleResNetBackbone1D,
        ProjectionHead,
        ResNet18Backbone1D,
        SUPPORTED_1D_ARCHITECTURES,
        TemporalAttentionPool,
        TimeDomainBackbone,
        TimeDomainClassifier,
        WDCNNResNetBackbone1D,
        build_1d_backbone,
    )
    from src.vibnet.signal.pretraining import (
        S5_ALL6_SOURCES,
        SUPPORTED_PRETRAIN_MODES,
        amplitude_scaling,
        apply_vibration_augmentations,
        build_pretrain_cache_key,
        circular_time_shift,
        create_contiguous_block_mask,
        gaussian_jitter,
        get_or_train_pretrained_backbone,
        load_s5_all6_time_domain_pool,
        nt_xent_loss,
        pretrain_contrastive_1d,
        pretrain_mae_1d,
        pretrain_multihead_sup,
        random_frequency_masking,
    )

    __all__.extend(
        [
            "CNN1DBiGRUBackbone",
            "ClassificationHead",
            "MAE1DDecoder",
            "MultiHeadTimeModel",
            "MultiScaleResBlock1D",
            "MultiScaleResNetBackbone1D",
            "ProjectionHead",
            "ResNet18Backbone1D",
            "S5_ALL6_SOURCES",
            "SUPPORTED_1D_ARCHITECTURES",
            "SUPPORTED_PRETRAIN_MODES",
            "TemporalAttentionPool",
            "TimeDomainBackbone",
            "TimeDomainClassifier",
            "WDCNNResNetBackbone1D",
            "amplitude_scaling",
            "apply_vibration_augmentations",
            "build_1d_backbone",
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
    )
except ImportError:  # pragma: no cover - stdlib-only environment fallback
    pass

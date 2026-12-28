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
        compute_phys3_channels,
        detrend_1d_numpy,
        get_norm_mode_in_channels,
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
            "compute_phys3_channels",
            "detrend_1d_numpy",
            "get_norm_mode_in_channels",
            "normalize_window_zscore_1d",
            "resample_1d_window",
            "resolve_fold_rms_preprocessor",
        ]
    )
except ImportError:  # pragma: no cover - stdlib-only environment fallback
    pass

try:
    from src.vibnet.signal.adaptation import (
        SUPPORTED_ALIGN_METHODS,
        adabn_adapt_and_predict,
        coral_loss,
        generate_confidence_pseudo_labels,
        mmd_rbf_loss,
        tent_adapt_and_predict,
        train_ssda_with_alignment,
    )
    from src.vibnet.signal.fusion import (
        GatedMultimodalFusionNet,
        TabularMLP141,
        fit_predict_gated_fusion_fold,
        fit_predict_late_fusion_fold,
        load_or_extract_tabular_141,
        verify_recording_key_alignment,
    )
    from src.vibnet.signal.models import (
        AbsActivation,
        CNN1DBiGRUBackbone,
        ClassificationHead,
        DilatedSEResBlock1D,
        MAE1DDecoder,
        MultiHeadTimeModel,
        MultiScaleResBlock1D,
        MultiScaleResNetBackbone1D,
        NormBasicBlock1D,
        ProjectionHead,
        ResNet18Backbone1D,
        SUPPORTED_1D_ARCHITECTURES,
        SUPPORTED_NORM_LAYERS,
        SincConv1d,
        SincNetBackbone1D,
        SqueezeExcitation1D,
        TCNSEBackbone1D,
        TemporalAttentionPool,
        TimeDomainBackbone,
        TimeDomainClassifier,
        WDCNNResNetBackbone1D,
        build_1d_backbone,
        make_norm_1d,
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
            "AbsActivation",
            "CNN1DBiGRUBackbone",
            "ClassificationHead",
            "DilatedSEResBlock1D",
            "GatedMultimodalFusionNet",
            "MAE1DDecoder",
            "MultiHeadTimeModel",
            "MultiScaleResBlock1D",
            "MultiScaleResNetBackbone1D",
            "NormBasicBlock1D",
            "ProjectionHead",
            "ResNet18Backbone1D",
            "S5_ALL6_SOURCES",
            "SUPPORTED_1D_ARCHITECTURES",
            "SUPPORTED_ALIGN_METHODS",
            "SUPPORTED_NORM_LAYERS",
            "SUPPORTED_PRETRAIN_MODES",
            "SincConv1d",
            "SincNetBackbone1D",
            "SqueezeExcitation1D",
            "TCNSEBackbone1D",
            "TabularMLP141",
            "TemporalAttentionPool",
            "TimeDomainBackbone",
            "TimeDomainClassifier",
            "WDCNNResNetBackbone1D",
            "adabn_adapt_and_predict",
            "amplitude_scaling",
            "apply_vibration_augmentations",
            "build_1d_backbone",
            "build_pretrain_cache_key",
            "circular_time_shift",
            "coral_loss",
            "create_contiguous_block_mask",
            "fit_predict_gated_fusion_fold",
            "fit_predict_late_fusion_fold",
            "gaussian_jitter",
            "generate_confidence_pseudo_labels",
            "get_or_train_pretrained_backbone",
            "load_or_extract_tabular_141",
            "load_s5_all6_time_domain_pool",
            "make_norm_1d",
            "mmd_rbf_loss",
            "nt_xent_loss",
            "pretrain_contrastive_1d",
            "pretrain_mae_1d",
            "pretrain_multihead_sup",
            "random_frequency_masking",
            "tent_adapt_and_predict",
            "train_ssda_with_alignment",
            "verify_recording_key_alignment",
        ]
    )
except ImportError:  # pragma: no cover - stdlib-only environment fallback
    pass

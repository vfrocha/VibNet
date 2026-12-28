"""
Leak-free 1D time-domain preprocessing and multi-channel input builder
(`src.vibnet.signal.preprocessing`).

Reuses `src.data.time_resampler.downsample_window` for resampling (`poly` / `uniform`)
to `target_len` (default `6144`, configurable to `2048` and `4096`), and provides
three strictly leak-free normalization modes:
  - `detrended_rms`: linear detrend -> division by healthy training `RMS_ref` -> `(B, 1, L)`.
  - `window_zscore`: linear detrend -> resample -> per-window Z-score -> `(B, 1, L)`.
  - `dual_channel`: stacks `[detrended_rms, window_zscore]` along channels -> `(B, 2, L)`.
  - `phys3_channel`: linear detrend -> resample -> stacks Z-scored `[signal, jerk, hilbert_envelope]` -> `(B, 3, L)`.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import detrend as scipy_detrend, hilbert as scipy_hilbert

from src.data.time_resampler import downsample_window
from src.vibnet.evaluation.da_dg_tl_runner import _is_normal_raw_class
from src.vibnet.preprocessing.signal_norm import EPSILON_RMS

SUPPORTED_TARGET_LENGTHS: Tuple[int, ...] = (2048, 4096, 6144)
SUPPORTED_RESAMPLE_MODES: Tuple[str, ...] = ("poly", "uniform")
SUPPORTED_NORM_MODES: Tuple[str, ...] = (
    "detrended_rms",
    "window_zscore",
    "dual_channel",
    "phys3_channel",
)
SUPPORTED_CWRU48K_RMS_POLICIES: Tuple[str, ...] = (
    "external_cwru12k_train_normal",
    "own_train_all_windows",
)
EPSILON_ZSCORE: float = 1e-8


def get_norm_mode_in_channels(norm_mode: str) -> int:
    """Return input channel count for a supported `norm_mode`."""
    n_mode = str(norm_mode).strip().lower()
    if n_mode not in SUPPORTED_NORM_MODES:
        raise ValueError(
            f"Unsupported norm_mode='{norm_mode}'. Expected one of {SUPPORTED_NORM_MODES}."
        )
    if n_mode == "phys3_channel":
        return 3
    if n_mode == "dual_channel":
        return 2
    return 1


def resample_1d_window(
    sig: np.ndarray,
    target_len: int = 6144,
    resample_mode: str = "poly",
) -> np.ndarray:
    """Resample a 1D window to `target_len` using `'poly'` or `'uniform'`."""
    t_len = int(target_len)
    if t_len <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}.")
    if t_len not in SUPPORTED_TARGET_LENGTHS:
        raise ValueError(
            f"Unsupported target_len={t_len}. Expected one of {SUPPORTED_TARGET_LENGTHS}."
        )
    mode_clean = str(resample_mode).strip().lower()
    if mode_clean not in SUPPORTED_RESAMPLE_MODES:
        raise ValueError(
            f"Unsupported resample_mode='{resample_mode}'. "
            f"Expected one of {SUPPORTED_RESAMPLE_MODES}."
        )
    return downsample_window(sig, target_len=t_len, mode=mode_clean)


def detrend_1d_numpy(sig: np.ndarray) -> np.ndarray:
    """Apply linear detrending to a 1D vibration window."""
    arr = np.asarray(sig, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot detrend an empty 1D signal window.")
    if arr.size == 1:
        return np.zeros_like(arr, dtype=np.float64)
    return np.asarray(scipy_detrend(arr, type="linear"), dtype=np.float64)


def compute_healthy_rms_ref(
    normal_waveforms: Iterable[np.ndarray],
    eps: float = EPSILON_RMS,
) -> float:
    """
    Compute `RMS_ref` as the arithmetic mean of per-window RMS values after
    linear detrending across healthy training windows only.
    """
    rms_values: List[float] = []
    for w in normal_waveforms:
        det = detrend_1d_numpy(w)
        rms_values.append(float(np.sqrt(np.mean(np.square(det)))))
    if not rms_values:
        raise ValueError("No healthy reference windows provided to compute RMS_ref.")
    return max(float(np.mean(rms_values)), float(eps))


def normalize_window_zscore_1d(
    sig: np.ndarray,
    eps: float = EPSILON_ZSCORE,
) -> np.ndarray:
    """Normalize a 1D window by its own mean and standard deviation (`float32`)."""
    arr = np.asarray(sig, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot Z-score normalize an empty 1D signal window.")
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    out = (arr - mean) / (std + float(eps))
    return np.asarray(out, dtype=np.float32)


def compute_phys3_channels(
    sig: np.ndarray,
    target_len: int = 6144,
    resample_mode: str = "poly",
) -> np.ndarray:
    """
    Build the 3-channel physical 1D representation `(3, target_len)` (`float32`):
      - Channel 0: linear-detrended resampled signal, Z-scored per window.
      - Channel 1: first finite difference (`jerk = diff(x, prepend=x[0])`), Z-scored per window.
      - Channel 2: instantaneous Hilbert amplitude envelope (`|hilbert(x)|`), Z-scored per window.
    """
    det = detrend_1d_numpy(sig)
    res = np.asarray(
        resample_1d_window(det, target_len=target_len, resample_mode=resample_mode),
        dtype=np.float64,
    )
    ch0 = normalize_window_zscore_1d(res)
    jerk = np.diff(res, prepend=res[0])
    ch1 = normalize_window_zscore_1d(jerk)
    env = np.abs(scipy_hilbert(res))
    ch2 = normalize_window_zscore_1d(env)
    stacked = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32, copy=False)
    return np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


class SignalPreprocessor:
    """
    Leak-free 1D time-domain preprocessor producing `(B, C, L)` tensors for
    `detrended_rms` (`C=1`), `window_zscore` (`C=1`), `dual_channel` (`C=2`),
    or `phys3_channel` (`C=3`).
    """

    def __init__(
        self,
        target_len: int = 6144,
        resample_mode: str = "poly",
        norm_mode: str = "detrended_rms",
        cwru48k_rms_policy: str = "external_cwru12k_train_normal",
    ) -> None:
        t_len = int(target_len)
        if t_len not in SUPPORTED_TARGET_LENGTHS:
            raise ValueError(
                f"Unsupported target_len={t_len}. Expected one of {SUPPORTED_TARGET_LENGTHS}."
            )
        r_mode = str(resample_mode).strip().lower()
        if r_mode not in SUPPORTED_RESAMPLE_MODES:
            raise ValueError(
                f"Unsupported resample_mode='{resample_mode}'. "
                f"Expected one of {SUPPORTED_RESAMPLE_MODES}."
            )
        n_mode = str(norm_mode).strip().lower()
        if n_mode not in SUPPORTED_NORM_MODES:
            raise ValueError(
                f"Unsupported norm_mode='{norm_mode}'. Expected one of {SUPPORTED_NORM_MODES}."
            )
        policy = str(cwru48k_rms_policy).strip()
        if policy not in SUPPORTED_CWRU48K_RMS_POLICIES:
            raise ValueError(
                f"Unsupported cwru48k_rms_policy='{cwru48k_rms_policy}'. "
                f"Expected one of {SUPPORTED_CWRU48K_RMS_POLICIES}."
            )

        self.target_len: int = t_len
        self.resample_mode: str = r_mode
        self.norm_mode: str = n_mode
        self.cwru48k_rms_policy: str = policy

        self.rms_ref_: Optional[float] = None
        self.calibration_mode_: str = "unfitted"
        self.is_fitted_: bool = False

    @property
    def in_channels(self) -> int:
        """Return `3` for `phys3_channel`, `2` for `dual_channel`, and `1` otherwise."""
        return get_norm_mode_in_channels(self.norm_mode)

    def fit(
        self,
        train_waveforms: Sequence[np.ndarray],
        normal_indices: Optional[Sequence[int]] = None,
        external_normal_waveforms: Optional[Sequence[np.ndarray]] = None,
        external_recording_keys: Optional[Sequence[str]] = None,
        forbidden_recording_keys: Optional[Sequence[str]] = None,
        fixed_rms_ref: Optional[float] = None,
    ) -> "SignalPreprocessor":
        """Fit normalization statistics strictly from training or external reference data."""
        if self.norm_mode == "window_zscore":
            self.rms_ref_ = None
            self.calibration_mode_ = "per_window_zscore"
            self.is_fitted_ = True
            return self

        if self.norm_mode == "phys3_channel":
            self.rms_ref_ = None
            self.calibration_mode_ = "per_window_phys3_channel"
            self.is_fitted_ = True
            return self

        if fixed_rms_ref is not None:
            self.rms_ref_ = max(float(fixed_rms_ref), EPSILON_RMS)
            self.calibration_mode_ = "fixed_source_rms_ref"
            self.is_fitted_ = True
            return self

        norm_idxs = list(normal_indices) if normal_indices is not None else []
        if norm_idxs:
            ref_waves = [train_waveforms[int(i)] for i in norm_idxs]
            self.rms_ref_ = compute_healthy_rms_ref(ref_waves)
            self.calibration_mode_ = "internal_train_normal"
            self.is_fitted_ = True
            return self

        if (
            self.cwru48k_rms_policy == "external_cwru12k_train_normal"
            and external_normal_waveforms is not None
            and len(external_normal_waveforms) > 0
        ):
            ext_keys = set(external_recording_keys or ())
            forb_keys = set(forbidden_recording_keys or ())
            leaked = ext_keys & forb_keys
            if leaked:
                raise ValueError(
                    f"External RMS reference leakage detected for recording keys: {sorted(leaked)[:5]}"
                )
            self.rms_ref_ = compute_healthy_rms_ref(external_normal_waveforms)
            self.calibration_mode_ = "external_cwru12k_train_normal"
            self.is_fitted_ = True
            return self

        if self.cwru48k_rms_policy == "own_train_all_windows":
            if not train_waveforms:
                raise ValueError("train_waveforms cannot be empty for own_train_all_windows.")
            self.rms_ref_ = compute_healthy_rms_ref(train_waveforms)
            self.calibration_mode_ = "own_train_all_windows"
            self.is_fitted_ = True
            return self

        raise ValueError(
            "Unable to calibrate RMS_ref: no healthy training windows found and "
            "no valid external reference waveforms provided."
        )

    def transform_single(self, sig: np.ndarray) -> np.ndarray:
        """Transform a single 1D waveform into shape `(C, L)` (`float32`)."""
        if not self.is_fitted_:
            raise RuntimeError("SignalPreprocessor must be fitted before calling transform().")

        det = detrend_1d_numpy(sig)

        if self.norm_mode == "detrended_rms":
            assert self.rms_ref_ is not None
            scaled = det / max(float(self.rms_ref_), EPSILON_RMS)
            ch0 = resample_1d_window(scaled, self.target_len, self.resample_mode)
            return np.expand_dims(ch0, axis=0).astype(np.float32, copy=False)

        if self.norm_mode == "window_zscore":
            res = resample_1d_window(det, self.target_len, self.resample_mode)
            ch0 = normalize_window_zscore_1d(res)
            return np.expand_dims(ch0, axis=0).astype(np.float32, copy=False)

        if self.norm_mode == "phys3_channel":
            return compute_phys3_channels(
                sig, target_len=self.target_len, resample_mode=self.resample_mode
            )

        # dual_channel: [detrended_rms, window_zscore]
        assert self.rms_ref_ is not None
        scaled = det / max(float(self.rms_ref_), EPSILON_RMS)
        ch_rms = resample_1d_window(scaled, self.target_len, self.resample_mode)
        res_det = resample_1d_window(det, self.target_len, self.resample_mode)
        ch_z = normalize_window_zscore_1d(res_det)
        return np.stack([ch_rms, ch_z], axis=0).astype(np.float32, copy=False)

    def transform(self, waveforms: Sequence[np.ndarray]) -> np.ndarray:
        """Transform a sequence of 1D waveforms into `(B, C, L)` `float32` tensor."""
        if len(waveforms) == 0:
            return np.empty((0, self.in_channels, self.target_len), dtype=np.float32)
        items = [self.transform_single(w) for w in waveforms]
        return np.stack(items, axis=0).astype(np.float32, copy=False)

    def fit_transform(
        self,
        train_waveforms: Sequence[np.ndarray],
        normal_indices: Optional[Sequence[int]] = None,
        external_normal_waveforms: Optional[Sequence[np.ndarray]] = None,
        external_recording_keys: Optional[Sequence[str]] = None,
        forbidden_recording_keys: Optional[Sequence[str]] = None,
        fixed_rms_ref: Optional[float] = None,
    ) -> np.ndarray:
        """Fit on training data only and return transformed `(B_train, C, L)` array."""
        self.fit(
            train_waveforms=train_waveforms,
            normal_indices=normal_indices,
            external_normal_waveforms=external_normal_waveforms,
            external_recording_keys=external_recording_keys,
            forbidden_recording_keys=forbidden_recording_keys,
            fixed_rms_ref=fixed_rms_ref,
        )
        return self.transform(train_waveforms)


def resolve_fold_rms_preprocessor(
    target_name: str,
    records: Sequence[Any],
    waveforms: Sequence[np.ndarray],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    target_len: int = 6144,
    resample_mode: str = "poly",
    norm_mode: str = "detrended_rms",
    cwru48k_rms_policy: str = "external_cwru12k_train_normal",
    external_cwru12k_normal_waveforms: Optional[Sequence[np.ndarray]] = None,
    external_cwru12k_keys: Optional[Sequence[str]] = None,
    forbidden_cwru12k_keys: Optional[Sequence[str]] = None,
) -> SignalPreprocessor:
    """
    Create and fit a `SignalPreprocessor` strictly on `train_indices` of a LOCO/SSDA fold,
    asserting zero sample or recording leakage with `test_indices`.
    """
    tr_set = set(int(i) for i in train_indices)
    te_set = set(int(i) for i in test_indices)
    if tr_set & te_set:
        raise ValueError("Train and test index sets overlap in resolve_fold_rms_preprocessor.")

    tr_recs = {getattr(records[i], "recording_key", None) for i in tr_set} - {None}
    te_recs = {getattr(records[i], "recording_key", None) for i in te_set} - {None}
    if tr_recs & te_recs:
        raise ValueError(
            f"Recording key leakage detected between train and test: {sorted(tr_recs & te_recs)[:5]}"
        )

    tr_list = sorted(tr_set)
    train_waves = [waveforms[i] for i in tr_list]
    local_normal_indices = [
        pos
        for pos, global_idx in enumerate(tr_list)
        if _is_normal_raw_class(target_name, str(records[global_idx].raw_class))
    ]

    effective_policy = cwru48k_rms_policy
    if target_name == "CWRU_48k" and not local_normal_indices:
        if cwru48k_rms_policy == "external_cwru12k_train_normal":
            if external_cwru12k_normal_waveforms is None or len(external_cwru12k_normal_waveforms) == 0:
                raise ValueError(
                    "CWRU_48k has 0 Normal windows and cwru48k_rms_policy='external_cwru12k_train_normal' "
                    "requires external CWRU_12k training normal waveforms."
                )

    prep = SignalPreprocessor(
        target_len=target_len,
        resample_mode=resample_mode,
        norm_mode=norm_mode,
        cwru48k_rms_policy=effective_policy,
    )
    prep.fit(
        train_waveforms=train_waves,
        normal_indices=local_normal_indices,
        external_normal_waveforms=external_cwru12k_normal_waveforms,
        external_recording_keys=external_cwru12k_keys,
        forbidden_recording_keys=forbidden_cwru12k_keys,
    )
    return prep


__all__ = [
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

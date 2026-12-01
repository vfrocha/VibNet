"""
Real Execution Engine for the VibNet-1D DA, DG, and TL Experimental Matrix
(`src.vibnet.evaluation.da_dg_tl_runner`).

Reuses all methodological primitives from `da_dg_tl_protocol`, `protocols`, `metrics`,
and `balancing` to execute:
  - **DG**: `S1..S4` on physically compatible targets (`CWRU_12k`, `CWRU_48k`), blocking
    `PU` under 141 features (`V` vs `m/s^2`). Uses unified geometric `RMS_global` in
    `m/s^2` fitted strictly on source training normal recordings, frozen TabNet encoder,
    variable-space source head (no expansion), and `RandomForest`/`SVM` (`Source-Only`).
  - **DA**: `S1..S4` on `CWRU_12k`, `CWRU_48k`, and `PU` with 20% adaptation / 80% test
    by recording (respecting `CWRU_12k` Normal 2/6 exception, `CWRU_48k` external
    calibration from `CWRU_12k` adaptation normal recordings, and `PU` SHA-256 duplicate
    grouping). Adapts only the canonically expanded TabNet head with frozen encoder, plus
    `RandomForest`/`SVM` (`Target-Only 20%` and `Source + Target 20%`).
  - **TL**: `S1..S4` on `CWRU_12k`, `CWRU_48k`, `PU`, `HUST_Gearbox`, and `UOEMD` under
    strict Leave-One-Condition-Out (LOCO) with native target class vocabularies, fold-local
    training-only RMS normalization, TabNet (`Scratch`, `Fine-Tuning`, `Linear Probing`),
    and `RandomForest`/`SVM` (`Target LOCO Train`).
  - Safe atomic resume (`COMPLETED.json` sentinels) without ever overwriting existing runs.
"""

from __future__ import annotations

from collections import defaultdict
import copy
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.features.extractors_v2 import extract_advanced_features
from src.features.signalai_wrapper import extract_fusion_features
from src.vibnet.data.registry import get_dataset_spec, get_sampling_rate_hz
from src.vibnet.evaluation.balancing import trim_single_remainder_sample
from src.vibnet.evaluation.da_dg_tl_protocol import (
    DATASET_PHYSICAL_UNITS,
    IMS_PRETRAIN_MAX_WINDOWS_DEFAULT,
    MultiRoundFoldSpec,
    PRETRAIN_ONLY_SOURCES_BY_CONFIG,
    PRETRAIN_SOURCE_CONFIGS,
    SOURCE_CONFIGS,
    WindowRecord,
    assert_zero_recording_overlap,
    audit_pseudo_labels,
    build_recording_key,
    compute_hierarchical_source_balance,
    compute_nearest_centroid_pseudo_labels,
    compute_safe_lgbm_min_child_samples,
    create_da_recording_split,
    create_loco_da_fold_splits,
    create_loco_ssda_fold_splits,
    create_pu_dg_healthy_calibration_split,
    create_source_recording_split,
    evaluate_dg_predictions_by_fold_specs,
    evaluate_dg_predictions_by_loco_fold,
    evaluate_variable_space_predictions,
    extract_tabnet_latent_features,
    fit_da_rms_normalizer,
    fit_dg_rms_normalizer,
    fit_self_supervised_tabnet_pretrainer,
    fit_source_only_standard_scaler,
    generate_multiround_fold_plans,
    load_dataset_window_records,
    load_ims_stratified_cap_window_records,
    parse_window_filename,
    predict_with_variable_class_head,
    prepare_self_supervised_pretraining_inputs,
    resolve_round_schedule,
    select_feature_subset_for_ablation,
    train_eval_classical_da_dg_baseline,
    train_eval_tabnet_scratch_da_dg_baseline,
    train_variable_class_head_with_frozen_tabnet_encoder,
)
from src.vibnet.evaluation.metrics import compute_fold_metrics
from src.vibnet.evaluation.protocols import LOCOFoldSplit, iter_loco_folds
from src.vibnet.preprocessing.signal_norm import (
    EPSILON_RMS,
    compute_reference_rms,
    detrend_linear_window,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def resolve_unnormalized_dataset_root(dataset_name: str, project_root: Path = PROJECT_ROOT) -> Path:
    """
    Return the parent directory containing unnormalized physical waveforms:
      - `MFPT` uses `data/processed_tl/detrended` (78 harmonized 1-second 48.828 kHz windows).
      - All other datasets use `data/processed`.
    """
    if dataset_name == "MFPT":
        return project_root / "data" / "processed_tl" / "detrended"
    return project_root / "data" / "processed"


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + `os.replace` so resume sentinels are never partial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def is_job_completed(job_dir: Path) -> bool:
    """Return True iff the job's atomic `COMPLETED.json` sentinel exists and is valid JSON."""
    sentinel = job_dir / "COMPLETED.json"
    if not sentinel.is_file():
        return False
    try:
        data = json.loads(sentinel.read_text(encoding="utf-8"))
        return bool(data.get("status") in ("COMPLETED", "BLOCKED_INCOMPATIBLE_UNIT"))
    except Exception:
        return False


def _extract_141_features_checked(
    waveforms: Sequence[np.ndarray],
    dataset_name: str,
) -> np.ndarray:
    fs_hz = int(get_sampling_rate_hz(dataset_name))
    X = extract_fusion_features(
        X_raw=np.asarray(waveforms, dtype=np.float32),
        fs=fs_hz,
        vibnet_extractor_func=extract_advanced_features,
        pipeline_name="all",
    )
    if X.ndim != 2 or X.shape != (len(waveforms), 141):
        raise RuntimeError(
            f"Expected (N={len(waveforms)}, 141) features for '{dataset_name}', got {X.shape}"
        )
    return X


@dataclass(frozen=True)
class NativeTLRecord:
    """Window record preserving the native class vocabulary for TL and LOCO-SSDA."""

    sample_id: str
    dataset: str
    condition: str
    raw_class: str
    recording_prefix: str
    recording_key: str
    window_index: int
    recording_sha256: str = ""


def load_native_tl_dataset_records(
    dataset_name: str,
    data_root: Path,
    load_waveforms: bool = True,
    deduplicate_identical_recordings_by_sha256: bool = False,
    grouping_mode: Optional[str] = None,
) -> Tuple[List[NativeTLRecord], Optional[List[np.ndarray]]]:
    """
    Scan `<data_root>/<dataset_name>/<condition>/<raw_class>/sNNNNN_wNN.npy` preserving
    each dataset's native class vocabulary (`HUST_Gearbox`, `UOEMD`, `PU`, `CWRU_12k`, `CWRU_48k`).

    When `deduplicate_identical_recordings_by_sha256=True`, assigns identical canonical
    `recording_key` (`sha256grp_...`) to exact byte-duplicate recordings within the same
    `(condition_group, raw_class)` scope (including cross-subcondition duplicates such as
    `PU Class_27` and `HUST_Gearbox 30Hz Cond_30_0/Cond_30_1`) so they are never split
    across `D_L`, `D_U`, and `D_test`.
    """
    ds_dir = Path(data_root) / dataset_name
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"TL dataset directory not found: {ds_dir}")

    raw_items: List[Tuple[str, str, str, int, str]] = []
    files_by_recording: Dict[Tuple[str, str, str], List[Tuple[int, Path]]] = defaultdict(list)
    waveforms: Optional[List[np.ndarray]] = [] if load_waveforms else None

    for fpath in sorted(ds_dir.rglob("*.npy")):
        rel_parts = fpath.relative_to(ds_dir).parts
        if len(rel_parts) != 3:
            raise ValueError(f"Invalid directory nesting depth ({len(rel_parts)} != 3) for '{fpath}'.")
        cond_name, raw_cls, fname = rel_parts
        rec_prefix, w_idx = parse_window_filename(fname)
        sample_id = f"{dataset_name}/{cond_name}/{raw_cls}/{fname}"
        raw_items.append((cond_name, raw_cls, rec_prefix, w_idx, sample_id))
        files_by_recording[(cond_name, raw_cls, rec_prefix)].append((w_idx, fpath))
        if waveforms is not None:
            arr = np.load(fpath, allow_pickle=False)
            waveforms.append(np.asarray(arr, dtype=np.float64).reshape(-1))

    if not raw_items:
        raise ValueError(f"No .npy files found under {ds_dir}")

    def _dedup_group(cond_n: str) -> str:
        if grouping_mode:
            return resolve_tl_condition_group(dataset_name, cond_n, grouping_mode=grouping_mode)
        return cond_n

    recording_sha_map: Dict[Tuple[str, str, str], str] = {}
    sha_to_members: Dict[Tuple[str, str, str], List[Tuple[str, str]]] = defaultdict(list)
    if deduplicate_identical_recordings_by_sha256:
        for (cond_name, raw_cls, rec_prefix), w_files in sorted(files_by_recording.items()):
            hasher = hashlib.sha256()
            for w_idx_i, fp in sorted(w_files, key=lambda x: x[0]):
                hasher.update(f"w{w_idx_i:04d}:".encode("utf-8"))
                hasher.update(fp.read_bytes())
            digest = hasher.hexdigest()
            grp_lbl = _dedup_group(cond_name)
            recording_sha_map[(cond_name, raw_cls, rec_prefix)] = digest
            sha_to_members[(grp_lbl, raw_cls, digest)].append((cond_name, rec_prefix))

    records: List[NativeTLRecord] = []
    for cond_name, raw_cls, rec_prefix, w_idx, sample_id in raw_items:
        rec_sha = recording_sha_map.get((cond_name, raw_cls, rec_prefix), "")
        grp_lbl = _dedup_group(cond_name)
        dup_members = (
            sorted(set(sha_to_members.get((grp_lbl, raw_cls, rec_sha), [(cond_name, rec_prefix)])))
            if rec_sha
            else [(cond_name, rec_prefix)]
        )
        if len(dup_members) > 1:
            unique_conds_in_dup = {c for c, _ in dup_members}
            if len(unique_conds_in_dup) == 1:
                grp_suffix = "sha256grp_" + "_".join(rp for _, rp in dup_members)
                rec_key = build_recording_key(dataset_name, cond_name, raw_cls, grp_suffix)
            else:
                grp_suffix = "sha256grp_" + "_".join(f"{c}__{rp}" for c, rp in dup_members)
                rec_key = build_recording_key(dataset_name, grp_lbl, raw_cls, grp_suffix)
        else:
            rec_key = build_recording_key(dataset_name, cond_name, raw_cls, rec_prefix)
        records.append(
            NativeTLRecord(
                sample_id=sample_id,
                dataset=dataset_name,
                condition=cond_name,
                raw_class=raw_cls,
                recording_prefix=rec_prefix,
                recording_key=rec_key,
                window_index=w_idx,
                recording_sha256=rec_sha,
            )
        )

    return records, waveforms


def _is_normal_raw_class(dataset_name: str, raw_class: str) -> bool:
    if dataset_name == "IMS" and raw_class == "Class_6":
        return True
    if dataset_name == "UOC" and raw_class == "Class_35":
        return True
    norm_candidates = {
        "Class_Normal",
        "Class_Healthy",
        "Class_0",
        "Class_23",
        "Class_26",
        "Class_40",
        "Class_47",
        "Class_H",
        "Class_N",
    }
    if raw_class in norm_candidates:
        return True
    try:
        spec = get_dataset_spec(dataset_name)
        if raw_class == spec.normal_class or raw_class == f"Class_{spec.normal_class}":
            return True
    except Exception:
        pass
    return False


def resolve_tl_condition_group(
    dataset_name: str,
    condition: str,
    grouping_mode: str = "native_condition",
) -> str:
    """
    Map a native operating condition directory name to its LOCO fold group label
    according to `grouping_mode`:
      - `"native_condition"`: returns `condition` unchanged.
      - `CWRU_48k` + `"by_severity"`: maps `Load_*HP_Sev_0.007` -> `"Sev_0.007"` (3 folds).
      - `HUST_Gearbox` + `"by_speed"`: maps `Cond_20_0..Cond_40_4` -> `"20Hz".."40Hz"`
        and `Cond_L*_VS_0_40_0` -> `"VS_0_40_0"` (6 folds).
      - `HUST_Gearbox` + `"by_load"`: maps `Cond_*_k` and `Cond_Lk_VS_0_40_0` -> `"Load_k"` (5 folds).
    """
    mode = str(grouping_mode or "native_condition").strip()
    if mode == "native_condition":
        return str(condition)

    cond_str = str(condition).strip()
    if dataset_name == "CWRU_48k" and mode == "by_severity":
        m = re.search(r"(Sev_\d+\.\d+)", cond_str)
        if not m:
            raise ValueError(
                f"Cannot extract severity group from CWRU_48k condition '{cond_str}'."
            )
        return m.group(1)

    if dataset_name == "HUST_Gearbox" and mode in ("by_speed", "by_load"):
        m_const = re.fullmatch(r"Cond_(20|25|30|35|40)_([0-4])", cond_str)
        if m_const:
            speed, load = m_const.groups()
            return f"{speed}Hz" if mode == "by_speed" else f"Load_{load}"
        m_var = re.fullmatch(r"Cond_L([0-4])_VS_0_40_0", cond_str)
        if m_var:
            load = m_var.group(1)
            return "VS_0_40_0" if mode == "by_speed" else f"Load_{load}"
        raise ValueError(
            f"Unexpected HUST_Gearbox condition '{cond_str}' for grouping_mode='{mode}'."
        )

    raise ValueError(
        f"Unsupported TL LOCO grouping_mode='{mode}' for dataset '{dataset_name}'."
    )


def build_tl_loco_folds(
    records: Sequence[NativeTLRecord],
    dataset_name: str,
    grouping_mode: str = "native_condition",
) -> List[LOCOFoldSplit]:
    """
    Build deterministic LOCO folds for TL using `grouping_mode` and explicitly assert
    zero leakage of raw operating conditions and recording keys between train and test.
    """
    group_labels = [
        resolve_tl_condition_group(dataset_name, r.condition, grouping_mode=grouping_mode)
        for r in records
    ]
    folds = list(iter_loco_folds(group_labels))
    for fold in folds:
        tr_raw_conds = {records[i].condition for i in fold.train_indices}
        te_raw_conds = {records[i].condition for i in fold.test_indices}
        if tr_raw_conds & te_raw_conds:
            raise ValueError(
                f"Raw condition leakage in TL fold {fold.fold_index} ({fold.test_condition}): "
                f"{sorted(tr_raw_conds & te_raw_conds)}"
            )
        tr_recs = {records[i].recording_key for i in fold.train_indices}
        te_recs = {records[i].recording_key for i in fold.test_indices}
        if tr_recs & te_recs:
            raise ValueError(
                f"Recording leakage in TL fold {fold.fold_index} ({fold.test_condition}): "
                f"{sorted(tr_recs & te_recs)[:5]}"
            )
    return folds


def _save_split_manifest_files(manifest: Any, out_dir: Path, prefix: str) -> None:
    atomic_write_json(out_dir / f"{prefix}.json", manifest.to_dict())
    csv_path = out_dir / f"{prefix}.csv"
    fieldnames = [
        "dataset",
        "recording_key",
        "recording_prefix",
        "raw_class",
        "harmonized_class",
        "condition",
        "partition",
        "seed",
        "window_count",
    ]
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for entry in manifest.recording_entries:
            writer.writerow(entry.to_dict())
    os.replace(tmp_csv, csv_path)


def _normalize_source_self_rms(
    records: Sequence[WindowRecord],
    waveforms: Sequence[np.ndarray],
    pretrain_train_indices: Sequence[int],
    active_sources: Sequence[str],
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """
    For DA and TL source pretraining: normalize each active source domain using ONLY
    its own healthy (`Normal` / `Class_23`) training recordings (`pretrain_train`),
    preserving linear `detrend` and zero validation leakage.
    """
    train_set = set(int(i) for i in pretrain_train_indices)
    rms_by_source: Dict[str, float] = {}
    for s_name in active_sources:
        norm_waves = []
        for idx in sorted(train_set):
            r = records[idx]
            if r.dataset == s_name and (
                r.harmonized_class == "Normal" or _is_normal_raw_class(s_name, r.raw_class)
            ):
                norm_waves.append(
                    np.asarray(detrend_linear_window(waveforms[idx]), dtype=np.float64)
                )
        if not norm_waves:
            raise ValueError(f"Source '{s_name}' has 0 healthy windows in training split.")
        rms_by_source[s_name] = float(compute_reference_rms(norm_waves))

    out: List[np.ndarray] = []
    for idx, r in enumerate(records):
        denom = max(rms_by_source[r.dataset], EPSILON_RMS)
        arr = np.asarray(detrend_linear_window(waveforms[idx]), dtype=np.float64)
        out.append((arr / denom).astype(np.float32))
    return out, rms_by_source


class MatrixExecutionContext:
    """
    In-memory cache for raw waveforms and extracted fold/source bundles during a single
    matrix process, preventing redundant feature extraction across seeds/targets while
    never sharing statistics across domains or partitions.
    """

    def __init__(
        self,
        run_dir: Path,
        config: Dict[str, Any],
        project_root: Path = PROJECT_ROOT,
        pretrainer_cache_dir: Optional[Path] = None,
        pretrain_seed: Optional[int] = None,
    ):
        self.run_dir = run_dir
        self.config = config
        self.project_root = project_root
        self.pretrain_seed: Optional[int] = int(pretrain_seed) if pretrain_seed is not None else None
        if pretrainer_cache_dir is not None:
            self.pretrainer_cache_dir: Optional[Path] = Path(pretrainer_cache_dir).expanduser().resolve()
        else:
            cfg_cache = (
                config.get("protocols", {})
                .get("SSDA", {})
                .get("pretrainer_cache_dir")
            )
            if cfg_cache:
                p_cfg = Path(str(cfg_cache)).expanduser()
                self.pretrainer_cache_dir = (
                    p_cfg.resolve() if p_cfg.is_absolute() else (project_root / p_cfg).resolve()
                )
            else:
                self.pretrainer_cache_dir = None
        self.hp = dict(config.get("models", {}).get("tabnet_hyperparameters", {}))
        self._raw_harmonized_cache: Dict[str, Tuple[List[WindowRecord], List[np.ndarray]]] = {}
        self._ims_capped_cache: Dict[Tuple[int, int], Tuple[List[WindowRecord], List[np.ndarray]]] = {}
        self._raw_native_tl_cache: Dict[str, Tuple[List[NativeTLRecord], List[np.ndarray]]] = {}
        self._raw_native_ssda_cache: Dict[Tuple[str, str], Tuple[List[NativeTLRecord], List[np.ndarray]]] = {}
        self._tl_fold_feature_cache: Dict[Tuple[str, str, str, int, str], Dict[str, Any]] = {}
        self._loco_da_fold_feature_cache: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
        self._ssda_fold_feature_cache: Dict[Tuple[str, str, str, int, int, str], Dict[str, Any]] = {}
        self._source_bundle_cache: Dict[Tuple[str, str, str, int, int], Dict[str, Any]] = {}
        self._source_features_141_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self._loaded_pretrainer_cache: Dict[Tuple[str, str, int], Tuple[Any, str]] = {}

    def get_harmonized_dataset(self, dataset_name: str) -> Tuple[List[WindowRecord], List[np.ndarray]]:
        if dataset_name not in self._raw_harmonized_cache:
            root = resolve_unnormalized_dataset_root(dataset_name, self.project_root)
            recs, waves = load_dataset_window_records(
                dataset_name=dataset_name,
                data_root=root,
                load_waveforms=True,
                deduplicate_identical_recordings_by_sha256=True,
            )
            assert waves is not None
            self._raw_harmonized_cache[dataset_name] = (recs, waves)
        return self._raw_harmonized_cache[dataset_name]

    def get_source_dataset_for_pretraining(
        self,
        dataset_name: str,
        seed: int,
        ims_max_windows: int = IMS_PRETRAIN_MAX_WINDOWS_DEFAULT,
    ) -> Tuple[List[WindowRecord], List[np.ndarray]]:
        if dataset_name == "IMS":
            cache_key = (int(seed), int(ims_max_windows))
            if cache_key not in self._ims_capped_cache:
                root = resolve_unnormalized_dataset_root("IMS", self.project_root)
                recs, waves = load_ims_stratified_cap_window_records(
                    data_root=root,
                    seed=int(seed),
                    max_windows=int(ims_max_windows),
                    load_waveforms=True,
                )
                assert waves is not None
                self._ims_capped_cache[cache_key] = (recs, waves)
            return self._ims_capped_cache[cache_key]
        return self.get_harmonized_dataset(dataset_name)

    def get_native_tl_dataset(self, dataset_name: str) -> Tuple[List[NativeTLRecord], List[np.ndarray]]:
        if dataset_name not in self._raw_native_tl_cache:
            root = resolve_unnormalized_dataset_root(dataset_name, self.project_root)
            recs, waves = load_native_tl_dataset_records(
                dataset_name=dataset_name,
                data_root=root,
                load_waveforms=True,
            )
            assert waves is not None
            self._raw_native_tl_cache[dataset_name] = (recs, waves)
        return self._raw_native_tl_cache[dataset_name]

    def get_native_ssda_dataset(
        self,
        dataset_name: str,
        grouping_mode: Optional[str] = None,
    ) -> Tuple[List[NativeTLRecord], List[np.ndarray]]:
        """
        Load native-vocabulary dataset with mandatory SHA-256 duplicate grouping
        within `(condition_group, raw_class)` (e.g. PU Class_27 and HUST_Gearbox 30Hz).
        """
        cache_key = (str(dataset_name), str(grouping_mode or ""))
        if cache_key not in self._raw_native_ssda_cache:
            root = resolve_unnormalized_dataset_root(dataset_name, self.project_root)
            recs, waves = load_native_tl_dataset_records(
                dataset_name=dataset_name,
                data_root=root,
                load_waveforms=True,
                deduplicate_identical_recordings_by_sha256=True,
                grouping_mode=grouping_mode,
            )
            assert waves is not None
            self._raw_native_ssda_cache[cache_key] = (recs, waves)
        return self._raw_native_ssda_cache[cache_key]

    def _resolve_pretrainer_candidate_dirs(self) -> List[Path]:
        candidate_dirs: List[Path] = [self.run_dir / "shared_pretrainers"]
        if self.pretrainer_cache_dir is not None:
            candidate_dirs.append(self.pretrainer_cache_dir)
            candidate_dirs.append(self.pretrainer_cache_dir / "shared_pretrainers")
        return candidate_dirs

    def _find_cached_pretrainer_and_scaler(
        self,
        norm_family: str,
        feature_mode: str,
        source_config_id: str,
        pretrain_seed: int,
    ) -> Tuple[Optional[Path], Optional[Path]]:
        dir_tag = (
            f"{norm_family}_{source_config_id}_seed{int(pretrain_seed)}"
            if feature_mode == "full_141"
            else f"{norm_family}_{feature_mode}_{source_config_id}_seed{int(pretrain_seed)}"
        )
        zip_name = f"tabnet_pretrainer_{source_config_id}_seed{int(pretrain_seed)}.zip"
        scaler_name = f"scaler_{source_config_id}_seed{int(pretrain_seed)}.npz"
        for base_dir in self._resolve_pretrainer_candidate_dirs():
            cand_zip = base_dir / dir_tag / zip_name
            if cand_zip.is_file():
                cand_scaler = base_dir / dir_tag / scaler_name
                return cand_zip, (cand_scaler if cand_scaler.is_file() else None)
        return None, None

    def get_or_load_pretrained_encoder(
        self,
        source_config_id: str,
        seed: int,
        feature_mode: str = "full_141",
        pretrain_seed: Optional[int] = None,
    ) -> Tuple[Any, str]:
        """
        Load a cached `TabNetPretrainer` `.zip` from `run_dir/shared_pretrainers/` or
        `self.pretrainer_cache_dir` (e.g., `run_s5_all6_unified_loco/shared_pretrainers`)
        when compatible (`input_dim == 141` for `full_141`), avoiding redundant pretraining.
        Uses `pretrain_seed` (or `self.pretrain_seed`) when fixed across rounds, falling
        back to `get_or_build_source_bundle("TL", ...)` on `eff_pt_seed` if absent.
        """
        eff_pt_seed = (
            int(pretrain_seed)
            if pretrain_seed is not None
            else (int(self.pretrain_seed) if self.pretrain_seed is not None else int(seed))
        )
        cache_key = (feature_mode, source_config_id, eff_pt_seed)
        if cache_key in self._loaded_pretrainer_cache:
            return self._loaded_pretrainer_cache[cache_key]

        expected_dim = 141 if feature_mode == "full_141" else 126
        cand_zip, _ = self._find_cached_pretrainer_and_scaler(
            norm_family="SELF_RMS_TRAIN",
            feature_mode=feature_mode,
            source_config_id=source_config_id,
            pretrain_seed=eff_pt_seed,
        )
        if cand_zip is not None:
            from pytorch_tabnet.pretraining import TabNetPretrainer

            pt = TabNetPretrainer()
            pt.load_model(str(cand_zip))
            actual_dim = int(getattr(pt.network, "input_dim", expected_dim))
            if actual_dim != expected_dim:
                raise ValueError(
                    f"Cached pretrainer '{cand_zip}' has input_dim={actual_dim}, "
                    f"expected {expected_dim}."
                )
            self._loaded_pretrainer_cache[cache_key] = (pt, str(cand_zip))
            return self._loaded_pretrainer_cache[cache_key]

        bundle = self.get_or_build_source_bundle(
            "TL",
            source_config_id,
            int(seed),
            feature_mode=feature_mode,
            pretrain_seed=eff_pt_seed,
        )
        res = (bundle["pretrainer"], str(bundle["shared_pretrainer_zip"]))
        self._loaded_pretrainer_cache[cache_key] = res
        return res

    def get_or_build_source_bundle(
        self,
        protocol: str,
        source_config_id: str,
        seed: int,
        feature_mode: str = "full_141",
        pretrain_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Build (or return cached) leak-free source split, RMS normalizer, features
        (`141` for `full_141` or `126` for `invariant_126`), StandardScaler, pretrained
        TabNetPretrainer, and (for DG/DA) frozen-encoder source head.
        - Reuses cached `tabnet_pretrainer_<sc>_seed<pretrain_seed>.zip` and `scaler_*.npz`
          when available in `run_dir/shared_pretrainers/` or `self.pretrainer_cache_dir`,
          allowing multiple evaluation rounds (`seed` = `round_seed`) to share one fixed
          pretrained encoder (`pretrain_seed`).
        """
        eff_pt_seed = (
            int(pretrain_seed)
            if pretrain_seed is not None
            else (int(self.pretrain_seed) if self.pretrain_seed is not None else int(seed))
        )
        head_seed = eff_pt_seed if protocol == "TL" else int(seed)

        dg_source_norm_mode = str(
            self.config.get("protocols", {})
            .get("DG", {})
            .get("dg_source_normalization_mode", "per_source_rms")
        )
        if protocol == "DG" and dg_source_norm_mode == "global_rms" and feature_mode == "full_141":
            norm_family = "DG_GLOBAL_MS2"
        else:
            norm_family = "SELF_RMS_TRAIN"

        cache_key = (norm_family, feature_mode, source_config_id, eff_pt_seed, head_seed)
        if cache_key in self._source_bundle_cache:
            bundle = self._source_bundle_cache[cache_key]
            if protocol in ("DG", "DA") and "source_head_ckpt" not in bundle:
                self._fit_source_head_into_bundle(bundle, source_config_id, head_seed)
            return bundle

        feat_cache_key = (norm_family, source_config_id, eff_pt_seed)
        if feat_cache_key in self._source_features_141_cache:
            feat_pack = self._source_features_141_cache[feat_cache_key]
            active_sources = feat_pack["active_sources"]
            supervised_sources = feat_pack["supervised_sources"]
            source_records = feat_pack["source_records"]
            src_partitions = feat_pack["src_partitions"]
            src_manifest = feat_pack["src_manifest"]
            X_source_141 = feat_pack["X_source_141"]
            dg_norm = feat_pack["dg_norm"]
            source_self_rms = feat_pack["source_self_rms"]
        else:
            supervised_sources = SOURCE_CONFIGS[source_config_id]
            active_sources = PRETRAIN_SOURCE_CONFIGS.get(
                source_config_id, supervised_sources
            )
            sc_cfg = (
                self.config.get("source_configurations", {}).get(source_config_id, {})
                if isinstance(self.config.get("source_configurations"), dict)
                else {}
            )
            ims_cap = int(
                sc_cfg.get("ims_pretrain_max_windows", IMS_PRETRAIN_MAX_WINDOWS_DEFAULT)
            )
            source_records = []
            source_waveforms: List[np.ndarray] = []
            for s_name in active_sources:
                recs, waves = self.get_source_dataset_for_pretraining(
                    s_name, seed=eff_pt_seed, ims_max_windows=ims_cap
                )
                source_records.extend(recs)
                source_waveforms.extend(waves)

            src_partitions, src_manifest = create_source_recording_split(
                records=source_records,
                seed=eff_pt_seed,
                val_fraction=0.20,
                source_config_id=source_config_id,
                include_additional_unsupervised_for_pretraining=True,
            )
            pretrain_idxs = list(src_partitions["pretrain_train"])

            # Always fit leak-free DGRMSNormalizer strictly from the supervised bearing
            # sources (`UORED`, `HUST`, `MFPT`), never including `Mechanical_Gear` (in Volts)
            # or pretrain-only sources in the physical m/s^2 target reference.
            sup_set = set(supervised_sources)
            source_normal_train_windows: Dict[str, List[np.ndarray]] = {
                s: [] for s in supervised_sources
            }
            for idx in pretrain_idxs:
                rec = source_records[idx]
                if rec.dataset in sup_set and (
                    rec.harmonized_class == "Normal"
                    or _is_normal_raw_class(rec.dataset, rec.raw_class)
                ):
                    source_normal_train_windows[rec.dataset].append(source_waveforms[idx])
            source_units = {s: DATASET_PHYSICAL_UNITS[s] for s in supervised_sources}
            dg_norm = fit_dg_rms_normalizer(
                source_normal_windows=source_normal_train_windows,
                source_units=source_units,
                aggregation_mode="geometric_mean_ms2",
                apply_detrend=True,
            )

            X_source_141 = np.zeros((len(source_records), 141), dtype=np.float32)
            source_self_rms: Dict[str, float] = {}

            if norm_family == "DG_GLOBAL_MS2" and set(active_sources) == sup_set:
                for s_name in active_sources:
                    ds_indices = [i for i, r in enumerate(source_records) if r.dataset == s_name]
                    ds_norm_waves = dg_norm.transform_source_windows(
                        source_name=s_name,
                        windows=[source_waveforms[i] for i in ds_indices],
                        feature_mode="full_141",
                        source_norm_mode="global_rms",
                    )
                    X_source_141[ds_indices] = _extract_141_features_checked(ds_norm_waves, s_name)
            else:
                norm_waves_all, source_self_rms = _normalize_source_self_rms(
                    records=source_records,
                    waveforms=source_waveforms,
                    pretrain_train_indices=pretrain_idxs,
                    active_sources=active_sources,
                )
                for s_name in active_sources:
                    ds_indices = [i for i, r in enumerate(source_records) if r.dataset == s_name]
                    X_source_141[ds_indices] = _extract_141_features_checked(
                        [norm_waves_all[i] for i in ds_indices], s_name
                    )

            self._source_features_141_cache[feat_cache_key] = {
                "active_sources": active_sources,
                "supervised_sources": supervised_sources,
                "source_records": source_records,
                "src_partitions": src_partitions,
                "src_manifest": src_manifest,
                "X_source_141": X_source_141,
                "dg_norm": dg_norm,
                "source_self_rms": source_self_rms,
            }

        pretrain_idxs = list(src_partitions["pretrain_train"])
        sup_train_idxs = list(src_partitions["source_train"])
        sup_val_idxs = list(src_partitions["source_val"])

        X_source_selected = select_feature_subset_for_ablation(X_source_141, mode=feature_mode)
        input_dim = int(X_source_selected.shape[1])

        cand_zip, cand_scaler = self._find_cached_pretrainer_and_scaler(
            norm_family=norm_family,
            feature_mode=feature_mode,
            source_config_id=source_config_id,
            pretrain_seed=eff_pt_seed,
        )

        if cand_zip is not None and cand_scaler is not None:
            from pytorch_tabnet.pretraining import TabNetPretrainer

            pretrainer = TabNetPretrainer()
            pretrainer.load_model(str(cand_zip))
            actual_dim = int(getattr(pretrainer.network, "input_dim", input_dim))
            if actual_dim != input_dim:
                raise ValueError(
                    f"Cached pretrainer '{cand_zip}' has input_dim={actual_dim}, expected {input_dim}."
                )
            sc_npz = np.load(cand_scaler)
            scaler = StandardScaler()
            scaler.mean_ = np.asarray(sc_npz["mean"], dtype=np.float64)
            scaler.scale_ = np.asarray(sc_npz["scale"], dtype=np.float64)
            scaler.var_ = np.asarray(sc_npz["var"], dtype=np.float64)
            scaler.n_samples_seen_ = int(np.asarray(sc_npz["n_samples_seen"]).reshape(-1)[0])
            scaler.n_features_in_ = int(scaler.mean_.shape[0])
            X_sup_val_scaled = scaler.transform(X_source_selected[sup_val_idxs]).astype(np.float32)
            X_sup_train_scaled = scaler.transform(X_source_selected[sup_train_idxs]).astype(np.float32)
            shared_zip_path = str(cand_zip)
            pretrain_audit = {
                "cached_pretrainer_reused": True,
                "pretrainer_zip": shared_zip_path,
                "scaler_npz": str(cand_scaler),
                "pretrain_seed": eff_pt_seed,
                "input_dim": input_dim,
            }
        else:
            scaler, _, X_sup_val_scaled, _ = fit_source_only_standard_scaler(
                X_source_train=X_source_selected[pretrain_idxs],
                X_source_val=X_source_selected[sup_val_idxs],
            )
            assert X_sup_val_scaled is not None
            X_sup_train_scaled = scaler.transform(X_source_selected[sup_train_idxs]).astype(np.float32)

            pretrain_inputs = prepare_self_supervised_pretraining_inputs(
                records=source_records,
                partitions=src_partitions,
                X_all_141=X_source_141,
                source_config_id=source_config_id,
                feature_mode=feature_mode,
                scaler=scaler,
            )
            pretrainer, pretrain_audit = fit_self_supervised_tabnet_pretrainer(
                pretrain_inputs=pretrain_inputs,
                seed=eff_pt_seed,
                max_epochs=int(self.hp.get("pretrain_epochs", 30)),
                batch_size=int(self.hp.get("batch_size", 64)),
                pretraining_ratio=0.5,
                tabnet_params=self.hp,
            )

            # Save shared pretrainer checkpoint safely inside run_dir/shared_pretrainers/
            dir_tag = (
                f"{norm_family}_{source_config_id}_seed{eff_pt_seed}"
                if feature_mode == "full_141"
                else f"{norm_family}_{feature_mode}_{source_config_id}_seed{eff_pt_seed}"
            )
            shared_dir = self.run_dir / "shared_pretrainers" / dir_tag
            shared_dir.mkdir(parents=True, exist_ok=True)
            pt_path = shared_dir / f"tabnet_pretrainer_{source_config_id}_seed{eff_pt_seed}"
            if not Path(str(pt_path) + ".zip").is_file():
                pretrainer.save_model(str(pt_path))
            scaler_path = shared_dir / f"scaler_{source_config_id}_seed{eff_pt_seed}.npz"
            if not scaler_path.is_file():
                np.savez(
                    scaler_path,
                    mean=scaler.mean_,
                    scale=scaler.scale_,
                    var=scaler.var_,
                    n_samples_seen=np.asarray([scaler.n_samples_seen_], dtype=np.int64),
                )
            shared_zip_path = str(pt_path) + ".zip"

        bundle: Dict[str, Any] = {
            "norm_family": norm_family,
            "dg_source_norm_mode": dg_source_norm_mode,
            "feature_mode": feature_mode,
            "input_dim": input_dim,
            "source_config_id": source_config_id,
            "active_sources": active_sources,
            "seed": head_seed,
            "pretrain_seed": eff_pt_seed,
            "source_records": source_records,
            "src_partitions": src_partitions,
            "src_manifest": src_manifest,
            "dg_norm": dg_norm,
            "source_self_rms": source_self_rms,
            "X_source_141": X_source_141,
            "X_source_selected": X_source_selected,
            "scaler": scaler,
            "X_sup_train_scaled": X_sup_train_scaled,
            "X_sup_val_scaled": X_sup_val_scaled,
            "pretrainer": pretrainer,
            "pretrain_audit": pretrain_audit,
            "shared_pretrainer_zip": shared_zip_path,
        }
        if protocol in ("DG", "DA"):
            self._fit_source_head_into_bundle(bundle, source_config_id, head_seed)
        self._source_bundle_cache[cache_key] = bundle
        return bundle

    def _fit_source_head_into_bundle(
        self,
        bundle: Dict[str, Any],
        source_config_id: str,
        seed: int,
    ) -> None:
        source_records = bundle["source_records"]
        sup_train_idxs = list(bundle["src_partitions"]["source_train"])
        sup_val_idxs = list(bundle["src_partitions"]["source_val"])
        y_sup_train = [str(source_records[i].harmonized_class) for i in sup_train_idxs]
        ds_sup_train = [source_records[i].dataset for i in sup_train_idxs]
        y_sup_val = [str(source_records[i].harmonized_class) for i in sup_val_idxs]

        balance_mode = str(
            self.config.get("source_balancing", {}).get(
                "default_mode", "hierarchical_class_equalized"
            )
        )
        bal_res = compute_hierarchical_source_balance(
            datasets=ds_sup_train,
            class_ids=y_sup_train,
            mode=balance_mode,
            seed=int(seed),
            partition_name="source_train",
        )
        head_ckpt = train_variable_class_head_with_frozen_tabnet_encoder(
            pretrained_tabnet=bundle["pretrainer"],
            X_train_scaled=bundle["X_sup_train_scaled"],
            y_train=y_sup_train,
            X_val_scaled=bundle["X_sup_val_scaled"],
            y_val=y_sup_val,
            seed=int(seed),
            sample_weights=bal_res.sample_weights,
            source_config_id=source_config_id,
            max_epochs=int(self.hp.get("head_max_epochs", 40)),
            patience=int(self.hp.get("head_patience", 10)),
            batch_size=int(self.hp.get("batch_size", 64)),
            lr=float(self.hp.get("lr_head_source", 0.01)),
        )
        val_pred_ids, val_probs, _ = predict_with_variable_class_head(
            pretrained_tabnet=bundle["pretrainer"],
            head_checkpoint=head_ckpt,
            X_test_scaled=bundle["X_sup_val_scaled"],
        )
        source_val_metrics = evaluate_variable_space_predictions(
            y_true=y_sup_val,
            y_pred=val_pred_ids,
            head_class_names=head_ckpt.class_names,
            y_proba=val_probs,
        )
        bundle["balance_mode"] = balance_mode
        bundle["y_sup_train"] = y_sup_train
        bundle["y_sup_val"] = y_sup_val
        bundle["bal_res"] = bal_res
        bundle["source_head_ckpt"] = head_ckpt
        bundle["source_val_metrics"] = source_val_metrics

    def get_or_extract_tl_fold_features(
        self,
        target_dataset: str,
        fold_index: int,
        fold_train_indices: Sequence[int],
        fold_test_indices: Sequence[int],
        grouping_mode: str = "native_condition",
        fold_strategy: str = "coupled_loco",
        fold_split_signature: str = "",
    ) -> Dict[str, Any]:
        """
        Compute fold-local RMS_ref strictly from healthy windows in the LOCO training
        conditions (or CWRU_12k Class_0 for CWRU_48k), normalize train & test windows
        with that exact RMS_ref + detrend, and extract 141 features (cached per target,
        grouping_mode, fold_strategy, fold & split_signature).
        """
        key = (
            target_dataset,
            str(grouping_mode),
            str(fold_strategy),
            int(fold_index),
            str(fold_split_signature),
        )
        if key in self._tl_fold_feature_cache:
            return self._tl_fold_feature_cache[key]

        recs, waves = self.get_native_tl_dataset(target_dataset)
        norm_train_waves: List[np.ndarray] = []
        for idx in fold_train_indices:
            if _is_normal_raw_class(target_dataset, recs[idx].raw_class):
                norm_train_waves.append(
                    np.asarray(detrend_linear_window(waves[idx]), dtype=np.float64)
                )

        if norm_train_waves:
            rms_ref = float(compute_reference_rms(norm_train_waves))
            rms_mode = "target_loco_train_conditions_normal"
        elif target_dataset == "CWRU_48k":
            ref_recs, ref_waves = self.get_native_tl_dataset("CWRU_12k")
            ref_norm_waves = [
                np.asarray(detrend_linear_window(ref_waves[i]), dtype=np.float64)
                for i, r in enumerate(ref_recs)
                if _is_normal_raw_class("CWRU_12k", r.raw_class)
            ]
            rms_ref = float(compute_reference_rms(ref_norm_waves))
            rms_mode = "external_cwru12k_normal_reference"
        else:
            raise ValueError(
                f"TL target '{target_dataset}' fold {fold_index} has 0 healthy windows in training conditions."
            )

        denom = max(rms_ref, EPSILON_RMS)
        train_norm = [
            (np.asarray(detrend_linear_window(waves[i]), dtype=np.float64) / denom).astype(np.float32)
            for i in fold_train_indices
        ]
        test_norm = [
            (np.asarray(detrend_linear_window(waves[i]), dtype=np.float64) / denom).astype(np.float32)
            for i in fold_test_indices
        ]
        X_tr = _extract_141_features_checked(train_norm, target_dataset)
        X_te = _extract_141_features_checked(test_norm, target_dataset)

        payload = {
            "X_train_raw": X_tr,
            "X_test_raw": X_te,
            "rms_ref": rms_ref,
            "rms_mode": rms_mode,
        }
        self._tl_fold_feature_cache[key] = payload
        return payload

    def get_or_extract_ssda_fold_features(
        self,
        target_dataset: str,
        fold_index: int,
        labeled_indices: Sequence[int],
        unlabeled_indices: Sequence[int],
        test_indices: Sequence[int],
        grouping_mode: str,
        seed: int,
        fold_strategy: str = "coupled_loco",
        fold_split_signature: str = "",
    ) -> Dict[str, Any]:
        """
        Compute leak-free SSDA fold RMS normalization and extract 141 physical features:
          - `RMS_ref` is estimated STRICTLY from Normal windows present in `labeled_indices`
            ($D_L$, the 10% labeled subset) — never touching $D_U$ or $D_{test}$.
          - Exception: `CWRU_48k` (has no Normal class) uses external `CWRU_12k` Normal
            recordings (`external_cwru12k_normal_reference`) without touching `CWRU_48k` $D_U$/$D_{test}$.
          - Applies `detrend_linear_window` + `/ max(rms_ref, EPSILON_RMS)` identically to
            $D_L$, $D_U$, and $D_{test}$, caching by `(target_dataset, grouping_mode, fold_strategy, seed, fold_index, fold_split_signature)`.
        """
        key = (
            target_dataset,
            str(grouping_mode),
            str(fold_strategy),
            int(seed),
            int(fold_index),
            str(fold_split_signature),
        )
        if key in self._ssda_fold_feature_cache:
            return self._ssda_fold_feature_cache[key]

        recs, waves = self.get_native_ssda_dataset(
            target_dataset, grouping_mode=grouping_mode
        )

        # Anti-leakage guard: RMS_ref normal candidates may ONLY come from labeled_indices
        norm_dl_waves: List[np.ndarray] = []
        norm_dl_rec_keys: List[str] = []
        for idx in labeled_indices:
            if _is_normal_raw_class(target_dataset, recs[idx].raw_class):
                norm_dl_waves.append(
                    np.asarray(detrend_linear_window(waves[idx]), dtype=np.float64)
                )
                norm_dl_rec_keys.append(recs[idx].recording_key)

        if norm_dl_waves:
            rms_ref = float(compute_reference_rms(norm_dl_waves))
            rms_mode = "fold_labeled_10pct_normal_only"
            n_rms_wins = len(norm_dl_waves)
            rms_rec_keys = sorted(set(norm_dl_rec_keys))
        elif target_dataset == "CWRU_48k":
            ref_recs, ref_waves = self.get_native_tl_dataset("CWRU_12k")
            ref_norm_waves: List[np.ndarray] = []
            ref_rec_keys: List[str] = []
            for i, r in enumerate(ref_recs):
                if _is_normal_raw_class("CWRU_12k", r.raw_class):
                    ref_norm_waves.append(
                        np.asarray(detrend_linear_window(ref_waves[i]), dtype=np.float64)
                    )
                    ref_rec_keys.append(r.recording_key)
            rms_ref = float(compute_reference_rms(ref_norm_waves))
            rms_mode = "external_cwru12k_normal_reference"
            n_rms_wins = len(ref_norm_waves)
            rms_rec_keys = sorted(set(ref_rec_keys))
        else:
            raise ValueError(
                f"SSDA target '{target_dataset}' fold {fold_index} has 0 Normal windows in D_L (10%)."
            )

        denom = max(rms_ref, EPSILON_RMS)
        l_norm = [
            (np.asarray(detrend_linear_window(waves[i]), dtype=np.float64) / denom).astype(np.float32)
            for i in labeled_indices
        ]
        u_norm = [
            (np.asarray(detrend_linear_window(waves[i]), dtype=np.float64) / denom).astype(np.float32)
            for i in unlabeled_indices
        ]
        te_norm = [
            (np.asarray(detrend_linear_window(waves[i]), dtype=np.float64) / denom).astype(np.float32)
            for i in test_indices
        ]

        X_L_raw = _extract_141_features_checked(l_norm, target_dataset)
        X_U_raw = (
            _extract_141_features_checked(u_norm, target_dataset)
            if u_norm
            else np.empty((0, 141), dtype=np.float32)
        )
        X_te_raw = _extract_141_features_checked(te_norm, target_dataset)

        payload = {
            "X_L_raw": X_L_raw,
            "X_U_raw": X_U_raw,
            "X_test_raw": X_te_raw,
            "rms_ref": rms_ref,
            "rms_mode": rms_mode,
            "n_rms_normal_windows": int(n_rms_wins),
            "rms_reference_recording_keys": rms_rec_keys,
        }
        self._ssda_fold_feature_cache[key] = payload
        return payload


# =============================================================================
# 1. DG JOB EXECUTOR (TABNET + RF + SVM)
# =============================================================================


def _resolve_job_round_specs(
    target_dataset: str,
    records: Sequence[Any],
    cond_groups: Sequence[str],
    fold_strategy: str,
    round_idx: int,
    total_rounds: int,
    schedule_seed: int,
    label_attr: str = "raw_class",
) -> Tuple[Any, Tuple[MultiRoundFoldSpec, ...]]:
    eff_total = max(int(total_rounds), int(round_idx) + 1)
    n_groups = len(set(str(g) for g in cond_groups))
    round_meta = resolve_round_schedule(
        target_dataset=target_dataset,
        round_mode="explicit",
        explicit_rounds=eff_total,
        n_folds_override=n_groups,
    )
    schedule = generate_multiround_fold_plans(
        records=records,
        n_rounds=eff_total,
        strategy=str(fold_strategy),
        round_seeds=round_meta["round_seeds"],
        condition_group_labels=cond_groups,
        label_attr=label_attr,
        schedule_seed=int(schedule_seed),
        dataset_name=target_dataset,
    )
    return schedule, schedule.rounds[int(round_idx)]


def execute_dg_job(
    ctx: MatrixExecutionContext,
    source_config_id: str,
    target_dataset: str,
    seed: int,
    job_dir: Path,
    include_classical: bool = True,
    feature_mode: str = "full_141",
    round_idx: int = 0,
    total_rounds: int = 1,
    fold_strategy: str = "per_class_permuted",
    pretrain_seed: Optional[int] = None,
    schedule_seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    job_dir.mkdir(parents=True, exist_ok=True)
    target_unit = DATASET_PHYSICAL_UNITS.get(target_dataset, "unknown")
    feature_dim = 141 if feature_mode == "full_141" else 126

    dg_cfg = ctx.config.get("protocols", {}).get("DG", {})
    dg_calib_map = dict(dg_cfg.get("dg_target_calibration_mode_by_target", {}))
    target_calib_mode = str(dg_calib_map.get(target_dataset, "source_global_rms_ms2"))
    pu_calib_k = int(dg_cfg.get("pu_healthy_calibration_recordings_per_condition", 2))
    dg_loco_grouping = str(
        dg_cfg.get("target_loco_grouping", {}).get(
            target_dataset,
            "by_severity" if target_dataset == "CWRU_48k" else "native_condition",
        )
    )

    is_volts_target = target_unit.lower() in ("v", "volt", "volts", "voltage")

    # Enforce physical unit block for Volts target (PU) ONLY when feature_mode == "full_141"
    # AND healthy_baseline_subset_rms calibration is NOT enabled for that target.
    if (
        feature_mode == "full_141"
        and is_volts_target
        and target_calib_mode != "healthy_baseline_subset_rms"
    ):
        blocked_payload = {
            "status": "BLOCKED_INCOMPATIBLE_UNIT",
            "protocol": "DG",
            "feature_mode": feature_mode,
            "source_config": source_config_id,
            "target": target_dataset,
            "seed": int(seed),
            "feature_dimension": feature_dim,
            "reason": (
                f"Target '{target_dataset}' has physical unit '{target_unit}' (Volts), "
                "which is incompatible with source RMS_global in m/s^2 without a verified "
                "sensor sensitivity calibration factor or healthy_baseline_subset_rms."
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(job_dir / "COMPLETED.json", blocked_payload)
        return blocked_payload

    bundle = ctx.get_or_build_source_bundle(
        "DG",
        source_config_id,
        int(seed),
        feature_mode=feature_mode,
        pretrain_seed=pretrain_seed,
    )
    dg_norm = bundle["dg_norm"]
    head_ckpt = bundle["source_head_ckpt"]
    pretrainer = bundle["pretrainer"]
    scaler = bundle["scaler"]
    dg_source_norm_mode = bundle["dg_source_norm_mode"]

    # Snapshot scaler mean/scale to assert it stays 100% source_train-only
    scaler_mean_before = scaler.mean_.copy()
    scaler_scale_before = scaler.scale_.copy()

    tgt_recs_all, tgt_waves_all = ctx.get_harmonized_dataset(target_dataset)
    pu_calib_metadata: Optional[Dict[str, Any]] = None

    if (
        feature_mode == "full_141"
        and is_volts_target
        and target_calib_mode == "healthy_baseline_subset_rms"
    ):
        calib_res = create_pu_dg_healthy_calibration_split(
            records=tgt_recs_all,
            waveforms=tgt_waves_all,
            seed=int(seed),
            recordings_per_condition=pu_calib_k,
            apply_detrend=True,
        )
        # Mandatory protocol assertions
        assert all(
            tgt_recs_all[i].harmonized_class == "Normal"
            for i in calib_res.calibration_indices
        ), "Non-Normal sample in PU DG healthy calibration subset!"
        assert set(calib_res.calibration_recording_keys).isdisjoint(
            set(calib_res.test_recording_keys)
        ), "PU DG calibration recording key leaked into test set!"

        tgt_recs = [tgt_recs_all[i] for i in calib_res.test_indices]
        tgt_waves = [tgt_waves_all[i] for i in calib_res.test_indices]
        tgt_norm_waves = dg_norm.transform_target_windows(
            windows=tgt_waves,
            target_dataset=target_dataset,
            feature_mode=feature_mode,
            target_calibration_rms_ref=calib_res.rms_ref_pu,
        )
        pu_calib_metadata = {
            "dg_target_calibration_mode": "healthy_baseline_subset_rms",
            "recordings_per_condition": int(calib_res.recordings_per_condition),
            "n_calibration_recordings": len(calib_res.calibration_recording_keys),
            "calibration_recording_keys": list(calib_res.calibration_recording_keys),
            "n_excluded_calibration_windows": int(calib_res.n_excluded_calibration_windows),
            "n_remaining_test_windows": int(calib_res.n_remaining_test_windows),
            "rms_ref_pu": float(calib_res.rms_ref_pu),
            "strictly_normal_only": True,
            "strictly_disjoint_from_test": True,
        }
    else:
        tgt_recs = list(tgt_recs_all)
        tgt_waves = list(tgt_waves_all)
        tgt_norm_waves = dg_norm.transform_target_windows(
            windows=tgt_waves,
            target_dataset=target_dataset,
            feature_mode=feature_mode,
        )

    X_tgt_141 = _extract_141_features_checked(tgt_norm_waves, target_dataset)
    X_tgt_selected = select_feature_subset_for_ablation(
        X_tgt_141,
        mode=feature_mode,
        expected_checkpoint_input_dim=feature_dim,
    )
    X_tgt_scaled = scaler.transform(X_tgt_selected).astype(np.float32)
    assert np.array_equal(scaler.mean_, scaler_mean_before) and np.array_equal(
        scaler.scale_, scaler_scale_before
    ), "StandardScaler was mutated during target evaluation!"

    y_tgt_true = [str(r.harmonized_class) for r in tgt_recs]
    all_sample_ids = [str(r.sample_id) for r in tgt_recs_all]
    eval_sample_ids = [str(r.sample_id) for r in tgt_recs]
    all_cond_groups = [
        resolve_tl_condition_group(target_dataset, r.condition, grouping_mode=dg_loco_grouping)
        for r in tgt_recs_all
    ]
    dg_schedule, dg_round_specs = _resolve_job_round_specs(
        target_dataset=target_dataset,
        records=tgt_recs_all,
        cond_groups=all_cond_groups,
        fold_strategy=fold_strategy,
        round_idx=int(round_idx),
        total_rounds=int(total_rounds),
        schedule_seed=int(schedule_seed),
        label_attr="raw_class",
    )

    # TabNet DG evaluation (frozen encoder, unexpanded source head)
    pred_ids, probs, pred_names = predict_with_variable_class_head(
        pretrained_tabnet=pretrainer,
        head_checkpoint=head_ckpt,
        X_test_scaled=X_tgt_scaled,
    )
    tabnet_metrics = evaluate_variable_space_predictions(
        y_true=y_tgt_true,
        y_pred=pred_ids,
        head_class_names=head_ckpt.class_names,
        y_proba=probs,
    )
    tabnet_loco_breakdown = evaluate_dg_predictions_by_fold_specs(
        fold_specs=dg_round_specs,
        all_sample_ids=all_sample_ids,
        eval_sample_ids=eval_sample_ids,
        y_true=y_tgt_true,
        y_pred=pred_ids,
        head_class_names=head_ckpt.class_names,
        y_proba=probs,
    )

    models_results: Dict[str, Any] = {
        "TabNet_DG": {
            "metrics": tabnet_metrics,
            "loco_grouping_mode": dg_loco_grouping,
            "loco_fold_breakdown": tabnet_loco_breakdown,
            "head_classes": list(head_ckpt.class_names),
            "head_output_dim": int(head_ckpt.num_classes),
            "selected_epoch": int(head_ckpt.selected_epoch),
            "encoder_param_max_abs_diff": float(head_ckpt.encoder_param_max_abs_diff),
            "encoder_buffer_max_abs_diff": float(head_ckpt.encoder_buffer_max_abs_diff),
        }
    }

    # Classical baselines (RF, SVM, and LightGBM Source-Only) + TabNet Scratch (Source-Only)
    if include_classical:
        sup_tr_idxs = list(bundle["src_partitions"]["source_train"])
        sup_val_idxs = list(bundle["src_partitions"]["source_val"])
        X_src_tr_raw = bundle["X_source_selected"][sup_tr_idxs]
        y_src_tr = bundle["y_sup_train"]
        w_src_tr = bundle["bal_res"].sample_weights
        X_src_val_raw = bundle["X_source_selected"][sup_val_idxs]
        y_src_val = bundle["y_sup_val"]

        for clf_name in ("RandomForest", "SVM", "LightGBM"):
            res = train_eval_classical_da_dg_baseline(
                protocol="DG",
                variant="Source-Only",
                model_name=clf_name,
                X_test_raw=X_tgt_selected,
                y_test=y_tgt_true,
                seed=int(seed),
                X_source_train_raw=X_src_tr_raw,
                y_source_train=y_src_tr,
                source_sample_weights=w_src_tr,
            )
            clf_loco_breakdown = evaluate_dg_predictions_by_fold_specs(
                fold_specs=dg_round_specs,
                all_sample_ids=all_sample_ids,
                eval_sample_ids=eval_sample_ids,
                y_true=y_tgt_true,
                y_pred=res.y_pred_canonical_ids,
                head_class_names=res.head_class_names,
                y_proba=res.y_proba_head,
            )
            models_results[f"{clf_name}_DG_SourceOnly"] = {
                "metrics": res.metrics,
                "loco_grouping_mode": dg_loco_grouping,
                "loco_fold_breakdown": clf_loco_breakdown,
                "head_classes": list(res.head_class_names),
                "hyperparameters": res.hyperparameters,
            }

        res_tn_sc = train_eval_tabnet_scratch_da_dg_baseline(
            protocol="DG",
            variant="Source-Only",
            X_test_raw=X_tgt_selected,
            y_test=y_tgt_true,
            seed=int(seed),
            X_source_train_raw=X_src_tr_raw,
            y_source_train=y_src_tr,
            source_sample_weights=w_src_tr,
            X_source_val_raw=X_src_val_raw,
            y_source_val=y_src_val,
            tabnet_params=ctx.hp,
        )
        tn_sc_loco_breakdown = evaluate_dg_predictions_by_fold_specs(
            fold_specs=dg_round_specs,
            all_sample_ids=all_sample_ids,
            eval_sample_ids=eval_sample_ids,
            y_true=y_tgt_true,
            y_pred=res_tn_sc.y_pred_canonical_ids,
            head_class_names=res_tn_sc.head_class_names,
            y_proba=res_tn_sc.y_proba_head,
        )
        models_results["TabNet_DG_Scratch_SourceOnly"] = {
            "metrics": res_tn_sc.metrics,
            "loco_grouping_mode": dg_loco_grouping,
            "loco_fold_breakdown": tn_sc_loco_breakdown,
            "head_classes": list(res_tn_sc.head_class_names),
            "hyperparameters": res_tn_sc.hyperparameters,
        }

    # Save checkpoints & manifests
    ckpt_dir = job_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latent_dim": head_ckpt.latent_dim,
            "class_names": head_ckpt.class_names,
            "head_state_dict": head_ckpt.head_state_dict,
            "source_config_id": source_config_id,
            "feature_mode": feature_mode,
            "feature_dimension": feature_dim,
            "selected_epoch": head_ckpt.selected_epoch,
            "encoder_param_max_abs_diff": head_ckpt.encoder_param_max_abs_diff,
            "encoder_buffer_max_abs_diff": head_ckpt.encoder_buffer_max_abs_diff,
        },
        ckpt_dir / f"source_head_{source_config_id}_{feature_mode}_seed{seed}.pt",
    )
    _save_split_manifest_files(bundle["src_manifest"], job_dir, "source_split_manifest")
    if pu_calib_metadata is not None:
        atomic_write_json(job_dir / "pu_dg_healthy_calibration_manifest.json", pu_calib_metadata)

    elapsed = round(time.time() - t0, 3)
    same_global_applied = bool(dg_source_norm_mode == "global_rms" and feature_mode == "full_141")
    dg_rms_dict: Dict[str, Any] = {
        "dg_source_normalization_mode": dg_source_norm_mode,
        "dg_target_calibration_mode": (
            "healthy_baseline_subset_rms"
            if pu_calib_metadata is not None
            else "source_global_rms_ms2"
        ),
        "global_rms_ref_ms2": float(dg_norm.global_target_rms_ref),
        "source_rms_refs_ms2": dg_norm.source_rms_refs_ms2,
        "source_self_rms_native": bundle.get("source_self_rms", {}),
        "target_unit": target_unit,
        "same_global_rms_ref_applied_to_sources_and_target": same_global_applied,
        "target_statistics_used": False,
        "standard_scaler_scope": "source_train_only",
    }
    if pu_calib_metadata is not None:
        dg_rms_dict.update(pu_calib_metadata)

    result_payload = {
        "status": "COMPLETED",
        "protocol": "DG",
        "feature_mode": feature_mode,
        "source_config": source_config_id,
        "sources": list(SOURCE_CONFIGS[source_config_id]),
        "pretrain_sources": list(
            PRETRAIN_SOURCE_CONFIGS.get(source_config_id, SOURCE_CONFIGS[source_config_id])
        ),
        "target": target_dataset,
        "loco_grouping_mode": dg_loco_grouping,
        "fold_strategy": str(fold_strategy),
        "round_idx": int(round_idx),
        "total_rounds": int(total_rounds),
        "round_seed": int(seed),
        "pretrain_seed": int(bundle.get("pretrain_seed", seed)),
        "unique_folds_in_schedule": int(dg_schedule.unique_folds),
        "unique_complete_rounds_in_schedule": int(dg_schedule.unique_complete_rounds),
        "seed": int(seed),
        "feature_dimension": feature_dim,
        "balance_mode": bundle.get("balance_mode", ""),
        "elapsed_seconds": elapsed,
        "shared_pretrainer_zip": bundle["shared_pretrainer_zip"],
        "dg_rms_normalization": dg_rms_dict,
        "pretrain_audit": bundle["pretrain_audit"],
        "source_val_metrics": bundle["source_val_metrics"],
        "models": models_results,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(job_dir / "metrics.json", result_payload)
    atomic_write_json(
        job_dir / "COMPLETED.json",
        {
            "status": "COMPLETED",
            "protocol": "DG",
            "feature_mode": feature_mode,
            "feature_dimension": feature_dim,
            "source_config": source_config_id,
            "target": target_dataset,
            "fold_strategy": str(fold_strategy),
            "round_idx": int(round_idx),
            "total_rounds": int(total_rounds),
            "round_seed": int(seed),
            "pretrain_seed": int(bundle.get("pretrain_seed", seed)),
            "unique_folds_in_schedule": int(dg_schedule.unique_folds),
            "unique_complete_rounds_in_schedule": int(dg_schedule.unique_complete_rounds),
            "seed": int(seed),
            "elapsed_seconds": elapsed,
            "tabnet_macro_f1": float(tabnet_metrics["macro_f1"]),
            "tabnet_loco_macro_f1_mean": float(
                tabnet_loco_breakdown["summary"]["macro_f1_mean"]
            ),
            "models_macro_f1": {
                m_name: float(m_data["metrics"]["macro_f1"])
                for m_name, m_data in models_results.items()
            },
            "models_loco_macro_f1_mean": {
                m_name: float(m_data["loco_fold_breakdown"]["summary"]["macro_f1_mean"])
                for m_name, m_data in models_results.items()
            },
            "timestamp_utc": result_payload["timestamp_utc"],
        },
    )
    return result_payload


# =============================================================================
# 2. DA JOB EXECUTOR (TABNET EXPANDED HEAD + RF/SVM TARGET-ONLY & SOURCE+TARGET)
# =============================================================================


def _aggregate_da_loco_fold_metrics(fold_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate variable-space evaluation dictionaries across $K$ `LOCO-DA` folds,
    providing both top-level mean keys (`macro_f1`, `accuracy`, `balanced_accuracy`,
    `roc_auc_ovr`, `roc_auc_valid`) for seamless compatibility with `metrics.json`
    and `export_da_dg_tl_report.py`, and explicit `*_mean` / `*_std` statistics.
    """
    f1_vals = [float(f["macro_f1"]) for f in fold_metrics]
    f1_ph_vals = [float(f.get("macro_f1_including_phantom_classes", f["macro_f1"])) for f in fold_metrics]
    acc_vals = [float(f["accuracy"]) for f in fold_metrics]
    bal_vals = [float(f["balanced_accuracy"]) for f in fold_metrics]
    auc_vals = [
        float(f["roc_auc_ovr"])
        for f in fold_metrics
        if f.get("roc_auc_valid") and f.get("roc_auc_ovr") is not None
    ]
    out_of_tgt_total = sum(int(f.get("out_of_target_prediction_count", 0)) for f in fold_metrics)
    n_test_total = sum(int(f.get("n_test_samples", 0)) for f in fold_metrics)

    return {
        "n_folds": len(fold_metrics),
        "macro_f1": float(np.mean(f1_vals)),
        "macro_f1_mean": float(np.mean(f1_vals)),
        "macro_f1_std": float(np.std(f1_vals, ddof=0)),
        "macro_f1_including_phantom_classes": float(np.mean(f1_ph_vals)),
        "accuracy": float(np.mean(acc_vals)),
        "accuracy_mean": float(np.mean(acc_vals)),
        "accuracy_std": float(np.std(acc_vals, ddof=0)),
        "balanced_accuracy": float(np.mean(bal_vals)),
        "balanced_accuracy_mean": float(np.mean(bal_vals)),
        "balanced_accuracy_std": float(np.std(bal_vals, ddof=0)),
        "roc_auc_ovr": float(np.mean(auc_vals)) if auc_vals else None,
        "roc_auc_ovr_mean": float(np.mean(auc_vals)) if auc_vals else None,
        "roc_auc_ovr_std": float(np.std(auc_vals, ddof=0)) if auc_vals else None,
        "roc_auc_valid": len(auc_vals) > 0,
        "roc_auc_valid_folds": len(auc_vals),
        "out_of_target_prediction_count": out_of_tgt_total,
        "n_test_samples": n_test_total,
    }


def _execute_loco_da_job(
    ctx: MatrixExecutionContext,
    bundle: Dict[str, Any],
    source_config_id: str,
    target_dataset: str,
    seed: int,
    job_dir: Path,
    include_classical: bool = True,
    max_loco_folds: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute `LOCO-DA` (`da_split_mode="loco_20pct"`) across the target's $K$ LOCO folds:
      - `CWRU_12k`: 4 Load folds (`Load_0HP..Load_3HP`), `min_recordings=2` for `Normal`.
      - `CWRU_48k`: 3 `by_severity` folds (`Sev_0.007, Sev_0.014, Sev_0.021`), calibrated
        via `external_cwru12k_normal_reference`.
      - `PU`: 4 Condition folds (`C1..C4`), respecting SHA-256 duplicate recording groups.
    """
    t0 = time.time()
    pretrainer = bundle["pretrainer"]
    source_head_ckpt = bundle["source_head_ckpt"]
    source_scaler = bundle["scaler"]

    da_cfg = ctx.config.get("protocols", {}).get("DA", {})
    grouping_mode = str(
        da_cfg.get("target_loco_grouping", {}).get(
            target_dataset,
            "by_severity" if target_dataset == "CWRU_48k" else "native_condition",
        )
    )
    min_norm_c12 = int(
        da_cfg.get("cwru_12k_normal_exception", {}).get("min_adaptation_recordings", 2)
    )

    tgt_recs, tgt_waves = ctx.get_harmonized_dataset(target_dataset)
    cond_groups = [
        resolve_tl_condition_group(target_dataset, r.condition, grouping_mode=grouping_mode)
        for r in tgt_recs
    ]
    all_folds = create_loco_da_fold_splits(
        records=tgt_recs,
        seed=int(seed),
        condition_group_labels=cond_groups,
        adapt_fraction=0.20,
        min_normal_recordings_cwru12k=min_norm_c12,
    )
    selected_folds = (
        all_folds[: int(max_loco_folds)] if max_loco_folds is not None else all_folds
    )

    # Pre-fetch CWRU_12k normal reference windows if needed for CWRU_48k
    c12_norm_waves: Optional[List[np.ndarray]] = None
    c12_norm_rec_keys: Optional[List[str]] = None
    if target_dataset == "CWRU_48k":
        c12_recs, c12_waves = ctx.get_harmonized_dataset("CWRU_12k")
        c12_norm_idxs = [
            i for i, r in enumerate(c12_recs) if r.harmonized_class == "Normal"
        ]
        c12_norm_waves = [c12_waves[i] for i in c12_norm_idxs]
        c12_norm_rec_keys = sorted({c12_recs[i].recording_key for i in c12_norm_idxs})

    per_model_folds: Dict[str, List[Dict[str, Any]]] = {
        "TabNet_DA_ExpandedHead": [],
    }
    if include_classical:
        per_model_folds["RandomForest_DA_TargetOnly20"] = []
        per_model_folds["RandomForest_DA_SourcePlusTarget20"] = []
        per_model_folds["SVM_DA_TargetOnly20"] = []
        per_model_folds["SVM_DA_SourcePlusTarget20"] = []
        per_model_folds["LightGBM_DA_TargetOnly20"] = []
        per_model_folds["LightGBM_DA_SourcePlusTarget20"] = []
        per_model_folds["TabNet_DA_TargetOnly20_Scratch"] = []
        per_model_folds["TabNet_DA_SourcePlusTarget20_Scratch"] = []

    fold_manifests: List[Dict[str, Any]] = []
    ckpt_dir = job_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    da_fixed_epochs = max(10, int(source_head_ckpt.selected_epoch))
    bs = int(ctx.hp.get("batch_size", 64))

    sup_tr_idxs = list(bundle["src_partitions"]["source_train"])
    X_src_tr_raw = bundle["X_source_141"][sup_tr_idxs]
    y_src_tr = bundle["y_sup_train"]
    w_src_tr = bundle["bal_res"].sample_weights

    last_da_head_ckpt = None

    for fold in selected_folds:
        adapt_idxs = list(fold.adapt_indices)
        test_idxs = list(fold.test_indices)

        # Anti-leakage verification between fold adaptation (from K-1 conditions) and test fold c_k
        assert set(fold.adapt_recording_keys).isdisjoint(
            set(fold.test_recording_keys)
        ), f"LOCO-DA recording leakage in fold {fold.test_condition}!"
        assert {cond_groups[i] for i in adapt_idxs}.isdisjoint(
            {cond_groups[i] for i in test_idxs}
        ), f"LOCO-DA condition group leakage in fold {fold.test_condition}!"

        cache_key = (target_dataset, grouping_mode, int(seed), int(fold.fold_index))
        if cache_key in ctx._loco_da_fold_feature_cache:
            f_pack = ctx._loco_da_fold_feature_cache[cache_key]
            X_adapt_raw = f_pack["X_adapt_raw"]
            X_test_raw = f_pack["X_test_raw"]
            da_norm = f_pack["da_norm"]
        else:
            if target_dataset == "CWRU_48k":
                da_norm = fit_da_rms_normalizer(
                    records=tgt_recs,
                    windows=tgt_waves,
                    adapt_indices=adapt_idxs,
                    test_indices=test_idxs,
                    apply_detrend=True,
                    cross_reference_normal_windows=c12_norm_waves,
                    cross_reference_recording_keys=c12_norm_rec_keys,
                    cross_reference_domain="CWRU_12k",
                )
            else:
                da_norm = fit_da_rms_normalizer(
                    records=tgt_recs,
                    windows=tgt_waves,
                    adapt_indices=adapt_idxs,
                    test_indices=test_idxs,
                    apply_detrend=True,
                )
            adapt_norm_waves = da_norm.transform_windows([tgt_waves[i] for i in adapt_idxs])
            test_norm_waves = da_norm.transform_windows([tgt_waves[i] for i in test_idxs])
            X_adapt_raw = _extract_141_features_checked(adapt_norm_waves, target_dataset)
            X_test_raw = _extract_141_features_checked(test_norm_waves, target_dataset)
            ctx._loco_da_fold_feature_cache[cache_key] = {
                "X_adapt_raw": X_adapt_raw,
                "X_test_raw": X_test_raw,
                "da_norm": da_norm,
            }

        y_adapt = [str(tgt_recs[i].harmonized_class) for i in adapt_idxs]
        y_test = [str(tgt_recs[i].harmonized_class) for i in test_idxs]

        X_adapt_scaled = source_scaler.transform(X_adapt_raw).astype(np.float32)
        X_test_scaled = source_scaler.transform(X_test_raw).astype(np.float32)

        # Protect BatchNorm / DataLoader against single-sample remainder on adaptation
        if len(X_adapt_scaled) > bs and (len(X_adapt_scaled) % bs == 1):
            X_tr_list, y_tr_list, _ = trim_single_remainder_sample(
                X_adapt_scaled.tolist(),
                y_adapt,
                batch_size=bs,
                seed=int(seed) + int(fold.fold_index),
            )
            X_adapt_fit = np.asarray(X_tr_list, dtype=np.float32)
            y_adapt_fit = [str(c) for c in y_tr_list]
        else:
            X_adapt_fit = X_adapt_scaled
            y_adapt_fit = y_adapt

        da_head_ckpt = train_variable_class_head_with_frozen_tabnet_encoder(
            pretrained_tabnet=pretrainer,
            X_train_scaled=X_adapt_fit,
            y_train=y_adapt_fit,
            seed=int(seed),
            init_head_checkpoint=source_head_ckpt,
            expand_for_target_classes=True,
            target_dataset=target_dataset,
            source_config_id=source_config_id,
            fixed_epochs=da_fixed_epochs,
            batch_size=bs,
            lr=float(ctx.hp.get("lr_head_da", 0.005)),
        )
        assert da_head_ckpt.encoder_param_max_abs_diff == 0.0
        assert da_head_ckpt.encoder_buffer_max_abs_diff == 0.0
        last_da_head_ckpt = da_head_ckpt

        pred_ids, probs, _ = predict_with_variable_class_head(
            pretrained_tabnet=pretrainer,
            head_checkpoint=da_head_ckpt,
            X_test_scaled=X_test_scaled,
        )
        fold_tn_met = evaluate_variable_space_predictions(
            y_true=y_test,
            y_pred=pred_ids,
            head_class_names=da_head_ckpt.class_names,
            y_proba=probs,
        )
        fold_tn_met["fold_index"] = fold.fold_index
        fold_tn_met["test_condition"] = fold.test_condition
        per_model_folds["TabNet_DA_ExpandedHead"].append(fold_tn_met)

        torch.save(
            {
                "fold_index": fold.fold_index,
                "test_condition": fold.test_condition,
                "latent_dim": da_head_ckpt.latent_dim,
                "class_names": da_head_ckpt.class_names,
                "head_state_dict": da_head_ckpt.head_state_dict,
                "transferred_from_source_classes": da_head_ckpt.transferred_from_source_classes,
                "introduced_by_expansion_classes": da_head_ckpt.introduced_by_expansion_classes,
                "learned_during_adaptation_classes": da_head_ckpt.learned_during_adaptation_classes,
                "encoder_param_max_abs_diff": da_head_ckpt.encoder_param_max_abs_diff,
                "encoder_buffer_max_abs_diff": da_head_ckpt.encoder_buffer_max_abs_diff,
            },
            ckpt_dir
            / f"da_expanded_head_{source_config_id}_to_{target_dataset}_fold{fold.fold_index}_{fold.test_condition}_seed{seed}.pt",
        )

        if include_classical:
            for clf_name in ("RandomForest", "SVM", "LightGBM"):
                res_to = train_eval_classical_da_dg_baseline(
                    protocol="DA",
                    variant="Target-Only 20%",
                    model_name=clf_name,
                    X_test_raw=X_test_raw,
                    y_test=y_test,
                    seed=int(seed),
                    X_target_adapt_raw=X_adapt_raw,
                    y_target_adapt=y_adapt,
                )
                m_to = dict(res_to.metrics)
                m_to["fold_index"] = fold.fold_index
                m_to["test_condition"] = fold.test_condition
                per_model_folds[f"{clf_name}_DA_TargetOnly20"].append(m_to)

                res_st = train_eval_classical_da_dg_baseline(
                    protocol="DA",
                    variant="Source + Target 20%",
                    model_name=clf_name,
                    X_test_raw=X_test_raw,
                    y_test=y_test,
                    seed=int(seed),
                    X_source_train_raw=X_src_tr_raw,
                    y_source_train=y_src_tr,
                    source_sample_weights=w_src_tr,
                    X_target_adapt_raw=X_adapt_raw,
                    y_target_adapt=y_adapt,
                )
                m_st = dict(res_st.metrics)
                m_st["fold_index"] = fold.fold_index
                m_st["test_condition"] = fold.test_condition
                per_model_folds[f"{clf_name}_DA_SourcePlusTarget20"].append(m_st)

            res_tn_to = train_eval_tabnet_scratch_da_dg_baseline(
                protocol="DA",
                variant="Target-Only 20%",
                X_test_raw=X_test_raw,
                y_test=y_test,
                seed=int(seed),
                X_target_adapt_raw=X_adapt_raw,
                y_target_adapt=y_adapt,
                tabnet_params=ctx.hp,
                fixed_epochs=da_fixed_epochs,
            )
            m_tn_to = dict(res_tn_to.metrics)
            m_tn_to["fold_index"] = fold.fold_index
            m_tn_to["test_condition"] = fold.test_condition
            per_model_folds["TabNet_DA_TargetOnly20_Scratch"].append(m_tn_to)

            res_tn_st = train_eval_tabnet_scratch_da_dg_baseline(
                protocol="DA",
                variant="Source + Target 20%",
                X_test_raw=X_test_raw,
                y_test=y_test,
                seed=int(seed),
                X_source_train_raw=X_src_tr_raw,
                y_source_train=y_src_tr,
                source_sample_weights=w_src_tr,
                X_target_adapt_raw=X_adapt_raw,
                y_target_adapt=y_adapt,
                tabnet_params=ctx.hp,
                fixed_epochs=da_fixed_epochs,
            )
            m_tn_st = dict(res_tn_st.metrics)
            m_tn_st["fold_index"] = fold.fold_index
            m_tn_st["test_condition"] = fold.test_condition
            per_model_folds["TabNet_DA_SourcePlusTarget20_Scratch"].append(m_tn_st)

        fold_manifests.append(
            {
                "fold_index": fold.fold_index,
                "test_condition": fold.test_condition,
                "train_conditions": list(fold.train_conditions),
                "split_signature": fold.split_signature,
                "n_adapt_recordings": len(fold.adapt_recording_keys),
                "n_discarded_train_recordings": len(fold.discarded_train_recording_keys),
                "n_test_recordings": len(fold.test_recording_keys),
                "n_adapt_windows": len(adapt_idxs),
                "n_test_windows": len(test_idxs),
                "recording_counts_by_class": fold.recording_counts_by_class,
                "window_counts_by_class": fold.window_counts_by_class,
                "rms_ref": float(da_norm.rms_ref),
                "rms_calibration_mode": da_norm.calibration_mode,
                "rms_reference_domain": da_norm.reference_domain,
            }
        )

    assert last_da_head_ckpt is not None
    models_results: Dict[str, Any] = {}
    for m_name, f_list in per_model_folds.items():
        agg_met = _aggregate_da_loco_fold_metrics(f_list)
        entry: Dict[str, Any] = {
            "metrics": agg_met,
            "loco_summary": agg_met,
            "per_fold": f_list,
        }
        if m_name == "TabNet_DA_ExpandedHead":
            entry.update(
                {
                    "head_classes": list(last_da_head_ckpt.class_names),
                    "head_output_dim": int(last_da_head_ckpt.num_classes),
                    "transferred_from_source_classes": list(
                        last_da_head_ckpt.transferred_from_source_classes
                    ),
                    "introduced_by_expansion_classes": list(
                        last_da_head_ckpt.introduced_by_expansion_classes
                    ),
                    "learned_during_adaptation_classes": list(
                        last_da_head_ckpt.learned_during_adaptation_classes
                    ),
                    "fixed_epochs_from_source": int(da_fixed_epochs),
                    "encoder_param_max_abs_diff": float(
                        last_da_head_ckpt.encoder_param_max_abs_diff
                    ),
                    "encoder_buffer_max_abs_diff": float(
                        last_da_head_ckpt.encoder_buffer_max_abs_diff
                    ),
                }
            )
        models_results[m_name] = entry

    _save_split_manifest_files(bundle["src_manifest"], job_dir, "source_split_manifest")
    atomic_write_json(job_dir / "loco_da_folds_manifest.json", fold_manifests)

    elapsed = round(time.time() - t0, 3)
    tabnet_macro_f1 = float(models_results["TabNet_DA_ExpandedHead"]["metrics"]["macro_f1"])
    result_payload = {
        "status": "COMPLETED",
        "protocol": "DA",
        "da_split_mode": "loco_20pct",
        "loco_grouping_mode": grouping_mode,
        "n_loco_folds_executed": len(selected_folds),
        "n_loco_folds_total_available": len(all_folds),
        "source_config": source_config_id,
        "sources": list(SOURCE_CONFIGS[source_config_id]),
        "pretrain_sources": list(
            PRETRAIN_SOURCE_CONFIGS.get(source_config_id, SOURCE_CONFIGS[source_config_id])
        ),
        "target": target_dataset,
        "seed": int(seed),
        "feature_dimension": 141,
        "elapsed_seconds": elapsed,
        "shared_pretrainer_zip": bundle["shared_pretrainer_zip"],
        "loco_da_folds_summary": fold_manifests,
        "models": models_results,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(job_dir / "metrics.json", result_payload)
    atomic_write_json(
        job_dir / "COMPLETED.json",
        {
            "status": "COMPLETED",
            "protocol": "DA",
            "da_split_mode": "loco_20pct",
            "loco_grouping_mode": grouping_mode,
            "n_loco_folds_executed": len(selected_folds),
            "source_config": source_config_id,
            "target": target_dataset,
            "seed": int(seed),
            "elapsed_seconds": elapsed,
            "tabnet_macro_f1": tabnet_macro_f1,
            "models_macro_f1": {
                m_name: float(m_data["metrics"]["macro_f1"])
                for m_name, m_data in models_results.items()
            },
            "timestamp_utc": result_payload["timestamp_utc"],
        },
    )
    return result_payload


def execute_da_job(
    ctx: MatrixExecutionContext,
    source_config_id: str,
    target_dataset: str,
    seed: int,
    job_dir: Path,
    include_classical: bool = True,
    max_loco_folds: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    job_dir.mkdir(parents=True, exist_ok=True)

    bundle = ctx.get_or_build_source_bundle("DA", source_config_id, int(seed))
    da_split_mode = str(
        ctx.config.get("protocols", {})
        .get("DA", {})
        .get("da_split_mode", "loco_20pct")
    )
    if da_split_mode == "loco_20pct":
        return _execute_loco_da_job(
            ctx=ctx,
            bundle=bundle,
            source_config_id=source_config_id,
            target_dataset=target_dataset,
            seed=int(seed),
            job_dir=job_dir,
            include_classical=include_classical,
            max_loco_folds=max_loco_folds,
        )

    pretrainer = bundle["pretrainer"]
    source_head_ckpt = bundle["source_head_ckpt"]
    source_scaler = bundle["scaler"]

    tgt_recs, tgt_waves = ctx.get_harmonized_dataset(target_dataset)
    da_parts, da_manifest = create_da_recording_split(
        records=tgt_recs,
        seed=int(seed),
        adapt_fraction=0.20,
        adapt_val_fraction=0.0,
    )
    assert_zero_recording_overlap(tgt_recs, da_parts)

    adapt_idxs = list(da_parts["adapt"])
    test_idxs = list(da_parts["test"])

    # Leak-free DA RMS normalization (internal adaptation Normal, or CWRU_12k adapt Normal for CWRU_48k)
    if target_dataset == "CWRU_48k":
        c12_recs, c12_waves = ctx.get_harmonized_dataset("CWRU_12k")
        c12_parts, _ = create_da_recording_split(
            records=c12_recs,
            seed=int(seed),
            adapt_fraction=0.20,
            adapt_val_fraction=0.0,
        )
        c12_adapt_norm_idxs = [
            i for i in c12_parts["adapt"] if c12_recs[i].harmonized_class == "Normal"
        ]
        c12_test_keys = sorted({c12_recs[i].recording_key for i in c12_parts["test"]})
        da_norm = fit_da_rms_normalizer(
            records=tgt_recs,
            windows=tgt_waves,
            adapt_indices=adapt_idxs,
            test_indices=test_idxs,
            apply_detrend=True,
            cross_reference_normal_windows=[c12_waves[i] for i in c12_adapt_norm_idxs],
            cross_reference_recording_keys=sorted(
                {c12_recs[i].recording_key for i in c12_adapt_norm_idxs}
            ),
            cross_reference_domain="CWRU_12k",
            cross_reference_forbidden_recording_keys=c12_test_keys,
        )
    else:
        da_norm = fit_da_rms_normalizer(
            records=tgt_recs,
            windows=tgt_waves,
            adapt_indices=adapt_idxs,
            test_indices=test_idxs,
            apply_detrend=True,
        )

    tgt_norm_waves = da_norm.transform_windows(tgt_waves)
    X_tgt_141 = _extract_141_features_checked(tgt_norm_waves, target_dataset)

    X_adapt_raw = X_tgt_141[adapt_idxs]
    y_adapt = [str(tgt_recs[i].harmonized_class) for i in adapt_idxs]
    X_test_raw = X_tgt_141[test_idxs]
    y_test = [str(tgt_recs[i].harmonized_class) for i in test_idxs]

    # Transform target with the frozen encoder's source StandardScaler
    X_adapt_scaled = source_scaler.transform(X_adapt_raw).astype(np.float32)
    X_test_scaled = source_scaler.transform(X_test_raw).astype(np.float32)

    # Adapt only the canonically expanded head on 20% target adaptation partition (encoder 100% frozen)
    da_fixed_epochs = max(10, int(source_head_ckpt.selected_epoch))
    da_head_ckpt = train_variable_class_head_with_frozen_tabnet_encoder(
        pretrained_tabnet=pretrainer,
        X_train_scaled=X_adapt_scaled,
        y_train=y_adapt,
        seed=int(seed),
        init_head_checkpoint=source_head_ckpt,
        expand_for_target_classes=True,
        target_dataset=target_dataset,
        source_config_id=source_config_id,
        fixed_epochs=da_fixed_epochs,
        batch_size=int(ctx.hp.get("batch_size", 64)),
        lr=float(ctx.hp.get("lr_head_da", 0.005)),
    )

    pred_ids, probs, _ = predict_with_variable_class_head(
        pretrained_tabnet=pretrainer,
        head_checkpoint=da_head_ckpt,
        X_test_scaled=X_test_scaled,
    )
    tabnet_da_metrics = evaluate_variable_space_predictions(
        y_true=y_test,
        y_pred=pred_ids,
        head_class_names=da_head_ckpt.class_names,
        y_proba=probs,
    )

    models_results: Dict[str, Any] = {
        "TabNet_DA_ExpandedHead": {
            "metrics": tabnet_da_metrics,
            "head_classes": list(da_head_ckpt.class_names),
            "head_output_dim": int(da_head_ckpt.num_classes),
            "transferred_from_source_classes": list(da_head_ckpt.transferred_from_source_classes),
            "introduced_by_expansion_classes": list(da_head_ckpt.introduced_by_expansion_classes),
            "learned_during_adaptation_classes": list(da_head_ckpt.learned_during_adaptation_classes),
            "fixed_epochs_from_source": int(da_fixed_epochs),
            "encoder_param_max_abs_diff": float(da_head_ckpt.encoder_param_max_abs_diff),
            "encoder_buffer_max_abs_diff": float(da_head_ckpt.encoder_buffer_max_abs_diff),
            "head_param_max_abs_diff": float(da_head_ckpt.head_param_max_abs_diff),
        }
    }

    if include_classical:
        sup_tr_idxs = list(bundle["src_partitions"]["source_train"])
        X_src_tr_raw = bundle["X_source_141"][sup_tr_idxs]
        y_src_tr = bundle["y_sup_train"]
        w_src_tr = bundle["bal_res"].sample_weights
        for clf_name in ("RandomForest", "SVM", "LightGBM"):
            res_to = train_eval_classical_da_dg_baseline(
                protocol="DA",
                variant="Target-Only 20%",
                model_name=clf_name,
                X_test_raw=X_test_raw,
                y_test=y_test,
                seed=int(seed),
                X_target_adapt_raw=X_adapt_raw,
                y_target_adapt=y_adapt,
            )
            models_results[f"{clf_name}_DA_TargetOnly20"] = {
                "metrics": res_to.metrics,
                "head_classes": list(res_to.head_class_names),
                "hyperparameters": res_to.hyperparameters,
            }
            res_st = train_eval_classical_da_dg_baseline(
                protocol="DA",
                variant="Source + Target 20%",
                model_name=clf_name,
                X_test_raw=X_test_raw,
                y_test=y_test,
                seed=int(seed),
                X_source_train_raw=X_src_tr_raw,
                y_source_train=y_src_tr,
                source_sample_weights=w_src_tr,
                X_target_adapt_raw=X_adapt_raw,
                y_target_adapt=y_adapt,
            )
            models_results[f"{clf_name}_DA_SourcePlusTarget20"] = {
                "metrics": res_st.metrics,
                "head_classes": list(res_st.head_class_names),
                "hyperparameters": res_st.hyperparameters,
                "joint_learning_note": res_st.joint_learning_note,
            }

        res_tn_to = train_eval_tabnet_scratch_da_dg_baseline(
            protocol="DA",
            variant="Target-Only 20%",
            X_test_raw=X_test_raw,
            y_test=y_test,
            seed=int(seed),
            X_target_adapt_raw=X_adapt_raw,
            y_target_adapt=y_adapt,
            tabnet_params=ctx.hp,
            fixed_epochs=da_fixed_epochs,
        )
        models_results["TabNet_DA_TargetOnly20_Scratch"] = {
            "metrics": res_tn_to.metrics,
            "head_classes": list(res_tn_to.head_class_names),
            "hyperparameters": res_tn_to.hyperparameters,
        }
        res_tn_st = train_eval_tabnet_scratch_da_dg_baseline(
            protocol="DA",
            variant="Source + Target 20%",
            X_test_raw=X_test_raw,
            y_test=y_test,
            seed=int(seed),
            X_source_train_raw=X_src_tr_raw,
            y_source_train=y_src_tr,
            source_sample_weights=w_src_tr,
            X_target_adapt_raw=X_adapt_raw,
            y_target_adapt=y_adapt,
            tabnet_params=ctx.hp,
            fixed_epochs=da_fixed_epochs,
        )
        models_results["TabNet_DA_SourcePlusTarget20_Scratch"] = {
            "metrics": res_tn_st.metrics,
            "head_classes": list(res_tn_st.head_class_names),
            "hyperparameters": res_tn_st.hyperparameters,
            "joint_learning_note": res_tn_st.joint_learning_note,
        }

    # Save checkpoints & manifests
    ckpt_dir = job_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latent_dim": da_head_ckpt.latent_dim,
            "class_names": da_head_ckpt.class_names,
            "head_state_dict": da_head_ckpt.head_state_dict,
            "transferred_from_source_classes": da_head_ckpt.transferred_from_source_classes,
            "introduced_by_expansion_classes": da_head_ckpt.introduced_by_expansion_classes,
            "learned_during_adaptation_classes": da_head_ckpt.learned_during_adaptation_classes,
            "encoder_param_max_abs_diff": da_head_ckpt.encoder_param_max_abs_diff,
            "encoder_buffer_max_abs_diff": da_head_ckpt.encoder_buffer_max_abs_diff,
        },
        ckpt_dir / f"da_expanded_head_{source_config_id}_to_{target_dataset}_seed{seed}.pt",
    )
    _save_split_manifest_files(bundle["src_manifest"], job_dir, "source_split_manifest")
    _save_split_manifest_files(da_manifest, job_dir, "target_da_split_manifest")

    elapsed = round(time.time() - t0, 3)
    result_payload = {
        "status": "COMPLETED",
        "protocol": "DA",
        "source_config": source_config_id,
        "sources": list(SOURCE_CONFIGS[source_config_id]),
        "target": target_dataset,
        "seed": int(seed),
        "feature_dimension": 141,
        "elapsed_seconds": elapsed,
        "shared_pretrainer_zip": bundle["shared_pretrainer_zip"],
        "da_rms_normalization": {
            "rms_ref": float(da_norm.rms_ref),
            "calibration_mode": da_norm.calibration_mode,
            "reference_domain": da_norm.reference_domain,
            "n_reference_windows": int(da_norm.n_reference_windows),
            "reference_recording_keys": list(da_norm.reference_recording_keys),
            "test_data_used_in_normalization": False,
        },
        "target_da_split_summary": {
            "split_signature": da_manifest.split_signature,
            "recording_counts_by_class": da_manifest.recording_counts_by_class,
            "window_counts_by_class": da_manifest.window_counts_by_class,
        },
        "models": models_results,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(job_dir / "metrics.json", result_payload)
    atomic_write_json(
        job_dir / "COMPLETED.json",
        {
            "status": "COMPLETED",
            "protocol": "DA",
            "source_config": source_config_id,
            "target": target_dataset,
            "seed": int(seed),
            "elapsed_seconds": elapsed,
            "tabnet_macro_f1": float(tabnet_da_metrics["macro_f1"]),
            "models_macro_f1": {
                m_name: float(m_data["metrics"]["macro_f1"])
                for m_name, m_data in models_results.items()
            },
            "timestamp_utc": result_payload["timestamp_utc"],
        },
    )
    return result_payload


# =============================================================================
# 3. TL JOB EXECUTOR (LOCO: SCRATCH, FINE-TUNING, LINEAR PROBING, RF, SVM)
# =============================================================================


def _fit_eval_tabnet_tl_classifier(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    expected_classes: List[int],
    seed: int,
    hp: Mapping[str, Any],
    pretrainer: Optional[Any] = None,
) -> Dict[str, Any]:
    from pytorch_tabnet.tab_model import TabNetClassifier

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    bs = min(int(hp.get("batch_size", 64)), max(2, len(X_tr)))
    if len(X_tr) > bs and (len(X_tr) % bs == 1):
        X_trim, y_trim, _ = trim_single_remainder_sample(
            X_tr.tolist(), y_tr.tolist(), batch_size=bs, seed=seed
        )
        X_fit = np.asarray(X_trim, dtype=np.float32)
        y_fit = np.asarray(y_trim, dtype=np.int64)
    else:
        X_fit = np.asarray(X_tr, dtype=np.float32)
        y_fit = np.asarray(y_tr, dtype=np.int64)

    clf = TabNetClassifier(
        n_d=int(hp.get("n_d", 16)),
        n_a=int(hp.get("n_a", 16)),
        n_steps=int(hp.get("n_steps", 4)),
        gamma=float(hp.get("gamma", 1.3)),
        n_independent=int(hp.get("n_independent", 2)),
        n_shared=int(hp.get("n_shared", 2)),
        mask_type=str(hp.get("mask_type", "sparsemax")),
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=float(hp.get("lr_tl_finetune", 0.01))),
        seed=int(seed),
        verbose=0,
    )
    eff_vbs = bs
    fit_kwargs: Dict[str, Any] = {
        "X_train": X_fit,
        "y_train": y_fit,
        "max_epochs": int(hp.get("head_max_epochs", 40)),
        "batch_size": bs,
        "virtual_batch_size": eff_vbs,
        "drop_last": False,
        "weights": 1,
    }
    if pretrainer is not None:
        fit_kwargs["from_unsupervised"] = pretrainer

    clf.fit(**fit_kwargs)
    preds = np.asarray(clf.predict(X_te), dtype=np.int64)
    probs = np.asarray(clf.predict_proba(X_te), dtype=np.float64)
    fm = compute_fold_metrics(
        y_true=y_te.tolist(),
        y_pred=preds.tolist(),
        y_proba=probs.tolist(),
        expected_classes=expected_classes,
    )
    return {
        "accuracy": fm.accuracy,
        "balanced_accuracy": float(balanced_accuracy_score(y_te.tolist(), preds.tolist())),
        "macro_f1": fm.macro_f1,
        "weighted_f1": fm.weighted_f1,
        "precision_macro": fm.precision_macro,
        "recall_macro": fm.recall_macro,
        "roc_auc_ovr": fm.roc_auc_ovr,
        "roc_auc_valid": fm.roc_auc_valid,
    }


def _fit_eval_tabnet_tl_linear_probing(
    pretrainer: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    num_classes: int,
    expected_classes: List[int],
    seed: int,
    hp: Mapping[str, Any],
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = copy.deepcopy(pretrainer.network).to(device)
    embedder = backbone.embedder
    encoder = backbone.encoder
    for p in embedder.parameters():
        p.requires_grad = False
    for p in encoder.parameters():
        p.requires_grad = False
    embedder.eval()
    encoder.eval()

    enc_before = {k: v.detach().cpu().numpy().copy() for k, v in encoder.state_dict().items()}

    with torch.no_grad():
        x_tr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32), device=device)
        steps_tr, _ = encoder(embedder(x_tr_t))
        z_tr = torch.sum(torch.stack(steps_tr, dim=0), dim=0).detach()

        x_te_t = torch.tensor(np.asarray(X_te, dtype=np.float32), device=device)
        steps_te, _ = encoder(embedder(x_te_t))
        z_te = torch.sum(torch.stack(steps_te, dim=0), dim=0).detach()

    latent_dim = int(z_tr.shape[1])
    head = nn.Linear(latent_dim, num_classes).to(device)

    # Balanced class weights strictly from y_tr (never y_te)
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    cls_w = np.where(counts > 0, len(y_tr) / (num_classes * np.maximum(counts, 1.0)), 0.0)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cls_w, dtype=torch.float32, device=device)
    )
    optimizer = optim.AdamW(head.parameters(), lr=float(hp.get("lr_head_source", 0.01)), weight_decay=1e-4)

    ds = TensorDataset(z_tr.cpu(), torch.tensor(y_tr, dtype=torch.long))
    gen = torch.Generator().manual_seed(int(seed))
    bs = min(int(hp.get("batch_size", 64)), max(2, len(ds)))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, generator=gen)

    max_ep = int(hp.get("head_max_epochs", 40))
    head.train()
    for _ in range(max_ep):
        for bz, by in loader:
            bz, by = bz.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(head(bz), by)
            loss.backward()
            optimizer.step()

    enc_after = {k: v.detach().cpu().numpy().copy() for k, v in encoder.state_dict().items()}
    enc_max_diff = max(
        float(np.max(np.abs(enc_after[k] - enc_before[k]))) for k in enc_before
    )
    if enc_max_diff > 0.0:
        raise AssertionError(f"Linear Probing encoder freeze violated: diff={enc_max_diff}")

    head.eval()
    with torch.no_grad():
        logits = head(z_te)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float64)
        preds = np.argmax(probs, axis=1).astype(np.int64)

    fm = compute_fold_metrics(
        y_true=y_te.tolist(),
        y_pred=preds.tolist(),
        y_proba=probs.tolist(),
        expected_classes=expected_classes,
    )
    return {
        "accuracy": fm.accuracy,
        "balanced_accuracy": float(balanced_accuracy_score(y_te.tolist(), preds.tolist())),
        "macro_f1": fm.macro_f1,
        "weighted_f1": fm.weighted_f1,
        "precision_macro": fm.precision_macro,
        "recall_macro": fm.recall_macro,
        "roc_auc_ovr": fm.roc_auc_ovr,
        "roc_auc_valid": fm.roc_auc_valid,
        "encoder_max_abs_diff": enc_max_diff,
    }


def _aggregate_loco_fold_metrics(fold_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ("accuracy", "macro_f1", "weighted_f1", "precision_macro", "recall_macro")
    agg: Dict[str, Any] = {"n_folds": len(fold_results)}
    for k in keys:
        vals = [float(f[k]) for f in fold_results]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals, ddof=0))
    bal_vals = [float(f.get("balanced_accuracy", f["recall_macro"])) for f in fold_results]
    agg["balanced_accuracy_mean"] = float(np.mean(bal_vals))
    agg["balanced_accuracy_std"] = float(np.std(bal_vals, ddof=0))
    auc_vals = [float(f["roc_auc_ovr"]) for f in fold_results if f.get("roc_auc_valid") and f.get("roc_auc_ovr") is not None]
    agg["roc_auc_ovr_mean"] = float(np.mean(auc_vals)) if auc_vals else None
    agg["roc_auc_ovr_std"] = float(np.std(auc_vals, ddof=0)) if auc_vals else None
    agg["roc_auc_valid_folds"] = len(auc_vals)
    return agg


def execute_tl_job(
    ctx: MatrixExecutionContext,
    source_config_id: str,
    target_dataset: str,
    seed: int,
    job_dir: Path,
    include_classical: bool = True,
    max_loco_folds: Optional[int] = None,
    round_idx: int = 0,
    total_rounds: int = 1,
    fold_strategy: str = "per_class_permuted",
    pretrain_seed: Optional[int] = None,
    schedule_seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    job_dir.mkdir(parents=True, exist_ok=True)

    eff_pt_seed = (
        int(pretrain_seed)
        if pretrain_seed is not None
        else (int(ctx.pretrain_seed) if ctx.pretrain_seed is not None else int(seed))
    )
    pretrainer, pretrainer_zip = ctx.get_or_load_pretrained_encoder(
        source_config_id=source_config_id,
        seed=int(seed),
        feature_mode="full_141",
        pretrain_seed=eff_pt_seed,
    )

    tgt_recs, _ = ctx.get_native_tl_dataset(target_dataset)
    native_classes = sorted({r.raw_class for r in tgt_recs})
    cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
    expected_ids = list(range(len(native_classes)))
    y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

    grouping_mode = str(
        ctx.config.get("protocols", {})
        .get("TL", {})
        .get("target_loco_grouping", {})
        .get(target_dataset, "native_condition")
    )
    cond_groups = [
        resolve_tl_condition_group(target_dataset, r.condition, grouping_mode=grouping_mode)
        for r in tgt_recs
    ]
    tl_schedule, round_specs = _resolve_job_round_specs(
        target_dataset=target_dataset,
        records=tgt_recs,
        cond_groups=cond_groups,
        fold_strategy=fold_strategy,
        round_idx=int(round_idx),
        total_rounds=int(total_rounds),
        schedule_seed=int(schedule_seed),
        label_attr="raw_class",
    )
    selected_folds = round_specs[: int(max_loco_folds)] if max_loco_folds is not None else round_specs

    per_model_folds: Dict[str, List[Dict[str, Any]]] = {
        "TabNet_TL_Scratch": [],
        "TabNet_TL_FineTuning": [],
        "TabNet_TL_LinearProbing": [],
    }
    if include_classical:
        per_model_folds["RandomForest_TL_LOCO"] = []
        per_model_folds["SVM_TL_LOCO"] = []
        per_model_folds["LightGBM_TL_LOCO"] = []

    fold_audit_rows: List[Dict[str, Any]] = []

    for fold in selected_folds:
        tr_idx = list(fold.train_indices)
        te_idx = list(fold.test_indices)
        y_tr = y_all[tr_idx]
        y_te = y_all[te_idx]

        tl_extract_kwargs: Dict[str, Any] = {
            "target_dataset": target_dataset,
            "fold_index": fold.fold_index,
            "fold_train_indices": tr_idx,
            "fold_test_indices": te_idx,
            "grouping_mode": grouping_mode,
        }
        try:
            tl_sig_params = inspect.signature(ctx.get_or_extract_tl_fold_features).parameters
            if "fold_strategy" in tl_sig_params:
                tl_extract_kwargs["fold_strategy"] = str(fold_strategy)
            if "fold_split_signature" in tl_sig_params:
                tl_extract_kwargs["fold_split_signature"] = fold.split_signature
        except (TypeError, ValueError):
            pass
        fold_feats = ctx.get_or_extract_tl_fold_features(**tl_extract_kwargs)
        # Fit StandardScaler strictly on LOCO training conditions
        fold_scaler = StandardScaler()
        X_tr_scaled = fold_scaler.fit_transform(fold_feats["X_train_raw"]).astype(np.float32)
        X_te_scaled = fold_scaler.transform(fold_feats["X_test_raw"]).astype(np.float32)

        train_cond_groups = sorted({cond_groups[i] for i in tr_idx})
        fold_audit_rows.append(
            {
                "fold_index": fold.fold_index,
                "round_index": int(round_idx),
                "round_seed": int(seed),
                "fold_strategy": str(fold_strategy),
                "loco_grouping_mode": grouping_mode,
                "test_condition": fold.test_condition,
                "class_test_conditions": dict(fold.class_test_conditions),
                "split_signature": fold.split_signature,
                "n_train_conditions": len(train_cond_groups),
                "n_train_windows": len(tr_idx),
                "n_test_windows": len(te_idx),
                "rms_ref": fold_feats["rms_ref"],
                "rms_mode": fold_feats["rms_mode"],
            }
        )

        common_meta = {
            "fold_index": int(fold.fold_index),
            "round_index": int(round_idx),
            "round_seed": int(seed),
            "test_condition": fold.test_condition,
            "split_signature": fold.split_signature,
        }

        # 1. Scratch
        m_scratch = _fit_eval_tabnet_tl_classifier(
            X_tr_scaled, y_tr, X_te_scaled, y_te, expected_ids, int(seed), ctx.hp, pretrainer=None
        )
        m_scratch.update(common_meta)
        per_model_folds["TabNet_TL_Scratch"].append(m_scratch)

        # 2. Fine-Tuning (initialized from source pretrainer)
        m_ft = _fit_eval_tabnet_tl_classifier(
            X_tr_scaled, y_tr, X_te_scaled, y_te, expected_ids, int(seed), ctx.hp, pretrainer=pretrainer
        )
        m_ft.update(common_meta)
        per_model_folds["TabNet_TL_FineTuning"].append(m_ft)

        # 3. Linear Probing (frozen encoder)
        m_lp = _fit_eval_tabnet_tl_linear_probing(
            pretrainer, X_tr_scaled, y_tr, X_te_scaled, y_te, len(native_classes), expected_ids, int(seed), ctx.hp
        )
        m_lp.update(common_meta)
        per_model_folds["TabNet_TL_LinearProbing"].append(m_lp)

        # 4. Classical baselines (RF and SVM on LOCO train)
        if include_classical:
            rf = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=int(seed),
                n_jobs=-1,
            )
            rf.fit(X_tr_scaled, y_tr)
            rf_preds = rf.predict(X_te_scaled)
            rf_probs = rf.predict_proba(X_te_scaled)
            rf_fm = compute_fold_metrics(y_te.tolist(), rf_preds.tolist(), rf_probs.tolist(), expected_ids)
            per_model_folds["RandomForest_TL_LOCO"].append(
                {
                    **common_meta,
                    "accuracy": rf_fm.accuracy,
                    "balanced_accuracy": float(balanced_accuracy_score(y_te.tolist(), rf_preds.tolist())),
                    "macro_f1": rf_fm.macro_f1,
                    "weighted_f1": rf_fm.weighted_f1,
                    "precision_macro": rf_fm.precision_macro,
                    "recall_macro": rf_fm.recall_macro,
                    "roc_auc_ovr": rf_fm.roc_auc_ovr,
                    "roc_auc_valid": rf_fm.roc_auc_valid,
                }
            )

            svm = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, class_weight="balanced", random_state=int(seed))
            svm.fit(X_tr_scaled, y_tr)
            svm_preds = svm.predict(X_te_scaled)
            svm_probs = svm.predict_proba(X_te_scaled)
            svm_fm = compute_fold_metrics(y_te.tolist(), svm_preds.tolist(), svm_probs.tolist(), expected_ids)
            per_model_folds["SVM_TL_LOCO"].append(
                {
                    **common_meta,
                    "accuracy": svm_fm.accuracy,
                    "balanced_accuracy": float(balanced_accuracy_score(y_te.tolist(), svm_preds.tolist())),
                    "macro_f1": svm_fm.macro_f1,
                    "weighted_f1": svm_fm.weighted_f1,
                    "precision_macro": svm_fm.precision_macro,
                    "recall_macro": svm_fm.recall_macro,
                    "roc_auc_ovr": svm_fm.roc_auc_ovr,
                    "roc_auc_valid": svm_fm.roc_auc_valid,
                }
            )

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
                random_state=int(seed),
                n_jobs=-1,
                verbosity=-1,
                force_col_wise=True,
            )
            lgbm.fit(X_tr_scaled, y_tr)
            lgbm_preds = lgbm.predict(X_te_scaled)
            lgbm_probs = lgbm.predict_proba(X_te_scaled)
            lgbm_fm = compute_fold_metrics(
                y_te.tolist(), lgbm_preds.tolist(), lgbm_probs.tolist(), expected_ids
            )
            per_model_folds["LightGBM_TL_LOCO"].append(
                {
                    **common_meta,
                    "accuracy": lgbm_fm.accuracy,
                    "balanced_accuracy": float(balanced_accuracy_score(y_te.tolist(), lgbm_preds.tolist())),
                    "macro_f1": lgbm_fm.macro_f1,
                    "weighted_f1": lgbm_fm.weighted_f1,
                    "precision_macro": lgbm_fm.precision_macro,
                    "recall_macro": lgbm_fm.recall_macro,
                    "roc_auc_ovr": lgbm_fm.roc_auc_ovr,
                    "roc_auc_valid": lgbm_fm.roc_auc_valid,
                }
            )

    models_summary = {
        m_name: {
            "summary": _aggregate_loco_fold_metrics(folds_list),
            "per_fold": folds_list,
        }
        for m_name, folds_list in per_model_folds.items()
    }
    cached_bundle = ctx._source_bundle_cache.get(
        ("SELF_RMS_TRAIN", "full_141", source_config_id, eff_pt_seed, eff_pt_seed)
    )
    if cached_bundle is not None and "src_manifest" in cached_bundle:
        _save_split_manifest_files(cached_bundle["src_manifest"], job_dir, "source_split_manifest")
    else:
        atomic_write_json(
            job_dir / "pretrainer_reuse_manifest.json",
            {
                "cached_pretrainer_zip": str(pretrainer_zip),
                "pretrain_seed": eff_pt_seed,
                "source_config": source_config_id,
            },
        )
    atomic_write_json(job_dir / "loco_folds_manifest.json", fold_audit_rows)

    elapsed = round(time.time() - t0, 3)
    result_payload = {
        "status": "COMPLETED",
        "protocol": "TL",
        "source_config": source_config_id,
        "sources": list(SOURCE_CONFIGS[source_config_id]),
        "target": target_dataset,
        "target_native_classes": native_classes,
        "loco_grouping_mode": grouping_mode,
        "fold_strategy": str(fold_strategy),
        "round_idx": int(round_idx),
        "total_rounds": int(total_rounds),
        "round_seed": int(seed),
        "pretrain_seed": eff_pt_seed,
        "unique_folds_in_schedule": int(tl_schedule.unique_folds),
        "unique_complete_rounds_in_schedule": int(tl_schedule.unique_complete_rounds),
        "seed": int(seed),
        "feature_dimension": 141,
        "n_loco_folds_executed": len(selected_folds),
        "n_loco_folds_total_available": len(round_specs),
        "elapsed_seconds": elapsed,
        "shared_pretrainer_zip": str(pretrainer_zip),
        "models": models_summary,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(job_dir / "metrics.json", result_payload)
    atomic_write_json(
        job_dir / "COMPLETED.json",
        {
            "status": "COMPLETED",
            "protocol": "TL",
            "source_config": source_config_id,
            "target": target_dataset,
            "loco_grouping_mode": grouping_mode,
            "fold_strategy": str(fold_strategy),
            "round_idx": int(round_idx),
            "total_rounds": int(total_rounds),
            "round_seed": int(seed),
            "pretrain_seed": eff_pt_seed,
            "unique_folds_in_schedule": int(tl_schedule.unique_folds),
            "unique_complete_rounds_in_schedule": int(tl_schedule.unique_complete_rounds),
            "seed": int(seed),
            "n_loco_folds_executed": len(selected_folds),
            "elapsed_seconds": elapsed,
            "models_macro_f1": {
                m_name: float(m_data["summary"]["macro_f1_mean"])
                for m_name, m_data in models_summary.items()
            },
            "timestamp_utc": result_payload["timestamp_utc"],
        },
    )
    return result_payload


# =============================================================================
# 4. SSDA JOB EXECUTOR (PROTOTYPE 10% LABELED + 90% UNLABELED UNDER LOCO)
# =============================================================================


def _fit_eval_classical_native(
    model_name: str,
    X_tr_scaled: np.ndarray,
    y_tr: np.ndarray,
    X_te_scaled: np.ndarray,
    y_te: np.ndarray,
    expected_classes: List[int],
    seed: int,
) -> Dict[str, Any]:
    """
    Train and evaluate a classical classifier (`RandomForest`, `SVM`, or `LightGBM`)
    on scaled native-class training features `(X_tr_scaled, y_tr)` and evaluate on
    `(X_te_scaled, y_te)` with zero test leakage.
    """
    m_norm = model_name.strip()
    if m_norm == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=int(seed),
            n_jobs=-1,
        )
    elif m_norm == "SVM":
        clf = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=int(seed),
        )
    elif m_norm == "LightGBM":
        from lightgbm import LGBMClassifier

        clf = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=compute_safe_lgbm_min_child_samples(
                len(X_tr_scaled), len(expected_classes)
            ),
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=int(seed),
            n_jobs=-1,
            verbosity=-1,
            force_col_wise=True,
        )
    else:
        raise ValueError(
            f"Unsupported classical model '{model_name}'. Expected 'RandomForest', 'SVM', or 'LightGBM'."
        )

    clf.fit(X_tr_scaled, y_tr)
    preds = np.asarray(clf.predict(X_te_scaled), dtype=np.int64)
    probs = np.asarray(clf.predict_proba(X_te_scaled), dtype=np.float64)
    fm = compute_fold_metrics(
        y_true=y_te.tolist(),
        y_pred=preds.tolist(),
        y_proba=probs.tolist(),
        expected_classes=expected_classes,
    )
    return {
        "accuracy": fm.accuracy,
        "balanced_accuracy": float(balanced_accuracy_score(y_te.tolist(), preds.tolist())),
        "macro_f1": fm.macro_f1,
        "weighted_f1": fm.weighted_f1,
        "precision_macro": fm.precision_macro,
        "recall_macro": fm.recall_macro,
        "roc_auc_ovr": fm.roc_auc_ovr,
        "roc_auc_valid": fm.roc_auc_valid,
    }


def _aggregate_pseudo_label_audits(
    per_fold_audits: List[Dict[str, Any]],
) -> Dict[str, Any]:
    acc_vals = [
        float(a["pseudo_label_accuracy"])
        for a in per_fold_audits
        if a.get("pseudo_label_accuracy") is not None
    ]
    f1_vals = [
        float(a["pseudo_label_macro_f1"])
        for a in per_fold_audits
        if a.get("pseudo_label_macro_f1") is not None
    ]
    bal_vals = [
        float(a["pseudo_label_balanced_accuracy"])
        for a in per_fold_audits
        if a.get("pseudo_label_balanced_accuracy") is not None
    ]
    return {
        "n_folds": len(per_fold_audits),
        "n_unlabeled_samples_total": sum(int(a.get("n_unlabeled_samples", 0)) for a in per_fold_audits),
        "accuracy_mean": float(np.mean(acc_vals)) if acc_vals else None,
        "accuracy_std": float(np.std(acc_vals, ddof=0)) if acc_vals else None,
        "macro_f1_mean": float(np.mean(f1_vals)) if f1_vals else None,
        "macro_f1_std": float(np.std(f1_vals, ddof=0)) if f1_vals else None,
        "balanced_accuracy_mean": float(np.mean(bal_vals)) if bal_vals else None,
        "balanced_accuracy_std": float(np.std(bal_vals, ddof=0)) if bal_vals else None,
        "per_fold": per_fold_audits,
    }


def execute_ssda_job(
    ctx: MatrixExecutionContext,
    source_config_id: str,
    target_dataset: str,
    seed: int,
    job_dir: Path,
    include_classical: bool = True,
    max_loco_folds: Optional[int] = None,
    round_idx: int = 0,
    total_rounds: int = 1,
    fold_strategy: str = "per_class_permuted",
    pretrain_seed: Optional[int] = None,
    schedule_seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute Inductive LOCO Semi-Supervised Domain Adaptation (`SSDA`,
    `da_mode="ssda_prototype_10pct"`):
      - Uses official LOCO folds of `target_dataset` (native target classes + mandatory
        SHA-256 duplicate grouping on `PU`).
      - Splits each fold's K-1 training pool by `recording_key` into `D_L` (10%,
        `min_recordings_per_class = 1`, true labels preserved) and `D_U` (90%, labels
        strictly masked throughout normalization, prototypes, and training).
      - `RMS_ref` computed strictly from `Normal` windows inside `D_L` (or external
        `CWRU_12k` Normal reference for `CWRU_48k`).
      - Fits `fold_scaler` on `X_L ∪ X_U` (100% unlabeled+labeled train of the fold,
        no labels used, no `D_test` touched) for latent extraction & 100% training.
        For `10pctOnly` supervised baselines, fits `scaler_10` strictly on `X_L` (zero
        use of `D_U`).
      - Step A/B/C: Extracts 16-d TabNet latent representations `Z_L`, `Z_U` from the
        cached pretrained encoder in `.eval()`, computes L2-normalized class prototypes
        from `Z_L`, and assigns cosine / L2-normalized Euclidean nearest-centroid
        pseudo-labels `y_pseudo_U` on `Z_U` (recording `pseudo_label_accuracy` and
        `pseudo_label_macro_f1` strictly as logging audit).
      - Step D/E: Initializes `TabNetClassifier(from_unsupervised=pretrainer)` and
        fine-tunes on `(X_L, y_L) ∪ (X_U, y_pseudo_U)` with `trim_single_remainder_sample`,
        evaluating on held-out `D_test`.
      - Runs the 8 paired baselines (`{RF,SVM,LightGBM,TabNetScratch}_SSDA_10pctOnly` and
        `{RF,SVM,LightGBM,TabNetScratch}_SSDA_Centroid100`) on the exact same fold split.
    """
    t0 = time.time()
    job_dir.mkdir(parents=True, exist_ok=True)

    ssda_cfg = ctx.config.get("protocols", {}).get("SSDA", {})
    labeled_fraction = float(ssda_cfg.get("labeled_fraction_per_class", 0.10))
    min_rec_per_cls = int(ssda_cfg.get("min_recordings_per_class", 1))
    normalize_l2 = bool(ssda_cfg.get("normalize_prototypes_l2", True))
    grouping_mode = str(
        ssda_cfg.get("target_loco_grouping", {}).get(
            target_dataset,
            ctx.config.get("protocols", {})
            .get("TL", {})
            .get("target_loco_grouping", {})
            .get(
                target_dataset,
                "by_severity"
                if target_dataset == "CWRU_48k"
                else ("by_speed" if target_dataset == "HUST_Gearbox" else "native_condition"),
            ),
        )
    )

    eff_pt_seed = (
        int(pretrain_seed)
        if pretrain_seed is not None
        else (int(ctx.pretrain_seed) if ctx.pretrain_seed is not None else int(seed))
    )
    pretrainer, pretrainer_zip = ctx.get_or_load_pretrained_encoder(
        source_config_id=source_config_id,
        seed=int(seed),
        feature_mode="full_141",
        pretrain_seed=eff_pt_seed,
    )
    pt_enc_before = {
        k: v.detach().cpu().numpy().copy()
        for k, v in pretrainer.network.encoder.state_dict().items()
    }
    pt_device = getattr(
        pretrainer,
        "device",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    tgt_recs, _ = ctx.get_native_ssda_dataset(
        target_dataset, grouping_mode=grouping_mode
    )
    native_classes = sorted({r.raw_class for r in tgt_recs})
    cls_to_id = {c: idx for idx, c in enumerate(native_classes)}
    expected_ids = list(range(len(native_classes)))
    y_all = np.asarray([cls_to_id[r.raw_class] for r in tgt_recs], dtype=np.int64)

    cond_groups = [
        resolve_tl_condition_group(target_dataset, r.condition, grouping_mode=grouping_mode)
        for r in tgt_recs
    ]
    ssda_schedule, round_specs = _resolve_job_round_specs(
        target_dataset=target_dataset,
        records=tgt_recs,
        cond_groups=cond_groups,
        fold_strategy=fold_strategy,
        round_idx=int(round_idx),
        total_rounds=int(total_rounds),
        schedule_seed=int(schedule_seed),
        label_attr="raw_class",
    )
    all_folds = create_loco_ssda_fold_splits(
        records=tgt_recs,
        seed=int(seed),
        condition_group_labels=cond_groups,
        labeled_fraction=labeled_fraction,
        min_recordings_per_class=min_rec_per_cls,
        label_attr="raw_class",
        precomputed_fold_specs=round_specs,
    )
    spec_by_fold_idx = {int(sp.fold_index): sp for sp in round_specs}
    selected_folds = (
        all_folds[: int(max_loco_folds)] if max_loco_folds is not None else all_folds
    )

    per_model_folds: Dict[str, List[Dict[str, Any]]] = {
        "TabNet_SSDA_Prototype_FT": [],
    }
    if include_classical:
        per_model_folds["RF_SSDA_10pctOnly"] = []
        per_model_folds["SVM_SSDA_10pctOnly"] = []
        per_model_folds["LightGBM_SSDA_10pctOnly"] = []
        per_model_folds["TabNet_SSDA_10pctOnly_Scratch"] = []
        per_model_folds["RF_SSDA_Centroid100"] = []
        per_model_folds["SVM_SSDA_Centroid100"] = []
        per_model_folds["LightGBM_SSDA_Centroid100"] = []
        per_model_folds["TabNet_SSDA_Centroid100_Scratch"] = []

    fold_manifests: List[Dict[str, Any]] = []
    latent16_pseudo_audits: List[Dict[str, Any]] = []
    raw141_pseudo_audits: List[Dict[str, Any]] = []

    for fold in selected_folds:
        l_idxs = list(fold.labeled_indices)
        u_idxs = list(fold.unlabeled_indices)
        te_idxs = list(fold.test_indices)

        # Anti-leakage verification across D_L, D_U, and D_test
        assert set(fold.labeled_recording_keys).isdisjoint(set(fold.unlabeled_recording_keys))
        assert set(fold.labeled_recording_keys).isdisjoint(set(fold.test_recording_keys))
        assert set(fold.unlabeled_recording_keys).isdisjoint(set(fold.test_recording_keys))

        y_L = y_all[l_idxs]
        y_U_hidden = y_all[u_idxs]
        y_te = y_all[te_idxs]

        ssda_extract_kwargs: Dict[str, Any] = {
            "target_dataset": target_dataset,
            "fold_index": fold.fold_index,
            "labeled_indices": l_idxs,
            "unlabeled_indices": u_idxs,
            "test_indices": te_idxs,
            "grouping_mode": grouping_mode,
            "seed": int(seed),
        }
        try:
            ssda_sig_params = inspect.signature(ctx.get_or_extract_ssda_fold_features).parameters
            if "fold_strategy" in ssda_sig_params:
                ssda_extract_kwargs["fold_strategy"] = str(fold_strategy)
            if "fold_split_signature" in ssda_sig_params:
                ssda_extract_kwargs["fold_split_signature"] = fold.split_signature
        except (TypeError, ValueError):
            pass
        fold_feats = ctx.get_or_extract_ssda_fold_features(**ssda_extract_kwargs)
        X_L_raw = fold_feats["X_L_raw"]
        X_U_raw = fold_feats["X_U_raw"]
        X_te_raw = fold_feats["X_test_raw"]

        # StandardScaler fitted on X_L ∪ X_U (100% of fold train; zero labels, zero D_test)
        X_train100_raw = np.vstack([X_L_raw, X_U_raw]) if len(X_U_raw) > 0 else X_L_raw
        fold_scaler = StandardScaler()
        fold_scaler.fit(X_train100_raw)
        X_L_scaled = fold_scaler.transform(X_L_raw).astype(np.float32)
        X_U_scaled = (
            fold_scaler.transform(X_U_raw).astype(np.float32)
            if len(X_U_raw) > 0
            else np.empty((0, X_L_scaled.shape[1]), dtype=np.float32)
        )
        X_te_scaled = fold_scaler.transform(X_te_raw).astype(np.float32)
        X_100_scaled = np.vstack([X_L_scaled, X_U_scaled]) if len(X_U_scaled) > 0 else X_L_scaled

        # Step A: Extract latent representations Z_L, Z_U using frozen pretrained TabNet encoder in .eval()
        Z_L = extract_tabnet_latent_features(
            embedder=pretrainer.network.embedder,
            encoder=pretrainer.network.encoder,
            X_scaled=X_L_scaled,
            device=pt_device,
        )
        Z_U = (
            extract_tabnet_latent_features(
                embedder=pretrainer.network.embedder,
                encoder=pretrainer.network.encoder,
                X_scaled=X_U_scaled,
                device=pt_device,
            )
            if len(X_U_scaled) > 0
            else np.empty((0, Z_L.shape[1]), dtype=np.float32)
        )
        assert Z_L.shape == (len(X_L_scaled), int(pretrainer.n_d))

        # Step B & C: Class prototypes from Z_L and nearest-centroid pseudo-labels on Z_U
        pl_latent = compute_nearest_centroid_pseudo_labels(
            Z_labeled=Z_L,
            y_labeled=y_L,
            Z_unlabeled=Z_U,
            expected_classes=expected_ids,
            normalize_l2=normalize_l2,
        )
        audit_l = audit_pseudo_labels(
            y_true_unlabeled=y_U_hidden,
            y_pseudo_unlabeled=pl_latent.y_pseudo,
            expected_classes=expected_ids,
        )
        audit_l["fold_index"] = fold.fold_index
        audit_l["test_condition"] = fold.test_condition
        audit_l["metric_name"] = pl_latent.metric_name
        audit_l["latent_dim"] = int(Z_L.shape[1])
        latent16_pseudo_audits.append(audit_l)

        # Step D & E: Full Fine-Tuning of TabNetClassifier(from_unsupervised=pretrainer) on D_L ∪ (D_U, y_hat)
        y_100_latent = (
            np.concatenate([y_L, pl_latent.y_pseudo], axis=0)
            if len(pl_latent.y_pseudo) > 0
            else y_L
        )
        m_proto_ft = _fit_eval_tabnet_tl_classifier(
            X_100_scaled,
            y_100_latent,
            X_te_scaled,
            y_te,
            expected_ids,
            int(seed),
            ctx.hp,
            pretrainer=pretrainer,
        )
        m_proto_ft["fold_index"] = fold.fold_index
        m_proto_ft["round_index"] = int(round_idx)
        m_proto_ft["round_seed"] = int(seed)
        m_proto_ft["split_signature"] = fold.split_signature
        m_proto_ft["test_condition"] = fold.test_condition
        m_proto_ft["pseudo_label_macro_f1"] = audit_l["pseudo_label_macro_f1"]
        m_proto_ft["pseudo_label_accuracy"] = audit_l["pseudo_label_accuracy"]
        per_model_folds["TabNet_SSDA_Prototype_FT"].append(m_proto_ft)

        # Verify cached pretrainer encoder weights were NOT mutated by from_unsupervised
        pt_enc_after = {
            k: v.detach().cpu().numpy().copy()
            for k, v in pretrainer.network.encoder.state_dict().items()
        }
        pt_enc_diff = max(
            float(np.max(np.abs(pt_enc_after[k] - pt_enc_before[k])))
            for k in pt_enc_before
        )
        assert pt_enc_diff == 0.0, f"Cached TabNetPretrainer encoder mutated: diff={pt_enc_diff}"

        sp_meta = spec_by_fold_idx.get(int(fold.fold_index))
        fold_audit_entry: Dict[str, Any] = {
            "fold_index": fold.fold_index,
            "round_index": int(round_idx),
            "round_seed": int(seed),
            "fold_strategy": str(fold_strategy),
            "loco_grouping_mode": grouping_mode,
            "test_condition": fold.test_condition,
            "class_test_conditions": dict(sp_meta.class_test_conditions) if sp_meta is not None else {},
            "train_conditions": list(fold.train_conditions),
            "split_signature": fold.split_signature,
            "n_labeled_recordings": len(fold.labeled_recording_keys),
            "n_unlabeled_recordings": len(fold.unlabeled_recording_keys),
            "n_test_recordings": len(fold.test_recording_keys),
            "n_labeled_windows": len(l_idxs),
            "n_unlabeled_windows": len(u_idxs),
            "n_test_windows": len(te_idxs),
            "recording_counts_by_class": fold.recording_counts_by_class,
            "window_counts_by_class": fold.window_counts_by_class,
            "rms_ref": float(fold_feats["rms_ref"]),
            "rms_mode": fold_feats["rms_mode"],
            "n_rms_normal_windows": int(fold_feats["n_rms_normal_windows"]),
            "latent16_pseudo_label_accuracy": audit_l["pseudo_label_accuracy"],
            "latent16_pseudo_label_macro_f1": audit_l["pseudo_label_macro_f1"],
        }

        if include_classical:
            # 1. Pure 10%-Only supervised baselines (StandardScaler fitted strictly on X_L_raw; zero D_U usage)
            scaler_10 = StandardScaler()
            X_L_10scaled = scaler_10.fit_transform(X_L_raw).astype(np.float32)
            X_te_10scaled = scaler_10.transform(X_te_raw).astype(np.float32)

            for short_prefix, clf_name in (
                ("RF", "RandomForest"),
                ("SVM", "SVM"),
                ("LightGBM", "LightGBM"),
            ):
                m_10 = _fit_eval_classical_native(
                    clf_name, X_L_10scaled, y_L, X_te_10scaled, y_te, expected_ids, int(seed)
                )
                m_10["fold_index"] = fold.fold_index
                m_10["round_index"] = int(round_idx)
                m_10["round_seed"] = int(seed)
                m_10["split_signature"] = fold.split_signature
                m_10["test_condition"] = fold.test_condition
                per_model_folds[f"{short_prefix}_SSDA_10pctOnly"].append(m_10)

            m_tn10 = _fit_eval_tabnet_tl_classifier(
                X_L_10scaled, y_L, X_te_10scaled, y_te, expected_ids, int(seed), ctx.hp, pretrainer=None
            )
            m_tn10["fold_index"] = fold.fold_index
            m_tn10["round_index"] = int(round_idx)
            m_tn10["round_seed"] = int(seed)
            m_tn10["split_signature"] = fold.split_signature
            m_tn10["test_condition"] = fold.test_condition
            per_model_folds["TabNet_SSDA_10pctOnly_Scratch"].append(m_tn10)

            # 2. Raw 141-d Centroid100 baselines (same L2-normalized nearest-centroid metric on X_L_scaled -> X_U_scaled)
            pl_raw = compute_nearest_centroid_pseudo_labels(
                Z_labeled=X_L_scaled,
                y_labeled=y_L,
                Z_unlabeled=X_U_scaled,
                expected_classes=expected_ids,
                normalize_l2=normalize_l2,
            )
            audit_r = audit_pseudo_labels(
                y_true_unlabeled=y_U_hidden,
                y_pseudo_unlabeled=pl_raw.y_pseudo,
                expected_classes=expected_ids,
            )
            audit_r["fold_index"] = fold.fold_index
            audit_r["test_condition"] = fold.test_condition
            audit_r["metric_name"] = pl_raw.metric_name
            audit_r["feature_dim"] = int(X_L_scaled.shape[1])
            raw141_pseudo_audits.append(audit_r)
            fold_audit_entry["raw141_pseudo_label_accuracy"] = audit_r["pseudo_label_accuracy"]
            fold_audit_entry["raw141_pseudo_label_macro_f1"] = audit_r["pseudo_label_macro_f1"]

            y_100_raw = (
                np.concatenate([y_L, pl_raw.y_pseudo], axis=0)
                if len(pl_raw.y_pseudo) > 0
                else y_L
            )
            for short_prefix, clf_name in (
                ("RF", "RandomForest"),
                ("SVM", "SVM"),
                ("LightGBM", "LightGBM"),
            ):
                m_c100 = _fit_eval_classical_native(
                    clf_name, X_100_scaled, y_100_raw, X_te_scaled, y_te, expected_ids, int(seed)
                )
                m_c100["fold_index"] = fold.fold_index
                m_c100["round_index"] = int(round_idx)
                m_c100["round_seed"] = int(seed)
                m_c100["split_signature"] = fold.split_signature
                m_c100["test_condition"] = fold.test_condition
                per_model_folds[f"{short_prefix}_SSDA_Centroid100"].append(m_c100)

            m_tnc100 = _fit_eval_tabnet_tl_classifier(
                X_100_scaled, y_100_raw, X_te_scaled, y_te, expected_ids, int(seed), ctx.hp, pretrainer=None
            )
            m_tnc100["fold_index"] = fold.fold_index
            m_tnc100["round_index"] = int(round_idx)
            m_tnc100["round_seed"] = int(seed)
            m_tnc100["split_signature"] = fold.split_signature
            m_tnc100["test_condition"] = fold.test_condition
            per_model_folds["TabNet_SSDA_Centroid100_Scratch"].append(m_tnc100)

        fold_manifests.append(fold_audit_entry)

    models_summary = {
        m_name: {
            "summary": _aggregate_loco_fold_metrics(folds_list),
            "per_fold": folds_list,
        }
        for m_name, folds_list in per_model_folds.items()
    }
    pseudo_audit_summary: Dict[str, Any] = {
        "latent_16d": _aggregate_pseudo_label_audits(latent16_pseudo_audits),
    }
    if raw141_pseudo_audits:
        pseudo_audit_summary["raw_141d"] = _aggregate_pseudo_label_audits(raw141_pseudo_audits)

    atomic_write_json(job_dir / "loco_ssda_folds_manifest.json", fold_manifests)

    elapsed = round(time.time() - t0, 3)
    result_payload = {
        "status": "COMPLETED",
        "protocol": "SSDA",
        "da_mode": "ssda_prototype_10pct",
        "source_config": source_config_id,
        "sources": list(SOURCE_CONFIGS[source_config_id]),
        "pretrain_sources": list(
            PRETRAIN_SOURCE_CONFIGS.get(source_config_id, SOURCE_CONFIGS[source_config_id])
        ),
        "target": target_dataset,
        "target_native_classes": native_classes,
        "loco_grouping_mode": grouping_mode,
        "labeled_fraction_per_class": labeled_fraction,
        "min_recordings_per_class": min_rec_per_cls,
        "prototype_metric": (
            "l2_normalized_euclidean_cosine" if normalize_l2 else "euclidean"
        ),
        "rms_reference_scope": "fold_labeled_10pct_normal_only",
        "standard_scaler_scope": {
            "prototype_ft_and_centroid100": "fold_train_100pct_labeled_plus_unlabeled",
            "10pct_only_baselines": "fold_labeled_10pct_only",
        },
        "seed": int(seed),
        "fold_strategy": str(fold_strategy),
        "round_idx": int(round_idx),
        "total_rounds": int(total_rounds),
        "round_seed": int(seed),
        "pretrain_seed": eff_pt_seed,
        "unique_folds_in_schedule": int(ssda_schedule.unique_folds),
        "unique_complete_rounds_in_schedule": int(ssda_schedule.unique_complete_rounds),
        "feature_dimension": 141,
        "n_loco_folds_executed": len(selected_folds),
        "n_loco_folds_total_available": len(all_folds),
        "elapsed_seconds": elapsed,
        "shared_pretrainer_zip": str(pretrainer_zip),
        "pseudo_label_audit": pseudo_audit_summary,
        "loco_ssda_folds_summary": fold_manifests,
        "models": models_summary,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(job_dir / "metrics.json", result_payload)
    atomic_write_json(
        job_dir / "COMPLETED.json",
        {
            "status": "COMPLETED",
            "protocol": "SSDA",
            "da_mode": "ssda_prototype_10pct",
            "source_config": source_config_id,
            "target": target_dataset,
            "loco_grouping_mode": grouping_mode,
            "fold_strategy": str(fold_strategy),
            "round_idx": int(round_idx),
            "total_rounds": int(total_rounds),
            "round_seed": int(seed),
            "pretrain_seed": eff_pt_seed,
            "unique_folds_in_schedule": int(ssda_schedule.unique_folds),
            "unique_complete_rounds_in_schedule": int(ssda_schedule.unique_complete_rounds),
            "seed": int(seed),
            "n_loco_folds_executed": len(selected_folds),
            "elapsed_seconds": elapsed,
            "pseudo_label_latent16_macro_f1_mean": pseudo_audit_summary["latent_16d"]["macro_f1_mean"],
            "pseudo_label_raw141_macro_f1_mean": (
                pseudo_audit_summary["raw_141d"]["macro_f1_mean"]
                if "raw_141d" in pseudo_audit_summary
                else None
            ),
            "models_macro_f1": {
                m_name: float(m_data["summary"]["macro_f1_mean"])
                for m_name, m_data in models_summary.items()
            },
            "timestamp_utc": result_payload["timestamp_utc"],
        },
    )
    return result_payload


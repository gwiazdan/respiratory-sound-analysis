"""Noisy/clean training pairs for denoisers, built from the classifier's train split only.

The classifier pipeline splits every dataset into train/test (``split=0.7, random_state=42``).
A denoiser that saw test recordings during training would leak information into the
classifier's evaluation, so :func:`collect_train_recordings` reproduces the pipeline split
and returns only train recordings. A validation subset for model selection is then held out
from them by patient (:func:`split_by_group`).

Pairs are built exactly the way the denoiser is used at inference time: recordings are
loaded and resampled to the pipeline rate (4 kHz) with the pipeline's own loader, noise is
mixed at 4 kHz, and only then both signals are resampled to the model sample rate.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm

from src.data_pipeline import (
    AudioProcessor,
    MultiDatasetPipelineBuilder,
    _load_feature_audio,
    processed_audio_path,
)
from src.dataset import Dataset, HFLungSoundDataset, ICBHIDataset, SPRSoundDataset
from src.denoising.noise import NoiseSource, mix_at_snr

log = logging.getLogger(__name__)

PIPELINE_SAMPLE_RATE = MultiDatasetPipelineBuilder.FEATURE_SAMPLE_RATE
DATASET_CHOICES = ("spr", "icbhi", "hf")
MIN_RMS = 1e-4  # near-silent segments make SNR meaningless


@dataclass(frozen=True)
class Recording:
    path: Path
    group: str  # patient / recording-day group (disjoint across train/val)
    source: str
    # recording-level annotations, used to check that clean-recording selection does not
    # remove pathological recordings disproportionately and to stratify group val splits
    crackles: bool = False
    wheezes: bool = False
    rhonchi: bool | None = None
    equipment: str = ""


def recording_group(source: str, wav_path: str | Path, patient: object = None) -> str:
    """Return a leak-free group identifier for patient/session-disjoint splitting.

    * Datasets with ``patient_id`` (ICBHI, SPRSound) group by ``(source, patient_id)``.
    * ``HF_Lung_V1`` lacks patient IDs, while its official train/test split is 100%
      calendar-day-disjoint. Grouping by recording calendar day prevents splitting
      15 s ``trunc`` slices (``_0.._3``) and consecutive ``steth`` auscultations
      taken seconds apart from the same patient across train and val.
    """
    if patient is not None and str(patient).strip() != "":
        return f"{source}:{patient}"
    stem = Path(wav_path).stem
    if source == "hf":
        parts = stem.split("_")
        if len(parts) == 3 and parts[0] == "trunc":
            date_parts = parts[1].split("-")
            if len(date_parts) >= 3:
                return f"hf:day:{date_parts[0]}-{date_parts[1]}-{date_parts[2]}"
        if len(parts) == 5 and parts[0] == "steth" and len(parts[1]) == 8 and parts[1].isdigit():
            d = parts[1]
            return f"hf:day:{d[:4]}-{d[4:6]}-{d[6:8]}"
    return f"{source}:{wav_path}"


def _datasets(data_dir: Path, names: Sequence[str]) -> dict[str, Dataset]:
    factories = {
        "spr": lambda: SPRSoundDataset(data_dir / "SPRSound"),
        "icbhi": lambda: ICBHIDataset(
            data_dir / "ICBHI_final_database",
            data_dir / "ICBHI_final_database" / "ICBHI_Challenge_diagnosis.txt",
        ),
        "hf": lambda: HFLungSoundDataset(data_dir),
    }
    unknown = set(names) - set(factories)
    if unknown:
        raise ValueError(f"Unknown datasets {sorted(unknown)}; choose from {DATASET_CHOICES}.")
    return {name: factories[name]() for name in names}


RECORDING_LABELS = ("crackles", "wheezes", "rhonchi")


def recording_table(
    data_dir: Path,
    datasets: Sequence[str] = DATASET_CHOICES,
    split: float = 0.7,
    random_state: int = 42,
    filesystem_order: bool = False,
) -> pd.DataFrame:
    """One row per recording of the pipeline train/test split (by patient).

    Rows are sorted by dataset, part and ``recording_id`` (the file name, unique across the
    datasets and independent of where a dataset is unpacked), so the order is the same on
    every machine. ``filesystem_order=True`` keeps the order in which
    the files were found instead (the order of predictions saved before the sorting was added).

    Columns: ``wav_path``, ``recording_id``, ``group`` (:func:`recording_group`), ``source``,
    ``equipment``, ``part`` (``train`` / ``test``) and the recording-level labels
    :data:`RECORDING_LABELS` as nullable booleans (``<NA>`` = the dataset does not annotate that class). The same
    table feeds the classifiers (:func:`src.classification.data.collect_recordings`) and the
    denoisers (:func:`collect_train_recordings`), so both use one split.
    """
    rows: list[dict[str, object]] = []
    for name, dataset in _datasets(data_dir, datasets).items():
        parts = dict(
            zip(("train", "test"), dataset.get_train_test(split, random_state), strict=True)
        )
        for part, frame in parts.items():
            present = [label for label in RECORDING_LABELS if label in frame.columns]
            labels = frame.groupby("wav_path")[present].max().astype("boolean")
            for row in frame.drop_duplicates("wav_path").itertuples(index=False):
                wav_path = str(row.wav_path)
                rows.append(
                    {
                        "wav_path": wav_path,
                        "group": recording_group(name, wav_path, getattr(row, "patient_id", None)),
                        "source": name,
                        "equipment": str(getattr(row, "recording_equipment", "") or ""),
                        "part": part,
                        **{
                            label: labels.loc[row.wav_path, label] if label in present else pd.NA
                            for label in RECORDING_LABELS
                        },
                    }
                )
            if part == "train":
                log.info("%s: %d train recordings", name, frame["wav_path"].nunique())
    table = pd.DataFrame(rows)
    for label in RECORDING_LABELS:
        table[label] = table[label].astype("boolean")
    table.insert(1, "recording_id", [recording_id(p) for p in table["wav_path"]])
    duplicated = table["recording_id"].duplicated(keep=False)
    if duplicated.any():
        examples = table.loc[duplicated, "wav_path"].head(4).tolist()
        raise ValueError(f"recording file names are not unique, e.g. {examples}")
    return table if filesystem_order else canonical_order(table, datasets)


def canonical_order(table: pd.DataFrame, datasets: Sequence[str] = DATASET_CHOICES) -> pd.DataFrame:
    """Rows of :func:`recording_table` sorted by dataset, part and ``recording_id``.

    ``rglob`` order depends on the file system, so sorting gives the same rows in the same
    order on every machine (saved predictions are then portable between computers).
    """
    source_rank = {name: i for i, name in enumerate(datasets)}
    part_rank = {"train": 0, "val": 0, "test": 1}
    return (
        table.assign(_source=table["source"].map(source_rank), _part=table["part"].map(part_rank))
        .sort_values(["_source", "_part", "recording_id"], kind="stable")
        .drop(columns=["_source", "_part"])
        .reset_index(drop=True)
    )


def recording_id(wav_path: str | Path) -> str:
    """Identifier of a recording that is the same on every machine: its file name.

    Paths differ between machines (e.g. SPRSound unpacked flat or as the full repository with
    copies of the files in several folders); the file names are unique across the datasets.
    """
    return PurePosixPath(str(wav_path).replace("\\", "/")).name


def recordings_from_table(table: pd.DataFrame) -> list[Recording]:
    """:class:`Recording` objects for the rows of :func:`recording_table` (in order)."""
    return [
        Recording(
            Path(path),
            group,
            source,
            crackles=bool(crackles) if not pd.isna(crackles) else False,
            wheezes=bool(wheezes) if not pd.isna(wheezes) else False,
            rhonchi=None if pd.isna(rhonchi) else bool(rhonchi),  # None = not annotated (ICBHI)
            equipment=equipment,
        )
        for path, group, source, equipment, crackles, wheezes, rhonchi in table[
            ["wav_path", "group", "source", "equipment", *RECORDING_LABELS]
        ].itertuples(index=False)
    ]


def collect_train_recordings(
    data_dir: Path,
    datasets: Sequence[str] = DATASET_CHOICES,
    split: float = 0.7,
    random_state: int = 42,
) -> list[Recording]:
    """Recordings from the classifier *train* split (same split as the pipeline)."""
    table = recording_table(data_dir, datasets, split, random_state)
    return recordings_from_table(table[table["part"] == "train"])


def _split_source_groups(
    recs: Sequence[Recording],
    val_fraction: float,
    rng: np.random.Generator,
    n_trials: int = 400,
) -> set[str]:
    """Select a subset of groups for one source matching ``val_fraction`` and label/equipment rates."""
    by_group: dict[str, list[Recording]] = {}
    for rec in recs:
        by_group.setdefault(rec.group, []).append(rec)
    group_names = sorted(by_group)
    n_groups = len(group_names)
    if n_groups <= 1:
        return set(group_names)

    n_total = len(recs)
    target_rows = max(1, round(n_total * val_fraction))
    target_groups = max(1, min(n_groups - 1, round(n_groups * val_fraction)))

    # Build per-group count matrix: [rows, crackles, wheezes, rhonchi_pos, rhonchi_valid, equip_0, ...]
    equipments = sorted({r.equipment for r in recs if r.equipment})
    equip_idx = {eq: i for i, eq in enumerate(equipments)}
    n_cols = 5 + len(equipments)
    mat = np.zeros((n_groups, n_cols), dtype=np.float64)
    for gi, gname in enumerate(group_names):
        g_recs = by_group[gname]
        mat[gi, 0] = len(g_recs)
        mat[gi, 1] = sum(1 for r in g_recs if r.crackles)
        mat[gi, 2] = sum(1 for r in g_recs if r.wheezes)
        mat[gi, 3] = sum(1 for r in g_recs if r.rhonchi is True)
        mat[gi, 4] = sum(1 for r in g_recs if r.rhonchi is not None)
        for r in g_recs:
            if r.equipment in equip_idx:
                mat[gi, 5 + equip_idx[r.equipment]] += 1.0

    totals = mat.sum(axis=0)
    full_c_rate = totals[1] / max(totals[0], 1.0)
    full_w_rate = totals[2] / max(totals[0], 1.0)
    full_r_rate = totals[3] / max(totals[4], 1.0) if totals[4] > 0 else 0.0
    full_eq_rates = totals[5:] / max(totals[0], 1.0) if len(equipments) > 1 else np.empty(0)

    def _cost(indices: list[int]) -> float:
        sub = mat[indices].sum(axis=0)
        rows = sub[0]
        if rows <= 0 or rows >= n_total:
            return float("inf")
        row_err = abs(rows - target_rows) / max(target_rows, 1.0)
        c_err = abs(sub[1] / rows - full_c_rate)
        w_err = abs(sub[2] / rows - full_w_rate)
        r_err = (
            abs(sub[3] / max(sub[4], 1.0) - full_r_rate) if totals[4] > 0 and sub[4] > 0 else 0.0
        )
        # Penalize missing positives for any label present in the source.
        miss_pen = 0.0
        if totals[1] > 0 and (sub[1] == 0 or sub[1] == rows):
            miss_pen += 5.0
        if totals[2] > 0 and (sub[2] == 0 or sub[2] == rows):
            miss_pen += 5.0
        if totals[3] > 0 and (sub[3] == 0 or sub[3] == sub[4]):
            miss_pen += 5.0
        eq_err = float(np.abs(sub[5:] / rows - full_eq_rates).sum()) if len(equipments) > 1 else 0.0
        return float(1.5 * row_err + 2.0 * (c_err + w_err + r_err) + 1.5 * eq_err + miss_pen)

    best_indices: list[int] | None = None
    best_cost = float("inf")
    for _ in range(n_trials):
        perm = rng.permutation(n_groups)
        # Grow candidate group set around target_rows (and target_groups) and check prefixes.
        cum_rows = 0.0
        chosen: list[int] = []
        for idx in perm:
            g_idx = int(idx)
            if len(chosen) >= n_groups - 1:
                break
            chosen.append(g_idx)
            cum_rows += mat[g_idx, 0]
            if cum_rows >= 0.7 * target_rows or len(chosen) >= target_groups:
                c = _cost(chosen)
                if c < best_cost:
                    best_cost = c
                    best_indices = list(chosen)
            if cum_rows >= 1.35 * target_rows and len(chosen) >= target_groups:
                break

    if best_indices is None:
        best_indices = list(range(target_groups))
    return {group_names[i] for i in best_indices}


def split_by_group(
    recordings: Sequence[Recording], val_fraction: float = 0.1, seed: int = 0
) -> tuple[list[Recording], list[Recording]]:
    """Hold out ``val_fraction`` of each source's recordings by disjoint group.

    Stratifies independently within every ``source`` so that validation preserves
    per-source sample share, equipment mix, and multi-label prevalence without
    ever splitting a group (patient or recording day) across train and val.
    """
    rng = np.random.default_rng(seed)
    sources = sorted({rec.source for rec in recordings})
    val_groups: set[str] = set()
    for src in sources:
        src_recs = [rec for rec in recordings if rec.source == src]
        val_groups.update(_split_source_groups(src_recs, val_fraction, rng))
    train = [rec for rec in recordings if rec.group not in val_groups]
    val = [rec for rec in recordings if rec.group in val_groups]
    return train, val


def _cache_file(recording: Recording, cache_dir: Path) -> Path:
    digest = hashlib.sha1(str(recording.path).encode("utf-8"), usedforsecurity=False)
    return cache_dir / f"{recording.source}_{recording.path.stem}_{digest.hexdigest()[:10]}.npy"


def _resolve_cache_file(
    recording: Recording, cache_dir: Path, audio_dir: Path | None = None
) -> Path:
    """Prefer an existing shared ``audio_dir`` file (from ``save_processed_audio``) if present."""
    if audio_dir is not None:
        shared = processed_audio_path(recording.path, audio_dir)
        if shared.is_file():
            return shared
    return _cache_file(recording, cache_dir)


def _cache_recording(
    recording: Recording,
    cache_dir: Path,
    audio_preprocessor: AudioProcessor | None = None,
) -> None:
    target = _cache_file(recording, cache_dir)
    if target.exists():
        return
    audio, _ = _load_feature_audio(str(recording.path), PIPELINE_SAMPLE_RATE, audio_preprocessor)
    temporary = target.with_suffix(".tmp.npy")
    np.save(temporary, np.asarray(audio, dtype=np.float16))
    temporary.replace(target)


def build_cache(
    recordings: Sequence[Recording],
    cache_dir: Path,
    n_jobs: int = -1,
    audio_preprocessor: AudioProcessor | None = None,
    audio_dir: Path | None = None,
) -> None:
    """Resample (and optionally preprocess) every recording at 4 kHz once as float16 ``.npy``.

    Recordings already present in ``audio_dir`` (built with the same ``audio_preprocessor``)
    are skipped so no duplicate files are written into ``cache_dir``.
    """
    missing = [
        rec for rec in recordings if not _resolve_cache_file(rec, cache_dir, audio_dir).exists()
    ]
    if not missing:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=n_jobs)(
        delayed(_cache_recording)(rec, cache_dir, audio_preprocessor)
        for rec in tqdm(missing, desc=f"Caching recordings at {PIPELINE_SAMPLE_RATE} Hz")
    )


def resample(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    divisor = gcd(source_sr, target_sr)
    return np.asarray(
        resample_poly(audio, target_sr // divisor, source_sr // divisor), dtype=np.float32
    )


class NoisyCleanDataset(TorchDataset[tuple[torch.Tensor, torch.Tensor]]):
    """``(clean, noisy)`` pairs of ``segment_seconds`` at ``model_sample_rate``.

    Training mode draws a fresh time shift, noise sample and SNR on every access; eval mode
    fixes them with ``seed`` so validation scores are comparable across epochs.
    """

    def __init__(
        self,
        recordings: Sequence[Recording],
        cache_dir: Path,
        noise: NoiseSource,
        snrs_db: Sequence[float],
        segment_seconds: float,
        model_sample_rate: int,
        train: bool = True,
        seed: int = 0,
        max_segments: int | None = None,
        audio_dir: Path | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.audio_dir = audio_dir
        self.noise = noise
        self.snrs = tuple(snrs_db)
        self.segment_len = int(segment_seconds * PIPELINE_SAMPLE_RATE)
        self.model_sample_rate = model_sample_rate
        self.train = train
        self.seed = seed
        self.files = [_resolve_cache_file(rec, cache_dir, audio_dir) for rec in recordings]
        self.index = self._segment_index()
        if max_segments is not None and len(self.index) > max_segments:
            picks = np.random.default_rng(seed).choice(len(self.index), max_segments, replace=False)
            self.index = [self.index[i] for i in sorted(picks)]
        self._audio: dict[int, np.ndarray] = {}

    def _segment_index(self) -> list[tuple[int, int]]:
        index: list[tuple[int, int]] = []
        for file_id, path in enumerate(self.files):
            audio = np.load(path, mmap_mode="r")
            for k in range(max(1, audio.size // self.segment_len)):
                segment = audio[k * self.segment_len : (k + 1) * self.segment_len]
                if segment.size and np.sqrt(np.mean(np.square(segment))) >= MIN_RMS:
                    index.append((file_id, k * self.segment_len))
        return index

    def __len__(self) -> int:
        return len(self.index)

    def _get_audio(self, file_id: int) -> np.ndarray:
        if file_id not in self._audio:
            self._audio[file_id] = np.load(self.files[file_id], mmap_mode="r")
        return self._audio[file_id]

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        file_id, start = self.index[item]
        audio = self._get_audio(file_id)
        if self.train:
            rng = np.random.default_rng()
            half = self.segment_len // 2
            start = int(
                np.clip(start + rng.integers(-half, half), 0, max(audio.size - self.segment_len, 0))
            )
        else:
            rng = np.random.default_rng(self.seed * 1_000_003 + item)

        if audio.size < self.segment_len:  # short recordings are repeat-padded
            audio = np.tile(audio, int(np.ceil(self.segment_len / max(audio.size, 1))))
            start = 0
        clean = np.array(audio[start : start + self.segment_len], dtype=np.float32)
        snr = float(self.snrs[int(rng.integers(0, len(self.snrs)))])
        noisy = mix_at_snr(clean, self.noise.sample(self.segment_len, rng), snr)

        clean = resample(clean, PIPELINE_SAMPLE_RATE, self.model_sample_rate)
        noisy = resample(noisy, PIPELINE_SAMPLE_RATE, self.model_sample_rate)
        return torch.from_numpy(clean), torch.from_numpy(noisy)


def si_sdr(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale-invariant SDR in dB per row of ``(batch, samples)`` tensors."""
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    reference = reference - reference.mean(dim=-1, keepdim=True)
    alpha = (estimate * reference).sum(-1, keepdim=True) / (
        reference.pow(2).sum(-1, keepdim=True) + eps
    )
    target = alpha * reference
    residual = estimate - target
    return 10 * torch.log10(target.pow(2).sum(-1) / (residual.pow(2).sum(-1) + eps) + eps)

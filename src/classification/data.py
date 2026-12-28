"""Recordings, labels and the train / validation / test split shared by every classifier.

Train and test are the pipeline split by patient
(:func:`src.denoising.training_data.recording_table`); ``val`` is held out from train by
patient exactly like the denoiser validation set (same ``val_fraction`` and ``seed``), so no
classifier or denoiser ever sees a test or validation patient while training.

Rows are sorted by ``rel_path`` (the path relative to ``data/``), so they are in the same order
on every machine. :func:`collect_recordings` also remembers the recording ids of the last split
(:func:`active_split`): saved predictions store them and are realigned by them when loaded
(:mod:`src.classification.evaluation`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_pipeline import MultiDatasetPipelineBuilder
from src.denoising.training_data import (
    DATASET_CHOICES,
    RECORDING_LABELS,
    canonical_order,
    recording_table,
    recordings_from_table,
    split_by_group,
)

SAMPLE_RATE = MultiDatasetPipelineBuilder.FEATURE_SAMPLE_RATE  # cached recordings, 4 kHz
TARGETS = RECORDING_LABELS  # ("crackles", "wheezes", "rhonchi")
SPLIT_PARTS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitIds:
    """``rel_path`` of the recordings of every part, in table order, and their labels.

    ``legacy`` holds the orders that predictions saved before the sorting may be in: this
    machine's file-system order and the order Windows (NTFS) gives, reconstructed from the
    paths, so files made on Windows can be read on Linux too. Which one a file uses is checked
    against its ``history.csv`` (:func:`src.classification.evaluation.load_predictions`).
    """

    current: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    legacy: dict[str, dict[str, np.ndarray]]


_ACTIVE_SPLIT: SplitIds | None = None


def active_split() -> SplitIds | None:
    """Recording ids of the split from the last :func:`collect_recordings` call."""
    return _ACTIVE_SPLIT


def collect_recordings(
    data_dir: Path,
    datasets: Sequence[str] = DATASET_CHOICES,
    split: float = 0.7,
    random_state: int = 42,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per recording: ``wav_path``, ``group``, ``source``, ``equipment``, ``part`` and labels.

    ``part`` is ``train`` / ``val`` / ``test``; labels are nullable booleans (``<NA>`` = the
    dataset does not annotate that class, e.g. rhonchi in ICBHI). Rows are sorted by
    ``rel_path`` within each dataset and part; the split is also remembered for saving and
    loading predictions (:func:`active_split`).
    """
    global _ACTIVE_SPLIT
    found = recording_table(data_dir, datasets, split, random_state, filesystem_order=True)
    train = found[found["part"] == "train"]
    _, val = split_by_group(recordings_from_table(train), val_fraction=val_fraction, seed=seed)
    val_paths = {str(rec.path) for rec in val}
    found.loc[found["wav_path"].isin(val_paths) & (found["part"] == "train"), "part"] = "val"
    table = canonical_order(found, datasets)
    windows = found.iloc[sorted(range(len(found)), key=_windows_key(found, data_dir))]
    _ACTIVE_SPLIT = SplitIds(
        current=_ids_by_part(table),
        labels={part: labels_array(table[table["part"] == part]) for part in SPLIT_PARTS},
        legacy={"filesystem": _ids_by_part(found), "windows": _ids_by_part(windows)},
    )
    return table


def _ids_by_part(table: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        part: table.loc[table["part"] == part, "rel_path"].to_numpy(dtype=str)
        for part in SPLIT_PARTS
    }


_SPR_TEST_DIR_RANK = {
    "test2022_json/inter_test_json": 2,
    "test2022_json/intra_test_json": 3,
    "test2023_json": 4,
    "test2024_json": 5,
    "test2025_json": 6,
}


def _windows_key(table: pd.DataFrame, data_dir: Path) -> Callable[[int], tuple[object, ...]]:
    """Sort key of row ``i`` giving the order the datasets list their files in on Windows.

    The loaders walk the annotation files; on NTFS they come case-insensitively sorted by
    folder and name. Used only to read predictions saved on Windows before rows were sorted.
    """
    spr_dir = Path(data_dir) / "SPRSound"
    spr_json = {p.stem: p.relative_to(spr_dir).as_posix() for p in spr_dir.rglob("*.json")}
    sources = table["source"].astype(str).to_numpy()
    paths = table["wav_path"].astype(str).to_numpy()

    def key(i: int) -> tuple[object, ...]:
        path = Path(paths[i])
        if sources[i] == "spr":
            relative = spr_json.get(path.stem, "")
            folder, name = relative.rpartition("/")[0], relative.rpartition("/")[2]
            if folder == "train2022_json":
                patient = name.split("_")[0]
                return (0, 0 if patient.isdigit() and int(patient) >= 65099000 else 1, name.upper())
            return (0, _SPR_TEST_DIR_RANK.get(folder, 7), name.upper())
        if sources[i] == "icbhi":
            return (1, 0, f"{path.stem}.txt".upper())
        return (2, 1 if "HF_Lung_V1_IP-main" in paths[i] else 0, f"{path.stem}_label.txt".upper())

    return key


def domain_keys(recordings: pd.DataFrame) -> np.ndarray:
    """Return ``source:equipment`` domain labels (e.g. ``hf:steth``, ``hf:trunc``, ``spr:``)."""
    sources = recordings["source"].astype(str)
    equipments = recordings["equipment"].fillna("").astype(str)
    return np.asarray((sources + ":" + equipments).to_numpy(), dtype=object)


def labels_array(recordings: pd.DataFrame) -> np.ndarray:
    """Return ``(recordings, classes)`` float32 targets with ``1.0 / 0.0 / np.nan``."""
    return np.asarray(
        recordings[list(TARGETS)].to_numpy(dtype=np.float32, na_value=np.nan),
        dtype=np.float32,
    )


def auc_per_class(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """ROC AUC of every class on its annotated rows; NaN when a class has one label only."""
    aucs: list[float] = []
    for k in range(y.shape[1]):
        valid = ~np.isnan(y[:, k])
        yk = y[valid, k]
        if len(yk) > 0 and 0 < yk.sum() < len(yk):
            aucs.append(float(roc_auc_score(yk, p[valid, k])))
        else:
            aucs.append(np.nan)
    return np.array(aucs, dtype=float)

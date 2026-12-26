"""Recordings, labels and the train / validation / test split shared by every classifier.

Train and test are the pipeline split by patient
(:func:`src.denoising.training_data.recording_table`); ``val`` is held out from train by
patient exactly like the denoiser validation set (same ``val_fraction`` and ``seed``), so no
classifier or denoiser ever sees a test or validation patient while training.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_pipeline import MultiDatasetPipelineBuilder
from src.denoising.training_data import (
    DATASET_CHOICES,
    RECORDING_LABELS,
    recording_table,
    recordings_from_table,
    split_by_group,
)

SAMPLE_RATE = MultiDatasetPipelineBuilder.FEATURE_SAMPLE_RATE  # cached recordings, 4 kHz
TARGETS = RECORDING_LABELS  # ("crackles", "wheezes", "rhonchi")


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
    dataset does not annotate that class, e.g. rhonchi in ICBHI).
    """
    table = recording_table(data_dir, datasets, split, random_state)
    train = table[table["part"] == "train"]
    _, val = split_by_group(recordings_from_table(train), val_fraction=val_fraction, seed=seed)
    val_paths = {str(rec.path) for rec in val}
    table.loc[table["wav_path"].isin(val_paths) & (table["part"] == "train"), "part"] = "val"
    return table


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

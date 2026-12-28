"""Results and denoisers copied between machines: row order of predictions and variant keys."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.classification import data, evaluation
from src.classification.data import SplitIds
from src.denoising.training_data import canonical_order, recording_id
from src.runtime import legacy_variant_key, migrate_variant_folders, variant_key

N_VAL, N_TEST = 40, 30


def _split(legacy_val: np.ndarray, legacy_test: np.ndarray) -> tuple[SplitIds, np.ndarray]:
    rng = np.random.default_rng(0)
    current = {
        "train": np.array([], dtype=str),
        "val": np.array([f"v{i:03d}.wav" for i in range(N_VAL)]),
        "test": np.array([f"t{i:03d}.wav" for i in range(N_TEST)]),
    }
    labels = {
        "train": np.zeros((0, 3), dtype=np.float32),
        "val": rng.integers(0, 2, (N_VAL, 3)).astype(np.float32),
        "test": rng.integers(0, 2, (N_TEST, 3)).astype(np.float32),
    }
    legacy = {
        "filesystem": {"train": current["train"], "val": legacy_val, "test": legacy_test},
        "windows": {"train": current["train"], "val": current["val"], "test": current["test"]},
    }
    return SplitIds(current=current, labels=labels, legacy=legacy), labels["val"]


@pytest.fixture
def split(monkeypatch: pytest.MonkeyPatch) -> SplitIds:
    rng = np.random.default_rng(1)
    base, _ = _split(np.array([]), np.array([]))
    ids, _ = _split(rng.permutation(base.current["val"]), rng.permutation(base.current["test"]))
    monkeypatch.setattr(data, "_ACTIVE_SPLIT", ids)
    return ids


def _scores(labels: np.ndarray, seed: int) -> np.ndarray:
    """Probabilities that separate the classes well (AUC clearly above 0.5)."""
    noise = np.random.default_rng(seed).normal(0, 0.3, labels.shape)
    return 1 / (1 + np.exp(-(2 * labels - 1 + noise)))


def test_canonical_order_ignores_the_order_files_were_found() -> None:
    table = pd.DataFrame(
        {
            "recording_id": ["b.wav", "a.wav", "c.wav", "d.wav"],
            "source": ["icbhi", "spr", "spr", "icbhi"],
            "part": ["test", "train", "test", "train"],
        }
    )
    shuffled = table.sample(frac=1, random_state=3)
    datasets = ("spr", "icbhi", "hf")
    assert canonical_order(table, datasets)["recording_id"].tolist() == [
        "a.wav",
        "c.wav",
        "d.wav",
        "b.wav",
    ]
    pd.testing.assert_frame_equal(
        canonical_order(table, datasets), canonical_order(shuffled, datasets)
    )


def test_recording_id_ignores_the_folder_layout() -> None:
    assert recording_id("C:\\data\\SPRSound\\Detection\\train_detection_wav\\x_1.wav") == "x_1.wav"
    assert recording_id("/home/n/data/SPRSound/train2022_wav/x_1.wav") == "x_1.wav"


def test_predictions_follow_their_ids(tmp_path: Path, split: SplitIds) -> None:
    val = _scores(split.labels["val"], 0)
    test = _scores(split.labels["test"], 1)
    evaluation.save_predictions(tmp_path, val=val, test=test)

    # The same file written by a machine with another row order and folder layout
    # (older files stored paths relative to data/ instead of file names).
    perm_val, perm_test = (
        np.random.default_rng(5).permutation(N_VAL),
        np.random.default_rng(6).permutation(N_TEST),
    )
    other = tmp_path / "other"
    other.mkdir()
    np.savez(
        other / "predictions.npz",
        val=val[perm_val],
        test=test[perm_test],
        val_ids=np.array([f"SPRSound/a/{x}" for x in split.current["val"][perm_val]]),
        test_ids=np.array([f"SPRSound\\b\\{x}" for x in split.current["test"][perm_test]]),
    )
    for directory in (tmp_path, other):
        loaded = evaluation.load_predictions(directory)
        np.testing.assert_array_equal(loaded["val"], val)
        np.testing.assert_array_equal(loaded["test"], test)


def _write_history(directory: Path, val_auc: np.ndarray) -> None:
    pd.DataFrame(
        {"epoch": [1, 2], **{f"val_auc_{t}": [0.5, val_auc[k]] for k, t in enumerate(data.TARGETS)}}
    ).to_csv(directory / "history.csv", index=False)
    (directory / "config.json").write_text(json.dumps({"best_epoch": 2, "best_epochs": [2, 2, 2]}))


def test_old_file_is_matched_to_its_order_and_converted(tmp_path: Path, split: SplitIds) -> None:
    val = _scores(split.labels["val"], 0)
    test = _scores(split.labels["test"], 1)
    # An old file (no ids) saved in this machine's file-system order.
    order_val = pd.Index(split.current["val"]).get_indexer(split.legacy["filesystem"]["val"])
    order_test = pd.Index(split.current["test"]).get_indexer(split.legacy["filesystem"]["test"])
    np.savez(tmp_path / "predictions.npz", val=val[order_val], test=test[order_test])
    _write_history(tmp_path, data.auc_per_class(split.labels["val"], val))

    loaded = evaluation.load_predictions(tmp_path)
    np.testing.assert_array_equal(loaded["val"], val)
    np.testing.assert_array_equal(loaded["test"], test)
    with np.load(tmp_path / "predictions.npz") as stored:  # rewritten with ids
        assert "val_ids" in stored.files
        assert "test_ids" in stored.files


def test_old_file_in_an_unknown_order_is_refused(tmp_path: Path, split: SplitIds) -> None:
    val = _scores(split.labels["val"], 0)
    shuffled = np.random.default_rng(9).permutation(N_VAL)
    np.savez(tmp_path / "predictions.npz", val=val[shuffled], test=_scores(split.labels["test"], 1))
    _write_history(tmp_path, data.auc_per_class(split.labels["val"], val))
    with pytest.raises(evaluation.UnknownRowOrderError):
        evaluation.load_predictions(tmp_path)
    with np.load(tmp_path / "predictions.npz") as stored:  # left untouched
        assert "val_ids" not in stored.files


def test_old_file_without_history_is_treated_as_missing(tmp_path: Path, split: SplitIds) -> None:
    np.savez(
        tmp_path / "predictions.npz",
        val=_scores(split.labels["val"], 0),
        test=_scores(split.labels["test"], 1),
    )
    assert not evaluation.has_valid_run(tmp_path)


def test_denoiser_key_survives_copying(tmp_path: Path) -> None:
    run = "manner_pre_x"
    original = tmp_path / "a" / run
    original.mkdir(parents=True)
    (original / "best.pt").write_bytes(b"weights" * 100)
    copy = tmp_path / "b" / run
    shutil.copytree(original, copy)
    os.utime(copy / "best.pt", (1_000_000_000, 1_000_000_000))  # a copy gets another mtime
    assert legacy_variant_key(run, tmp_path / "a") != legacy_variant_key(run, tmp_path / "b")
    assert variant_key(run, tmp_path / "a") == variant_key(run, tmp_path / "b")


def test_folders_with_the_old_key_are_renamed(tmp_path: Path) -> None:
    old, new = "manner_pre_x_100_200", "manner_pre_x_abc123"
    (tmp_path / "models" / "classifier_mel" / f"{old}_dombal_cap30" / "seed0").mkdir(parents=True)
    (tmp_path / "models" / "classifier_beats" / "frozen" / old).mkdir(parents=True)
    (tmp_path / "models" / "classifier_mel" / f"{old}9_other").mkdir(parents=True)  # other key
    renamed = migrate_variant_folders(old, new, [tmp_path / "models"])
    assert sorted(p.name for p in renamed) == [new, f"{new}_dombal_cap30"]
    assert (tmp_path / "models" / "classifier_mel" / f"{new}_dombal_cap30" / "seed0").is_dir()
    assert (tmp_path / "models" / "classifier_mel" / f"{old}9_other").is_dir()

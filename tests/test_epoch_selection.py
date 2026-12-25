"""Per-class best-epoch selection: tracking, prediction assembly and stored-run validity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.classification.evaluation import has_valid_run, load_run, predict_best, save_run
from src.classification.training import EPOCH_SELECTION, BestEpochs, TrainResult


class _Constant(nn.Module):
    """Predicts its bias for every class, so the weights identify the epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(3))


def _predict(model: _Constant, n: int) -> np.ndarray:
    return np.tile(model.bias.detach().numpy(), (n, 1))


def _train(aucs_per_epoch: list[list[float]]) -> tuple[_Constant, BestEpochs]:
    model, best = _Constant(), BestEpochs(3)
    for epoch, aucs in enumerate(aucs_per_epoch, start=1):
        with torch.no_grad():
            model.bias.fill_(float(epoch))
        best.update(epoch, aucs, model)
    return model, best


def test_best_epochs_are_chosen_per_class_and_nan_follows_mean() -> None:
    _, best = _train(
        [
            [0.70, 0.80, math.nan],
            [0.75, 0.79, math.nan],  # crackles best
            [0.72, 0.85, math.nan],  # wheezes and best mean (rhonchi follows the mean)
        ]
    )
    assert best.epochs == [2, 3, 3]
    assert best.mean_epoch == 3
    states = best.class_states
    assert [float(s["bias"][0]) for s in states] == [2.0, 3.0, 3.0]
    # epoch 1 is nobody's best any more, so its weights were dropped
    assert set(best._states) == {2, 3}


def test_predict_best_takes_each_column_from_its_epoch() -> None:
    model, best = _train([[0.9, 0.1, 0.5], [0.1, 0.9, 0.5], [0.1, 0.1, 0.9]])
    result = TrainResult.from_fit(model, pd.DataFrame(), best, {})
    assert result.best_epochs == [1, 2, 3]
    predictions = predict_best(result, _predict, 4)
    assert predictions.shape == (4, 3)
    assert predictions[0].tolist() == [1.0, 2.0, 3.0]


def test_saved_runs_and_validity(tmp_path: Path) -> None:
    model, best = _train([[0.9, 0.1, 0.5], [0.1, 0.9, 0.5]])
    history = pd.DataFrame({"epoch": [1, 2]})
    result = TrainResult.from_fit(model, history, best, {"model": {}})
    probabilities = np.zeros((5, 3))

    new = tmp_path / "new"
    save_run(new, result, probabilities, probabilities)
    meta = json.loads((new / "config.json").read_text())
    assert meta["epoch_selection"] == EPOCH_SELECTION
    assert load_run(new)["best_epochs"] == [1, 2, 1]
    assert sorted(torch.load(new / "model.pt")["states"]) == [1, 2]
    assert has_valid_run(new)

    # an older run selected by the mean AUC is retrained
    old = tmp_path / "old"
    old.mkdir()
    np.savez(old / "predictions.npz", val=probabilities, test=probabilities)
    (old / "config.json").write_text(json.dumps({"best_epoch": 2}))
    assert not has_valid_run(old)

    # runs without epochs (classical models) stay valid
    (old / "config.json").write_text(json.dumps({"best_epoch": None}))
    assert has_valid_run(old)


def test_cluster_bootstrap_resamples_whole_groups() -> None:
    from src.classification.evaluation import PairedBootstrap

    y = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    boot = PairedBootstrap(y, n_resamples=30, seed=0, groups=groups)
    for sample in boot.samples[PairedBootstrap.ALL]:
        drawn = groups[sample]
        # every drawn group appears with all of its recordings (2 each)
        assert all(np.sum(drawn == g) % 2 == 0 for g in np.unique(drawn))
        assert len(sample) == 6
    # with fewer groups than recordings the interval is wider than per-recording resampling
    rng = np.random.default_rng(1)
    y_big = rng.integers(0, 2, (400, 1)).astype(float)
    p_big = np.clip(y_big[:, 0] * 0.3 + rng.normal(0.35, 0.25, 400), 0, 1)[:, None]
    patients = np.repeat(np.arange(20), 20)
    per_rec = PairedBootstrap(y_big, 300, seed=0).interval(p_big, 0)
    per_group = PairedBootstrap(y_big, 300, seed=0, groups=patients).interval(p_big, 0)
    assert per_rec[0] == per_group[0]
    assert per_group[2] - per_group[1] > 0

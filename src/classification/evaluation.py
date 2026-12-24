"""Evaluation shared by the classification notebooks (07-13).

Every model is trained with several seeds; a *run* is the probabilities of one seed on the
validation and test recordings (``predictions.npz``), stored next to its training history.
Runs are kept in a dict keyed by ``(model, audio variant, seed)``; the *ensemble* of a model
and variant is the mean probability over its seeds.

* **metrics** - AUC (threshold-free) and sensitivity, specificity, ICBHI score and F1 at the
  threshold chosen on the validation set (Youden's J), never on the test set,
* **paired bootstrap** - resampling test recordings with replacement, ΔAUC of two models on
  the same resamples and its 95% interval,
* **late fusion** - weighted mean of the members' logits, weights per class chosen on the
  validation set from a 0.05 grid on the simplex.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from src.classification.mel_cnn import TARGETS

PARTS = ("val", "test")
FUSION_GRID = np.round(np.linspace(0, 1, 21), 2)

Run = dict[str, Any]  # "val", "test" (probabilities), "history", "best_epoch"
RunKey = tuple[str, str, int]  # (model, audio variant, seed)


# --------------------------------------------------------------------------- #
# Stored runs
# --------------------------------------------------------------------------- #
def save_run(
    directory: Path, result: Any, val: np.ndarray, test: np.ndarray, weights: bool = True
) -> None:
    """Save a trained run: probabilities, history, configs and (optionally) the weights."""
    directory.mkdir(parents=True, exist_ok=True)
    if weights:
        torch.save(result.model.state_dict(), directory / "model.pt")
    result.history.to_csv(directory / "history.csv", index=False)
    (directory / "config.json").write_text(
        json.dumps({**result.configs, "best_epoch": result.best_epoch}, indent=2, default=str)
    )
    np.savez(directory / "predictions.npz", val=val, test=test)


def load_run(directory: Path) -> Run:
    stored = np.load(directory / "predictions.npz")
    history = directory / "history.csv"
    config = directory / "config.json"
    return {
        "val": stored["val"],
        "test": stored["test"],
        "history": pd.read_csv(history) if history.exists() else None,
        "best_epoch": json.loads(config.read_text())["best_epoch"] if config.exists() else None,
    }


def has_valid_run(directory: Path, n_classes: int = len(TARGETS)) -> bool:
    """Whether ``directory`` has ``predictions.npz`` matching ``n_classes``."""
    path = directory / "predictions.npz"
    if not path.exists():
        return False
    with np.load(path) as stored:
        return all(
            part in stored and stored[part].ndim == 2 and stored[part].shape[1] == n_classes
            for part in PARTS
        )


def load_seeds(directory: Path, n_classes: int | None = len(TARGETS)) -> dict[int, Run]:
    """All runs ``directory/seed<k>`` with predictions matching ``n_classes``, by seed."""
    return {
        int(path.name[4:]): load_run(path)
        for path in sorted(directory.glob("seed*"))
        if (
            has_valid_run(path, n_classes)
            if n_classes is not None
            else (path / "predictions.npz").exists()
        )
    }


def group_runs(
    runs: Mapping[RunKey, Run], order: Sequence[str] = ()
) -> dict[str, dict[str, list[int]]]:
    """``model -> variant -> seeds``; models in ``order`` first, the rest as they come."""
    models: dict[str, dict[str, list[int]]] = {}
    for model, variant, seed in runs:
        models.setdefault(model, {}).setdefault(variant, []).append(seed)
    ordered = [m for m in order if m in models] + [m for m in models if m not in order]
    return {m: models[m] for m in ordered}


def ensemble_of(runs: Iterable[Run]) -> dict[str, np.ndarray]:
    """Mean probabilities over seeds."""
    runs = list(runs)
    return {part: np.mean([run[part] for run in runs], axis=0) for part in PARTS}


def ensembles(
    runs: Mapping[RunKey, Run], models: Mapping[str, Mapping[str, Sequence[int]]]
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    return {
        (m, variant): ensemble_of(runs[m, variant, s] for s in seeds)
        for m, by_variant in models.items()
        for variant, seeds in by_variant.items()
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def auc_per_class(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    aucs: list[float] = []
    for k in range(y.shape[1]):
        valid = ~np.isnan(y[:, k])
        yk = y[valid, k]
        if len(yk) > 0 and 0 < yk.sum() < len(yk):
            aucs.append(float(roc_auc_score(yk, p[valid, k])))
        else:
            aucs.append(np.nan)
    return np.array(aucs, dtype=float)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity (chosen on the validation set)."""
    valid = ~np.isnan(y)
    yv = y[valid]
    if len(yv) == 0 or not (0 < yv.sum() < len(yv)):
        return 0.5
    fpr, tpr, thresholds = roc_curve(yv, p[valid])
    return float(thresholds[np.argmax(tpr - fpr)])


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    valid = ~np.isnan(y)
    if not valid.any():
        return {"AUC": np.nan, "Se": np.nan, "Sp": np.nan, "ICBHI": np.nan, "F1": np.nan}
    yv = y[valid]
    pv = p[valid]
    predicted = pv >= threshold
    positives, negatives = yv == 1, yv == 0
    se = float(predicted[positives].mean()) if positives.any() else np.nan
    sp = float((~predicted[negatives]).mean()) if negatives.any() else np.nan
    precision = float(predicted[positives].sum() / max(int(predicted.sum()), 1))
    return {
        "AUC": float(roc_auc_score(yv, pv)) if positives.any() and negatives.any() else np.nan,
        "Se": se,
        "Sp": sp,
        "ICBHI": (se + sp) / 2,
        "F1": 2 * precision * se / max(precision + se, 1e-12) if not np.isnan(se) else np.nan,
    }


def evaluate(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Test metrics per class (optionally on ``mask``) at the validation threshold."""
    mask = np.ones(len(p_test), bool) if mask is None else mask
    return {
        target: binary_metrics(
            y_test[mask, k], p_test[mask, k], youden_threshold(y_val[:, k], p_val[:, k])
        )
        for k, target in enumerate(TARGETS)
    }


def results_table(
    runs: Mapping[RunKey, Run],
    models: Mapping[str, Mapping[str, Sequence[int]]],
    ensemble: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Per class, model and variant: mean ± std over seeds (AUC, ICBHI) and the ensemble."""
    rows = []
    for m, by_variant in models.items():
        for variant, seeds in by_variant.items():
            per_seed = [
                evaluate(y_val, runs[m, variant, s]["val"], y_test, runs[m, variant, s]["test"])
                for s in seeds
            ]
            together = evaluate(
                y_val, ensemble[m, variant]["val"], y_test, ensemble[m, variant]["test"]
            )
            for target in TARGETS:
                table = pd.DataFrame([result[target] for result in per_seed]) * 100
                row: dict[str, object] = {
                    "klasa": target,
                    "model": m,
                    "wariant": variant,
                    "ziarna": len(seeds),
                }
                row.update({f"{k} średnia": table[k].mean() for k in ("AUC", "ICBHI")})
                row.update({f"{k} odch.": table[k].std() for k in ("AUC", "ICBHI")})
                row.update({f"zespół {k}": 100 * v for k, v in together[target].items()})
                rows.append(row)
    return (
        pd.DataFrame(rows)
        .set_index(["klasa", "model", "wariant"])
        .sort_index(level=0, sort_remaining=False)
    )


def per_source_table(
    models: Mapping[str, Mapping[str, Sequence[int]]],
    ensemble: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_source: np.ndarray,
    variant: str,
    columns: Sequence[str] = ("AUC",),
) -> pd.DataFrame:
    """Ensemble metrics of one audio variant on each source dataset separately."""
    table = {}
    for m, by_variant in models.items():
        if variant not in by_variant:
            continue
        for source in np.unique(test_source):
            result = evaluate(
                y_val,
                ensemble[m, variant]["val"],
                y_test,
                ensemble[m, variant]["test"],
                test_source == source,
            )
            for target in TARGETS:
                table[target, source, m] = result[target]
    frame = pd.DataFrame(table).T.rename_axis(["klasa", "zbiór", "model"]) * 100
    return frame[list(columns)].unstack("model").reindex(columns=list(models), level=1)


# --------------------------------------------------------------------------- #
# Paired bootstrap
# --------------------------------------------------------------------------- #
class PairedBootstrap:
    """ΔAUC of two models on the same bootstrap resamples of the test recordings.

    ``subsets`` (name -> mask) restricts the comparison to part of the test set; each subset
    gets its own resamples, drawn in order from one generator seeded with ``seed``.
    Recordings, not patients, are resampled, so the intervals may be slightly too narrow.
    """

    ALL = "wszystkie"

    def __init__(
        self,
        y_test: np.ndarray,
        n_resamples: int = 2000,
        seed: int = 0,
        subsets: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.y_test = y_test
        self.subsets = dict(subsets or {self.ALL: np.ones(len(y_test), bool)})
        rng = np.random.default_rng(seed)
        self.samples = {}
        for name, mask in self.subsets.items():
            pool = np.flatnonzero(mask)
            self.samples[name] = [rng.choice(pool, len(pool)) for _ in range(n_resamples)]

    def interval(
        self, p: np.ndarray, k: int, subset: str | None = None
    ) -> tuple[float, float, float]:
        """AUC of one model and its 95% bootstrap interval (all in percent)."""
        subset = subset or next(iter(self.subsets))
        y = self.y_test[:, k]
        pool = np.flatnonzero(self.subsets[subset] & ~np.isnan(y))
        if len(pool) == 0 or not (0 < y[pool].sum() < len(pool)):
            return np.nan, np.nan, np.nan
        aucs = []
        for idx in self.samples[subset]:
            idx_ok = idx[~np.isnan(y[idx])]
            if len(idx_ok) > 0 and 0 < y[idx_ok].sum() < len(idx_ok):
                aucs.append(float(roc_auc_score(y[idx_ok], p[idx_ok, k])))
        if not aucs:
            return 100 * float(roc_auc_score(y[pool], p[pool, k])), np.nan, np.nan
        low, high = np.percentile(aucs, [2.5, 97.5])
        return 100 * float(roc_auc_score(y[pool], p[pool, k])), 100 * float(low), 100 * float(high)

    def compare(
        self, p_new: np.ndarray, p_ref: np.ndarray, k: int, subset: str | None = None
    ) -> dict[str, object]:
        subset = subset or next(iter(self.subsets))
        y = self.y_test[:, k]
        pool = np.flatnonzero(self.subsets[subset] & ~np.isnan(y))
        if len(pool) == 0 or not (0 < y[pool].sum() < len(pool)):
            return {
                "ΔAUC [pp]": np.nan,
                "95% CI od": np.nan,
                "95% CI do": np.nan,
                "istotna": "b.d.",
            }
        diff_list = []
        for idx in self.samples[subset]:
            idx_ok = idx[~np.isnan(y[idx])]
            if len(idx_ok) > 0 and 0 < y[idx_ok].sum() < len(idx_ok):
                diff_list.append(
                    float(roc_auc_score(y[idx_ok], p_new[idx_ok, k]))
                    - float(roc_auc_score(y[idx_ok], p_ref[idx_ok, k]))
                )
        if not diff_list:
            return {
                "ΔAUC [pp]": np.nan,
                "95% CI od": np.nan,
                "95% CI do": np.nan,
                "istotna": "b.d.",
            }
        diff = np.array(diff_list)
        low, high = np.percentile(diff, [2.5, 97.5])
        return {
            "ΔAUC [pp]": 100
            * float(
                roc_auc_score(y[pool], p_new[pool, k]) - roc_auc_score(y[pool], p_ref[pool, k])
            ),
            "95% CI od": 100 * float(low),
            "95% CI do": 100 * float(high),
            "istotna": "tak" if low > 0 or high < 0 else "nie",
        }


# --------------------------------------------------------------------------- #
# Late fusion
# --------------------------------------------------------------------------- #
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.asarray(np.log(p) - np.log1p(-p))


def fuse(probabilities: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Weighted mean of logits; ``weights`` is ``(members, classes)``, columns sum to 1."""
    z = sum(w[None, :] * logit(p) for w, p in zip(weights, probabilities, strict=True))
    return np.asarray(1 / (1 + np.exp(-z)))


def tune_fusion(
    val_probabilities: Sequence[np.ndarray], y_val: np.ndarray, grid: np.ndarray = FUSION_GRID
) -> np.ndarray:
    """Per-class weights on the simplex maximising the validation AUC of the fused model.

    Candidates are ordered by the weight of the first member (ascending); ties keep the first.
    """
    members = len(val_probabilities)
    candidates = np.array(
        [[*w, 1 - sum(w)] for w in product(grid, repeat=members - 1) if sum(w) <= 1 + 1e-9]
    )
    best = np.zeros((members, y_val.shape[1]))
    for k in range(y_val.shape[1]):
        valid = ~np.isnan(y_val[:, k])
        yk = y_val[valid, k]
        if len(yk) == 0 or not (0 < yk.sum() < len(yk)):
            best[:, k] = 1.0 / members
            continue
        scores = [
            roc_auc_score(
                yk,
                fuse([p[valid, k : k + 1] for p in val_probabilities], w[:, None])[:, 0],
            )
            for w in candidates
        ]
        best[:, k] = candidates[int(np.argmax(scores))]
    return best


def add_fusion(
    runs: dict[RunKey, Run],
    models: dict[str, dict[str, list[int]]],
    ensemble: dict[tuple[str, str], dict[str, np.ndarray]],
    name: str,
    members: Sequence[str],
    variant: str,
    y_val: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray | None:
    """Add a fused model to ``runs``/``models``/``ensemble`` (in place); returns its weights.

    Weights are tuned on the members' validation ensembles unless given; seed ``k`` of the
    fusion combines seed ``k`` of every member. Returns ``None`` if a member lacks ``variant``.
    """
    if not all(variant in models.get(m, {}) for m in members):
        return None
    if weights is None:
        weights = tune_fusion([ensemble[m, variant]["val"] for m in members], y_val)
    seeds = sorted(set.intersection(*(set(models[m][variant]) for m in members)))
    for seed in seeds:
        runs[name, variant, seed] = {
            part: fuse([runs[m, variant, seed][part] for m in members], weights) for part in PARTS
        }
    models.setdefault(name, {})[variant] = seeds
    ensemble[name, variant] = ensemble_of(runs[name, variant, s] for s in seeds)
    return weights


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_learning_curves(
    runs: Mapping[RunKey, Run],
    models: Mapping[str, Mapping[str, Sequence[int]]],
    names: Sequence[str],
    variants: Sequence[str],
) -> None:
    """Validation AUC per epoch: one row per model, one column per class, colour = variant."""
    fig, axes = plt.subplots(
        len(names),
        len(TARGETS),
        figsize=(6 * len(TARGETS), 3.2 * len(names)),
        sharey=True,
        squeeze=False,
    )
    palette = dict(zip(variants, sns.color_palette("Dark2", len(variants)), strict=True))
    for row, m in enumerate(names):
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            for variant, seeds in models[m].items():
                for seed in seeds:
                    history = runs[m, variant, seed]["history"]
                    ax.plot(
                        history["epoch"],
                        history[f"val_auc_{target}"],
                        color=palette[variant],
                        alpha=0.7,
                        label=variant if seed == seeds[0] else None,
                    )
            ax.set_title(f"{m} - {target}: AUC na walidacji", fontsize=10)
            ax.set_xlabel("epoka")
        axes[row, 0].legend(fontsize=8)
    fig.tight_layout()
    plt.show()

"""Tabular preprocessing and domain-balanced weighting helpers for classical ML (notebook 07).

Provides:
* :class:`HeavyTailTransformer` — leak-free per-feature winsorization + selective ``log1p``
  for strongly right-skewed non-negative features (fit strictly on ``train``), protecting
  ``StandardScaler`` and ``PCA`` from heavy-tailed impulse/ratio outliers.
* :func:`domain_balanced_sample_weight` — per-equipment class balancing during training so
  ``P_w(y=1 | equipment) = 0.5`` for every stethoscope, eliminating equipment-prior shortcuts
  while remaining 100% blind to ``recording_equipment`` at validation and test time.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class HeavyTailTransformer(BaseEstimator, TransformerMixin):
    """Winsorize extreme tails and apply ``log1p`` to right-skewed non-negative features."""

    def __init__(
        self,
        skew_threshold: float = 1.5,
        lower_quantile: float = 0.001,
        upper_quantile: float = 0.999,
    ) -> None:
        self.skew_threshold = float(skew_threshold)
        self.lower_quantile = float(lower_quantile)
        self.upper_quantile = float(upper_quantile)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> HeavyTailTransformer:  # noqa: N803
        del y
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("Expected a 2D feature matrix.")
        self.n_features_in_ = arr.shape[1]
        self.lower_ = np.quantile(arr, self.lower_quantile, axis=0)
        self.upper_ = np.quantile(arr, self.upper_quantile, axis=0)
        clipped = np.clip(arr, self.lower_, self.upper_)

        # Detect non-negative features with strong right skewness on the clipped training data.
        means = np.mean(clipped, axis=0)
        stds = np.std(clipped, axis=0)
        centered = clipped - means
        with np.errstate(divide="ignore", invalid="ignore"):
            skew = np.where(
                stds > 1e-12,
                np.mean(centered**3, axis=0) / np.maximum(stds**3, 1e-36),
                0.0,
            )
        self.log1p_mask_ = (self.lower_ >= 0.0) & (skew > self.skew_threshold)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        arr = np.asarray(X, dtype=np.float64)
        out = np.clip(arr, self.lower_, self.upper_)
        if np.any(self.log1p_mask_):
            out = out.copy()
            out[:, self.log1p_mask_] = np.log1p(np.maximum(out[:, self.log1p_mask_], 0.0))
        return out


def domain_balanced_sample_weight(
    y: np.ndarray,
    domains: np.ndarray,
    max_ratio: float = 10.0,
) -> np.ndarray:
    """Balance positive and negative weights within every domain (e.g. ``recording_equipment``).

    Within each domain containing both classes, positives and negatives each receive half of
    that domain's total weight, removing ``domain -> label`` prior shortcuts from the training
    objective while keeping test-time inference completely blind to domain metadata.
    Individual positive/negative weight multipliers are capped at ``max_ratio`` to avoid
    variance blow-up on rare classes (e.g. ``rhonchi`` in SPRSound at ~1% prevalence).
    """
    y_bin = np.asarray(y, dtype=int)
    dom = np.asarray(domains)
    if len(y_bin) != len(dom):
        raise ValueError("y and domains must have the same length.")
    weights = np.ones(len(y_bin), dtype=np.float64)

    for d in np.unique(dom):
        mask = dom == d
        n_d = int(np.sum(mask))
        n_pos = int(np.sum(y_bin[mask] == 1))
        n_neg = n_d - n_pos
        if n_pos == 0 or n_neg == 0:
            # Domain has only one class; down-weight gently so it does not inject a pure shortcut.
            weights[mask] = 0.5
            continue
        w_pos = min(n_d / (2.0 * n_pos), max_ratio)
        w_neg = min(n_d / (2.0 * n_neg), max_ratio)
        # Re-scale within the domain so total domain weight stays proportional to n_d.
        raw_total = n_pos * w_pos + n_neg * w_neg
        scale = n_d / max(raw_total, 1e-12)
        weights[mask & (y_bin == 1)] = w_pos * scale
        weights[mask & (y_bin == 0)] = w_neg * scale

    mean_w = float(np.mean(weights))
    return weights / mean_w if mean_w > 0.0 else weights

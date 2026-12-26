"""Training recipe shared by every recording-level classifier.

The mel-CNN / CRNN (:mod:`src.classification.mel_cnn`), the pooling heads on frozen encoders
and the fine-tuned encoders (:mod:`src.classification.frozen`, BEATs, Audio-JEPA) all train
with the same loop (:func:`fit`):

* masked, class-weighted BCE (:func:`weighted_bce`) - NaN targets (classes a dataset does not
  annotate) are ignored, positives re-weighted by ``negatives / positives``,
* AdamW with a OneCycle schedule, bfloat16 autocast on CUDA and gradient clipping,
* after every epoch the validation AUC of each class; each class keeps the weights of its own
  best epoch (:class:`BestEpochs`), and predictions combine them
  (:func:`src.classification.evaluation.predict_best`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from src.classification.data import TARGETS, auc_per_class
from src.runtime import auto_num_workers, unwrap_compiled

# Each class keeps the weights of its own best validation epoch (see :class:`BestEpochs`).
EPOCH_SELECTION = "per_class"

GroupWeighting = Literal["none", "sqrt", "cap"]
_VALID_GROUP_WEIGHTINGS: tuple[GroupWeighting, ...] = ("none", "sqrt", "cap")

StateDict = dict[str, torch.Tensor]
Batch3 = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Batch4 = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
Batches = Iterable[Batch3] | Iterable[Batch4]


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters of one training run (the notebooks set the important ones)."""

    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3  # model trained from scratch, or the head of a pretrained encoder
    backbone_lr: float = 5e-5  # pretrained encoder when fine-tuned
    weight_decay: float = 1e-2
    crop_seconds: float = 15.0  # random training crops; fine-tuning uses ``chunk_seconds``
    grad_clip: float = 5.0  # max gradient norm, 0 = off
    amp: bool = True  # bfloat16 autocast on CUDA
    num_workers: int = field(default_factory=auto_num_workers)
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    preload_vram: bool = True
    compile: bool = False
    val_batch_size: int = 128
    # Optional per-sample, per-class loss weighting (computed strictly on the train split)
    domain_balance: bool = False  # balance P_w(y_k=1 | source, equipment) = 0.5 per class
    domain_max_ratio: float = 10.0  # cap per-domain class multiplier (prevents variance blow-up)
    group_weighting: GroupWeighting = "none"  # "none", "cap" (recommended), or "sqrt"
    group_cap: float = 30.0  # max effective clips per patient/day when group_weighting="cap"
    class_weights: tuple[float, ...] | None = None  # optional per-class loss multipliers


class BestEpochs:
    """Best validation epoch separately for every class, with CPU copies of those weights.

    A class without a validation AUC (no positives) follows the mean AUC. Only the states of
    epochs that are still some class's best are kept, so memory is at most one copy per class.
    ``mean_epoch`` (best mean AUC) is kept for reference only. Parameter names of compiled
    submodules (``_orig_mod.``) are stored as in the uncompiled model.
    """

    def __init__(self, n_classes: int) -> None:
        self.scores = [-math.inf] * n_classes
        self.epochs = [0] * n_classes
        self.mean_score = -math.inf
        self.mean_epoch = 0
        self._states: dict[int, StateDict] = {}

    def update(self, epoch: int, aucs: Sequence[float], model: nn.Module) -> None:
        valid = [a for a in aucs if not math.isnan(a)]
        mean = float(np.mean(valid)) if valid else -math.inf
        if mean > self.mean_score:
            self.mean_score, self.mean_epoch = mean, epoch
        scores = [mean if math.isnan(a) else a for a in aucs]
        improved = [k for k, score in enumerate(scores) if score > self.scores[k]]
        if not improved:
            return
        self._states[epoch] = {
            name.replace("_orig_mod.", ""): value.detach().to("cpu", copy=True)
            for name, value in model.state_dict().items()
        }
        for k in improved:
            self.scores[k], self.epochs[k] = scores[k], epoch
        self._states = {e: state for e, state in self._states.items() if e in self.epochs}

    @property
    def class_states(self) -> list[StateDict]:
        """Weights of each class's best epoch (empty if no epoch was ever scored)."""
        if not all(e in self._states for e in self.epochs):
            return []
        return [self._states[e] for e in self.epochs]


@dataclass
class TrainResult:
    model: nn.Module  # holds the weights of the first class's best epoch
    history: pd.DataFrame
    best_epoch: int  # best mean validation AUC, for reference
    configs: dict[str, object] = field(default_factory=dict)
    best_epochs: list[int] = field(default_factory=list)  # per class, used for predictions
    class_states: list[StateDict] = field(default_factory=list, repr=False)

    @classmethod
    def from_fit(
        cls,
        model: nn.Module,
        history: pd.DataFrame,
        best: BestEpochs,
        configs: dict[str, object],
    ) -> TrainResult:
        """Result of :func:`fit`; ``model`` is left with the first class's best weights."""
        raw_model = unwrap_compiled(model)
        states = best.class_states
        if states:
            raw_model.load_state_dict(states[0])
        raw_model.eval()
        return cls(raw_model, history, best.mean_epoch, configs, list(best.epochs), states)


def _format_num(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def training_tag(cfg: TrainConfig) -> str:
    """Short folder suffix identifying non-default loss weighting (empty for unweighted runs)."""
    parts: list[str] = []
    if cfg.domain_balance:
        parts.append(
            "dombal"
            if math.isclose(cfg.domain_max_ratio, 10.0)
            else f"dombal_r{_format_num(cfg.domain_max_ratio)}"
        )
    if cfg.group_weighting == "cap":
        parts.append(f"cap{_format_num(cfg.group_cap)}")
    elif cfg.group_weighting == "sqrt":
        parts.append("sqrt")
    if cfg.class_weights is not None:
        cw = "-".join(_format_num(float(w)) for w in cfg.class_weights)
        parts.append(f"cw{cw}")
    return "_".join(parts)


def run_variant_key(base_key: str, cfg: TrainConfig) -> str:
    """Folder key under ``models/classifier_*/`` incorporating :func:`training_tag` when active."""
    tag = training_tag(cfg)
    return f"{base_key}_{tag}" if tag else base_key


def compute_sample_weights(
    labels: np.ndarray,
    *,
    domains: Sequence[str] | np.ndarray | None = None,
    groups: Sequence[str] | np.ndarray | None = None,
    domain_balance: bool = False,
    max_ratio: float = 10.0,
    group_weighting: GroupWeighting = "none",
    group_cap: float = 30.0,
    class_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Per-sample, per-class ``(N, C)`` float32 loss weights computed strictly on ``train``.

    1. **Session / group down-weighting** is applied *first* (``"cap"`` caps each group's total
       base mass to ``group_cap`` while keeping small groups at 1.0; ``"sqrt"`` uses
       ``1 / sqrt(n_group)``). Applying it before domain balancing preserves exact domain
       priors and prevents mega-sessions (e.g. a 190-positive single day in ``hf:trunc``) from
       being amplified to dominate the positive loss.
    2. **Per-domain class balancing** (when ``domain_balance=True``) equalises the weighted
       positive and negative mass within each ``(source, equipment)`` domain separately for
       every class (subject to ``max_ratio``), removing ``domain -> label`` prior shortcuts
       while remaining 100% blind to domain metadata at validation and test time.
    3. Each class column is normalised to mean ``class_weights[k]`` (default ``1.0``) over its
       annotated (non-NaN) rows, with ``0.0`` on structural ``NaN`` entries.
    """
    arr = np.asarray(labels, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D labels array, got shape {arr.shape}.")
    n, n_classes = arr.shape
    if group_weighting not in _VALID_GROUP_WEIGHTINGS:
        raise ValueError(
            f"group_weighting must be one of {_VALID_GROUP_WEIGHTINGS}, got {group_weighting!r}."
        )
    if max_ratio <= 0.0:
        raise ValueError("max_ratio must be strictly positive.")
    if group_weighting == "cap" and group_cap <= 0.0:
        raise ValueError("group_cap must be strictly positive when group_weighting='cap'.")

    if class_weights is not None:
        if len(class_weights) != n_classes:
            raise ValueError(
                f"class_weights length ({len(class_weights)}) must match n_classes ({n_classes})."
            )
        cw = np.asarray(class_weights, dtype=np.float64)
        if np.any(cw < 0.0):
            raise ValueError("class_weights must be non-negative.")
    else:
        cw = np.ones(n_classes, dtype=np.float64)

    base = np.ones(n, dtype=np.float64)
    if group_weighting != "none":
        if groups is None:
            raise ValueError(f"groups must be provided when group_weighting={group_weighting!r}.")
        grp = np.asarray(groups, dtype=object)
        if len(grp) != n:
            raise ValueError("groups and labels must have the same length.")
        _, inv, counts = np.unique(grp, return_inverse=True, return_counts=True)
        group_counts = counts[inv].astype(np.float64)
        if group_weighting == "sqrt":
            base = 1.0 / np.sqrt(group_counts)
        else:
            base = np.minimum(1.0, float(group_cap) / group_counts)

    dom: np.ndarray | None = None
    if domain_balance:
        if domains is None:
            raise ValueError("domains must be provided when domain_balance=True.")
        dom = np.asarray(domains, dtype=object)
        if len(dom) != n:
            raise ValueError("domains and labels must have the same length.")

    weights = np.zeros((n, n_classes), dtype=np.float64)
    for k in range(n_classes):
        yk = arr[:, k]
        valid = np.isfinite(yk)
        if not np.any(valid):
            continue
        wk = np.zeros(n, dtype=np.float64)
        if domain_balance and dom is not None:
            for d in np.unique(dom[valid]):
                dm = valid & (dom == d)
                pos = dm & (yk == 1.0)
                neg = dm & (yk == 0.0)
                m_pos = float(base[pos].sum())
                m_neg = float(base[neg].sum())
                m_d = m_pos + m_neg
                if m_pos <= 0.0 or m_neg <= 0.0:
                    # Single-class domain: down-weight gently so it does not inject a pure shortcut.
                    wk[dm] = 0.5 * base[dm]
                    continue
                r_pos = min(m_d / (2.0 * m_pos), max_ratio)
                r_neg = min(m_d / (2.0 * m_neg), max_ratio)
                scale = m_d / max(m_pos * r_pos + m_neg * r_neg, 1e-12)
                wk[pos] = base[pos] * r_pos * scale
                wk[neg] = base[neg] * r_neg * scale
        else:
            pos = valid & (yk == 1.0)
            neg = valid & (yk == 0.0)
            m_pos = float(base[pos].sum())
            m_neg = float(base[neg].sum())
            pw = m_neg / max(m_pos, 1e-12) if m_pos > 0.0 else 1.0
            wk[pos] = base[pos] * pw
            wk[neg] = base[neg]

        mean_k = float(wk[valid].mean())
        if mean_k > 0.0:
            weights[valid, k] = (wk[valid] / mean_k) * cw[k]

    return weights.astype(np.float32)


def resolve_sample_weights(
    labels: np.ndarray,
    cfg: TrainConfig,
    domains: Sequence[str] | np.ndarray | None = None,
    groups: Sequence[str] | np.ndarray | None = None,
) -> np.ndarray | None:
    """Return ``(N, C)`` weights if ``cfg`` enables weighting, else ``None`` (legacy BCE)."""
    if not cfg.domain_balance and cfg.group_weighting == "none" and cfg.class_weights is None:
        return None
    return compute_sample_weights(
        labels,
        domains=domains,
        groups=groups,
        domain_balance=cfg.domain_balance,
        max_ratio=cfg.domain_max_ratio,
        group_weighting=cfg.group_weighting,
        group_cap=cfg.group_cap,
        class_weights=cfg.class_weights,
    )


class MaskedBCEWithLogitsLoss(nn.Module):
    """Multi-label BCEWithLogitsLoss that ignores NaN targets (structural NA).

    Supports both global per-class ``pos_weight`` (when ``sample_weights`` is ``None``) and
    per-sample, per-class ``sample_weights`` (e.g. from :func:`compute_sample_weights`).
    """

    def __init__(self, pos_weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("pos_weight", pos_weight.float())

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = torch.isfinite(targets)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        if sample_weights is None:
            per_element = nn.functional.binary_cross_entropy_with_logits(
                logits,
                safe_targets,
                pos_weight=cast(torch.Tensor, self.pos_weight),
                reduction="none",
            )
        else:
            per_element = (
                nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    safe_targets,
                    reduction="none",
                )
                * sample_weights.float()
            )
        masked = torch.where(valid, per_element, torch.zeros_like(per_element))
        return masked.sum() / valid.sum().clamp_min(1)


def weighted_bce(labels: np.ndarray, device: torch.device) -> MaskedBCEWithLogitsLoss:
    """Masked BCE with per-class ``pos_weight = negatives / positives`` on annotated rows."""
    arr = np.asarray(labels, dtype=np.float32)
    positives = np.sum(arr == 1.0, axis=0)
    negatives = np.sum(arr == 0.0, axis=0)
    pos_weight = negatives / np.maximum(positives, 1.0)
    return MaskedBCEWithLogitsLoss(torch.as_tensor(pos_weight, dtype=torch.float32, device=device))


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)  # BEATs' layer drop draws from numpy


def fit(
    model: nn.Module,
    step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    loader: Batches,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    validate: Callable[[], np.ndarray],
    val_labels: np.ndarray,
    cfg: TrainConfig,
    progress: bool = True,
) -> tuple[pd.DataFrame, BestEpochs]:
    """Train for ``cfg.epochs``; returns the history and the best epoch of every class.

    ``step(data, lengths)`` returns logits (possibly through a compiled model), ``validate()``
    the validation probabilities. The OneCycle peak of every parameter group is its ``lr``.
    """
    raw_model = unwrap_compiled(model)
    device = next(raw_model.parameters()).device
    use_amp = cfg.amp and device.type == "cuda"
    steps_per_epoch = len(cast(Sequence[object], loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group["lr"] for group in optimizer.param_groups],
        total_steps=cfg.epochs * steps_per_epoch,
        pct_start=0.1,
    )
    history: list[dict[str, float]] = []
    best = BestEpochs(len(TARGETS))
    for epoch in tqdm(range(1, cfg.epochs + 1), desc="epoki", disable=not progress, leave=False):
        raw_model.train()
        total_loss = torch.zeros((), device=device)
        batches = 0
        for batch in tqdm(loader, desc=f"epoka {epoch}", disable=not progress, leave=False):
            if len(batch) == 4:
                data, lengths, labels, weights = batch
                weights_dev: torch.Tensor | None = (
                    weights if weights.device == device else weights.to(device, non_blocking=True)
                )
            else:
                data, lengths, labels = batch
                weights_dev = None
            data_dev = data if data.device == device else data.to(device, non_blocking=True)
            labels_dev = labels if labels.device == device else labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = step(data_dev, lengths)
            loss = (
                criterion(logits.float(), labels_dev, weights_dev)
                if weights_dev is not None
                else criterion(logits.float(), labels_dev)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            total_loss.add_(loss.detach())
            batches += 1
        aucs = [float(a) for a in auc_per_class(val_labels, validate())]
        valid_aucs = [a for a in aucs if not math.isnan(a)]
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss.item()) / max(batches, 1),
                **{f"val_auc_{t}": a for t, a in zip(TARGETS, aucs, strict=False)},
                "val_auc_mean": float(np.mean(valid_aucs)) if valid_aucs else math.nan,
            }
        )
        best.update(epoch, aucs, raw_model)
    return pd.DataFrame(history), best

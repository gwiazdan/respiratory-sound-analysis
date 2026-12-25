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
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from src.classification.data import TARGETS, auc_per_class
from src.runtime import auto_num_workers, unwrap_compiled

# Each class keeps the weights of its own best validation epoch (see :class:`BestEpochs`).
EPOCH_SELECTION = "per_class"

StateDict = dict[str, torch.Tensor]
Batches = Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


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


class MaskedBCEWithLogitsLoss(nn.Module):
    """Multi-label BCEWithLogitsLoss that ignores NaN targets (structural NA)."""

    def __init__(self, pos_weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("pos_weight", pos_weight.float())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(targets)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        per_element = nn.functional.binary_cross_entropy_with_logits(
            logits,
            safe_targets,
            pos_weight=cast(torch.Tensor, self.pos_weight),
            reduction="none",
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
        for data, lengths, labels in tqdm(
            loader, desc=f"epoka {epoch}", disable=not progress, leave=False
        ):
            data_dev = data if data.device == device else data.to(device, non_blocking=True)
            labels_dev = labels if labels.device == device else labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = step(data_dev, lengths)
            loss = criterion(logits.float(), labels_dev)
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

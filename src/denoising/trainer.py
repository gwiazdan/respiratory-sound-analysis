"""Training loop shared by every denoiser (notebook ``05_denoising_training.ipynb``).

The model-specific parts (loss, optimiser, schedule) are the recipes of
:mod:`src.denoising.training`; this module runs them: one epoch of optimiser steps
(:func:`train_epoch`), validation with SI-SDR before and after denoising (:func:`evaluate`)
and the checkpoint written after every epoch (:func:`checkpoint`), which also lets a run
resume (:func:`resume`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, cast

import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from src.denoising.base import DenoisingModel, load_checkpoint
from src.denoising.models import model_config
from src.denoising.training import Autocast, TrainingRecipe
from src.denoising.training_data import si_sdr
from src.runtime import unwrap_compiled

Batches = Iterable[tuple[torch.Tensor, torch.Tensor]]
LOG_EVERY = 50  # steps between progress-bar loss updates


def bf16_autocast(device: torch.device, enabled: bool = True) -> Autocast:
    """Autocast factory for the recipes: bfloat16 on CUDA, no-op otherwise."""

    def autocast() -> AbstractContextManager[object]:
        if enabled and device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    return autocast


def train_epoch(
    model: nn.Module,
    recipe: TrainingRecipe,
    loader: Batches,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    autocast: Autocast,
    steps: int,
    grad_clip: float = 0.0,
    desc: str = "epoka",
) -> float:
    """``steps`` optimiser steps (``model`` may be compiled); returns the mean training loss."""
    raw_model = unwrap_compiled(model)
    device = next(raw_model.parameters()).device
    raw_model.train()
    total_loss = torch.zeros((), device=device)
    window_loss = torch.zeros((), device=device)
    window_steps = 0
    batches = iter(loader)
    progress = tqdm(range(steps), desc=desc, leave=False)
    for step_idx in progress:
        clean, noisy = (x.to(device, non_blocking=True) for x in next(batches))
        loss, _ = recipe.loss(model, clean, noisy, autocast)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        detached = loss.detach()
        total_loss.add_(detached)
        window_loss.add_(detached)
        window_steps += 1
        if (step_idx + 1) % LOG_EVERY == 0 or step_idx + 1 == steps:
            progress.set_postfix(loss=f"{(window_loss / window_steps).item():.4f}")
            window_loss.zero_()
            window_steps = 0
    return float((total_loss / max(steps, 1)).item())


@torch.inference_mode()
def evaluate(
    model: nn.Module, recipe: TrainingRecipe, loader: Batches, autocast: Autocast
) -> tuple[float, pd.DataFrame]:
    """Mean loss and, per segment, input SNR and SI-SDR before / after denoising (dB)."""
    device = next(unwrap_compiled(model).parameters()).device
    model.eval()
    total_loss = torch.zeros((), device=device)
    n_batches = 0
    rows: list[dict[str, float]] = []
    for clean, noisy in tqdm(loader, desc="walidacja", leave=False):
        clean = clean.to(device, non_blocking=True)
        noisy = noisy.to(device, non_blocking=True)
        loss, enhanced = recipe.loss(model, clean, noisy, autocast)
        total_loss.add_(loss.detach())
        n_batches += 1
        noise_power = (noisy - clean).pow(2).sum(-1).clamp_min(1e-12)
        snr_in = 10 * torch.log10(clean.pow(2).sum(-1) / noise_power)
        rows.extend(
            {"snr_in": snr, "si_sdr_noisy": before, "si_sdr_enhanced": after}
            for snr, before, after in zip(
                snr_in.tolist(),
                si_sdr(noisy, clean).tolist(),
                si_sdr(enhanced, clean).tolist(),
                strict=True,
            )
        )
    return float((total_loss / max(n_batches, 1)).item()), pd.DataFrame(rows)


def checkpoint(
    model_name: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epoch: int,
    best_si_sdr: float,
    stale_epochs: int,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Checkpoint dict read by :func:`src.denoising.load_model` and :func:`resume`."""
    base = cast(DenoisingModel, unwrap_compiled(model))
    return {
        "model": model_name,
        "state_dict": base.state_dict(),
        "config": model_config(base),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "best_val_si_sdr": float(best_si_sdr),
        "epochs_without_improvement": int(stale_epochs),
        **metadata,
    }


def resume(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
) -> tuple[int, float, int]:
    """Load ``last.pt`` into the model, optimiser and scheduler.

    Returns the next epoch, the best validation SI-SDR so far and the epochs without
    improvement; raises if the network configuration differs from the checkpoint.
    """
    base = cast(DenoisingModel, unwrap_compiled(model))
    state = load_checkpoint(path)
    if state["config"] != model_config(base):
        raise ValueError(f"Network configuration differs from {path}: {state['config']}")
    base.load_state_dict(state["state_dict"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler"):
        scheduler.load_state_dict(state["scheduler"])
    return (
        int(state["epoch"]) + 1,
        float(state["best_val_si_sdr"]),
        int(state.get("epochs_without_improvement", 0)),
    )

"""Shared denoiser training loop: one epoch, validation, checkpoint and resume."""

from __future__ import annotations

from pathlib import Path

import torch

from src.denoising import build_model, load_model
from src.denoising.trainer import bf16_autocast, checkpoint, evaluate, resume, train_epoch
from src.denoising.training import recipe_for


def _batches(n: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    clean = torch.randn(n, 2, 4000, generator=generator) * 0.1
    noise = torch.randn(n, 2, 4000, generator=generator) * 0.05
    return list(zip(clean, clean + noise, strict=True))


def test_train_evaluate_checkpoint_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_model("wave-u-net", num_layers=3, num_filters=8)
    recipe = recipe_for(model, stft_loss_weight=0.0)
    optimizer = recipe.optimizer(model.parameters(), 1e-3)
    scheduler = recipe.scheduler(optimizer, 3, 2, 1e-3)
    autocast = bf16_autocast(torch.device("cpu"))

    loss = train_epoch(model, recipe, _batches(3, 0), optimizer, scheduler, autocast, steps=3)
    assert loss > 0
    val_loss, scores = evaluate(model, recipe, _batches(2, 1), autocast)
    assert val_loss > 0
    assert list(scores.columns) == ["snr_in", "si_sdr_noisy", "si_sdr_enhanced"]
    assert len(scores) == 4  # 2 batches x 2 segments

    path = tmp_path / "last.pt"
    torch.save(checkpoint("wave-u-net", model, optimizer, scheduler, 1, 5.0, 0, {"x": 1}), path)
    loaded = load_model(path).state_dict()
    assert all(torch.equal(loaded[name], value) for name, value in model.state_dict().items())

    fresh = build_model("wave-u-net", num_layers=3, num_filters=8)
    fresh_optimizer = recipe.optimizer(fresh.parameters(), 1e-3)
    assert resume(path, fresh, fresh_optimizer, None) == (2, 5.0, 0)
    for name, value in model.state_dict().items():
        assert torch.equal(fresh.state_dict()[name], value)

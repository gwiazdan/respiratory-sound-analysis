"""Unit tests for the Audio-JEPA-base encoder and classifier wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.classification.audio_jepa import (
    ACTIVE_FREQ_PATCHES,
    FRAME_SECONDS,
    AudioJepaClassifier,
    AudioJepaEncoder,
    _remap_state_dict,
)
from src.classification.audio_jepa_model import AudioJepaViT
from src.classification.frozen import ENCODER_SAMPLE_RATE, HeadConfig, embed_recordings
from src.classification.mel_cnn import SAMPLE_RATE, TARGETS


def _tiny_vit(drop_path_rate: float = 0.0) -> AudioJepaViT:
    """Small ViT with the same (128, 256) / (16, 16) patch geometry as Audio-JEPA-base."""
    return AudioJepaViT(
        embed_dim=64,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        drop_path_rate=drop_path_rate,
    )


def test_encoder_shapes_and_valid_mask() -> None:
    torch.manual_seed(0)
    encoder = AudioJepaEncoder(_tiny_vit(), HeadConfig(time_mask=32)).eval()
    lengths = torch.tensor([2 * ENCODER_SAMPLE_RATE, 10 * ENCODER_SAMPLE_RATE])
    audio = torch.randn(2, 10 * ENCODER_SAMPLE_RATE)
    audio[0, lengths[0] :] = 0.0

    with torch.no_grad():
        frames, valid = encoder(audio, lengths)

    assert frames.shape == (2, 16, 64)
    assert valid.shape == (2, 16)
    assert int(valid[0].sum()) == 3  # 2 s / 0.625 s = 3.2 -> 3 valid patches
    assert int(valid[1].sum()) == 16
    assert torch.isfinite(frames).all()


def test_padding_mask_isolates_short_sequence_in_batch() -> None:
    """Padded time patches must not perturb attention outputs of valid patches."""
    torch.manual_seed(42)
    vit = _tiny_vit().eval()
    short_spec = torch.randn(1, 1, 128, 8 * 16)  # 8 valid time patches
    padded_spec = torch.cat([short_spec, torch.randn(1, 1, 128, 8 * 16) * 50.0], dim=-1)
    valid = torch.cat([torch.ones(1, 8, dtype=torch.bool), torch.zeros(1, 8, dtype=torch.bool)], 1)
    padding_mask = (~valid).repeat(1, 8)

    with torch.no_grad():
        out_single = vit(short_spec).reshape(1, 8, 8, 64).mean(dim=1)
        out_padded = vit(padded_spec, padding_mask=padding_mask).reshape(1, 8, 16, 64).mean(dim=1)

    assert torch.allclose(out_single, out_padded[:, :8], atol=1e-5)


def test_embed_recordings_chunks_long_audio(tmp_path: Path) -> None:
    torch.manual_seed(1)
    encoder = AudioJepaEncoder(_tiny_vit(), HeadConfig(time_mask=32)).eval()
    files = []
    for name, seconds in [("short.npy", 3.0), ("long.npy", 18.0)]:
        path = tmp_path / name
        np.save(path, np.random.default_rng(0).standard_normal(round(seconds * SAMPLE_RATE)))
        files.append(path)

    embeddings = list(embed_recordings(encoder, files, batch_size=2))
    assert len(embeddings) == 2
    assert embeddings[0].dtype == np.float16
    assert embeddings[0].shape[1] == 64
    assert embeddings[0].shape[0] == int(3.0 // FRAME_SECONDS)  # 4 steps
    # 18 s in two 10 s chunks (0..10 s and 8..18 s, 2 s overlap trimmed): ~29 steps
    assert 27 <= embeddings[1].shape[0] <= 30


@pytest.mark.parametrize("freeze_blocks", [0, 1])
def test_classifier_finetune_backward_and_freeze(freeze_blocks: int) -> None:
    torch.manual_seed(2)
    model = AudioJepaClassifier(
        _tiny_vit(drop_path_rate=0.1),
        HeadConfig(head="attention", time_mask=32),
        freeze_blocks=freeze_blocks,
    ).train()
    audio = torch.randn(2, 10 * SAMPLE_RATE)
    lengths = torch.tensor([6 * SAMPLE_RATE, 10 * SAMPLE_RATE])

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model(audio, lengths)
    loss = logits.float().pow(2).mean()
    loss.backward()

    assert logits.shape == (2, len(TARGETS))
    assert torch.isfinite(logits).all()
    block0_grad = model.encoder.model.blocks[0].norm1.weight.grad
    last_grad = model.encoder.model.blocks[-1].norm1.weight.grad
    if freeze_blocks == 0:
        assert block0_grad is not None
    else:
        assert block0_grad is None
    assert last_grad is not None


def test_specaugment_preserves_db_range_and_short_clip_pads_silence() -> None:
    torch.manual_seed(7)
    encoder = AudioJepaEncoder(
        _tiny_vit(), HeadConfig(freq_mask=32, time_mask=48)
    ).train()

    # Very short clip (< 16 mel frames): padded tail must be -100 dB silence, never 0 dB.
    short_audio = 0.01 * torch.randn(1, 2000)
    mel_short, _ = encoder.spectrogram(short_audio, torch.tensor([2000]))
    assert mel_short.shape[-1] == 16
    assert float(mel_short[..., -1].max()) == pytest.approx(-100.0)

    # During training, SpecAugment must fill with the spectrogram mean, never 0.0 dB spikes.
    seen_max: list[float] = []

    def _capture(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        seen_max.append(float(args[0].max().item()))

    hook = encoder.model.register_forward_pre_hook(_capture)
    try:
        quiet_audio = 0.01 * torch.randn(2, 4 * ENCODER_SAMPLE_RATE)
        encoder(quiet_audio, torch.tensor([4 * ENCODER_SAMPLE_RATE, 4 * ENCODER_SAMPLE_RATE]))
    finally:
        hook.remove()

    assert len(seen_max) == 1
    assert seen_max[0] < -5.0


def test_active_freq_patches_slices_bands_and_validates() -> None:
    torch.manual_seed(3)
    vit = _tiny_vit().eval()
    enc_active = AudioJepaEncoder(vit, HeadConfig(), active_freq_patches=ACTIVE_FREQ_PATCHES).eval()
    enc_all = AudioJepaEncoder(vit, HeadConfig(), active_freq_patches=8).eval()
    audio = torch.randn(2, 4 * ENCODER_SAMPLE_RATE)
    lengths = torch.tensor([4 * ENCODER_SAMPLE_RATE, 4 * ENCODER_SAMPLE_RATE])

    with torch.no_grad():
        out_active, valid_a = enc_active(audio, lengths)
        out_all, valid_all = enc_all(audio, lengths)

    assert out_active.shape == out_all.shape
    assert torch.equal(valid_a, valid_all)
    assert not torch.allclose(out_active, out_all)

    with pytest.raises(ValueError, match="active_freq_patches"):
        AudioJepaEncoder(vit, HeadConfig(), active_freq_patches=0)
    with pytest.raises(ValueError, match="active_freq_patches"):
        AudioJepaEncoder(vit, HeadConfig(), active_freq_patches=9)


def test_remap_state_dict_handles_expected_prefixes() -> None:
    raw = {
        "adapter.patch_embed.patch_embed.proj.weight": torch.zeros(1),
        "adapter.encoder.norm.weight": torch.zeros(1),
        "adapter.spectrogram.mel_spec.mel_scale.fb": torch.zeros(1),
    }
    mapped = _remap_state_dict(raw)
    assert set(mapped) == {"patch_embed.proj.weight", "norm.weight"}
    with pytest.raises(KeyError):
        _remap_state_dict({"unexpected.key": torch.zeros(1)})

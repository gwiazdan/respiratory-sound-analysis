"""Recording-level crackle/wheeze classifier on Audio-JEPA-base (AudioSet SSL).

Audio-JEPA-base (Tuncay et al., 2025/2026, ``ltuncay/Audio-JEPA-base`` on Hugging Face;
updated 16 kHz / 200k-step AudioSet checkpoint of ICME 2025 Audio-JEPA) turns 16 kHz audio
into a 128-band log-mel spectrogram (128 ms window, 39.0625 ms hop, 256 frames for 10 s),
cuts it into 16x16 patches (8 frequency bands x 16 time steps = 128 tokens) and encodes
them with a 12-layer ViT-Base student encoder (85.5M parameters). We average the eight
frequency patches of each time step, which gives one 768-d vector every **625 ms**, and pool
these over the recording with the shared heads of :mod:`src.classification.frozen`.

Two modes are supported (matching :mod:`src.classification.beats`):

* **frozen** - Audio-JEPA extracts frame vectors once (:func:`extract_features`) and a small
  pooling head is trained on them (:func:`train_head`),
* **fine-tuned** - Audio-JEPA and the head are trained jointly on random 10 s crops
  (:func:`train_finetune`) with differential learning rates and SpecAugment.

The vendored model code is in :mod:`src.classification.audio_jepa_model` (MIT licence); the
pretrained weights are MIT-licensed.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torchaudio
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as nn_functional

from src.classification.audio_jepa_model import AudioJepaViT
from src.classification.data import SAMPLE_RATE
from src.classification.frozen import (
    ENCODER_SAMPLE_RATE,
    CropDataset,
    HeadConfig,
    PoolingHead,
    embed_recordings,
    frame_mask,
    normalise_rms,
    sequence_loader,
)
from src.classification.training import (
    TrainConfig,
    TrainResult,
    fit,
    resolve_sample_weights,
    seed_everything,
    weighted_bce,
)
from src.classification.vram import SequenceSource, VRAMBatchLoader, VRAMSequenceStore
from src.runtime import configure_torch_gpu, make_adamw, maybe_compile, unwrap_compiled

N_FFT = 2048
WIN_LENGTH = 2048  # 128 ms at 16 kHz
HOP_LENGTH = 625  # 39.0625 ms at 16 kHz
N_MELS = 128
PATCH_SIZE = 16
MAX_TIME_FRAMES = 256  # 16 time patches = 10.0 s
CHUNK_SECONDS = 10.0
FRAME_SECONDS = (PATCH_SIZE * HOP_LENGTH) / ENCODER_SAMPLE_RATE  # 0.625 s
# For 4 kHz respiratory audio (Nyquist = 2 kHz), the first 5 of 8 frequency patches cover
# 7.8..2703 Hz (100% of the active band), while patches 5..7 (2641..7992 Hz) are empty stopband.
ACTIVE_FREQ_PATCHES = 5
_SILENCE_DB = -100.0  # AmplitudeToDB(amin=1e-10) silence floor

CHECKPOINT_NAME = "audio_jepa_base.safetensors"
CHECKPOINT_URL = "https://huggingface.co/ltuncay/Audio-JEPA-base/resolve/main/model.safetensors"
CHECKPOINT_SHA256 = "bf1cf136e3307ea9e0cf1242e5edfc86d82708206d12f009d86e0b955f40633d"

_PATCH_PREFIX = "adapter.patch_embed.patch_embed."
_ENCODER_PREFIX = "adapter.encoder."
_SPECTROGRAM_PREFIX = "adapter.spectrogram."


# --------------------------------------------------------------------------- #
# Pretrained weights
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_checkpoint(directory: Path) -> Path:
    """Path of the Audio-JEPA-base safetensors checkpoint in ``directory``; downloaded once."""
    path = directory / CHECKPOINT_NAME
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        print(f"Pobieram {CHECKPOINT_NAME} (326 MiB) z {CHECKPOINT_URL}")
        with urllib.request.urlopen(CHECKPOINT_URL) as response, temporary.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        if _sha256(temporary) != CHECKPOINT_SHA256:
            temporary.unlink()
            raise RuntimeError("Pobrany plik Audio-JEPA-base ma niezgodny skrót SHA-256.")
        temporary.replace(path)
    return path


def _remap_state_dict(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map ``ltuncay/Audio-JEPA-base`` checkpoint keys onto :class:`AudioJepaViT`."""
    state: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if key.startswith(_PATCH_PREFIX):
            state[f"patch_embed.{key.removeprefix(_PATCH_PREFIX)}"] = value
        elif key.startswith(_ENCODER_PREFIX):
            state[key.removeprefix(_ENCODER_PREFIX)] = value
        elif key.startswith(_SPECTROGRAM_PREFIX):
            continue
        else:
            raise KeyError(f"Nieoczekiwany klucz w checkpoincie Audio-JEPA-base: {key!r}")
    return state


def load_audio_jepa(directory: Path, *, drop_path_rate: float = 0.0) -> AudioJepaViT:
    """Pretrained Audio-JEPA-base ViT-Base encoder (CPU, eval mode)."""
    path = ensure_checkpoint(directory)
    if _sha256(path) != CHECKPOINT_SHA256:
        raise RuntimeError(f"{path} ma niezgodny skrót SHA-256 - usuń plik i pobierz ponownie.")
    raw = load_file(str(path), device="cpu")
    model = AudioJepaViT(drop_path_rate=drop_path_rate)
    model.load_state_dict(_remap_state_dict(raw), strict=True)
    return model.eval()


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class AudioJepaEncoder(nn.Module):
    """16 kHz waveform (at most 10 s) -> one 768-d vector per 625 ms and valid-step mask."""

    frame_seconds = FRAME_SECONDS

    def __init__(
        self,
        model: AudioJepaViT,
        config: HeadConfig,
        *,
        active_freq_patches: int = ACTIVE_FREQ_PATCHES,
    ) -> None:
        super().__init__()
        if config.chunk_seconds > CHUNK_SECONDS:
            raise ValueError(f"Audio-JEPA-base encodes at most {CHUNK_SECONDS:g} s per chunk.")
        self.model = model
        self.config = config
        self.dim = model.embed_dim
        self.freq_patches = model.grid_size[0]
        if not 1 <= active_freq_patches <= self.freq_patches:
            raise ValueError(
                f"active_freq_patches must be in 1..{self.freq_patches}, got {active_freq_patches}."
            )
        self.active_freq_patches = active_freq_patches
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=ENCODER_SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            f_min=0.0,
            f_max=8000.0,
            power=2.0,
            normalized=True,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        self.freq_masking = torchaudio.transforms.FrequencyMasking(config.freq_mask, iid_masks=True)
        self.time_masking = torchaudio.transforms.TimeMasking(config.time_mask, iid_masks=True)

    def spectrogram(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-mel spectrogram ``(batch, 1, 128, 16*steps)`` and valid mel frames per row."""
        with torch.autocast(device_type=audio.device.type, enabled=False):
            mel = self.amplitude_to_db(self.melspec(audio.float()))[:, None]
        if mel.shape[-1] > MAX_TIME_FRAMES:
            mel = mel[..., :MAX_TIME_FRAMES]
        raw_frames = mel.shape[-1]
        if raw_frames < PATCH_SIZE:
            mel = nn_functional.pad(mel, (0, PATCH_SIZE - raw_frames), value=_SILENCE_DB)
        else:
            remainder = raw_frames % PATCH_SIZE
            if remainder:
                mel = mel[..., : raw_frames - remainder]
        frames = (1 + lengths.to(mel.device) // HOP_LENGTH).clamp(1, mel.shape[-1])
        return mel, frames

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mel, frames = self.spectrogram(audio, lengths)
        if self.training:
            # Fill SpecAugment masks with the batch spectrogram mean rather than 0.0 dB
            # (on unnormalised AmplitudeToDB in [-100, -30] dB, 0.0 dB is a +40..100 dB spike).
            fill = mel.mean().detach()
            mel = self.time_masking(self.freq_masking(mel, mask_value=fill), mask_value=fill)
        steps = mel.shape[-1] // PATCH_SIZE
        valid_steps = (frames // PATCH_SIZE).clamp(1, steps)
        valid = torch.arange(steps, device=mel.device)[None, :] < valid_steps[:, None]
        # Token order is row-major (freq, time), so tile the time mask across frequency rows.
        padding_mask = (~valid).repeat(1, self.freq_patches)
        tokens = self.model(mel, padding_mask=padding_mask if padding_mask.any() else None)
        x = tokens.reshape(tokens.shape[0], self.freq_patches, steps, self.dim)[
            :, : self.active_freq_patches
        ].mean(dim=1)
        return x, valid


class _AudioJepaCore(nn.Module):
    """Compiled 16 kHz encoder + head wrapper (keeps eager Resample outside dynamo)."""

    def __init__(self, encoder: AudioJepaEncoder, head: PoolingHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, audio16: torch.Tensor, lengths16: torch.Tensor) -> torch.Tensor:
        frames, mask = self.encoder(audio16, lengths16)
        logits: torch.Tensor = self.head(frames, mask)
        return logits


class AudioJepaClassifier(nn.Module):
    """4 kHz recordings -> crackle/wheeze/rhonchi logits (used for fine-tuning)."""

    def __init__(
        self,
        model: AudioJepaViT,
        config: HeadConfig | None = None,
        *,
        freeze_blocks: int = 0,
        active_freq_patches: int = ACTIVE_FREQ_PATCHES,
    ) -> None:
        super().__init__()
        self.config = config = config or HeadConfig(time_mask=32)
        self.resampler = torchaudio.transforms.Resample(SAMPLE_RATE, ENCODER_SAMPLE_RATE)
        self.encoder = AudioJepaEncoder(model, config, active_freq_patches=active_freq_patches)
        self.head = PoolingHead(self.encoder.dim, config)
        if freeze_blocks < 0 or freeze_blocks > len(model.blocks):
            raise ValueError(
                f"freeze_blocks must be in 0..{len(model.blocks)}, got {freeze_blocks}."
            )
        if freeze_blocks > 0:
            for param in self.encoder.model.patch_embed.parameters():
                param.requires_grad = False
            for block in self.encoder.model.blocks[:freeze_blocks]:
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, audio: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=audio.device.type, enabled=False):
            audio16 = self.resampler(audio.float())
        frames, mask = self.encoder(
            audio16, lengths.to(audio.device) * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
        )
        logits: torch.Tensor = self.head(frames, mask)
        return logits


# --------------------------------------------------------------------------- #
# Fine-tuning
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def predict_audio(
    model: AudioJepaClassifier, files: SequenceSource, batch_size: int = 64
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` of a fine-tuned model on whole recordings."""
    raw_model = cast(AudioJepaClassifier, unwrap_compiled(model))
    device = next(raw_model.parameters()).device
    use_amp = device.type == "cuda"
    raw_model.eval()
    outputs = []
    frames_list = list(embed_recordings(raw_model.encoder, files, batch_size))
    for start in range(0, len(frames_list), 256):
        group = frames_list[start : start + 256]
        lengths = torch.tensor([len(frames) for frames in group])
        data = torch.zeros(len(group), int(lengths.max()), group[0].shape[1])
        for row, frames in enumerate(group):
            data[row, : len(frames)] = torch.from_numpy(frames.astype(np.float32))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = raw_model.head(
                data.to(device, non_blocking=True), frame_mask(lengths, data.shape[1], device)
            )
        outputs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(outputs)


def train_finetune(
    jepa: AudioJepaViT,
    train_files: SequenceSource,
    train_labels: np.ndarray,
    val_files: SequenceSource,
    val_labels: np.ndarray,
    config: HeadConfig | None = None,
    train_config: TrainConfig | None = None,
    progress: bool = True,
    *,
    freeze_blocks: int = 0,
    active_freq_patches: int = ACTIVE_FREQ_PATCHES,
    train_domains: Sequence[str] | np.ndarray | None = None,
    train_groups: Sequence[str] | np.ndarray | None = None,
) -> TrainResult:
    """Fine-tune Audio-JEPA-base and the head together on random ``chunk_seconds`` crops."""
    config = config or HeadConfig(time_mask=32)
    cfg = train_config or TrainConfig(epochs=25, batch_size=32, backbone_lr=8e-5, compile=True)
    seed_everything(cfg.seed)
    device = configure_torch_gpu(cfg.device)
    sample_weights = resolve_sample_weights(train_labels, cfg, train_domains, train_groups)
    model = AudioJepaClassifier(
        jepa,
        config,
        freeze_blocks=freeze_blocks,
        active_freq_patches=active_freq_patches,
    ).to(device)
    compiled_core = maybe_compile(
        _AudioJepaCore(model.encoder, model.head), enabled=cfg.compile, dynamic=True
    )

    def step_model(audio: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=audio.device.type, enabled=False):
            audio16 = model.resampler(audio.float())
        return cast(
            torch.Tensor,
            compiled_core(audio16, lengths.to(audio.device) * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)),
        )

    crop = round(config.chunk_seconds * SAMPLE_RATE)
    train_store: VRAMSequenceStore | None
    if isinstance(train_files, VRAMSequenceStore):
        train_store = train_files
    elif cfg.preload_vram:
        train_store = VRAMSequenceStore.try_from_files(
            train_files, device, reserve_bytes=7 * 1024**3, desc="VRAM train audio"
        )
    else:
        train_store = None

    val_source: SequenceSource
    if isinstance(val_files, VRAMSequenceStore):
        val_source = val_files
    elif cfg.preload_vram and train_store is not None:
        val_store = VRAMSequenceStore.try_from_files(
            val_files, device, reserve_bytes=6 * 1024**3, desc="VRAM val audio"
        )
        val_source = val_store if val_store is not None else val_files
    else:
        val_source = val_files

    if train_store is not None:
        loader: VRAMBatchLoader | torch.utils.data.DataLoader[object] = VRAMBatchLoader(
            train_store,
            train_labels,
            cfg.batch_size,
            crop=crop,
            shuffle=True,
            seed=cfg.seed,
            target_rms=config.target_rms,
            weights=sample_weights,
        )
    else:
        train_paths = cast(list[Path], train_files)
        transform = (
            partial(normalise_rms, target=config.target_rms)
            if config.target_rms is not None
            else None
        )
        dataset = CropDataset(
            train_paths,
            train_labels,
            crop,
            transform=transform,
            weights=sample_weights,
        )
        loader = cast(
            torch.utils.data.DataLoader[object],
            sequence_loader(dataset, cfg.batch_size, True, cfg.num_workers, cfg.seed),
        )

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": cfg.lr}]
    if encoder_params:
        param_groups.insert(0, {"params": encoder_params, "lr": cfg.backbone_lr})
    optimizer = make_adamw(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay, device=device)
    history, best = fit(
        model,
        step_model,
        loader,  # type: ignore[arg-type]
        optimizer,
        weighted_bce(train_labels, device),
        lambda: predict_audio(model, val_source, batch_size=cfg.val_batch_size),
        val_labels,
        cfg,
        progress,
    )
    return TrainResult.from_fit(
        model,
        history,
        best,
        {
            "model": asdict(config),
            "train": asdict(cfg),
            "freeze_blocks": freeze_blocks,
            "active_freq_patches": active_freq_patches,
        },
    )

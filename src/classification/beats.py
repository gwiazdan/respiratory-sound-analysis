"""Recording-level crackle/wheeze classifier on BEATs, an AudioSet-pretrained transformer.

BEATs (Chen et al., 2022, "BEATs: Audio Pre-Training with Acoustic Tokenizers") turns
16 kHz audio into a 128-band log-mel filterbank, cuts it into 16x16 patches (160 ms x 16
bands) and encodes them with a 12-layer transformer (90M parameters). We average the eight
frequency patches of each time step, which gives one 768-d vector every 160 ms, and pool these
over the recording with the same kind of head as the mel-CNN (notebook 08), so the two models
differ only in the front end.

Two ways to use it:

* **frozen** - BEATs only extracts features once and a small head is trained on them, with
  the shared pipeline of :mod:`src.classification.frozen` (minutes per run),
* **fine-tuned** - BEATs and the head are trained together on 10 s crops
  (:func:`train_finetune`); hours per run.

Recordings come from the 4 kHz folders of notebook 08 (original or denoised). They are
upsampled to 16 kHz, so the filterbank bands above 2 kHz stay empty; this is the price of
reusing an AudioSet model on stethoscope audio. Recordings longer than ``chunk_seconds`` are
encoded in consecutive chunks (BEATs was pretrained on 10 s clips) and the frame vectors are
concatenated before pooling.

The vendored model code is in :mod:`src.classification.beats_model` (MIT licence).
"""

from __future__ import annotations

import hashlib
import urllib.request
import warnings
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as ta_kaldi
from torch import nn

from src.classification.beats_model import BEATs, BEATsConfig
from src.classification.frozen import (
    ENCODER_SAMPLE_RATE,
    CropDataset,
    HeadConfig,
    HeadResult,
    HeadTrainConfig,
    PoolingHead,
    embed_recordings,
    fit,
    frame_mask,
    normalise_rms,
    seed_everything,
    sequence_loader,
    weighted_bce,
)
from src.classification.mel_cnn import SAMPLE_RATE

FRAME_SECONDS = 0.16  # one transformer time step: 16 filterbank frames of 10 ms
FBANK_MEAN, FBANK_STD = 15.41663, 6.55582  # BEATs' AudioSet normalisation

# BEATs iter3+ pretrained (self-supervised) on AudioSet-2M, not fine-tuned on AudioSet labels.
# The official link (OneDrive, github.com/microsoft/unilm/tree/master/beats) cannot be
# downloaded without a browser; two independent Hugging Face mirrors hold a byte-identical
# copy, and the hash below is checked after every download and load.
CHECKPOINT_NAME = "BEATs_iter3_plus_AS2M.pt"
CHECKPOINT_URL = f"https://huggingface.co/lpepino/beats_ckpts/resolve/main/{CHECKPOINT_NAME}"
CHECKPOINT_SHA256 = "d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34"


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
    """Path of the BEATs checkpoint in ``directory``; downloaded on first use."""
    path = directory / CHECKPOINT_NAME
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        print(f"Pobieram {CHECKPOINT_NAME} (360 MB) z {CHECKPOINT_URL}")
        urllib.request.urlretrieve(CHECKPOINT_URL, temporary)
        if _sha256(temporary) != CHECKPOINT_SHA256:
            temporary.unlink()
            raise RuntimeError("Pobrany plik BEATs ma niezgodny skrót SHA-256.")
        temporary.replace(path)
    return path


def load_beats(directory: Path) -> BEATs:
    """Pretrained BEATs encoder (CPU, eval mode)."""
    path = ensure_checkpoint(directory)
    if _sha256(path) != CHECKPOINT_SHA256:
        raise RuntimeError(f"{path} ma niezgodny skrót SHA-256 - usuń plik i pobierz ponownie.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # torch.nn.utils.weight_norm
        model = BEATs(BEATsConfig(checkpoint["cfg"]))
    model.load_state_dict(checkpoint["model"])
    return model.eval()


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


class BeatsEncoder(nn.Module):
    """16 kHz waveform -> one 768-d vector per 160 ms and the mask of valid steps."""

    frame_seconds = FRAME_SECONDS

    def __init__(self, beats: BEATs, config: HeadConfig) -> None:
        super().__init__()
        self.beats = beats
        self.config = config
        self.freq_masking = torchaudio.transforms.FrequencyMasking(config.freq_mask, iid_masks=True)
        self.time_masking = torchaudio.transforms.TimeMasking(config.time_mask, iid_masks=True)
        self.dim = beats.cfg.encoder_embed_dim
        self.patch = beats.input_patch_size

    def filterbank(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised Kaldi filterbank ``(batch, frames, 128)`` and valid frames per row."""
        with torch.autocast(device_type=audio.device.type, enabled=False):
            banks = [
                ta_kaldi.fbank(
                    waveform[None].float() * 2**15,
                    num_mel_bins=128,
                    sample_frequency=ENCODER_SAMPLE_RATE,
                    frame_length=25,
                    frame_shift=10,
                )
                for waveform in audio
            ]
        fbank = (torch.stack(banks) - FBANK_MEAN) / (2 * FBANK_STD)
        frames = 1 + (lengths.to(fbank.device) - 400) // 160
        return fbank, frames.clamp(1, fbank.shape[1])

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fbank, frames = self.filterbank(audio, lengths)
        if self.training:
            spec = fbank.transpose(1, 2)[:, None]  # (batch, 1, mels, frames)
            spec = self.time_masking(self.freq_masking(spec))
            fbank = spec[:, 0].transpose(1, 2)
        beats = self.beats
        patches = beats.patch_embedding(fbank[:, None])  # (batch, 512, steps, 8)
        steps, bands = patches.shape[2], patches.shape[3]
        tokens = patches.reshape(patches.shape[0], patches.shape[1], -1).transpose(1, 2)
        tokens = beats.layer_norm(tokens)
        if beats.post_extract_proj is not None:
            tokens = beats.post_extract_proj(tokens)
        tokens = beats.dropout_input(tokens)
        valid = (
            torch.arange(steps, device=tokens.device)[None, :]
            < (frames // self.patch).clamp(1, steps)[:, None]
        )
        padding = ~valid.repeat_interleave(bands, dim=1)  # token order is (step, band)
        x, _ = beats.encoder(tokens, padding_mask=padding if padding.any() else None)
        x = x.reshape(x.shape[0], steps, bands, self.dim).mean(dim=2)
        return x, valid


class BeatsClassifier(nn.Module):
    """4 kHz recordings -> crackle/wheeze logits (used for fine-tuning)."""

    def __init__(self, beats: BEATs, config: HeadConfig | None = None) -> None:
        super().__init__()
        self.config = config = config or HeadConfig()
        self.encoder = BeatsEncoder(beats, config)
        self.head = PoolingHead(self.encoder.dim, config)

    def forward(self, audio: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        audio16 = torchaudio.functional.resample(audio, SAMPLE_RATE, ENCODER_SAMPLE_RATE)
        frames, mask = self.encoder(
            audio16, lengths.to(audio.device) * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
        )
        logits: torch.Tensor = self.head(frames, mask)
        return logits


# --------------------------------------------------------------------------- #
# Fine-tuning
# --------------------------------------------------------------------------- #


@torch.no_grad()
def predict_audio(
    model: BeatsClassifier, files: Sequence[Path], batch_size: int = 16
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` of a fine-tuned model on whole recordings."""
    device = next(model.parameters()).device
    model.eval()
    outputs = []
    frames_list = list(embed_recordings(model.encoder, files, batch_size))
    for start in range(0, len(frames_list), 64):
        group = frames_list[start : start + 64]
        lengths = torch.tensor([len(frames) for frames in group])
        data = torch.zeros(len(group), int(lengths.max()), group[0].shape[1])
        for row, frames in enumerate(group):
            data[row, : len(frames)] = torch.from_numpy(frames.astype(np.float32))
        logits = model.head(data.to(device), frame_mask(lengths, data.shape[1], device))
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs)


def train_finetune(
    beats: BEATs,
    train_files: Sequence[Path],
    train_labels: np.ndarray,
    val_files: Sequence[Path],
    val_labels: np.ndarray,
    config: HeadConfig | None = None,
    train_config: HeadTrainConfig | None = None,
    progress: bool = True,
) -> HeadResult:
    """Fine-tune BEATs and the head together on random ``chunk_seconds`` crops of 4 kHz audio."""
    config = config or HeadConfig()
    cfg = train_config or HeadTrainConfig()
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    model = BeatsClassifier(beats, config).to(device)
    crop = round(config.chunk_seconds * SAMPLE_RATE)
    dataset = CropDataset(
        # partial, not lambda: DataLoader workers on Windows must pickle the transform
        train_files,
        train_labels,
        crop,
        transform=partial(normalise_rms, target=config.target_rms),
    )
    loader = sequence_loader(dataset, cfg.batch_size, True, cfg.num_workers, cfg.seed)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg.backbone_lr},
            {"params": model.head.parameters(), "lr": cfg.lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    history, best_epoch = fit(
        model,
        model,
        loader,
        optimizer,
        weighted_bce(train_labels, device),
        cfg.epochs,
        lambda: predict_audio(model, val_files),
        val_labels,
        progress,
    )
    return HeadResult(model, history, best_epoch, {"model": asdict(config), "train": asdict(cfg)})

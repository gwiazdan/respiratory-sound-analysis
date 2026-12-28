"""Recording-level crackle/wheeze classifier on OPERA-CT, a respiratory-audio foundation model.

OPERA-CT (Zhang et al., 2024, "Towards Open Respiratory Acoustic Foundation Models:
Pretraining and Benchmarking", NeurIPS Datasets and Benchmarks, arXiv:2406.16148) is an
HTS-AT (hierarchical Swin transformer, 31M parameters) pretrained contrastively on about 400 h
of **respiratory** audio - coughs, breathing and exhalation from COVID-19 Sounds, UK COVID-19
and COUGHVID, and lung sounds from ICBHI and HF Lung - instead of AudioSet. The question of
notebook 12 is whether in-domain pretraining gives better features for adventitious sounds
than general AudioSet pretraining (BEATs, ATST-Frame).

The front end follows OPERA's ``pre_process_audio_mel_t``: 16 kHz, 64-band mel spectrogram
(50-8000 Hz, 1024-point window, 32 ms hop), dB with an 80 dB floor, min-max scaled to [0, 1]
per input. OPERA encodes 8 s inputs (251 frames, stretched to 1024 frames inside HTS-AT) and
averages the final token map into one 768-d vector; here the token map is kept in time order:
**one 768-d vector per 1/32 of the input, i.e. every 250 ms** (the two frequency groups are
averaged). Recordings are encoded in 8 s chunks; a chunk shorter than 8 s (only in recordings
shorter than 8 s) is repeat-padded, as OPERA does, and the padded steps are masked.

Only the frozen mode is used, with the pooling heads of :mod:`src.classification.frozen`.

The vendored model code is in :mod:`src.classification.opera_model` (MIT licence); the
pretrained weights are CC BY-NC 4.0 (non-commercial use).
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import torch
import torchaudio
from torch import nn

from src.classification.frozen import HeadConfig
from src.classification.opera_model import HTSAT

OPERA_SAMPLE_RATE = 16_000
HOP = 512  # 32 ms
INPUT_FRAMES = 251  # 8 s, the length OPERA pads and encodes
CHUNK_SECONDS = 8.0
FRAME_SECONDS = 0.25  # 8 s / 32 time steps of the final token map

CHECKPOINT_NAME = "encoder-operaCT.ckpt"
CHECKPOINT_URL = "https://huggingface.co/evelyn0414/OPERA/resolve/main/encoder-operaCT.ckpt"
CHECKPOINT_SHA256 = "83c35b435518ad5f395bf4d34e552caa088faf9e63f6b8058d5288e9abb350ae"
ENCODER_NAME = "opera_ct_encoder.pt"
ENCODER_PREFIX = "encoder.encoder.htsat."
# unused by the frozen encoder: torchlibrosa front end (replaced) and the AudioSet TSCAM head
UNUSED = ("spectrogram_extractor.", "logmel_extractor.", "tscam_conv.", "head.")


# --------------------------------------------------------------------------- #
# Pretrained weights
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_encoder_weights(directory: Path) -> Path:
    """Path of the OPERA-CT encoder weights in ``directory``, prepared on first use.

    The official Lightning checkpoint (356 MB) is downloaded from Hugging Face (if absent),
    its SHA-256 checked, and the HTS-AT encoder saved as a plain state dict. The checkpoint
    holds only tensors, so it is read with ``weights_only=True``.
    """
    encoder_path = directory / ENCODER_NAME
    if encoder_path.exists():
        return encoder_path
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / CHECKPOINT_NAME
    if not checkpoint.exists():
        temporary = checkpoint.with_suffix(".part")
        print(f"Pobieram {CHECKPOINT_NAME} (356 MB) z Hugging Face")
        with urllib.request.urlopen(CHECKPOINT_URL) as response, temporary.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        temporary.replace(checkpoint)
    if _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError(
            f"{checkpoint} ma niezgodny skrót SHA-256 - usuń plik i pobierz ponownie."
        )
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {
        key.removeprefix(ENCODER_PREFIX): value
        for key, value in stored["state_dict"].items()
        if key.startswith(ENCODER_PREFIX)
        and not key.removeprefix(ENCODER_PREFIX).startswith(UNUSED)
    }
    temporary = encoder_path.with_suffix(".tmp")
    torch.save({"state_dict": state, "source_sha256": CHECKPOINT_SHA256}, temporary)
    temporary.replace(encoder_path)
    return encoder_path


def load_opera_ct(directory: Path) -> HTSAT:
    """Pretrained OPERA-CT encoder (CPU, eval mode)."""
    stored = torch.load(ensure_encoder_weights(directory), map_location="cpu", weights_only=True)
    if stored.get("source_sha256") != CHECKPOINT_SHA256:
        raise RuntimeError(f"{directory / ENCODER_NAME} nie pochodzi z oczekiwanego checkpointu.")
    model = HTSAT()
    model.load_state_dict(stored["state_dict"])
    return model.eval()


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class OperaEncoder(nn.Module):
    """16 kHz waveform (at most 8 s) -> one 768-d vector per 250 ms and the valid mask."""

    frame_seconds = FRAME_SECONDS

    def __init__(self, model: HTSAT, config: HeadConfig) -> None:
        super().__init__()
        if config.chunk_seconds > CHUNK_SECONDS:
            raise ValueError(f"OPERA-CT encodes at most {CHUNK_SECONDS:g} s per chunk.")
        self.model = model
        self.config = config
        self.dim = model.num_features
        # librosa.feature.melspectrogram defaults: Slaney mel scale and normalisation,
        # zero ("constant") padding with center=True, power spectrogram
        self.melspec = torchaudio.transforms.MelSpectrogram(
            OPERA_SAMPLE_RATE,
            n_fft=1024,
            win_length=1024,
            hop_length=HOP,
            f_min=50,
            f_max=8000,
            n_mels=64,
            pad_mode="constant",
            norm="slaney",
            mel_scale="slaney",
        )

    def spectrogram(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised log-mel ``(batch, 251, 64)`` (repeat-padded) and valid frames per row."""
        with torch.autocast(device_type=audio.device.type, enabled=False):
            power = self.melspec(audio.float())  # (batch, 64, frames)
            db = 10 * torch.log10(power.clamp(min=1e-10)).transpose(1, 2)  # (batch, frames, 64)
            frames = (1 + lengths.to(db.device) // HOP).clamp(1, min(db.shape[1], INPUT_FRAMES))
            valid = torch.arange(db.shape[1], device=db.device)[None, :] < frames[:, None]
            valid = valid[..., None]
            top = db.masked_fill(~valid, -torch.inf).amax(dim=(1, 2), keepdim=True)
            db = torch.maximum(db, top - 80)  # librosa power_to_db(top_db=80)
            low = db.masked_fill(~valid, torch.inf).amin(dim=(1, 2), keepdim=True)
            mel = (db - low) / (top - low).clamp(min=1e-6)
            # repeat-pad every row to 8 s, as OPERA does for short inputs
            index = torch.arange(INPUT_FRAMES, device=db.device)[None, :] % frames[:, None]
            mel = mel.gather(1, index[..., None].expand(-1, -1, mel.shape[2]))
        return mel, frames

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mel, frames = self.spectrogram(audio, lengths)
        x = self.model.frame_tokens(mel).mean(dim=1)  # (batch, 32, 768)
        steps = x.shape[1]
        valid_steps = torch.ceil(frames * steps / INPUT_FRAMES).clamp(1, steps)
        valid = torch.arange(steps, device=x.device)[None, :] < valid_steps[:, None]
        return x, valid

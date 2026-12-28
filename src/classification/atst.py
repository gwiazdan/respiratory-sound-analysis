"""Recording-level crackle/wheeze classifier on ATST-Frame, a frame-level AudioSet transformer.

ATST-Frame (Li et al., 2024, "Self-supervised Audio Teacher-Student Transformer for Both
Clip-level and Frame-level Tasks", IEEE/ACM TASLP, arXiv:2306.04186) is pretrained
(self-supervised) on AudioSet for frame-level tasks such as sound event detection. It turns
16 kHz audio into a 64-band log-mel spectrogram (10 ms hop), cuts it into patches spanning
**all 64 bands x 4 frames** and encodes them with a 12-layer transformer (85M parameters):
one 768-d vector every **40 ms**, four times denser than BEATs (160 ms, notebook 10). The
question of notebook 11 is whether this finer time resolution helps with crackles - short
(a few ms) explosive sounds, the class with the lowest AUC in the earlier notebooks.

Only the frozen mode is used, so ATST-Frame is compared with the frozen BEATs; fine-tuning
it was not tested. Frame vectors are extracted once (:func:`extract_features` from
:mod:`src.classification.frozen`) and the same pooling head is trained on them
(:func:`src.classification.frozen.train_head` with ``frame_seconds=0.04``), so the two
transformers differ only in the encoder.

The vendored model code is in :mod:`src.classification.atst_model` (MIT licence); the
pretrained checkpoint is CC BY 4.0.
"""

from __future__ import annotations

import hashlib
import http.cookiejar
import importlib
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torchaudio
from torch import nn

from src.classification.atst_model import FrameAST, FrameAST_base
from src.classification.frozen import HeadConfig

ATST_SAMPLE_RATE = 16_000
FRAME_SECONDS = 0.04  # one patch: 4 mel frames of 10 ms
MEL_MIN, MEL_MAX = -79.6482, 50.6842  # ATST-Frame's AudioSet min-max normalisation (dB)
MAX_FRAMES = 250  # positional embedding length: 10 s

# Official checkpoint linked in github.com/Audio-WestlakeU/audiossl/tree/main/audiossl/methods/
# atstframe (Google Drive). The 1.5 GB Lightning file holds the student, teacher and optimiser;
# only the teacher encoder (as in the authors' embedding.py) is kept in ENCODER_NAME.
CHECKPOINT_NAME = "atstframe_base.ckpt"
CHECKPOINT_DRIVE_ID = "1bGJSZWlAIIJ6GL5Id5dW0PTB72DL-QDQ"
CHECKPOINT_SHA256 = "9f812544983add849f45ef03c4ce10184729adee082c0bdd347764f4835bb3da"
ENCODER_NAME = "atstframe_base_encoder.pt"
ENCODER_PREFIX = "model.teacher.encoder."


# --------------------------------------------------------------------------- #
# Pretrained weights
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_from_drive(file_id: str, target: Path) -> None:
    """Google Drive download of a large file (accepts the 'cannot scan for viruses' page)."""
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    url = "https://drive.usercontent.google.com/download"
    query = {"id": file_id, "export": "download"}
    with opener.open(f"{url}?{urllib.parse.urlencode(query)}") as response:
        content_type = response.headers.get("Content-Type", "")
        page = response.read() if "text/html" in content_type else None
        if page is None:  # small file: served directly
            target.write_bytes(response.read())
            return
    fields = dict(re.findall(rb'name="(\w+)" value="([^"]*)"', page))
    if b"confirm" not in fields:
        raise RuntimeError("Google Drive nie zwrócił formularza pobierania - pobierz plik ręcznie.")
    query = {key.decode(): value.decode() for key, value in fields.items()}
    with (
        opener.open(f"{url}?{urllib.parse.urlencode(query)}") as response,
        target.open("wb") as out,
    ):
        while block := response.read(1 << 20):
            out.write(block)


def _load_lightning_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """Teacher-encoder weights of the official checkpoint, read with ``weights_only=True``.

    The pickle references only tensors, ``OrderedDict`` and numpy scalars (Lightning's saved
    hyper-parameters); the numpy scalar is the one non-default global allowed here.
    """
    scalar = importlib.import_module("numpy._core.multiarray").scalar
    allowed: list[Any] = [
        (scalar, "numpy.core.multiarray.scalar"),  # the name stored in the pickle (numpy 1.x)
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Int64DType,
    ]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return {
        key.removeprefix(ENCODER_PREFIX): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith(ENCODER_PREFIX)
    }


def ensure_encoder_weights(directory: Path) -> Path:
    """Path of the teacher-encoder weights in ``directory``, prepared on first use.

    The official checkpoint is downloaded (if absent), its SHA-256 checked, and the teacher
    encoder saved as a plain state dict; the 1.5 GB checkpoint can be deleted afterwards.
    """
    encoder_path = directory / ENCODER_NAME
    if encoder_path.exists():
        return encoder_path
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / CHECKPOINT_NAME
    if not checkpoint.exists():
        temporary = checkpoint.with_suffix(".part")
        print(f"Pobieram {CHECKPOINT_NAME} (1,5 GB) z Google Drive")
        _download_from_drive(CHECKPOINT_DRIVE_ID, temporary)
        temporary.replace(checkpoint)
    if _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError(
            f"{checkpoint} ma niezgodny skrót SHA-256 - usuń plik i pobierz ponownie."
        )
    state = _load_lightning_checkpoint(checkpoint)
    temporary = encoder_path.with_suffix(".tmp")
    torch.save({"state_dict": state, "source_sha256": CHECKPOINT_SHA256}, temporary)
    temporary.replace(encoder_path)
    return encoder_path


def load_atst_frame(directory: Path) -> FrameAST:
    """Pretrained ATST-Frame base encoder (CPU, eval mode)."""
    stored = torch.load(ensure_encoder_weights(directory), map_location="cpu", weights_only=True)
    if stored.get("source_sha256") != CHECKPOINT_SHA256:
        raise RuntimeError(f"{directory / ENCODER_NAME} nie pochodzi z oczekiwanego checkpointu.")
    model = cast(FrameAST, FrameAST_base())
    model.load_state_dict(stored["state_dict"])
    return model.eval()


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class AtstEncoder(nn.Module):
    """16 kHz waveform -> one 768-d vector per 40 ms and the mask of valid frames.

    The front end follows the authors' ``embedding.py``: mel spectrogram (64 bands,
    60-7800 Hz, 1024-point window, 10 ms hop), dB with an 80 dB floor below each recording's
    maximum, min-max scaling to about [-1, 1]. ``layers`` averages the normalised outputs of
    the last ``layers`` blocks (1 = last block only).
    """

    frame_seconds = FRAME_SECONDS

    def __init__(self, model: FrameAST, config: HeadConfig, layers: int = 1) -> None:
        super().__init__()
        if config.chunk_seconds * 100 // 4 > MAX_FRAMES:
            raise ValueError(
                f"ATST-Frame accepts at most {MAX_FRAMES * FRAME_SECONDS:g} s per chunk."
            )
        if not 1 <= layers <= len(model.blocks):
            raise ValueError(f"layers must be in 1..{len(model.blocks)}.")
        self.model = model
        self.config = config
        self.layers = layers
        self.dim = model.embed_dim
        self.melspec = torchaudio.transforms.MelSpectrogram(
            ATST_SAMPLE_RATE,
            f_min=60,
            f_max=7800,
            hop_length=160,
            win_length=1024,
            n_fft=1024,
            n_mels=64,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)

    def spectrogram(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised log-mel ``(batch, 1, 64, frames)`` and valid frames per row."""
        with torch.autocast(device_type=audio.device.type, enabled=False):
            mel = self.to_db(self.melspec(audio.float())[:, None])  # top_db per recording
        mel = (mel - MEL_MIN) / (MEL_MAX - MEL_MIN) * 2 - 1
        frames = 1 + lengths.to(mel.device) // 160  # center=True
        return mel, frames.clamp(1, mel.shape[-1])

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mel, frames = self.spectrogram(audio, lengths)
        outputs, patch_length = self.model.get_intermediate_layers(mel, frames, n=self.layers)
        x = torch.stack(outputs).mean(dim=0) if len(outputs) > 1 else outputs[0]
        valid = (
            torch.arange(x.shape[1], device=x.device)[None, :] < patch_length.clamp(min=1)[:, None]
        )
        return x, valid

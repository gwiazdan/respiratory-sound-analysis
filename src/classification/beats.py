"""Recording-level crackle/wheeze classifier on BEATs, an AudioSet-pretrained transformer.

BEATs (Chen et al., 2022, "BEATs: Audio Pre-Training with Acoustic Tokenizers") turns
16 kHz audio into a 128-band log-mel filterbank, cuts it into 16x16 patches (160 ms x 16
bands) and encodes them with a 12-layer transformer (90M parameters). We average the eight
frequency patches of each time step, which gives one 768-d vector every 160 ms, and pool these
over the recording with the same kind of head as the mel-CNN (notebook 08), so the two models
differ only in the front end.

Two ways to use it:

* **frozen** - BEATs only extracts features once and a small head is trained on them, with
  the shared pipeline of :mod:`src.classification.frozen` (seconds per run with VRAM store),
* **fine-tuned** - BEATs and the head are trained together on 10 s crops
  (:func:`train_finetune`).

Recordings come from the 4 kHz preprocessed folders (original or denoised). They are
upsampled to 16 kHz via a cached GPU ``torchaudio.transforms.Resample`` module, and the
Kaldi filterbank is computed in one vectorised GPU pass (exact match to
``torchaudio.compliance.kaldi.fbank``).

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
from typing import cast

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as ta_kaldi
from torch import nn
from torch.nn import functional as nn_functional

from src.classification.beats_model import BEATs, BEATsConfig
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

FRAME_SECONDS = 0.16  # one transformer time step: 16 filterbank frames of 10 ms
FBANK_MEAN, FBANK_STD = 15.41663, 6.55582  # BEATs' AudioSet normalisation
_KALDI_FRAME_LEN = 400  # 25 ms at 16 kHz
_KALDI_FRAME_SHIFT = 160  # 10 ms at 16 kHz
_KALDI_PADDED_FFT = 512
_KALDI_PREEMPH = 0.97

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

        # Precompute exact Kaldi Povey window and 128-band Mel filterbank once on device.
        povey_window = torch.hann_window(_KALDI_FRAME_LEN, periodic=False).pow(0.85)
        mel_energies, _ = ta_kaldi.get_mel_banks(
            num_bins=128,
            window_length_padded=_KALDI_PADDED_FFT,
            sample_freq=float(ENCODER_SAMPLE_RATE),
            low_freq=20.0,
            high_freq=0.0,
            vtln_low=100.0,
            vtln_high=-500.0,
            vtln_warp_factor=1.0,
        )
        mel_fb = nn_functional.pad(mel_energies, (0, 1), mode="constant", value=0.0).T.contiguous()
        self.register_buffer("_kaldi_window", povey_window, persistent=False)
        self.register_buffer("_kaldi_mel_fb", mel_fb, persistent=False)

    def filterbank(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorised Kaldi filterbank ``(batch, frames, 128)`` and valid frames per row."""
        with torch.autocast(device_type=audio.device.type, enabled=False):
            x = audio.float() * (2**15)
            if x.shape[-1] < _KALDI_FRAME_LEN:
                x = nn_functional.pad(x, (0, _KALDI_FRAME_LEN - x.shape[-1]))
            frames_raw = x.unfold(dimension=-1, size=_KALDI_FRAME_LEN, step=_KALDI_FRAME_SHIFT)
            frames_dc = frames_raw - frames_raw.mean(dim=-1, keepdim=True)
            pre = torch.empty_like(frames_dc)
            pre[..., 0] = frames_dc[..., 0] * (1.0 - _KALDI_PREEMPH)
            pre[..., 1:] = frames_dc[..., 1:] - _KALDI_PREEMPH * frames_dc[..., :-1]
            window = cast(torch.Tensor, self._kaldi_window)
            mel_fb = cast(torch.Tensor, self._kaldi_mel_fb)
            spec = torch.fft.rfft(pre * window, n=_KALDI_PADDED_FFT).abs().pow(2)
            mel = torch.matmul(spec, mel_fb).clamp_min(torch.finfo(torch.float32).eps).log()
        fbank = (mel - FBANK_MEAN) / (2 * FBANK_STD)
        frames = 1 + (lengths.to(fbank.device) - _KALDI_FRAME_LEN) // _KALDI_FRAME_SHIFT
        return fbank, frames.clamp(1, fbank.shape[1])

    def augment_fbank(self, fbank: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment (frequency & time masking) during training."""
        if not self.training:
            return fbank
        spec = fbank.transpose(1, 2)[:, None]  # (batch, 1, mels, frames)
        spec = self.time_masking(self.freq_masking(spec))
        return cast(torch.Tensor, spec[:, 0].transpose(1, 2))

    def encode_fbank(
        self, fbank: torch.Tensor, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a normalised filterbank ``(batch, frames, 128)`` with the BEATs transformer."""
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

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fbank, frames = self.filterbank(audio, lengths)
        return self.encode_fbank(self.augment_fbank(fbank), frames)


class _BeatsCore(nn.Module):
    """Compiled patch-embedding + transformer + head wrapper.

    Keeps eager ``Resample`` (Dynamo ``Tensor.item()`` graph break), the ``rfft``-based
    Kaldi filterbank (unsupported complex ops in Inductor), and SpecAugment outside
    ``torch.compile`` so dynamic-shape compilation avoids Inductor's
    ``tiling_utils.get_pw_red_splits`` assertion while still fusing the transformer and head.
    """

    def __init__(self, encoder: BeatsEncoder, head: PoolingHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, fbank: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        features, mask = self.encoder.encode_fbank(fbank, frames)
        logits: torch.Tensor = self.head(features, mask)
        return logits


class BeatsClassifier(nn.Module):
    """4 kHz recordings -> crackle/wheeze logits (used for fine-tuning)."""

    def __init__(self, beats: BEATs, config: HeadConfig | None = None) -> None:
        super().__init__()
        self.config = config = config or HeadConfig()
        self.resampler = torchaudio.transforms.Resample(SAMPLE_RATE, ENCODER_SAMPLE_RATE)
        self.encoder = BeatsEncoder(beats, config)
        self.head = PoolingHead(self.encoder.dim, config)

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
    model: BeatsClassifier, files: SequenceSource, batch_size: int = 64
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` of a fine-tuned model on whole recordings."""
    raw_model = cast(BeatsClassifier, unwrap_compiled(model))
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
    beats: BEATs,
    train_files: SequenceSource,
    train_labels: np.ndarray,
    val_files: SequenceSource,
    val_labels: np.ndarray,
    config: HeadConfig | None = None,
    train_config: TrainConfig | None = None,
    progress: bool = True,
    *,
    train_domains: Sequence[str] | np.ndarray | None = None,
    train_groups: Sequence[str] | np.ndarray | None = None,
) -> TrainResult:
    """Fine-tune BEATs and the head together on random ``chunk_seconds`` crops of 4 kHz audio."""
    config = config or HeadConfig()
    cfg = train_config or TrainConfig(epochs=15, batch_size=16, compile=True)
    seed_everything(cfg.seed)
    device = configure_torch_gpu(cfg.device)
    sample_weights = resolve_sample_weights(train_labels, cfg, train_domains, train_groups)
    model = BeatsClassifier(beats, config).to(device)
    compiled_core = maybe_compile(
        _BeatsCore(model.encoder, model.head), enabled=cfg.compile, dynamic=True
    )

    def step_model(audio: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=audio.device.type, enabled=False):
            audio16 = model.resampler(audio.float())
        fbank, frames = model.encoder.filterbank(
            audio16, lengths.to(audio.device) * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
        )
        return cast(torch.Tensor, compiled_core(model.encoder.augment_fbank(fbank), frames))

    crop = round(config.chunk_seconds * SAMPLE_RATE)
    train_store: VRAMSequenceStore | None
    if isinstance(train_files, VRAMSequenceStore):
        train_store = train_files
    elif cfg.preload_vram:
        train_store = VRAMSequenceStore.try_from_files(
            train_files, device, reserve_bytes=8 * 1024**3, desc="VRAM train audio"
        )
    else:
        train_store = None

    val_source: SequenceSource
    if isinstance(val_files, VRAMSequenceStore):
        val_source = val_files
    elif cfg.preload_vram and train_store is not None:
        val_store = VRAMSequenceStore.try_from_files(
            val_files, device, reserve_bytes=7 * 1024**3, desc="VRAM val audio"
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
            # partial, not lambda: DataLoader workers on Windows must pickle the transform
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

    optimizer = make_adamw(
        [
            {"params": model.encoder.parameters(), "lr": cfg.backbone_lr},
            {"params": model.head.parameters(), "lr": cfg.lr},
        ],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        device=device,
    )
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
        model, history, best, {"model": asdict(config), "train": asdict(cfg)}
    )

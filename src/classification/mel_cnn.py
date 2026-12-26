"""Recording-level crackle/wheeze classifier: a small CNN on log-mel spectrograms.

The classifier answers "does this recording contain crackles / wheezes?" from the whole
recording. A CNN turns the log-mel spectrogram into per-frame embeddings and attention
pooling over time aggregates them into one prediction per class, so a short event (a wheeze
of half a second, a few crackles) can decide the result instead of being averaged out as in
whole-recording feature statistics. Optionally a bidirectional LSTM/GRU between the CNN and
the pooling turns the model into a CRNN (``MelCNNConfig.rnn``).

Recordings are read from folders written by
:func:`src.denoising.inference.save_processed_audio` (4 kHz, preprocessed with
:class:`src.audio.AudioPreprocessor`, original or denoised), so training never waits for the
denoiser. On 16 GB+ GPUs the 4 kHz ``float16`` audio fits directly in VRAM (~1.5 GB),
eliminating disk I/O during training and validation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from src.classification.data import SAMPLE_RATE, TARGETS
from src.classification.training import (
    TrainConfig,
    TrainResult,
    fit,
    resolve_sample_weights,
    seed_everything,
    weighted_bce,
)
from src.classification.vram import VRAMBatchLoader, VRAMSequenceStore
from src.runtime import configure_torch_gpu, make_adamw, maybe_compile, unwrap_compiled

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
_AudioItem = (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
)


class RecordingAudioDataset(TorchDataset[_AudioItem]):
    """Cached 4 kHz recordings with multi-label targets and optional sample weights."""

    def __init__(
        self,
        files: Sequence[Path],
        labels: np.ndarray,
        crop_samples: int | None = None,
        weights: np.ndarray | None = None,
    ) -> None:
        if len(files) != len(labels):
            raise ValueError("files and labels must have the same length.")
        if weights is not None and len(weights) != len(files):
            raise ValueError("weights and files must have the same length.")
        self.files = list(files)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.weights = torch.as_tensor(weights, dtype=torch.float32) if weights is not None else None
        self.crop_samples = crop_samples

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> _AudioItem:
        audio = np.load(self.files[index], mmap_mode="r")
        if self.crop_samples is not None and audio.size > self.crop_samples:
            start = int(torch.randint(0, audio.size - self.crop_samples + 1, ()).item())
            audio = audio[start : start + self.crop_samples]
        waveform = torch.from_numpy(np.array(audio, dtype=np.float32, copy=True))
        if self.weights is not None:
            return waveform, self.labels[index], self.weights[index]
        return waveform, self.labels[index]


def collate_padded(
    batch: list[_AudioItem],
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Zero-pad to the longest recording; returns audio, lengths, labels (and optional weights)."""
    lengths = torch.tensor([max(item[0].numel(), 1) for item in batch])
    audio = torch.zeros(len(batch), int(lengths.max()))
    for row, item in enumerate(batch):
        audio[row, : item[0].numel()] = item[0]
    labels = torch.stack([item[1] for item in batch])
    if len(batch[0]) == 3:
        weights = torch.stack([item[2] for item in batch])  # type: ignore[misc]
        return audio, lengths, labels, weights
    return audio, lengths, labels


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MelCNNConfig:
    sample_rate: int = SAMPLE_RATE
    n_fft: int = 256  # 64 ms window: short enough for crackles, 15.6 Hz bins
    hop_length: int = 40  # 10 ms frames
    n_mels: int = 48
    f_min: float = 80.0  # aligned with AudioPreprocessor.f_hp = 80 Hz
    f_max: float = 2000.0
    channels: tuple[int, ...] = (32, 64, 128, 256)
    dropout: float = 0.3
    n_classes: int = len(TARGETS)
    freq_mask: int = 8  # SpecAugment (training only)
    time_mask: int = 40
    n_time_masks: int = 2
    # recurrent layer between the CNN and the pooling (CRNN): "lstm", "gru" or None (mel-CNN)
    rnn: str | None = None
    rnn_hidden: int = 128  # per direction; the layer is bidirectional
    rnn_layers: int = 1


def _conv_block(c_in: int, c_out: int, pool: tuple[int, int] | None) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    ]
    if pool is not None:
        layers.append(nn.AvgPool2d(pool))
    return nn.Sequential(*layers)


class MelCNN(nn.Module):
    """Log-mel front end, VGG-style CNN and attention pooling over time.

    Each spectrogram is standardised over its own valid frames (removes gain differences
    between stethoscopes); padding never influences the result.

    With ``config.rnn`` set the model is a CRNN: a bidirectional LSTM/GRU reads the CNN frame
    vectors (one per 80 ms) before the pooling, so each frame vector also carries the context
    of the whole recording (e.g. the breathing phase it falls in). Padded frames are excluded
    with packed sequences.
    """

    def __init__(self, config: MelCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config = config or MelCNNConfig()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            f_min=config.f_min,
            f_max=config.f_max,
            n_mels=config.n_mels,
            power=2.0,
        )
        self.freq_masking = torchaudio.transforms.FrequencyMasking(config.freq_mask, iid_masks=True)
        self.time_masking = torchaudio.transforms.TimeMasking(config.time_mask, iid_masks=True)
        blocks = []
        c_in = 1
        for index, c_out in enumerate(config.channels):
            last = index == len(config.channels) - 1
            blocks.append(_conv_block(c_in, c_out, None if last else (2, 2)))
            c_in = c_out
        self.cnn = nn.Sequential(*blocks)
        self.time_reduction = 2 ** (len(config.channels) - 1)
        self.dropout = nn.Dropout(config.dropout)
        self.rnn: nn.LSTM | nn.GRU | None = None
        if config.rnn is not None:
            rnn_types = {"lstm": nn.LSTM, "gru": nn.GRU}
            if config.rnn not in rnn_types:
                raise ValueError(f"rnn must be one of {sorted(rnn_types)} or None.")
            self.rnn = rnn_types[config.rnn](
                c_in,
                config.rnn_hidden,
                num_layers=config.rnn_layers,
                batch_first=True,
                bidirectional=True,
                dropout=config.dropout if config.rnn_layers > 1 else 0.0,
            )
            c_in = 2 * config.rnn_hidden
        self.attention = nn.Conv1d(c_in, config.n_classes, 1)
        self.classifier = nn.Conv1d(c_in, config.n_classes, 1)

    def log_mel(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standardised log-mel ``(batch, mels, frames)`` and the valid-frame mask."""
        with torch.autocast(device_type=audio.device.type, enabled=False):
            spec = torch.log(self.mel(audio.float()) + 1e-10)
        frames = spec.shape[-1]
        valid = (lengths.to(spec.device) // self.config.hop_length + 1).clamp(1, frames)
        mask = torch.arange(frames, device=spec.device)[None, :] < valid[:, None]
        weight = mask[:, None, :].float()
        count = weight.sum(dim=(1, 2), keepdim=True) * spec.shape[1]
        mean = (spec * weight).sum(dim=(1, 2), keepdim=True) / count
        var = (((spec - mean) * weight) ** 2).sum(dim=(1, 2), keepdim=True) / count
        spec = (spec - mean) / torch.sqrt(var + 1e-5) * weight
        return spec, mask

    def forward(self, audio: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        spec, mask = self.log_mel(audio, lengths)
        x = spec[:, None]
        if self.training:
            x = self.freq_masking(x)
            for _ in range(self.config.n_time_masks):
                x = self.time_masking(x)
        # channels_last (NHWC) lets cuDNN use its faster bf16 convolution kernels (~30%)
        x = self.cnn(x.contiguous(memory_format=torch.channels_last)).mean(dim=2)
        x = self.dropout(x)
        frames = x.shape[-1]
        valid = (mask.sum(dim=1) // self.time_reduction).clamp(1, frames)
        reduced_mask = torch.arange(frames, device=x.device)[None, :] < valid[:, None]
        if self.rnn is not None:
            x = self.dropout(self._recurrent(self.rnn, x, valid))
        attention = self.attention(x).float().masked_fill(~reduced_mask[:, None, :], -1e4)
        weights = torch.softmax(attention, dim=-1)
        logits: torch.Tensor = (weights * self.classifier(x).float()).sum(dim=-1)
        return logits

    @staticmethod
    def _recurrent(rnn: nn.LSTM | nn.GRU, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Bidirectional RNN over the valid frames of ``x`` ``(batch, channels, frames)``."""
        frames = x.shape[-1]
        # the RNN runs in float32: cuDNN RNNs do not support bfloat16 autocast
        with torch.autocast(device_type=x.device.type, enabled=False):
            packed = nn.utils.rnn.pack_padded_sequence(
                x.float().transpose(1, 2), valid.cpu(), batch_first=True, enforce_sorted=False
            )
            output, _ = rnn(packed)
            padded, _ = nn.utils.rnn.pad_packed_sequence(
                output, batch_first=True, total_length=frames
            )
        return padded.transpose(1, 2)


# --------------------------------------------------------------------------- #
# Training and inference
# --------------------------------------------------------------------------- #
def _loader(
    dataset: RecordingAudioDataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
    generator: torch.Generator | None = None,
) -> DataLoader[_AudioItem]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_padded,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


@torch.inference_mode()
def predict(
    model: MelCNN,
    files: Sequence[Path] | VRAMSequenceStore,
    batch_size: int = 128,
    device: str | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` from whole recordings."""
    raw_model = cast(MelCNN, unwrap_compiled(model))
    resolved = torch.device(device) if device is not None else next(raw_model.parameters()).device
    use_amp = resolved.type == "cuda"
    raw_model.eval()
    outputs = []

    if isinstance(files, VRAMSequenceStore):
        order = np.argsort(files.lengths)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            audio, lengths = files.gather_batch(idx, dtype=torch.float32)
            with torch.autocast(device_type=resolved.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = raw_model(audio, lengths)
            outputs.append(torch.sigmoid(logits).float().cpu().numpy())
        probabilities = np.concatenate(outputs)
        result = np.empty_like(probabilities)
        result[order] = probabilities
        return result

    # sort by length so each batch pads little, then restore the input order
    sizes = np.array([np.load(path, mmap_mode="r").size for path in files])
    order = np.argsort(sizes)
    dataset = RecordingAudioDataset([files[i] for i in order], np.zeros((len(files), 1)))
    for audio, lengths, _ in _loader(dataset, batch_size, False, num_workers):
        with torch.autocast(device_type=resolved.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = raw_model(audio.to(resolved, non_blocking=True), lengths)
        outputs.append(torch.sigmoid(logits).float().cpu().numpy())
    probabilities = np.concatenate(outputs)
    result = np.empty_like(probabilities)
    result[order] = probabilities
    return result


def train_classifier(
    train_files: Sequence[Path] | VRAMSequenceStore,
    train_labels: np.ndarray,
    val_files: Sequence[Path] | VRAMSequenceStore,
    val_labels: np.ndarray,
    model_config: MelCNNConfig | None = None,
    train_config: TrainConfig | None = None,
    progress: bool = True,
    *,
    train_domains: Sequence[str] | np.ndarray | None = None,
    train_groups: Sequence[str] | np.ndarray | None = None,
) -> TrainResult:
    """Train a mel-CNN / CRNN with the shared recipe (:func:`src.classification.training.fit`)."""
    model_config = model_config or MelCNNConfig()
    cfg = train_config or TrainConfig(compile=True)
    seed_everything(cfg.seed)
    device = configure_torch_gpu(cfg.device)
    sample_weights = resolve_sample_weights(train_labels, cfg, train_domains, train_groups)
    model = MelCNN(model_config).to(device)
    model = model.to(memory_format=torch.channels_last)  # type: ignore[call-overload]
    raw_cnn = model.cnn
    # MelCNN without RNN compiles cleanly end-to-end; CRNN uses pack_padded_sequence(.cpu())
    # so compiling model.cnn once avoids graph breaks while fusing all 2-D convolutions.
    step_model: nn.Module = model
    if cfg.compile and device.type == "cuda":
        if model_config.rnn is None:
            step_model = maybe_compile(model, enabled=True, dynamic=True)
        else:
            model.cnn = cast(nn.Sequential, maybe_compile(raw_cnn, enabled=True, dynamic=True))

    crop = round(cfg.crop_seconds * model_config.sample_rate)
    train_store: VRAMSequenceStore | None
    if isinstance(train_files, VRAMSequenceStore):
        train_store = train_files
    elif cfg.preload_vram:
        train_store = VRAMSequenceStore.try_from_files(
            train_files, device, reserve_bytes=3 * 1024**3, desc="VRAM train audio"
        )
    else:
        train_store = None

    val_source: Sequence[Path] | VRAMSequenceStore
    if isinstance(val_files, VRAMSequenceStore):
        val_source = val_files
    elif cfg.preload_vram and train_store is not None:
        val_store = VRAMSequenceStore.try_from_files(
            val_files, device, reserve_bytes=2 * 1024**3, desc="VRAM val audio"
        )
        val_source = val_store if val_store is not None else val_files
    else:
        val_source = val_files

    loader: DataLoader[_AudioItem] | VRAMBatchLoader
    if train_store is not None:
        loader = VRAMBatchLoader(
            train_store,
            train_labels,
            cfg.batch_size,
            crop=crop,
            shuffle=True,
            seed=cfg.seed,
            weights=sample_weights,
        )
    else:
        train_set = RecordingAudioDataset(
            cast(Sequence[Path], train_files),
            train_labels,
            crop_samples=crop,
            weights=sample_weights,
        )
        generator = torch.Generator().manual_seed(cfg.seed)
        loader = _loader(train_set, cfg.batch_size, True, cfg.num_workers, generator)

    optimizer = make_adamw(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device
    )
    history, best = fit(
        model,
        step_model,
        loader,  # type: ignore[arg-type]
        optimizer,
        weighted_bce(train_labels, device),
        lambda: predict(model, val_source, batch_size=cfg.val_batch_size, device=str(device)),
        val_labels,
        cfg,
        progress,
    )
    model.cnn = raw_cnn
    return TrainResult.from_fit(
        model, history, best, {"model": asdict(model_config), "train": asdict(cfg)}
    )


def count_parameters(model: nn.Module) -> int:
    return cast(int, sum(p.numel() for p in model.parameters()))

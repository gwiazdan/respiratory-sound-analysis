"""Recording-level crackle/wheeze classifier: a small CNN on log-mel spectrograms.

The classifier answers "does this recording contain crackles / wheezes?" from the whole
recording. A CNN turns the log-mel spectrogram into per-frame embeddings and attention
pooling over time aggregates them into one prediction per class, so a short event (a wheeze
of half a second, a few crackles) can decide the result instead of being averaged out as in
whole-recording feature statistics. Optionally a bidirectional LSTM/GRU between the CNN and
the pooling turns the model into a CRNN (``MelCNNConfig.rnn``).

Recordings are read from folders written by
:func:`src.denoising.inference.save_processed_audio` (4 kHz, original or denoised), so
training never waits for the denoiser.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from tqdm.auto import tqdm

from src.data_pipeline import MultiDatasetPipelineBuilder
from src.denoising.training_data import DATASET_CHOICES, _datasets, split_by_group

SAMPLE_RATE = MultiDatasetPipelineBuilder.FEATURE_SAMPLE_RATE
TARGETS = ("crackles", "wheezes")


# --------------------------------------------------------------------------- #
# Recordings
# --------------------------------------------------------------------------- #
def collect_recordings(
    data_dir: Path,
    datasets: Sequence[str] = DATASET_CHOICES,
    split: float = 0.7,
    random_state: int = 42,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per recording with its part of the classifier split.

    ``part`` is ``train`` / ``val`` / ``test``. Train and test are the pipeline split
    (by patient); ``val`` is held out from train by patient exactly like the denoiser
    validation set (same ``val_fraction`` and ``seed``).
    """
    from src.denoising.training_data import Recording

    rows: list[dict[str, object]] = []
    for name, dataset in _datasets(data_dir, datasets).items():
        parts = dict(
            zip(("train", "test"), dataset.get_train_test(split, random_state), strict=True)
        )
        for part, frame in parts.items():
            labels = frame.groupby("wav_path")[list(TARGETS)].max().astype(bool)
            for row in frame.drop_duplicates("wav_path").itertuples(index=False):
                wav_path = str(row.wav_path)
                patient = getattr(row, "patient_id", None)
                rows.append(
                    {
                        "wav_path": wav_path,
                        "group": f"{name}:{patient}"
                        if patient is not None
                        else f"{name}:{wav_path}",
                        "source": name,
                        "part": part,
                        **{target: bool(labels.loc[row.wav_path, target]) for target in TARGETS},
                    }
                )
    table = pd.DataFrame(rows)
    train = table[table["part"] == "train"]
    recordings = [
        Recording(Path(path), group, source)
        for path, group, source in train[["wav_path", "group", "source"]].itertuples(index=False)
    ]
    _, val = split_by_group(recordings, val_fraction=val_fraction, seed=seed)
    val_paths = {str(rec.path) for rec in val}
    table.loc[table["wav_path"].isin(val_paths) & (table["part"] == "train"), "part"] = "val"
    return table


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class RecordingAudioDataset(TorchDataset[tuple[torch.Tensor, torch.Tensor]]):
    """Cached 4 kHz recordings with multi-label targets; random crops when training."""

    def __init__(
        self, files: Sequence[Path], labels: np.ndarray, crop_samples: int | None = None
    ) -> None:
        if len(files) != len(labels):
            raise ValueError("files and labels must have the same length.")
        self.files = list(files)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.crop_samples = crop_samples

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        audio = np.load(self.files[index], mmap_mode="r")
        if self.crop_samples is not None and audio.size > self.crop_samples:
            start = int(torch.randint(0, audio.size - self.crop_samples + 1, ()).item())
            audio = audio[start : start + self.crop_samples]
        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32))
        return waveform, self.labels[index]


def collate_padded(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pad to the longest recording; returns audio, lengths and labels."""
    lengths = torch.tensor([max(audio.numel(), 1) for audio, _ in batch])
    audio = torch.zeros(len(batch), int(lengths.max()))
    for row, (waveform, _) in enumerate(batch):
        audio[row, : waveform.numel()] = waveform
    labels = torch.stack([label for _, label in batch])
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
    f_min: float = 50.0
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
        x = self.cnn(x).mean(dim=2)  # average over frequency -> (batch, channels, frames')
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
@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 40
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    crop_seconds: float = 15.0
    num_workers: int = 4
    seed: int = 0
    amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class TrainResult:
    model: MelCNN
    history: pd.DataFrame
    best_epoch: int
    configs: dict[str, object] = field(default_factory=dict)


def _loader(
    dataset: RecordingAudioDataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
    generator: torch.Generator | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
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


def _mean_auc(labels: np.ndarray, probabilities: np.ndarray) -> list[float]:
    return [
        float(roc_auc_score(labels[:, k], probabilities[:, k]))
        if 0 < labels[:, k].sum() < len(labels)
        else math.nan
        for k in range(labels.shape[1])
    ]


@torch.no_grad()
def predict(
    model: MelCNN,
    files: Sequence[Path],
    batch_size: int = 16,
    device: str | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` from whole recordings."""
    device = device or str(next(model.parameters()).device)
    # sort by length so each batch pads little, then restore the input order
    sizes = np.array([np.load(path, mmap_mode="r").size for path in files])
    order = np.argsort(sizes)
    dataset = RecordingAudioDataset([files[i] for i in order], np.zeros((len(files), 1)))
    model.eval()
    outputs = []
    for audio, lengths, _ in _loader(dataset, batch_size, False, num_workers):
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            logits = model(audio.to(device, non_blocking=True), lengths)
        outputs.append(torch.sigmoid(logits).float().cpu().numpy())
    probabilities = np.concatenate(outputs)
    result = np.empty_like(probabilities)
    result[order] = probabilities
    return result


def train_classifier(
    train_files: Sequence[Path],
    train_labels: np.ndarray,
    val_files: Sequence[Path],
    val_labels: np.ndarray,
    model_config: MelCNNConfig | None = None,
    train_config: TrainConfig | None = None,
    progress: bool = True,
) -> TrainResult:
    """Train with BCE (positive classes re-weighted) and keep the epoch with the best mean
    validation AUC."""
    model_config = model_config or MelCNNConfig()
    cfg = train_config or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    model = MelCNN(model_config).to(device)

    crop = round(cfg.crop_seconds * model_config.sample_rate)
    train_set = RecordingAudioDataset(train_files, train_labels, crop_samples=crop)
    generator = torch.Generator().manual_seed(cfg.seed)
    loader = _loader(train_set, cfg.batch_size, True, cfg.num_workers, generator)

    positives = train_labels.sum(axis=0)
    pos_weight = torch.as_tensor(
        (len(train_labels) - positives) / np.maximum(positives, 1),
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, total_steps=cfg.epochs * len(loader), pct_start=0.1
    )
    use_amp = cfg.amp and device.type == "cuda"

    history: list[dict[str, float]] = []
    best_score, best_epoch, best_state = -math.inf, 0, None
    for epoch in tqdm(range(1, cfg.epochs + 1), desc="epoki", disable=not progress, leave=False):
        model.train()
        total, batches = 0.0, 0
        for audio, lengths, labels in loader:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(audio.to(device, non_blocking=True), lengths)
            loss = criterion(logits.float(), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            batches += 1
        val_probabilities = predict(model, val_files, device=str(device))
        aucs = _mean_auc(val_labels, val_probabilities)
        score = float(np.nanmean(aucs))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(batches, 1),
                **{f"val_auc_{t}": a for t, a in zip(TARGETS, aucs, strict=False)},
                "val_auc_mean": score,
            }
        )
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return TrainResult(
        model=model,
        history=pd.DataFrame(history),
        best_epoch=best_epoch,
        configs={"model": asdict(model_config), "train": asdict(cfg)},
    )


def count_parameters(model: nn.Module) -> int:
    return cast(int, sum(p.numel() for p in model.parameters()))

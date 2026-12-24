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

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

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
from src.denoising.training_data import (
    DATASET_CHOICES,
    _datasets,
    recording_group,
    split_by_group,
)
from src.runtime import (
    auto_num_workers,
    configure_torch_gpu,
    make_adamw,
    maybe_compile,
    unwrap_compiled,
)

if TYPE_CHECKING:
    from src.classification.frozen import VRAMBatchLoader, VRAMSequenceStore

SAMPLE_RATE = MultiDatasetPipelineBuilder.FEATURE_SAMPLE_RATE
TARGETS = ("crackles", "wheezes", "rhonchi")


def labels_array(recordings: pd.DataFrame) -> np.ndarray:
    """Return ``(recordings, classes)`` float32 targets with ``1.0 / 0.0 / np.nan``."""
    return np.asarray(
        recordings[list(TARGETS)].to_numpy(dtype=np.float32, na_value=np.nan),
        dtype=np.float32,
    )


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
            labels = frame.groupby("wav_path")[list(TARGETS)].max().astype("boolean")
            for row in frame.drop_duplicates("wav_path").itertuples(index=False):
                wav_path = str(row.wav_path)
                patient = getattr(row, "patient_id", None)
                equipment = getattr(row, "recording_equipment", "") or ""
                rows.append(
                    {
                        "wav_path": wav_path,
                        "group": recording_group(name, wav_path, patient),
                        "source": name,
                        "equipment": str(equipment),
                        "part": part,
                        **{target: labels.loc[row.wav_path, target] for target in TARGETS},
                    }
                )
    table = pd.DataFrame(rows)
    for target in TARGETS:
        table[target] = table[target].astype("boolean")
    train = table[table["part"] == "train"]
    recordings = [
        Recording(
            Path(path),
            group,
            source,
            crackles=bool(crackles),
            wheezes=bool(wheezes),
            rhonchi=None if pd.isna(rhonchi) else bool(rhonchi),
            equipment=equipment,
        )
        for path, group, source, equipment, crackles, wheezes, rhonchi in train[
            ["wav_path", "group", "source", "equipment", *TARGETS]
        ].itertuples(index=False)
    ]
    _, val = split_by_group(recordings, val_fraction=val_fraction, seed=seed)
    val_paths = {str(rec.path) for rec in val}
    table.loc[table["wav_path"].isin(val_paths) & (table["part"] == "train"), "part"] = "val"
    return table.drop(columns=["equipment"])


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
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    crop_seconds: float = 15.0
    num_workers: int = field(default_factory=auto_num_workers)
    seed: int = 0
    amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    preload_vram: bool = True
    compile: bool = True
    val_batch_size: int = 128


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


class MaskedBCEWithLogitsLoss(nn.Module):
    """Multi-label BCEWithLogitsLoss that ignores NaN targets (structural NA)."""

    def __init__(self, pos_weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("pos_weight", pos_weight.float())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(targets)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        per_element = nn.functional.binary_cross_entropy_with_logits(
            logits,
            safe_targets,
            pos_weight=cast(torch.Tensor, self.pos_weight),
            reduction="none",
        )
        masked = torch.where(valid, per_element, torch.zeros_like(per_element))
        return masked.sum() / valid.sum().clamp_min(1)


def weighted_bce(labels: np.ndarray, device: torch.device) -> MaskedBCEWithLogitsLoss:
    """Masked BCE with per-class ``pos_weight = negatives / positives`` on annotated rows."""
    arr = np.asarray(labels, dtype=np.float32)
    positives = np.sum(arr == 1.0, axis=0)
    negatives = np.sum(arr == 0.0, axis=0)
    pos_weight = negatives / np.maximum(positives, 1.0)
    return MaskedBCEWithLogitsLoss(torch.as_tensor(pos_weight, dtype=torch.float32, device=device))


def _mean_auc(labels: np.ndarray, probabilities: np.ndarray) -> list[float]:
    aucs: list[float] = []
    for k in range(labels.shape[1]):
        valid = ~np.isnan(labels[:, k])
        y = labels[valid, k]
        if len(y) > 0 and 0 < y.sum() < len(y):
            aucs.append(float(roc_auc_score(y, probabilities[valid, k])))
        else:
            aucs.append(math.nan)
    return aucs


@torch.inference_mode()
def predict(
    model: MelCNN,
    files: Sequence[Path] | VRAMSequenceStore,
    batch_size: int = 128,
    device: str | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` from whole recordings."""
    from src.classification.frozen import VRAMSequenceStore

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
) -> TrainResult:
    """Train with BCE (positive classes re-weighted) and keep the epoch with the best mean
    validation AUC."""
    from src.classification.frozen import VRAMBatchLoader, VRAMSequenceStore

    model_config = model_config or MelCNNConfig()
    cfg = train_config or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = configure_torch_gpu(cfg.device)
    model = MelCNN(model_config).to(device)
    raw_cnn = model.cnn
    compiled_cnn: nn.Sequential | None = None
    # MelCNN without RNN compiles cleanly end-to-end; CRNN uses pack_padded_sequence(.cpu())
    # so compiling model.cnn once avoids graph breaks while fusing all 2-D convolutions.
    if cfg.compile and device.type == "cuda" and model_config.rnn is None:
        step_model: nn.Module = maybe_compile(model, enabled=True, dynamic=True)
    else:
        if cfg.compile and device.type == "cuda" and model_config.rnn is not None:
            compiled_cnn = cast(nn.Sequential, maybe_compile(raw_cnn, enabled=True, dynamic=True))
            model.cnn = compiled_cnn
        step_model = model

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

    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | VRAMBatchLoader
    if train_store is not None:
        loader = VRAMBatchLoader(
            train_store,
            train_labels,
            cfg.batch_size,
            crop=crop,
            shuffle=True,
            seed=cfg.seed,
        )
    else:
        train_set = RecordingAudioDataset(
            cast(Sequence[Path], train_files), train_labels, crop_samples=crop
        )
        generator = torch.Generator().manual_seed(cfg.seed)
        loader = _loader(train_set, cfg.batch_size, True, cfg.num_workers, generator)

    criterion = weighted_bce(train_labels, device)
    optimizer = make_adamw(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, total_steps=cfg.epochs * len(loader), pct_start=0.1
    )
    use_amp = cfg.amp and device.type == "cuda"

    history: list[dict[str, float]] = []
    best_score, best_epoch, best_state = -math.inf, 0, None
    for epoch in tqdm(range(1, cfg.epochs + 1), desc="epoki", disable=not progress, leave=False):
        model.train()
        total_loss = torch.zeros((), device=device)
        batches = 0
        for audio, lengths, labels in loader:
            audio_dev = audio if audio.device == device else audio.to(device, non_blocking=True)
            labels_dev = labels if labels.device == device else labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = step_model(audio_dev, lengths)
            loss = criterion(logits.float(), labels_dev)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss.add_(loss.detach())
            batches += 1
        val_probabilities = predict(
            model, val_source, batch_size=cfg.val_batch_size, device=str(device)
        )
        aucs = _mean_auc(val_labels, val_probabilities)
        score = float(np.nanmean(aucs))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss.item()) / max(batches, 1),
                **{f"val_auc_{t}": a for t, a in zip(TARGETS, aucs, strict=False)},
                "val_auc_mean": score,
            }
        )
        if score > best_score:
            best_score, best_epoch = score, epoch
            if compiled_cnn is not None:
                model.cnn = raw_cnn
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if compiled_cnn is not None:
                model.cnn = compiled_cnn
    if compiled_cnn is not None:
        model.cnn = raw_cnn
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

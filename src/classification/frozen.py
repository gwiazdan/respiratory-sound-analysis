"""Shared pipeline for frozen pretrained audio encoders (BEATs, ATST-Frame, OPERA-CT).

An encoder turns a 16 kHz recording into a sequence of frame vectors (one every
``encoder.frame_seconds``). The vectors of every recording are computed once
(:func:`extract_features`, recordings longer than ``chunk_seconds`` in consecutive chunks)
and a small pooling head (:class:`PoolingHead`) is trained on them (:func:`train_head`), so
the encoders are compared with the same head and training recipe. The training loop
(:func:`fit`) is also used for fine-tuning BEATs (:func:`src.classification.beats.train_finetune`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from tqdm.auto import tqdm

from src.classification.mel_cnn import SAMPLE_RATE, TARGETS, _mean_auc

ENCODER_SAMPLE_RATE = 16_000  # all three encoders take 16 kHz audio


# --------------------------------------------------------------------------- #
# Configuration and head
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HeadConfig:
    """Encoder input (chunking, RMS) and pooling head; ``freq_mask``/``time_mask`` are used
    only when fine-tuning BEATs."""

    chunk_seconds: float = 10.0  # chunk length fed to the encoder (BEATs: 10 s pretraining clips)
    target_rms: float = 0.05  # every recording is scaled to this RMS before the encoder
    head: str = "attention"  # "attention" (as the mel-CNN) or "class_specific"
    hidden: int = 256  # 0 = linear head on the frame vectors
    dropout: float = 0.3
    topk_ratio: float = 0.1  # class_specific head: crackle logit = mean of the top 10% frames
    freq_mask: int = 24  # SpecAugment on the filterbank (fine-tuning only)
    time_mask: int = 80
    n_classes: int = len(TARGETS)


def normalise_rms(audio: np.ndarray, target: float) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
    return audio * (target / max(rms, 1e-4))


class PoolingHead(nn.Module):
    """Frame vectors -> per-class logits.

    ``attention``: per-class attention pooling over time (as the mel-CNN).
    ``class_specific``: following Li et al. (arXiv:2610.22854), crackles - short impulses -
    take the mean of the ``topk_ratio`` highest frame logits, wheezes - sustained tones - keep
    attention pooling.
    """

    def __init__(self, dim: int, config: HeadConfig) -> None:
        super().__init__()
        if config.head not in ("attention", "class_specific"):
            raise ValueError(f"Unknown head {config.head!r}.")
        if config.head == "class_specific" and TARGETS != ("crackles", "wheezes"):
            raise ValueError("class_specific head expects TARGETS = ('crackles', 'wheezes').")
        self.config = config
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config.dropout)
        if config.hidden:
            self.proj: nn.Module = nn.Sequential(
                nn.Linear(dim, config.hidden), nn.GELU(), nn.Dropout(config.dropout)
            )
            dim = config.hidden
        else:
            self.proj = nn.Identity()
        self.frame_logits = nn.Linear(dim, config.n_classes)
        self.attention = nn.Linear(dim, config.n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.dropout(self.norm(x)))
        frame_logits = self.frame_logits(h).float()  # (batch, steps, classes)
        attention = self.attention(h).float().masked_fill(~mask[..., None], -1e4)
        pooled: torch.Tensor = (torch.softmax(attention, dim=1) * frame_logits).sum(dim=1)
        if self.config.head == "attention":
            return pooled
        ranked = (
            frame_logits.masked_fill(~mask[..., None], -1e4).sort(dim=1, descending=True).values
        )
        k = torch.ceil(self.config.topk_ratio * mask.sum(dim=1)).clamp(min=1).long()
        top = ranked[:, :, 0].cumsum(dim=1).gather(1, (k - 1)[:, None])[:, 0] / k
        logits: torch.Tensor = torch.stack([top, pooled[:, 1]], dim=1)
        return logits


# --------------------------------------------------------------------------- #
# Whole recordings in chunks
# --------------------------------------------------------------------------- #
def _chunk_starts(n_samples: int, chunk: int) -> list[int]:
    """Consecutive chunks; the last one is aligned to the end (overlap trimmed later)."""
    if n_samples <= chunk:
        return [0]
    starts = list(range(0, n_samples - chunk + 1, chunk))
    if starts[-1] + chunk < n_samples:
        starts.append(n_samples - chunk)
    return starts


@torch.no_grad()
def embed_recordings(
    encoder: nn.Module,
    files: Sequence[Path],
    batch_size: int = 16,
    progress: bool = False,
) -> Iterator[np.ndarray]:
    """Frame vectors ``(steps, dim)`` (float16) of each whole recording, in input order.

    ``encoder`` maps a 16 kHz batch and its lengths to ``(frame vectors, valid mask)`` and has
    ``config`` (chunk length, RMS) and ``frame_seconds`` - ``BeatsEncoder``, ``AtstEncoder``
    or ``OperaEncoder``.
    """
    device = next(encoder.parameters()).device
    config = cast(HeadConfig, encoder.config)
    chunk = round(config.chunk_seconds * SAMPLE_RATE)
    step_samples = cast(float, encoder.frame_seconds) * SAMPLE_RATE
    was_training = encoder.training
    encoder.eval()
    try:
        desc = type(encoder).__name__.removesuffix("Encoder")
        for start in tqdm(range(0, len(files), batch_size), disable=not progress, desc=desc):
            group = files[start : start + batch_size]
            pieces: list[tuple[int, int, int, np.ndarray]] = []  # (file, chunk start, trim, audio)
            for index, path in enumerate(group):
                recording = normalise_rms(np.load(path), config.target_rms)
                starts = _chunk_starts(recording.size, chunk)
                for position, begin in enumerate(starts):
                    previous_end = starts[position - 1] + chunk if position else begin
                    trim = round(max(previous_end - begin, 0) / step_samples)
                    pieces.append((index, begin, trim, recording[begin : begin + chunk]))
            outputs: list[list[np.ndarray]] = [[] for _ in group]
            for offset in range(0, len(pieces), batch_size):
                batch = pieces[offset : offset + batch_size]
                lengths = torch.tensor([max(piece[3].size, 1) for piece in batch])
                audio = torch.zeros(len(batch), int(lengths.max()))
                for row, piece in enumerate(batch):
                    audio[row, : piece[3].size] = torch.from_numpy(piece[3])
                audio16 = torchaudio.functional.resample(
                    audio.to(device), SAMPLE_RATE, ENCODER_SAMPLE_RATE
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    frames, mask = encoder(
                        audio16, lengths.to(device) * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
                    )
                vectors = frames.float().cpu().numpy()
                valid = mask.sum(dim=1).cpu().numpy()
                for row, (index, _, trim, _) in enumerate(batch):
                    outputs[index].append(vectors[row, min(trim, valid[row] - 1) : valid[row]])
            for parts in outputs:
                yield np.concatenate(parts).astype(np.float16)
    finally:
        encoder.train(was_training)


def extract_features(
    encoder: nn.Module,
    files: Sequence[Path],
    out_dir: Path,
    batch_size: int = 16,
) -> list[Path]:
    """Save the frame vectors of every recording as ``.npy`` (once); returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / Path(path).name for path in files]
    missing = [i for i, target in enumerate(targets) if not target.exists()]
    for i, frames in zip(
        missing,
        embed_recordings(encoder, [files[i] for i in missing], batch_size, progress=True),
        strict=True,
    ):
        temporary = targets[i].with_suffix(".tmp.npy")
        np.save(temporary, frames)
        temporary.replace(targets[i])
    return targets


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class CropDataset(TorchDataset[tuple[torch.Tensor, torch.Tensor]]):
    """``.npy`` arrays (audio or frame vectors) with labels; random crops along axis 0."""

    def __init__(
        self,
        files: Sequence[Path],
        labels: np.ndarray,
        crop: int | None = None,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if len(files) != len(labels):
            raise ValueError("files and labels must have the same length.")
        self.files = list(files)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.crop = crop
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        array = np.load(self.files[index])
        if self.transform is not None:
            array = self.transform(array)
        if self.crop is not None and len(array) > self.crop:
            start = int(torch.randint(0, len(array) - self.crop + 1, ()).item())
            array = array[start : start + self.crop]
        return torch.from_numpy(np.asarray(array, dtype=np.float32)), self.labels[index]


def collate_sequences(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pad along axis 0; returns data, lengths and labels."""
    lengths = torch.tensor([max(len(item), 1) for item, _ in batch])
    shape = (len(batch), int(lengths.max()), *batch[0][0].shape[1:])
    data = torch.zeros(shape)
    for row, (item, _) in enumerate(batch):
        data[row, : len(item)] = item
    return data, lengths, torch.stack([label for _, label in batch])


def sequence_loader(
    dataset: CropDataset, batch_size: int, shuffle: bool, workers: int, seed: int = 0
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_sequences,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
    )


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def frame_mask(lengths: torch.Tensor, steps: int, device: torch.device) -> torch.Tensor:
    return torch.arange(steps, device=device)[None, :] < lengths.to(device)[:, None]


@torch.no_grad()
def predict_features(
    head: PoolingHead, feature_files: Sequence[Path], batch_size: int = 64
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` of a head on precomputed frame vectors."""
    device = next(head.parameters()).device
    head.eval()
    outputs = []
    for data, lengths, _ in sequence_loader(
        CropDataset(feature_files, np.zeros((len(feature_files), 1))), batch_size, False, 0
    ):
        logits = head(data.to(device), frame_mask(lengths, data.shape[1], device))
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HeadTrainConfig:
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3  # head
    backbone_lr: float = 5e-5  # fine-tuning only
    weight_decay: float = 1e-2
    crop_seconds: float = 15.0  # frozen: as the mel-CNN; fine-tuning uses chunk_seconds
    num_workers: int = 4
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class HeadResult:
    model: nn.Module
    history: pd.DataFrame
    best_epoch: int
    configs: dict[str, object] = field(default_factory=dict)


def weighted_bce(labels: np.ndarray, device: torch.device) -> nn.BCEWithLogitsLoss:
    positives = labels.sum(axis=0)
    pos_weight = (len(labels) - positives) / np.maximum(positives, 1)
    return nn.BCEWithLogitsLoss(
        pos_weight=torch.as_tensor(pos_weight, dtype=torch.float32, device=device)
    )


def fit(
    model: nn.Module,
    step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    validate: Callable[[], np.ndarray],
    val_labels: np.ndarray,
    progress: bool,
) -> tuple[pd.DataFrame, int]:
    """Shared loop: OneCycle schedule, best epoch by mean validation AUC (as notebook 08)."""
    max_lr = [group["lr"] for group in optimizer.param_groups]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=epochs * len(loader), pct_start=0.1
    )
    device = next(model.parameters()).device
    history: list[dict[str, float]] = []
    best_score, best_epoch, best_state = -math.inf, 0, None
    for epoch in tqdm(range(1, epochs + 1), desc="epoki", disable=not progress, leave=False):
        model.train()
        total, batches = 0.0, 0
        for data, lengths, labels in tqdm(
            loader, desc=f"epoka {epoch}", disable=not progress, leave=False
        ):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = step(data.to(device, non_blocking=True), lengths)
            loss = criterion(logits.float(), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            batches += 1
        aucs = _mean_auc(val_labels, validate())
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
    return pd.DataFrame(history), best_epoch


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)  # BEATs' layer drop draws from numpy


def train_head(
    train_features: Sequence[Path],
    train_labels: np.ndarray,
    val_features: Sequence[Path],
    val_labels: np.ndarray,
    config: HeadConfig | None = None,
    train_config: HeadTrainConfig | None = None,
    progress: bool = True,
    *,
    frame_seconds: float,
) -> HeadResult:
    """Frozen encoder: train only the pooling head on precomputed frame vectors.

    ``frame_seconds`` is the step of the stored vectors (``encoder.frame_seconds``: 0.16 s
    for BEATs, 0.04 s for ATST-Frame, 0.25 s for OPERA-CT); it turns ``crop_seconds`` into a
    number of vectors.
    """
    config = config or HeadConfig()
    cfg = train_config or HeadTrainConfig()
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    head = PoolingHead(int(np.load(train_features[0], mmap_mode="r").shape[1]), config).to(device)
    crop = round(cfg.crop_seconds / frame_seconds)
    loader = sequence_loader(
        CropDataset(train_features, train_labels, crop),
        cfg.batch_size,
        True,
        cfg.num_workers,
        cfg.seed,
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def step(data: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = head(data, frame_mask(lengths, data.shape[1], device))
        return logits

    history, best_epoch = fit(
        head,
        step,
        loader,
        optimizer,
        weighted_bce(train_labels, device),
        cfg.epochs,
        lambda: predict_features(head, val_features),
        val_labels,
        progress,
    )
    return HeadResult(head, history, best_epoch, {"model": asdict(config), "train": asdict(cfg)})

"""Shared pipeline for pretrained audio encoders (BEATs, ATST-Frame, OPERA-CT, Audio-JEPA).

An encoder turns a 16 kHz recording into a sequence of frame vectors (one every
``encoder.frame_seconds``). The vectors of every recording are computed once
(:func:`extract_features`, recordings longer than ``chunk_seconds`` in consecutive chunks)
and a small pooling head (:class:`PoolingHead`) is trained on them (:func:`train_head`), so
the encoders are compared with the same head and training recipe. The training loop
(:func:`fit`) is also used for fine-tuning BEATs and Audio-JEPA.

For 16 GB+ NVIDIA GPUs, :class:`VRAMSequenceStore` packs recordings or precomputed frame
vectors into a single contiguous ``float16`` GPU tensor (streaming one ``.npy`` file at a
time so host RAM stays minimal), eliminating disk I/O and PCIe overhead during training and
validation with automatic fallback to memory-mapped disk reads when VRAM is tighter.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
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

from src.classification.mel_cnn import (
    SAMPLE_RATE,
    TARGETS,
    _mean_auc,
)
from src.classification.mel_cnn import (
    weighted_bce as weighted_bce,
)
from src.runtime import (
    auto_num_workers,
    configure_torch_gpu,
    free_vram_bytes,
    make_adamw,
    unwrap_compiled,
)

ENCODER_SAMPLE_RATE = 16_000  # all pretrained encoders take 16 kHz audio


# --------------------------------------------------------------------------- #
# Configuration and head
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HeadConfig:
    """Encoder input (chunking, RMS) and pooling head; ``freq_mask``/``time_mask`` are used
    only when fine-tuning.

    ``target_rms`` scales each recording to a fixed full-band RMS before the encoder
    (matching the AudioSet calibration of BEATs / ATST-Frame / Audio-JEPA even when input
    recordings have already been standardised with :class:`src.audio.AudioPreprocessor`).
    Set ``target_rms=None`` to skip per-recording RMS rescaling.
    """

    chunk_seconds: float = 10.0  # chunk length fed to the encoder (BEATs: 10 s pretraining clips)
    target_rms: float | None = 0.05  # per-recording RMS scaling before the encoder (None = skip)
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
    ``class_specific``: following Li et al. (arXiv:2610.22854), crackles - short impulses
    (DAS) - take the mean of the ``topk_ratio`` highest frame logits, while continuous sound
    classes (wheezes, rhonchi; CAS) keep attention pooling.
    """

    def __init__(self, dim: int, config: HeadConfig) -> None:
        super().__init__()
        if config.head not in ("attention", "class_specific"):
            raise ValueError(f"Unknown head {config.head!r}.")
        if config.head == "class_specific" and (not TARGETS or TARGETS[0] != "crackles"):
            raise ValueError("class_specific head expects TARGETS[0] == 'crackles'.")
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
        logits: torch.Tensor = torch.cat([top[:, None], pooled[:, 1:]], dim=1)
        return logits


# --------------------------------------------------------------------------- #
# Contiguous VRAM sequence store (audio waveforms or frame feature sequences)
# --------------------------------------------------------------------------- #
class VRAMSequenceStore:
    """Contiguous ``float16`` GPU store for variable-length 1-D audio or 2-D frame sequences.

    Streams one ``.npy`` file at a time straight into a preallocated CUDA buffer so peak host
    RAM usage stays below a few megabytes (critical on low-RAM hosts) while eliminating all
    per-epoch disk I/O and CPU->GPU transfers.
    """

    def __init__(
        self,
        data: torch.Tensor,
        starts: np.ndarray,
        lengths: np.ndarray,
        rms: torch.Tensor | None = None,
    ) -> None:
        self.data = data
        self.starts = starts
        self.lengths = lengths
        self.rms = rms

    def __len__(self) -> int:
        return len(self.lengths)

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def trailing_shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape[1:])

    @property
    def nbytes(self) -> int:
        extra = self.rms.numel() * self.rms.element_size() if self.rms is not None else 0
        return int(self.data.numel() * self.data.element_size() + extra)

    def subset(self, indices: Sequence[int] | np.ndarray) -> VRAMSequenceStore:
        """Zero-copy view selecting a subset of items (shares the underlying GPU buffer)."""
        idx = np.asarray(indices, dtype=np.int64)
        rms = (
            self.rms[torch.as_tensor(idx, dtype=torch.long, device=self.device)]
            if self.rms is not None
            else None
        )
        return VRAMSequenceStore(self.data, self.starts[idx], self.lengths[idx], rms)

    @classmethod
    def try_from_files(
        cls,
        files: Sequence[Path],
        device: torch.device | str,
        *,
        reserve_bytes: int = 3 * 1024**3,
        progress: bool = False,
        desc: str = "VRAM cache",
    ) -> VRAMSequenceStore | None:
        """Load ``files`` into CUDA VRAM if ``free_vram >= total_bytes + reserve_bytes``."""
        resolved = torch.device(device)
        if resolved.type != "cuda" or not torch.cuda.is_available() or not files:
            return None

        shapes = [np.load(path, mmap_mode="r").shape for path in files]
        trailing = shapes[0][1:]
        lengths = np.array([shape[0] for shape in shapes], dtype=np.int64)
        total_len = int(lengths.sum())
        trailing_elems = int(math.prod(trailing)) if trailing else 1
        needed_bytes = total_len * trailing_elems * 2 + (len(files) * 4 if not trailing else 0)
        if needed_bytes + reserve_bytes > free_vram_bytes(resolved):
            return None

        starts = np.empty(len(files), dtype=np.int64)
        cursor = 0
        for i, length in enumerate(lengths):
            starts[i] = cursor
            cursor += int(length)

        data = torch.empty((max(total_len, 1), *trailing), dtype=torch.float16, device=resolved)
        rms = torch.zeros(len(files), dtype=torch.float32, device=resolved) if not trailing else None
        for i, path in enumerate(tqdm(files, desc=desc, disable=not progress, leave=False)):
            arr = np.asarray(np.load(path), dtype=np.float16)
            length = int(lengths[i])
            if length == 0:
                continue
            start = int(starts[i])
            chunk = torch.from_numpy(np.ascontiguousarray(arr))
            data[start : start + length].copy_(chunk, non_blocking=True)
            if rms is not None:
                seg = data[start : start + length].float()
                rms[i] = torch.sqrt(torch.mean(seg.pow(2)))
        return cls(data, starts, lengths, rms)

    def gather_batch(
        self,
        indices: np.ndarray,
        *,
        crop: int | None = None,
        rng: np.random.Generator | None = None,
        target_rms: float | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather a batch of (optionally randomly cropped & RMS-scaled) sequences on GPU."""
        lens = self.lengths[indices].copy()
        starts = self.starts[indices].copy()
        if crop is not None:
            over = lens > crop
            if over.any():
                if rng is None:
                    rng = np.random.default_rng()
                slack = lens[over] - crop + 1
                offsets = np.array([int(rng.integers(0, int(s))) for s in slack], dtype=np.int64)
                starts[over] += offsets
                lens[over] = crop

        max_len = int(max(int(lens.max()), 1))
        batch_size = len(indices)
        device = self.device
        starts_t = torch.as_tensor(starts, dtype=torch.long, device=device)[:, None]
        lens_t = torch.as_tensor(lens, dtype=torch.long, device=device)
        pos = torch.arange(max_len, device=device)[None, :]
        valid = pos < lens_t[:, None]
        idx = (starts_t + pos).clamp_max(max(self.data.shape[0] - 1, 0))
        batch = self.data[idx].to(dtype=dtype)
        mask_shape = (batch_size, max_len, *((1,) * (batch.ndim - 2)))
        batch.masked_fill_(~valid.reshape(mask_shape), 0)
        if target_rms is not None and self.rms is not None:
            rec_idx = torch.as_tensor(indices, dtype=torch.long, device=device)
            scales = target_rms / self.rms[rec_idx].clamp_min(1e-4)
            batch.mul_(scales.to(dtype=dtype)[:, None])
        return batch, lens_t.clamp_min(1)

    def get_row(self, index: int, *, target_rms: float | None = None) -> torch.Tensor:
        """Single recording/sequence on GPU as ``float32``."""
        start = int(self.starts[index])
        length = int(self.lengths[index])
        row = self.data[start : start + length].float()
        if target_rms is not None and self.rms is not None:
            scale = target_rms / self.rms[index].clamp_min(1e-4)
            row = row * scale
        return row


class VRAMBatchLoader:
    """Drop-in GPU batch iterator backed by :class:`VRAMSequenceStore` (zero disk I/O)."""

    def __init__(
        self,
        store: VRAMSequenceStore,
        labels: np.ndarray,
        batch_size: int,
        *,
        crop: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        target_rms: float | None = None,
    ) -> None:
        self.store = store
        self.labels = torch.as_tensor(labels, dtype=torch.float32, device=store.device)
        self.batch_size = batch_size
        self.crop = crop
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.target_rms = target_rms

    def __len__(self) -> int:
        return math.ceil(len(self.store) / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        n = len(self.store)
        order = self.rng.permutation(n) if self.shuffle else np.arange(n, dtype=np.int64)
        for start in range(0, n, self.batch_size):
            idx = order[start : start + self.batch_size]
            data, lengths = self.store.gather_batch(
                idx,
                crop=self.crop,
                rng=self.rng,
                target_rms=self.target_rms,
                dtype=torch.float32,
            )
            batch_labels = self.labels[torch.as_tensor(idx, dtype=torch.long, device=self.store.device)]
            yield data, lengths, batch_labels


SequenceSource = Sequence[Path] | VRAMSequenceStore
BatchIterable = Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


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


@torch.inference_mode()
def embed_recordings(
    encoder: nn.Module,
    files: SequenceSource,
    batch_size: int = 64,
    progress: bool = False,
) -> Iterator[np.ndarray]:
    """Frame vectors ``(steps, dim)`` (float16) of each whole recording, in input order.

    ``encoder`` maps a 16 kHz batch and its lengths to ``(frame vectors, valid mask)`` and has
    ``config`` (chunk length, RMS) and ``frame_seconds`` - ``BeatsEncoder``, ``AtstEncoder``,
    ``OperaEncoder`` or ``AudioJepaEncoder``.
    """
    device = next(encoder.parameters()).device
    config = cast(HeadConfig, encoder.config)
    chunk = round(config.chunk_seconds * SAMPLE_RATE)
    step_samples = cast(float, encoder.frame_seconds) * SAMPLE_RATE
    resampler = torchaudio.transforms.Resample(SAMPLE_RATE, ENCODER_SAMPLE_RATE).to(device)
    use_amp = device.type == "cuda"
    was_training = encoder.training
    encoder.eval()
    try:
        desc = type(encoder).__name__.removesuffix("Encoder")
        total = len(files)
        for start in tqdm(range(0, total, batch_size), disable=not progress, desc=desc):
            end = min(start + batch_size, total)
            group_size = end - start
            outputs: list[list[np.ndarray]] = [[] for _ in range(group_size)]

            if isinstance(files, VRAMSequenceStore):
                gpu_pieces: list[tuple[int, int, torch.Tensor]] = []
                for local_idx, global_idx in enumerate(range(start, end)):
                    recording = files.get_row(global_idx, target_rms=config.target_rms)
                    starts = _chunk_starts(int(recording.numel()), chunk)
                    for position, begin in enumerate(starts):
                        previous_end = starts[position - 1] + chunk if position else begin
                        trim = round(max(previous_end - begin, 0) / step_samples)
                        gpu_pieces.append((local_idx, trim, recording[begin : begin + chunk]))
                for offset in range(0, len(gpu_pieces), batch_size):
                    batch = gpu_pieces[offset : offset + batch_size]
                    lengths = torch.tensor(
                        [max(int(piece[2].numel()), 1) for piece in batch], device=device
                    )
                    audio = torch.zeros(len(batch), int(lengths.max().item()), device=device)
                    for row, piece in enumerate(batch):
                        audio[row, : piece[2].numel()] = piece[2]
                    audio16 = resampler(audio)
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                    ):
                        frames, mask = encoder(
                            audio16, lengths * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
                        )
                    vectors = frames.float().cpu().numpy()
                    valid = mask.sum(dim=1).cpu().numpy()
                    for row, (local_idx, trim, _) in enumerate(batch):
                        outputs[local_idx].append(
                            vectors[row, min(trim, valid[row] - 1) : valid[row]]
                        )
            else:
                group = files[start:end]
                pieces: list[tuple[int, int, int, np.ndarray]] = []
                for index, path in enumerate(group):
                    raw = np.asarray(np.load(path), dtype=np.float32)
                    recording_np = (
                        normalise_rms(raw, config.target_rms)
                        if config.target_rms is not None
                        else raw
                    )
                    starts = _chunk_starts(recording_np.size, chunk)
                    for position, begin in enumerate(starts):
                        previous_end = starts[position - 1] + chunk if position else begin
                        trim = round(max(previous_end - begin, 0) / step_samples)
                        pieces.append((index, begin, trim, recording_np[begin : begin + chunk]))
                for offset in range(0, len(pieces), batch_size):
                    batch_cpu = pieces[offset : offset + batch_size]
                    lengths = torch.tensor([max(p[3].size, 1) for p in batch_cpu])
                    audio = torch.zeros(len(batch_cpu), int(lengths.max()))
                    for row, piece_cpu in enumerate(batch_cpu):
                        audio[row, : piece_cpu[3].size] = torch.from_numpy(piece_cpu[3])
                    audio16 = resampler(audio.to(device, non_blocking=True))
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                    ):
                        frames, mask = encoder(
                            audio16, lengths.to(device) * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
                        )
                    vectors = frames.float().cpu().numpy()
                    valid = mask.sum(dim=1).cpu().numpy()
                    for row, (index, _, trim, _) in enumerate(batch_cpu):
                        outputs[index].append(
                            vectors[row, min(trim, valid[row] - 1) : valid[row]]
                        )

            for parts in outputs:
                yield np.concatenate(parts).astype(np.float16)
    finally:
        encoder.train(was_training)


def extract_features(
    encoder: nn.Module,
    files: Sequence[Path],
    out_dir: Path,
    batch_size: int = 64,
) -> list[Path]:
    """Save the frame vectors of every recording as ``.npy`` (once); returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / Path(path).name for path in files]
    missing = [i for i, target in enumerate(targets) if not target.exists()]
    if not missing:
        return targets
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
        array = np.load(self.files[index], mmap_mode="r")
        if self.transform is not None:
            array = self.transform(np.asarray(array, dtype=np.float32))
            if self.crop is not None and len(array) > self.crop:
                start = int(torch.randint(0, len(array) - self.crop + 1, ()).item())
                array = array[start : start + self.crop]
        elif self.crop is not None and len(array) > self.crop:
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


@torch.inference_mode()
def predict_features(
    head: PoolingHead,
    feature_files: SequenceSource,
    batch_size: int = 256,
) -> np.ndarray:
    """Probabilities ``(recordings, classes)`` of a head on precomputed frame vectors."""
    raw_head = unwrap_compiled(head)
    device = next(raw_head.parameters()).device
    use_amp = device.type == "cuda"
    raw_head.eval()
    outputs = []
    if isinstance(feature_files, VRAMSequenceStore):
        order = np.argsort(feature_files.lengths)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            data, lengths = feature_files.gather_batch(idx, dtype=torch.float32)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = raw_head(data, frame_mask(lengths, data.shape[1], device))
            outputs.append(torch.sigmoid(logits).float().cpu().numpy())
        probabilities = np.concatenate(outputs)
        result = np.empty_like(probabilities)
        result[order] = probabilities
        return result

    for data, lengths, _ in sequence_loader(
        CropDataset(feature_files, np.zeros((len(feature_files), 1))), batch_size, False, 0
    ):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = raw_head(
                data.to(device, non_blocking=True), frame_mask(lengths, data.shape[1], device)
            )
        outputs.append(torch.sigmoid(logits).float().cpu().numpy())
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
    num_workers: int = field(default_factory=auto_num_workers)
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    preload_vram: bool = True
    compile: bool = False  # enabled for heavy fine-tuned backbones, skipped for tiny frozen heads
    val_batch_size: int = 64


@dataclass
class HeadResult:
    model: nn.Module
    history: pd.DataFrame
    best_epoch: int
    configs: dict[str, object] = field(default_factory=dict)


def fit(
    model: nn.Module,
    step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | VRAMBatchLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    validate: Callable[[], np.ndarray],
    val_labels: np.ndarray,
    progress: bool,
) -> tuple[pd.DataFrame, int]:
    """Shared loop: OneCycle schedule, best epoch by mean validation AUC (as notebook 08)."""
    raw_model = unwrap_compiled(model)
    device = next(raw_model.parameters()).device
    configure_torch_gpu(device)
    use_amp = device.type == "cuda"
    max_lr = [group["lr"] for group in optimizer.param_groups]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=epochs * len(loader), pct_start=0.1
    )
    history: list[dict[str, float]] = []
    best_score, best_epoch, best_state = -math.inf, 0, None
    for epoch in tqdm(range(1, epochs + 1), desc="epoki", disable=not progress, leave=False):
        raw_model.train()
        total_loss = torch.zeros((), device=device)
        batches = 0
        for data, lengths, labels in tqdm(
            loader, desc=f"epoka {epoch}", disable=not progress, leave=False
        ):
            data_dev = data if data.device == device else data.to(device, non_blocking=True)
            labels_dev = labels if labels.device == device else labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = step(data_dev, lengths)
            loss = criterion(logits.float(), labels_dev)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total_loss.add_(loss.detach())
            batches += 1
        aucs = _mean_auc(val_labels, validate())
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
            best_state = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
    if best_state is not None:
        raw_model.load_state_dict(best_state)
    raw_model.eval()
    return pd.DataFrame(history), best_epoch


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)  # BEATs' layer drop draws from numpy


def train_head(
    train_features: SequenceSource,
    train_labels: np.ndarray,
    val_features: SequenceSource,
    val_labels: np.ndarray,
    config: HeadConfig | None = None,
    train_config: HeadTrainConfig | None = None,
    progress: bool = True,
    *,
    frame_seconds: float,
) -> HeadResult:
    """Frozen encoder: train only the pooling head on precomputed frame vectors.

    ``train_features`` and ``val_features`` may be sequences of ``.npy`` paths or preloaded
    :class:`VRAMSequenceStore` views (zero disk I/O across seeds and heads).
    """
    config = config or HeadConfig()
    cfg = train_config or HeadTrainConfig()
    seed_everything(cfg.seed)
    device = configure_torch_gpu(cfg.device)

    if isinstance(train_features, VRAMSequenceStore):
        dim = int(train_features.trailing_shape[0])
        train_store: VRAMSequenceStore | None = train_features
    else:
        dim = int(np.load(train_features[0], mmap_mode="r").shape[1])
        train_store = (
            VRAMSequenceStore.try_from_files(
                train_features, device, reserve_bytes=2 * 1024**3, desc="VRAM train features"
            )
            if cfg.preload_vram
            else None
        )

    if isinstance(val_features, VRAMSequenceStore):
        val_source: SequenceSource = val_features
    elif cfg.preload_vram and train_store is not None:
        val_store = VRAMSequenceStore.try_from_files(
            val_features, device, reserve_bytes=1 * 1024**3, desc="VRAM val features"
        )
        val_source = val_store if val_store is not None else val_features
    else:
        val_source = val_features

    head = PoolingHead(dim, config).to(device)
    crop = round(cfg.crop_seconds / frame_seconds)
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
        loader = sequence_loader(
            CropDataset(cast(Sequence[Path], train_features), train_labels, crop),
            cfg.batch_size,
            True,
            cfg.num_workers,
            cfg.seed,
        )
    optimizer = make_adamw(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device)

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
        lambda: predict_features(head, val_source, batch_size=max(cfg.val_batch_size, 256)),
        val_labels,
        progress,
    )
    return HeadResult(head, history, best_epoch, {"model": asdict(config), "train": asdict(cfg)})

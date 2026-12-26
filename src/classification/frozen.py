"""Shared pipeline for pretrained audio encoders (BEATs, ATST-Frame, OPERA-CT, Audio-JEPA).

An encoder turns a 16 kHz recording into a sequence of frame vectors (one every
``encoder.frame_seconds``). The vectors of every recording are computed once
(:func:`extract_features`, recordings longer than ``chunk_seconds`` in consecutive chunks)
and a small pooling head (:class:`PoolingHead`) is trained on them (:func:`train_head`), so
the encoders are compared with the same head and training recipe. The training loop
(:func:`src.classification.training.fit`) is shared with mel-CNN and fine-tuning.

For 16 GB+ NVIDIA GPUs, :class:`VRAMSequenceStore` packs recordings or precomputed frame
vectors into a single contiguous ``float16`` GPU tensor (streaming one ``.npy`` file at a
time so host RAM stays minimal), eliminating disk I/O and PCIe overhead during training and
validation with automatic fallback to memory-mapped disk reads when VRAM is tighter
(:mod:`src.classification.vram`). Training itself is :mod:`src.classification.training`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from tqdm.auto import tqdm

from src.classification.data import SAMPLE_RATE, TARGETS
from src.classification.training import (
    TrainConfig,
    TrainResult,
    fit,
    resolve_sample_weights,
    seed_everything,
    weighted_bce,
)
from src.classification.vram import (
    SequenceSource,
    VRAMBatchLoader,
    VRAMSequenceStore,
)
from src.runtime import (
    configure_torch_gpu,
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
                        outputs[index].append(vectors[row, min(trim, valid[row] - 1) : valid[row]])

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
_CropItem = (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
)


class CropDataset(TorchDataset[_CropItem]):
    """``.npy`` arrays (audio or frame vectors) with labels and optional sample weights."""

    def __init__(
        self,
        files: Sequence[Path],
        labels: np.ndarray,
        crop: int | None = None,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        weights: np.ndarray | None = None,
    ) -> None:
        if len(files) != len(labels):
            raise ValueError("files and labels must have the same length.")
        if weights is not None and len(weights) != len(files):
            raise ValueError("weights and files must have the same length.")
        self.files = list(files)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.weights = torch.as_tensor(weights, dtype=torch.float32) if weights is not None else None
        self.crop = crop
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> _CropItem:
        array = np.load(self.files[index], mmap_mode="r")
        if self.transform is not None:
            array = self.transform(np.asarray(array, dtype=np.float32))
            if self.crop is not None and len(array) > self.crop:
                start = int(torch.randint(0, len(array) - self.crop + 1, ()).item())
                array = array[start : start + self.crop]
        elif self.crop is not None and len(array) > self.crop:
            start = int(torch.randint(0, len(array) - self.crop + 1, ()).item())
            array = array[start : start + self.crop]
        tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))
        if self.weights is not None:
            return tensor, self.labels[index], self.weights[index]
        return tensor, self.labels[index]


def collate_sequences(
    batch: list[_CropItem],
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Zero-pad along axis 0; returns data, lengths, labels (and optional weights)."""
    lengths = torch.tensor([max(len(item[0]), 1) for item in batch])
    shape = (len(batch), int(lengths.max()), *batch[0][0].shape[1:])
    data = torch.zeros(shape)
    for row, item in enumerate(batch):
        data[row, : len(item[0])] = item[0]
    labels = torch.stack([item[1] for item in batch])
    if len(batch[0]) == 3:
        weights = torch.stack([item[2] for item in batch])  # type: ignore[misc]
        return data, lengths, labels, weights
    return data, lengths, labels


def sequence_loader(
    dataset: CropDataset, batch_size: int, shuffle: bool, workers: int, seed: int = 0
) -> DataLoader[_CropItem]:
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
def train_head(
    train_features: SequenceSource,
    train_labels: np.ndarray,
    val_features: SequenceSource,
    val_labels: np.ndarray,
    config: HeadConfig | None = None,
    train_config: TrainConfig | None = None,
    progress: bool = True,
    *,
    frame_seconds: float,
    train_domains: Sequence[str] | np.ndarray | None = None,
    train_groups: Sequence[str] | np.ndarray | None = None,
) -> TrainResult:
    """Frozen encoder: train only the pooling head on precomputed frame vectors.

    ``train_features`` and ``val_features`` may be sequences of ``.npy`` paths or preloaded
    :class:`VRAMSequenceStore` views (zero disk I/O across seeds and heads).
    """
    config = config or HeadConfig()
    cfg = train_config or TrainConfig()
    seed_everything(cfg.seed)
    device = configure_torch_gpu(cfg.device)
    sample_weights = resolve_sample_weights(train_labels, cfg, train_domains, train_groups)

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
    loader: DataLoader[_CropItem] | VRAMBatchLoader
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
        loader = sequence_loader(
            CropDataset(
                cast(Sequence[Path], train_features),
                train_labels,
                crop,
                weights=sample_weights,
            ),
            cfg.batch_size,
            True,
            cfg.num_workers,
            cfg.seed,
        )
    optimizer = make_adamw(
        head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device
    )

    def step(data: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = head(data, frame_mask(lengths, data.shape[1], device))
        return logits

    history, best = fit(
        head,
        step,
        loader,  # type: ignore[arg-type]
        optimizer,
        weighted_bce(train_labels, device),
        lambda: predict_features(head, val_source, batch_size=max(cfg.val_batch_size, 256)),
        val_labels,
        cfg,
        progress,
    )
    return TrainResult.from_fit(
        head, history, best, {"model": asdict(config), "train": asdict(cfg)}
    )

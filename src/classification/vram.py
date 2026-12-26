"""Contiguous GPU buffers for variable-length audio or frame-vector sequences.

On 16 GB+ NVIDIA GPUs :class:`VRAMSequenceStore` packs recordings (4 kHz audio) or
precomputed frame vectors into one contiguous ``float16`` GPU tensor, streaming one ``.npy``
file at a time so host RAM stays minimal. This removes disk I/O and PCIe transfers during
training and validation; callers fall back to memory-mapped disk reads when VRAM is tighter.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.runtime import free_vram_bytes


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
        rms = (
            torch.zeros(len(files), dtype=torch.float32, device=resolved) if not trailing else None
        )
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
        weights: np.ndarray | None = None,
    ) -> None:
        if len(store) != len(labels):
            raise ValueError("store and labels must have the same length.")
        if weights is not None and len(weights) != len(store):
            raise ValueError("weights and store must have the same length.")
        self.store = store
        self.labels = torch.as_tensor(labels, dtype=torch.float32, device=store.device)
        self.weights = (
            torch.as_tensor(weights, dtype=torch.float32, device=store.device)
            if weights is not None
            else None
        )
        self.batch_size = batch_size
        self.crop = crop
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.target_rms = target_rms

    def __len__(self) -> int:
        return math.ceil(len(self.store) / self.batch_size)

    def __iter__(
        self,
    ) -> Iterator[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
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
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.store.device)
            batch_labels = self.labels[idx_t]
            if self.weights is not None:
                yield data, lengths, batch_labels, self.weights[idx_t]
            else:
                yield data, lengths, batch_labels


SequenceSource = Sequence[Path] | VRAMSequenceStore
BatchIterable = Iterable[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
]

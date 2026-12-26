"""Steps repeated in every classification notebook (08-14).

* :func:`audio_variants` - the audio variants to compare: original recordings and the output
  of each trained denoiser, with the cache key of each (:func:`src.runtime.variant_key`),
* :func:`prepare_audio` - the 4 kHz ``.npy`` file of every recording for every variant,
  denoising once and reusing the cache afterwards.

Classifiers read :func:`src.audio.default_preprocessor` output (no limiter); denoisers are
trained and run on :func:`src.audio.denoising_preprocessor` output (20 ms envelope limiter).
"""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import torch

from src.audio import AudioNormalizer
from src.denoising import enhance_signal, has_audio_dir, load_model, save_processed_audio
from src.runtime import denoiser_run, variant_key

RAW = "bez odszumiania"  # name of the variant without denoising (notebook tables are Polish)
DENOISERS = ("wave-u-net", "manner", "cmgan")

#: variant name -> (denoiser run folder in ``models/`` or ``None``, cache / results key)
Variants = dict[str, tuple[str | None, str]]


def audio_variants(
    preprocessor: AudioNormalizer | None,
    models_dir: Path,
    denoisers: Sequence[str] = DENOISERS,
    denoising_preprocessor: AudioNormalizer | None = None,
) -> Variants:
    """Original audio plus every denoiser in ``denoisers`` that has ``best.pt``.

    The original variant is ``preprocessor`` output (:func:`src.audio.default_preprocessor`).
    Denoisers are the runs of notebook 05, trained on ``denoising_preprocessor`` output
    (:func:`src.audio.denoising_preprocessor`; ``None`` = ``preprocessor``), so their run
    folder and cache key carry that preprocessor's tag. Missing ones are skipped with a message.
    """
    den_pre = denoising_preprocessor if denoising_preprocessor is not None else preprocessor
    variants: Variants = {RAW: (None, variant_key(None, models_dir, preprocessor))}
    for model in denoisers:
        name, run = model.replace("-", "_"), denoiser_run(model, den_pre)
        if not (models_dir / run / "best.pt").exists():
            print(f"Pomijam {name!r}: brak models/{run}/best.pt")
            continue
        variants[name] = (run, variant_key(run, models_dir, den_pre))
    return variants


def prepare_audio(
    variants: Mapping[str, tuple[str | None, str]],
    wav_paths: Sequence[str],
    audio_cache: Path,
    models_dir: Path,
    preprocessor: AudioNormalizer | None,
    device: str | torch.device,
    denoising_preprocessor: AudioNormalizer | None = None,
) -> dict[str, list[Path]]:
    """Processed 4 kHz audio of every recording for every variant (cached in ``audio_cache``).

    The original variant is ``preprocessor`` output; denoised variants are the denoiser applied
    to ``denoising_preprocessor`` output (``None`` = ``preprocessor``), read from its cache when
    present. A denoiser is loaded only when its cache is missing.
    """
    den_pre = denoising_preprocessor if denoising_preprocessor is not None else preprocessor
    denoiser_input = audio_cache / variant_key(None, models_dir, den_pre)
    files: dict[str, list[Path]] = {}
    for name, (run, key) in variants.items():
        cache_dir = audio_cache / key
        model = None
        process = None
        if run is not None and not has_audio_dir(cache_dir, wav_paths):
            model = load_model(models_dir / run / "best.pt", device=str(device))
            process = partial(enhance_signal, model)
        files[name] = save_processed_audio(
            wav_paths,
            cache_dir,
            process,
            audio_preprocessor=preprocessor if run is None else den_pre,
            source_audio_dir=denoiser_input
            if run is not None and denoiser_input.is_dir()
            else None,
        )
        del model, process
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return files

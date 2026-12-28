"""Steps repeated in every classification notebook (08-14).

* :func:`audio_variants` - the audio variants to compare: original recordings and the output
  of each trained denoiser, with the cache key of each (:func:`src.runtime.variant_key`),
* :func:`prepare_audio` - the 4 kHz ``.npy`` file of every recording for every variant,
  denoising once and reusing the cache afterwards.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import torch

from src.audio import AudioNormalizer
from src.denoising import enhance_signal, has_audio_dir, load_model, save_processed_audio
from src.runtime import denoiser_run, legacy_variant_key, migrate_variant_folders, variant_key

RAW = "bez odszumiania"  # name of the variant without denoising (notebook tables are Polish)
DENOISERS = ("wave-u-net", "manner", "cmgan")


class _UnsetType:
    pass


_UNSET = _UnsetType()

#: variant name -> (denoiser run folder in ``models/`` or ``None``, cache / results key)
Variants = dict[str, tuple[str | None, str]]


def _resolve_denoising_preprocessor(
    preprocessor: AudioNormalizer | None,
    denoising_preprocessor: AudioNormalizer | _UnsetType | None,
) -> AudioNormalizer | None:
    if isinstance(denoising_preprocessor, _UnsetType):
        return preprocessor
    return denoising_preprocessor


def audio_variants(
    preprocessor: AudioNormalizer | None,
    models_dir: Path,
    denoisers: Sequence[str] = DENOISERS,
    denoising_preprocessor: AudioNormalizer | _UnsetType | None = _UNSET,
) -> Variants:
    """Original audio plus every denoiser in ``denoisers`` that has ``best.pt``.

    The original variant uses ``preprocessor`` (e.g. :func:`src.audio.default_preprocessor`
    without a limiter). Denoisers use ``denoising_preprocessor`` (defaulting to
    ``preprocessor`` if omitted), matching the runs trained by notebook 05
    (:func:`src.runtime.denoiser_run`); missing ones are skipped with a message.

    A denoiser's key is a digest of its ``best.pt`` (:func:`src.runtime.variant_key`). Results
    and caches still named with the older size/mtime key are renamed to it on the way
    (in ``models_dir`` and in ``data/cache`` next to it).
    """
    den_pre = _resolve_denoising_preprocessor(preprocessor, denoising_preprocessor)
    variants: Variants = {RAW: (None, variant_key(None, models_dir, preprocessor))}
    for model in denoisers:
        name, run = model.replace("-", "_"), denoiser_run(model, den_pre)
        if not (models_dir / run / "best.pt").exists():
            print(f"Pomijam {name!r}: brak models/{run}/best.pt")
            continue
        key = variant_key(run, models_dir, den_pre)
        renamed = migrate_variant_folders(
            legacy_variant_key(run, models_dir, den_pre),
            key,
            (models_dir, models_dir.parent / "data" / "cache"),
        )
        if renamed:
            print(f"{name}: {len(renamed)} folderów przemianowano na klucz {key}")
        variants[name] = (run, key)
    return variants


def prepare_audio(
    variants: Mapping[str, tuple[str | None, str]],
    wav_paths: Sequence[str],
    audio_cache: Path,
    models_dir: Path,
    preprocessor: AudioNormalizer | None,
    device: str | torch.device,
    denoising_preprocessor: AudioNormalizer | _UnsetType | None = _UNSET,
) -> dict[str, list[Path]]:
    """Processed 4 kHz audio of every recording for every variant (cached in ``audio_cache``).

    When ``denoising_preprocessor`` matches ``preprocessor``, the original variant is reused
    as denoiser input instead of decoding every ``.wav`` again. Otherwise denoisers read the
    cache folder for ``denoising_preprocessor`` if present, or preprocess directly with
    ``denoising_preprocessor``. A denoiser is loaded only when its cache is missing.
    """
    den_pre = _resolve_denoising_preprocessor(preprocessor, denoising_preprocessor)
    denoiser_input_dir = audio_cache / variant_key(None, models_dir, den_pre)
    files: dict[str, list[Path]] = {}
    for name, (run, key) in variants.items():
        cache_dir = audio_cache / key
        model = None
        process = None
        if run is not None and not has_audio_dir(cache_dir, wav_paths):
            model = load_model(models_dir / run / "best.pt", device=str(device))
            process = partial(enhance_signal, model)
        active_pre = preprocessor if run is None else den_pre
        source_dir = denoiser_input_dir if run is not None and denoiser_input_dir.is_dir() else None
        files[name] = save_processed_audio(
            wav_paths,
            cache_dir,
            process,
            audio_preprocessor=active_pre,
            source_audio_dir=source_dir,
        )
        del model, process
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return files

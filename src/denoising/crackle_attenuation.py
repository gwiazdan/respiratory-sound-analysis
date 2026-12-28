"""How much the denoising path attenuates crackle impulses in real test recordings.

Crackles are short broadband impulses, so a denoiser may remove them together with noise. For a
random sample of test recordings labelled with crackles this module compares the energy above
300 Hz before and after processing in two groups of 32 ms frames: the strongest 1% (impulses) and
the weakest 50% (background). Two stages are measured separately:

* ``limiter`` - the envelope limiter that precedes every denoiser, relative to the unlimited
  signal used by the classifiers without denoising,
* each denoiser - relative to its actual input, i.e. the signal after the limiter.

Only the 4 kHz audio caches written by the classification notebooks are read
(``data/cache/classifier_audio``); nothing is denoised or trained here. Run from the repository
root::

    uv run python -m src.denoising.crackle_attenuation
"""

import argparse
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import stft

from src.audio import default_preprocessor, denoising_preprocessor
from src.classification.data import collect_recordings
from src.denoising.inference import processed_audio_path
from src.denoising.training_data import PIPELINE_SAMPLE_RATE
from src.runtime import denoiser_run, variant_key

DENOISERS = {"Wave-U-Net": "wave-u-net", "MANNER": "manner", "CMGAN": "cmgan"}
MIN_FREQ_HZ = 300.0
FRAME, HOP = 128, 32  # 32 ms / 8 ms at 4 kHz
PEAK_QUANTILE, BACKGROUND_QUANTILE = 0.99, 0.5


def frame_energy(audio: np.ndarray, min_freq_hz: float = MIN_FREQ_HZ) -> np.ndarray:
    """Energy above ``min_freq_hz`` in every STFT frame."""
    freqs, _, spectrum = stft(
        np.asarray(audio, dtype=np.float32),
        PIPELINE_SAMPLE_RATE,
        nperseg=FRAME,
        noverlap=FRAME - HOP,
    )
    return np.asarray((np.abs(spectrum[freqs >= min_freq_hz]) ** 2).sum(axis=0), dtype=np.float64)


def attenuation_db(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    """Energy change [dB] in the strongest 1% and weakest 50% frames of ``before``."""
    reference, result = frame_energy(before), frame_energy(after)
    masks = {
        "impulses": reference >= np.quantile(reference, PEAK_QUANTILE),
        "background": reference <= np.quantile(reference, BACKGROUND_QUANTILE),
    }
    size = min(reference.size, result.size)
    tiny = 1e-20
    return {
        name: float(
            10
            * np.log10(
                (result[:size][mask[:size]].sum() + tiny)
                / (reference[:size][mask[:size]].sum() + tiny)
            )
        )
        for name, mask in masks.items()
    }


def measure(
    wav_paths: list[str],
    raw_dir: Path,
    denoised_dirs: Mapping[str, Path],
    limit: Callable[[np.ndarray], np.ndarray],
    workers: int = 8,
) -> pd.DataFrame:
    """One row per recording and stage with the attenuation of impulses and background."""

    def one(wav_path: str) -> list[dict[str, object]]:
        raw = np.load(processed_audio_path(wav_path, raw_dir)).astype(np.float64)
        limited = limit(raw)
        rows: list[dict[str, object]] = [
            {"recording": Path(wav_path).name, "stage": "limiter", **attenuation_db(raw, limited)}
        ]
        for name, folder in denoised_dirs.items():
            denoised = np.load(processed_audio_path(wav_path, folder))
            rows.append(
                {
                    "recording": Path(wav_path).name,
                    "stage": name,
                    **attenuation_db(limited, denoised),
                }
            )
        return rows

    with ThreadPoolExecutor(max(1, workers)) as pool:
        return pd.DataFrame([row for rows in pool.map(one, wav_paths) for row in rows])


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """Median, quartiles and share of recordings whose impulses lose more than 1 dB."""
    grouped = frame.groupby("stage", sort=False)
    quartiles = grouped["impulses"].quantile([0.25, 0.5, 0.75]).unstack()
    return pd.DataFrame(
        {
            "impulses: median [dB]": quartiles[0.5],
            "Q1 [dB]": quartiles[0.25],
            "Q3 [dB]": quartiles[0.75],
            "loss > 1 dB [%]": 100 * grouped["impulses"].agg(lambda x: float((x < -1).mean())),
            "background: median [dB]": grouped["background"].median(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Attenuation of crackle impulses by denoising.")
    parser.add_argument("--root", type=Path, default=Path(), help="repository root")
    parser.add_argument("--recordings", type=int, default=400, help="sample size")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    models, cache = args.root / "models", args.root / "data" / "cache" / "classifier_audio"
    preprocessor = denoising_preprocessor()
    raw_dir = cache / variant_key(None, models, default_preprocessor())
    denoised_dirs = {
        name: cache / variant_key(denoiser_run(model, preprocessor), models, preprocessor)
        for name, model in DENOISERS.items()
    }
    missing = [str(path) for path in (raw_dir, *denoised_dirs.values()) if not path.is_dir()]
    if missing:
        raise SystemExit("Missing audio caches (run a classification notebook): " + str(missing))

    table = collect_recordings(args.root / "data")
    crackles = table["crackles"].fillna(False).astype(bool)
    paths = table.loc[(table["part"] == "test") & crackles, "wav_path"].astype(str).to_numpy()
    size = min(args.recordings, len(paths))
    sample = np.random.default_rng(args.seed).choice(paths, size, replace=False).tolist()

    result = summarise(measure(sample, raw_dir, denoised_dirs, preprocessor._limit))  # noqa: SLF001
    sys.stdout.write(f"{size} of {len(paths)} test recordings with crackles\n")
    sys.stdout.write(result.round(2).to_string() + "\n")


if __name__ == "__main__":
    main()

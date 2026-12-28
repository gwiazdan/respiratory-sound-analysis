"""Tests of the crackle-impulse attenuation measurement."""

import numpy as np
import pandas as pd
import pytest

from src.denoising.crackle_attenuation import attenuation_db, summarise


def _signal_with_impulse() -> tuple[np.ndarray, slice]:
    audio = np.random.default_rng(0).normal(0, 0.001, 40_000)
    impulse = slice(20_000, 20_100)
    audio[impulse] += np.random.default_rng(1).normal(0, 0.5, 100)
    return audio, impulse


def test_identity_and_global_gain() -> None:
    audio, _ = _signal_with_impulse()
    assert attenuation_db(audio, audio)["impulses"] == pytest.approx(0.0, abs=1e-6)
    halved = attenuation_db(audio, 0.5 * audio)
    assert halved["impulses"] == pytest.approx(-6.02, abs=0.01)
    assert halved["background"] == pytest.approx(-6.02, abs=0.01)


def test_attenuated_impulse_leaves_background_unchanged() -> None:
    audio, impulse = _signal_with_impulse()
    weaker = audio.copy()
    weaker[impulse] *= 0.5
    result = attenuation_db(audio, weaker)
    assert result["impulses"] < -5
    assert result["background"] == pytest.approx(0.0, abs=0.1)


def test_summary_counts_losses_above_one_db() -> None:
    frame = pd.DataFrame(
        {"stage": ["a"] * 4, "impulses": [-2.0, -0.5, 0.0, -3.0], "background": [0.0] * 4}
    )
    assert summarise(frame).loc["a", "loss > 1 dB [%]"] == pytest.approx(50.0)

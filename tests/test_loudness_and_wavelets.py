"""Tests for alternative stethoscope loudness normalizers and wavelet feature extraction."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.audio import (
    AudioNormalizer,
    SlowEnvelopeAGCPreprocessor,
    WaveletSubbandPreprocessor,
    build_normalization_suite,
    default_preprocessor,
)
from src.data_pipeline import (
    MultiDatasetPipelineBuilder,
    _extract_audio_features,
    transform_spr,
)
from src.dataset import Dataset
from src.runtime import variant_key
from src.wavelets import WaveletFeatureExtractor


class _MiniDataset(Dataset):
    def __init__(self, root: Path, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        super().__init__(root)
        self._train = train_df
        self._test = test_df

    def get_train_test(
        self, split: float = 0.7, random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self._train.copy(), self._test.copy()


def test_normalization_suite_metadata_convergence_and_edge_cases(tmp_path: Path) -> None:
    sr = 4000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    # Two recordings with 25x different vesicular amplitude and opposite sub-80 Hz rumble.
    sig_quiet = (
        0.008 * np.sin(2 * np.pi * 220 * t)
        + 0.004 * np.sin(2 * np.pi * 480 * t)
        + 0.4 * np.sin(2 * np.pi * 25 * t)
    )
    sig_loud = (
        0.20 * np.sin(2 * np.pi * 220 * t)
        + 0.10 * np.sin(2 * np.pi * 480 * t)
        + 0.01 * np.sin(2 * np.pi * 25 * t)
    )

    short_12 = np.linspace(-0.2, 0.3, 12, dtype=np.float32)
    short_128 = 0.05 * np.sin(2 * np.pi * 250 * np.arange(128, dtype=np.float32) / sr)
    silence = np.zeros(sr * 2, dtype=np.float32)
    constant_dc = np.full(sr * 2, 0.25, dtype=np.float32)
    spiky = sig_quiet.copy()
    spiky[2000:2005] = 5.0

    all_tags: set[str] = set()
    for mode, expected_suffix, check_ceiling in (
        ("none", "_nolim", False),
        ("envelope", "_env20", True),
    ):
        suite = build_normalization_suite(limiter=mode)
        assert len(suite) == 6
        tags = [norm.cache_tag for norm in suite.values()]
        assert len(tags) == len(set(tags)), "Every normalizer must have a unique cache_tag."
        assert all(tag.endswith(expected_suffix) for tag in tags)
        assert all_tags.isdisjoint(tags), "Limiter modes must not collide in cache_tag."
        all_tags.update(tags)

        for name, norm in suite.items():
            assert isinstance(norm, AudioNormalizer), name
            cfg = norm.config_dict()
            assert cfg["sr"] == 4000
            assert cfg["limiter"] == mode
            assert variant_key(None, tmp_path, norm) == f"raw_{norm.cache_tag}"

            # Edge cases: empty, ultra-short, silence, DC, extreme spike.
            assert norm(np.array([], dtype=np.float32)).size == 0
            for edge in (short_12, short_128, silence, constant_dc, spiky):
                out = norm(edge)
                assert out.dtype == np.float32
                assert out.shape == edge.shape
                assert np.isfinite(out).all(), f"Non-finite output for {name} ({mode})"
                assert np.isfinite(out.astype(np.float16)).all(), f"Non-finite float16 for {name} ({mode})"
                if check_ceiling:
                    assert float(np.max(np.abs(out))) <= 0.99 + 1e-5, f"Ceiling exceeded for {name} ({mode})"

            # Pure digital silence stays strictly zero.
            assert float(np.max(np.abs(norm(silence)))) == 0.0

            # Gain convergence across 25x input disparity.
            out_q = norm(sig_quiet)
            out_l = norm(sig_loud)
            rms_q = float(np.sqrt(np.mean(out_q**2)))
            rms_l = float(np.sqrt(np.mean(out_l**2)))
            assert 0.02 < rms_q < 0.12, f"Unexpected RMS {rms_q} for {name} ({mode})"
            assert abs(rms_q - rms_l) / max(rms_q, rms_l) < 0.15, (
                f"Divergent RMS for {name} ({mode}): {rms_q} vs {rms_l}"
            )


def test_slow_envelope_agc_flattens_slow_drift_and_keeps_crackle_impulses() -> None:
    sr = 4000
    t = np.arange(sr * 8, dtype=np.float32) / sr
    # Slow 8x amplitude envelope drift (first half quiet, second half loud).
    slow_env = np.where(t < 4.0, 0.01, 0.08).astype(np.float32)
    carrier = np.sin(2 * np.pi * 220 * t)
    sig = slow_env * carrier
    # Inject a 10 ms crackle burst in the quiet half.
    burst_t = np.arange(40, dtype=np.float32) / sr
    sig[8000:8040] += 0.12 * np.exp(-burst_t / 0.003) * np.sin(2 * np.pi * 900 * burst_t)

    agc = SlowEnvelopeAGCPreprocessor()
    out = agc(sig)

    rms_first = float(np.sqrt(np.mean(out[sr : 3 * sr] ** 2)))
    rms_second = float(np.sqrt(np.mean(out[5 * sr : 7 * sr] ** 2)))
    # Slow 8x drift should be equalised closely.
    assert abs(rms_first - rms_second) / max(rms_first, rms_second) < 0.25
    # Crackle impulse must still stand well above local background RMS.
    local_peak = float(np.max(np.abs(out[7980:8060])))
    assert local_peak > 3.0 * rms_first


def test_wavelet_subband_preprocessor_partially_compensates_high_band_rolloff() -> None:
    sr = 4000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    # Stethoscope A (flat-ish) vs Stethoscope B (heavily attenuated >500 Hz, like Yunting).
    low = 0.05 * np.sin(2 * np.pi * 200 * t)
    hi_a = 0.025 * np.sin(2 * np.pi * 800 * t)
    hi_b = 0.0025 * np.sin(2 * np.pi * 800 * t)

    norm = WaveletSubbandPreprocessor(max_band_gain_db=9.0, alpha=0.5)
    out_a = norm(low + hi_a)
    out_b = norm(low + hi_b)

    def _hi_ratio(x: np.ndarray) -> float:
        freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
        power = np.abs(np.fft.rfft(x)) ** 2
        return float(
            power[(freqs >= 600) & (freqs <= 1000)].sum()
            / (power[(freqs >= 150) & (freqs <= 300)].sum() + 1e-12)
        )

    raw_gap = _hi_ratio(low + hi_a) / _hi_ratio(low + hi_b)
    eq_gap = _hi_ratio(out_a) / _hi_ratio(out_b)
    assert eq_gap < raw_gap * 0.5, (
        f"Expected subband gap compression: raw={raw_gap:.2f}, eq={eq_gap:.2f}"
    )


def test_wavelet_feature_extractor_sensitivity_and_scale_invariance() -> None:
    sr = 4000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    rng = np.random.default_rng(123)
    # Broadband vesicular-like noise + low tone.
    base = 0.04 * np.sin(2 * np.pi * 180 * t) + 0.015 * rng.standard_normal(len(t)).astype(
        np.float32
    )

    # Synthetic crackles: sparse 10 ms high-frequency bursts (~850 Hz -> D2).
    crackle_sig = base.copy()
    for pos in range(1200, len(t) - 60, 2400):
        bt = np.arange(40, dtype=np.float32) / sr
        crackle_sig[pos : pos + 40] += 0.45 * np.exp(-bt / 0.003) * np.sin(2 * np.pi * 850 * bt)

    # Synthetic continuous tonal wheeze (~380 Hz -> D3 & WPD b1: 250-500 Hz).
    wheeze_sig = base + 0.08 * np.sin(2 * np.pi * 380 * t)

    for wavelet_name in ("db4", "sym5"):
        ext = WaveletFeatureExtractor(wavelet=wavelet_name)
        assert ext.cache_tag == f"wvt_{wavelet_name}_l5_wp3"

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            f_base = ext(base, sr)
            f_crackle = ext(crackle_sig, sr)
            f_wheeze = ext(wheeze_sig, sr)
            f_short = ext(base[:128], sr)
            f_zero = ext(np.zeros(512, dtype=np.float32), sr)

        for feat in (f_base, f_crackle, f_wheeze, f_short, f_zero):
            assert len(feat) == 55
            assert all(k.startswith("wvt_") for k in feat)
            assert all(np.isfinite(v) for v in feat.values())

        # Crackles must boost D2 impulsiveness (kurtosis, p995_mad, spike_rate).
        assert f_crackle["wvt_d2_kurtosis"] > f_base["wvt_d2_kurtosis"] + 5.0
        assert f_crackle["wvt_d2_p995_mad"] > f_base["wvt_d2_p995_mad"] * 1.5
        assert f_crackle["wvt_d2_spike_rate"] > f_base["wvt_d2_spike_rate"]

        # Continuous tonal wheeze at 380 Hz must concentrate WPD band 1 (250-500 Hz) & lower entropy.
        assert f_wheeze["wvt_wpd_b1_rel_energy"] > f_base["wvt_wpd_b1_rel_energy"] * 2.0
        assert f_wheeze["wvt_wpd_band_entropy"] < f_base["wvt_wpd_band_entropy"]

    # Scale invariance for all relative / dimensionless wavelet features.
    ext = WaveletFeatureExtractor("db4")
    f_lo = ext(crackle_sig * 0.1, sr)
    f_hi = ext(crackle_sig * 10.0, sr)
    for key, val_lo in f_lo.items():
        if key.endswith("_log_energy"):
            assert f_hi[key] == pytest.approx(val_lo + 4.0, abs=1e-3)
        else:
            assert f_hi[key] == pytest.approx(val_lo, rel=1e-3, abs=1e-4), f"Scale drift in {key}"


def test_pipeline_extra_feature_extractor_preserves_baseline_cache_and_caches_wavelets(
    tmp_path: Path,
) -> None:
    sr = 4000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    wav_tr = tmp_path / "tr.wav"
    wav_te = tmp_path / "te.wav"
    sf.write(str(wav_tr), 0.05 * np.sin(2 * np.pi * 220 * t), sr)
    sf.write(str(wav_te), 0.05 * np.sin(2 * np.pi * 350 * t), sr)

    train_df = pd.DataFrame(
        {
            "wav_path": [str(wav_tr)],
            "filename": ["tr"],
            "start": [0.0],
            "end": [2.0],
            "chest_location": ["p1"],
            "recording_equipment": ["Yunting"],
            "crackles": [True],
            "wheezes": [False],
            "rhonchi": [False],
        }
    )
    test_df = pd.DataFrame(
        {
            "wav_path": [str(wav_te)],
            "filename": ["te"],
            "start": [0.0],
            "end": [2.0],
            "chest_location": ["p2"],
            "recording_equipment": ["Yunting"],
            "crackles": [False],
            "wheezes": [True],
            "rhonchi": [False],
        }
    )

    pre = default_preprocessor()
    wvt = WaveletFeatureExtractor("db4")

    # Direct extraction check: 71 + 55 = 126 features (+ "index" = 127 keys).
    f_comb = _extract_audio_features(
        0.05 * np.sin(2 * np.pi * 220 * t), sr, 0, extra_feature_extractor=wvt
    )
    assert len(f_comb) == 127

    cache_dir = tmp_path / "cache"
    b_base = MultiDatasetPipelineBuilder(cache_path=cache_dir, cache_suffix="_base").add_source(
        _MiniDataset(tmp_path, train_df, test_df), transform_spr
    )
    b_wvt = MultiDatasetPipelineBuilder(cache_path=cache_dir, cache_suffix="_wvt").add_source(
        _MiniDataset(tmp_path, train_df, test_df), transform_spr
    )

    key_base = b_base._feature_cache_key(0.7, 42, pre, None, None)
    key_wvt = b_wvt._feature_cache_key(0.7, 42, pre, None, wvt)
    assert key_base != key_wvt

    df_base = b_base.build_dataset_with_features(n_jobs=1, audio_preprocessor=pre)
    df_wvt = b_wvt.build_dataset_with_features(
        n_jobs=1, audio_preprocessor=pre, extra_feature_extractor=wvt
    )
    # Second call hits Parquet cache cleanly.
    df_wvt_cached = b_wvt.build_dataset_with_features(
        n_jobs=1, audio_preprocessor=pre, extra_feature_extractor=wvt
    )

    wvt_cols = [c for c in df_wvt.columns if c.startswith("wvt_")]
    assert len(wvt_cols) == 55
    assert not any(c.startswith("wvt_") for c in df_base.columns)
    assert df_wvt[wvt_cols].notna().all().all()
    pd.testing.assert_frame_equal(df_wvt, df_wvt_cached)

"""Regression tests for preprocessing audit fixes (notebook 07 pipeline)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from src.audio import default_preprocessor
from src.classification.classic import HeavyTailTransformer, domain_balanced_sample_weight
from src.data_pipeline import _extract_audio_features, _mel_filterbank
from src.denoising.training_data import Recording, recording_group, split_by_group


def test_recording_group_clusters_hf_lung_by_calendar_day() -> None:
    # Multiple 15 s truncations and chest points from the same day share one group.
    g1 = recording_group("hf", "/data/trunc_2019-06-03-09-33-50-L1_0.wav")
    g2 = recording_group("hf", "/data/trunc_2019-06-03-09-33-50-L1_3.wav")
    g3 = recording_group("hf", "/data/trunc_2019-06-03-14-12-00-L8_1.wav")
    g4 = recording_group("hf", "/data/steth_20190603_09_37_11.wav")
    g_other = recording_group("hf", "/data/steth_20190604_09_37_11.wav")
    assert g1 == g2 == g3 == g4 == "hf:day:2019-06-03"
    assert g_other == "hf:day:2019-06-04"

    # Datasets with explicit patient IDs keep patient grouping.
    assert recording_group("icbhi", "/data/101_1b1_Al_sc_Meditron.wav", 101) == "icbhi:101"
    assert (
        recording_group("spr", "/data/anon.wav", "anon:test2025:3.9:0") == "spr:anon:test2025:3.9:0"
    )


def test_split_by_group_is_disjoint_and_stratified_per_source() -> None:
    rng = np.random.default_rng(0)
    recs: list[Recording] = []
    # Two sources with very different sizes and group counts.
    for p in range(20):
        c = bool(p % 2 == 0)
        w = bool(p % 3 == 0)
        recs.extend(
            Recording(
                Path(f"icbhi_{p}_{k}.wav"),
                group=f"icbhi:{p}",
                source="icbhi",
                crackles=c,
                wheezes=w,
                rhonchi=None,
                equipment="AKGC417L" if p < 10 else "Meditron",
            )
            for k in range(3)
        )
    for d in range(40):
        eq = "Litt3200" if d < 30 else "HF-Type-1"
        recs.extend(
            Recording(
                Path(f"hf_{d}_{k}.wav"),
                group=f"hf:day:2019-01-{d + 1:02d}",
                source="hf",
                crackles=bool(rng.random() < 0.35),
                wheezes=bool(rng.random() < 0.30),
                rhonchi=bool(rng.random() < 0.15),
                equipment=eq,
            )
            for k in range(10)
        )

    train, val = split_by_group(recs, val_fraction=0.15, seed=0)
    assert len(train) + len(val) == len(recs)
    assert {r.group for r in train}.isdisjoint(r.group for r in val)
    # Every source must be represented in both train and val.
    for src in ("icbhi", "hf"):
        val_src = [r for r in val if r.source == src]
        tot_src = [r for r in recs if r.source == src]
        frac = len(val_src) / len(tot_src)
        assert 0.08 <= frac <= 0.25, f"Unexpected val share {frac:.3f} for {src}"


def test_audio_preprocessor_ignores_digital_zero_dropouts() -> None:
    sr = 4000
    t = np.arange(sr * 10, dtype=np.float32) / sr
    sig = 0.04 * np.sin(2 * np.pi * 200 * t)
    # Zero out 85% of the recording (simulating microphone dropout like HF_Lung edge cases).
    sig[: int(0.85 * len(sig))] = 0.0

    pre = default_preprocessor()
    out = pre(sig)
    active_rms = float(np.sqrt(np.mean(out[int(0.86 * len(out)) :] ** 2)))
    # Gain should normalize the active 15% segment to ~0.025 rather than saturating to 0.99.
    assert 0.015 < active_rms < 0.045
    assert float(np.max(np.abs(out))) < 0.25


def test_feature_extraction_has_no_empty_mels_no_zero_padding_bias_and_bounded_ratios() -> None:
    sr = 4000
    t = np.arange(sr * 6, dtype=np.float32) / sr
    # Constant-amplitude tone: without zero-padding, audio_rms_min should closely match audio_rms_mean.
    tone = 0.05 * np.sin(2 * np.pi * 240 * t)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fb_short = _mel_filterbank(sr, 128)
        fb_long = _mel_filterbank(sr, 2048)
        feats_tone = _extract_audio_features(tone, sr, 0)
        feats_short = _extract_audio_features(tone[:128], sr, 1)

    assert (fb_short.sum(axis=1) > 0).all()
    assert (fb_long.sum(axis=1) > 0).all()
    assert feats_tone["audio_rms_min"] > 0.9 * feats_tone["audio_rms_mean"]
    assert feats_short["crest_factor"] > 0

    # Recording with 80% digital silence must produce bounded TEO/burst ratios and band_sum == 1.
    dropout = tone.copy()
    dropout[: int(0.80 * len(dropout))] = 0.0
    feats_drop = _extract_audio_features(dropout, sr, 2)
    band_sum = (
        feats_drop["band_80_250_mean"]
        + feats_drop["band_250_600_mean"]
        + feats_drop["band_600_1200_mean"]
        + feats_drop["band_1200_2000_mean"]
    )
    assert abs(band_sum - 1.0) < 1e-4
    assert feats_drop["teo_p999_med"] <= 1e4
    assert feats_drop["hf_burst_p99"] <= 100.0
    assert feats_drop["rms32_p99_med"] <= 100.0


def test_heavy_tail_transformer_and_domain_balanced_sample_weight() -> None:
    rng = np.random.default_rng(42)
    x_tr = np.column_stack(
        [
            rng.lognormal(mean=2.0, sigma=2.5, size=500),  # strongly right-skewed >= 0
            rng.standard_normal(500),  # symmetric signed
        ]
    )
    x_tr[0, 0] = 1e6  # extreme outlier
    x_te = np.array([[5e6, -10.0], [10.0, 0.5]])

    ht = HeavyTailTransformer(skew_threshold=1.5).fit(x_tr)
    assert bool(ht.log1p_mask_[0]) is True
    assert bool(ht.log1p_mask_[1]) is False
    out_tr = ht.transform(x_tr)
    out_te = ht.transform(x_te)
    assert np.isfinite(out_tr).all()
    assert np.isfinite(out_te).all()
    # Extreme test outlier must be capped at train upper quantile before log1p.
    assert out_te[0, 0] <= np.log1p(ht.upper_[0]) + 1e-9

    # Domain-balanced weights equalize weighted positive/negative mass within each domain.
    y = np.array([1] * 20 + [0] * 80 + [1] * 5 + [0] * 95)
    domains = np.array(["Litt3200"] * 100 + ["HF-Type-1"] * 100)
    w = domain_balanced_sample_weight(y, domains, max_ratio=10.0)
    assert np.isclose(w.mean(), 1.0, atol=1e-6)
    # Within Litt3200 (20/80 -> w_pos=2.5, w_neg=0.625, both < max_ratio): exact 50/50 balance!
    litt = domains == "Litt3200"
    assert np.isclose(w[litt & (y == 1)].sum(), w[litt & (y == 0)].sum(), rtol=1e-5)
    # Within HF-Type-1 (5/95 -> w_pos capped at 10.0), positive weight must greatly exceed negative.
    hf1 = domains == "HF-Type-1"
    assert w[hf1 & (y == 1)].mean() > 10.0 * w[hf1 & (y == 0)].mean()

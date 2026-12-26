from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.eda_utils import (
    cluster_dependence_summary,
    collect_provenance_info,
    compare_groups_clustered,
    compare_groups_stats,
    compute_band_energy_shares,
    compute_group_psd_summary,
    configure_publication_style,
    contingency_summary_table,
    extract_audio_integrity_batch,
    outlier_sensitivity_table,
    posthoc_pairwise_mw,
    summarize_numeric,
    target_classification_profile,
    wilson_ci,
)


def test_compute_band_energy_shares_separates_low_mid_and_high_tones() -> None:
    sr = 8000
    t = np.arange(sr * 2) / sr

    low_tone = 0.5 * np.sin(2 * np.pi * 40.0 * t)
    low_shares = compute_band_energy_shares(low_tone, sr)
    assert low_shares["energy_pct_lt_80hz"] > 95.0
    assert low_shares["energy_pct_gt_2000hz"] < 0.1

    wheeze_tone = 0.5 * np.sin(2 * np.pi * 600.0 * t)
    mid_shares = compute_band_energy_shares(wheeze_tone, sr)
    assert mid_shares["energy_pct_400_1000hz"] > 95.0

    high_tone = 0.5 * np.sin(2 * np.pi * 3000.0 * t)
    high_shares = compute_band_energy_shares(high_tone, sr)
    assert high_shares["energy_pct_gt_2000hz"] > 95.0


def test_extract_audio_integrity_batch_detects_clipping_dc_silence_and_duplicates(
    tmp_path: Path,
) -> None:
    sr = 4000
    t = np.arange(sr) / sr

    clean = (0.2 * np.sin(2 * np.pi * 250.0 * t)).astype(np.float32)
    clipped = np.clip(2.0 * np.sin(2 * np.pi * 250.0 * t), -1.0, 1.0).astype(np.float32)
    dc_shifted = (0.15 + 0.05 * np.sin(2 * np.pi * 250.0 * t)).astype(np.float32)
    silent = np.zeros(sr, dtype=np.float32)

    p_clean = tmp_path / "clean.wav"
    p_dup = tmp_path / "clean_dup.wav"
    p_clip = tmp_path / "clipped.wav"
    p_dc = tmp_path / "dc.wav"
    p_sil = tmp_path / "silent.wav"

    sf.write(p_clean, clean, sr, subtype="PCM_16")
    sf.write(p_dup, clean, sr, subtype="PCM_16")
    sf.write(p_clip, clipped, sr, subtype="PCM_16")
    sf.write(p_dc, dc_shifted, sr, subtype="PCM_16")
    sf.write(p_sil, silent, sr, subtype="PCM_16")

    res = extract_audio_integrity_batch(
        {
            "clean": p_clean,
            "clean_dup": p_dup,
            "clipped": p_clip,
            "dc": p_dc,
            "silent": p_sil,
        },
        n_jobs=1,
    ).set_index("filename")

    assert bool(res.loc["clean", "is_clipped"]) is False
    assert bool(res.loc["clipped", "is_clipped"]) is True
    assert float(res.loc["dc", "dc_offset"]) > 0.10
    assert bool(res.loc["silent", "is_near_silent"]) is True
    assert res.loc["clean", "sha256_prefix"] == res.loc["clean_dup", "sha256_prefix"]
    assert res.loc["clean", "sha256_prefix"] != res.loc["clipped", "sha256_prefix"]


def test_wilson_ci_handles_extremes_and_small_n() -> None:
    lo0, hi0 = wilson_ci(0, 10)
    assert lo0 == 0.0
    assert 0.0 < hi0 < 0.4

    lo1, hi1 = wilson_ci(1, 1)
    assert 0.1 < lo1 < 0.3
    assert hi1 == 1.0


def test_summarize_numeric_and_outlier_sensitivity() -> None:
    vals = pd.Series([1.0, 1.1, 1.2, 1.0, 0.9, 1.05, 1.15, 0.95, 1.02, 50.0])
    summary = summarize_numeric(vals)
    metrics = set(summary["Metryka"])
    assert "MAD (skalowane)" in metrics
    assert "Średnia ucięta 5%" in metrics
    assert "Outliery (1,5\u00d7IQR)" in metrics

    df = pd.DataFrame({"x": vals})
    sens = outlier_sensitivity_table(df, {"x": "Cecha X"})
    assert len(sens) == 1
    assert "1 (10.0%)" in str(sens.loc[0, "Outliery IQR [n (%)]"])


def test_compare_groups_stats_and_posthoc_with_welch_and_delong_ci() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "grp": ["A"] * 40 + ["B"] * 40,
            "feat": np.concatenate([rng.normal(0.0, 1.0, 40), rng.normal(1.8, 2.5, 40)]),
        }
    )
    tbl = compare_groups_stats(df, "grp", {"feat": "Cecha"}, group_order=["A", "B"])
    assert "p (Levene)" in tbl.columns
    assert "p (Welch)" in tbl.columns
    assert "r_rb 95% CI" in tbl.columns
    assert float(tbl.loc[0, "r_rb (kierunek 1 vs 0)"]) > 0.4

    ph = posthoc_pairwise_mw(df, "grp", "feat", group_order=["A", "B"])
    assert len(ph) == 1
    assert "p_FDR" in ph.columns


def test_target_classification_profile_binary_and_multilabel() -> None:
    df = pd.DataFrame(
        {
            "crackles": [0, 1, 1, 0, 0],
            "wheezes": [0, 0, 1, 1, 0],
        }
    )
    prof, co = target_classification_profile(
        df,
        ["crackles", "wheezes"],
        level_name="Cykl",
        label_names={"crackles": "Trzeszczenia", "wheezes": "Świsty", "rhonchi": "Furczenia"},
        structurally_missing_cols=["rhonchi"],
    )
    any_row = prof[prof["Zadanie"] == "Binarne"].iloc[0]
    assert int(any_row["Pozytywne (k)"]) == 3
    assert float(any_row["Udział (%)"]) == 60.0
    assert any("BRAK ADNOTACJI" in str(x) for x in prof["Etykieta / Metryka"])
    assert len(co) == 1
    assert int(co.loc[0, "Współwystąpienia (k)"]) == 1


def test_cluster_dependence_summary_and_clustered_comparison() -> None:
    rng = np.random.default_rng(42)
    cluster_means = np.repeat(np.linspace(0.0, 10.0, 10), 10)
    df = pd.DataFrame(
        {
            "patient_id": np.repeat(np.arange(10), 10),
            "grp": np.repeat([0, 1], 50),
            "feat": cluster_means + rng.normal(0.0, 0.2, 100),
        }
    )
    hier, icc_df = cluster_dependence_summary(df, "patient_id", {"feat": "Cecha"})
    assert len(hier) >= 5
    assert float(icc_df.loc[0, "ICC(1)"]) > 0.90
    assert float(icc_df.loc[0, "Efektywne N_eff"]) < 20.0

    clust_stats = compare_groups_clustered(
        df, "patient_id", "grp", {"feat": "Cecha"}, group_order=[0, 1], group_agg="first"
    )
    assert len(clust_stats) == 1


def test_compute_group_psd_summary_and_provenance(tmp_path: Path) -> None:
    sr = 4000
    t = np.arange(sr) / sr
    p1 = tmp_path / "a.wav"
    p2 = tmp_path / "b.wav"
    sf.write(p1, (0.2 * np.sin(2 * np.pi * 200.0 * t)).astype(np.float32), sr)
    sf.write(p2, (0.2 * np.sin(2 * np.pi * 800.0 * t)).astype(np.float32), sr)

    df = pd.DataFrame({"wav_path": [str(p1), str(p2)], "grp": ["low", "high"]})
    freqs, summary = compute_group_psd_summary(
        df, "wav_path", "grp", ["low", "high"], target_sr=sr, n_jobs=1
    )
    assert len(freqs) > 10
    assert freqs[int(np.argmax(summary["low"]["median"]))] < 400.0
    assert freqs[int(np.argmax(summary["high"]["median"]))] > 600.0

    prov = collect_provenance_info("TestDataset", seed=42)
    assert "Python" in set(prov["Parametr"])


def test_contingency_summary_table_basic() -> None:
    df = pd.DataFrame({"a": ["x", "x", "x", "y", "y", "y"], "b": [0, 0, 1, 1, 1, 0]})
    res = contingency_summary_table(df, [("A vs B", "a", "b")], n_resamples=200, seed=42)
    assert len(res) == 1
    assert "p_FDR" in res.columns


def test_configure_publication_style_sets_unified_type42_typography() -> None:
    import matplotlib.pyplot as plt

    regular, medium, bold, heavy = configure_publication_style()
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["axes.spines.right"] is False
    assert float(plt.rcParams["axes.labelsize"]) >= 12.0
    assert float(plt.rcParams["xtick.labelsize"]) >= 11.0
    assert regular.get_family() == medium.get_family() == bold.get_family() == heavy.get_family()

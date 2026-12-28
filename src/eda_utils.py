from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import librosa
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import soundfile as sf
from joblib import Parallel, delayed
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from scipy.signal import resample_poly, welch
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_FIGURES_DIR = REPO_ROOT / "reports" / "figures"

FEATURE_COLUMNS: tuple[str, ...] = (
    "audio_rms",
    "audio_zcr",
    "crest_factor",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
)

BAND_ENERGY_COLUMNS: tuple[str, ...] = (
    "energy_pct_lt_80hz",
    "energy_pct_80_200hz",
    "energy_pct_200_400hz",
    "energy_pct_400_1000hz",
    "energy_pct_1000_2000hz",
    "energy_pct_gt_2000hz",
)

EQUIPMENT_FULL_NAMES: dict[str, str] = {
    "AKGC417L": "AKG C417L Microphone",
    "LittC2SE": "3M Littmann Classic II SE Stethoscope",
    "Litt3200": "3M Littmann 3200 Electronic Stethoscope",
    "Meditron": "WelchAllyn Meditron Master Elite Stethoscope",
    "HF-Type-1": "HF-Type-1 Device",
    "Yunting": "Yunting Model II Stethoscope",
    "trunc": "HF-Type-1 Device",
    "steth": "3M Littmann 3200 Electronic Stethoscope",
}

EQUIPMENT_MULTILINE_NAMES: dict[str, str] = {
    "AKGC417L": "AKG C417L\nMicrophone",
    "LittC2SE": "3M Littmann Classic\nII SE Stethoscope",
    "Litt3200": "3M Littmann 3200\nElectronic Stethoscope",
    "Meditron": "WelchAllyn Meditron\nMaster Elite Stethoscope",
    "HF-Type-1": "HF-Type-1\nDevice",
    "Yunting": "Yunting Model II\nStethoscope",
    "trunc": "HF-Type-1\nDevice",
    "steth": "3M Littmann 3200\nElectronic Stethoscope",
}


def configure_publication_style(
    preferred_families: tuple[str, ...] = (
        "IBM Plex Sans",
        "Liberation Sans",
        "DejaVu Sans",
    ),
) -> tuple[FontProperties, FontProperties, FontProperties, FontProperties]:
    """Configure unified publication-grade typography and clean Matplotlib/Seaborn aesthetics.

    Selects the first locally installed sans-serif family from ``preferred_families``
    (defaulting to ``IBM Plex Sans``, which has complete Polish diacritic and mathematical
    symbol coverage with zero network dependency), applies it globally across ticks, labels,
    legends, and annotations, and returns ``(regular, medium, bold, heavy)`` ``FontProperties``
    handles sized for readability when embedded at A4 thesis width.
    """
    installed = {f.name for f in fm.fontManager.ttflist}
    family = next((name for name in preferred_families if name in installed), "DejaVu Sans")

    sns.set_theme(
        style="whitegrid",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": [family, "DejaVu Sans"],
            "font.size": 12.5,
            "axes.titlesize": 14.0,
            "axes.titleweight": "semibold",
            "axes.titlepad": 10.0,
            "axes.labelsize": 14.0,
            "axes.labelweight": "medium",
            "axes.labelpad": 8.0,
            "axes.labelcolor": "#0f172a",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": True,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "xtick.color": "#1e293b",
            "ytick.color": "#1e293b",
            "xtick.major.pad": 5.0,
            "ytick.major.pad": 5.0,
            "legend.fontsize": 12.0,
            "legend.title_fontsize": 12.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cbd5e1",
            "figure.labelsize": 14.0,
            "figure.titlesize": 14.5,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.55,
            "grid.linewidth": 0.65,
            "grid.linestyle": "--",
            "text.color": "#0f172a",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        },
    )
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    regular = FontProperties(family=family, weight=400)
    medium = FontProperties(family=family, weight=500)
    bold = FontProperties(family=family, weight=600)
    heavy = FontProperties(family=family, weight=700)
    return regular, medium, bold, heavy


_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")


def _with_decimal_comma(text: str) -> str:
    """Replace decimal points with commas; inside ``$...$`` use ``{,}`` to avoid extra spacing."""
    parts = text.split("$")
    return "$".join(
        _DECIMAL_POINT.sub("{,}" if i % 2 else ",", part) for i, part in enumerate(parts)
    )


def apply_decimal_comma(fig: Figure) -> None:
    """Switch all numbers drawn on the figure (ticks, annotations, legends) to Polish notation."""

    def localise(formatter: Any) -> None:
        original = formatter.format_ticks

        def format_ticks(values: Any) -> list[str]:
            return [_with_decimal_comma(label) for label in original(values)]

        formatter.format_ticks = format_ticks

    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            localise(axis.get_major_formatter())
            localise(axis.get_minor_formatter())
    for artist in fig.findobj(Text):
        if isinstance(artist, Text) and _DECIMAL_POINT.search(artist.get_text()):
            artist.set_text(_with_decimal_comma(artist.get_text()))


def save_figure(
    fig: Figure,
    dataset_slug: str,
    filename: str,
    dpi: int = 300,
) -> Path:
    """Save a matplotlib figure as a vector PDF in ``reports/figures/<dataset_slug>/``.

    Numbers are written with a decimal comma, as in the Polish text of the thesis.

    Always call this before ``plt.show()`` when inline figures are auto-closed.
    """
    out_dir = REPORTS_FIGURES_DIR / dataset_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename
    out_path = out_dir / f"{stem}.pdf"
    apply_decimal_comma(fig)
    fig.savefig(
        out_path,
        format="pdf",
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="white",
    )
    return out_path


def get_wav_info(wav_path: str | Path) -> tuple[int, float]:
    """Read native sample rate (Hz) and duration (s) directly from WAV header."""
    info = sf.info(str(wav_path))
    return int(info.samplerate), float(info.duration)


def load_audio_resampled(
    wav_path: str | Path,
    target_sr: int | None = 4000,
) -> tuple[np.ndarray, int, int]:
    """Load mono float32 audio and optionally resample with polyphase anti-aliasing."""
    audio, native_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32)
    native_sr_int = int(native_sr)

    if target_sr is not None and native_sr_int != target_sr:
        audio = resample_poly(audio, target_sr, native_sr_int).astype(np.float32)
        return audio, int(target_sr), native_sr_int

    return audio, native_sr_int, native_sr_int


def extract_signal_features(y: np.ndarray, sr: int) -> dict[str, float]:
    """Extract standard time- and frequency-domain summary features from a 1D signal."""
    if len(y) < 32:
        return dict.fromkeys(FEATURE_COLUMNS, float("nan"))

    n_fft = max(64, min(2048, 2 ** int(np.floor(np.log2(len(y))))))
    hop_length = max(1, n_fft // 4)

    rms_frames = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)
    rms = float(np.mean(rms_frames))
    zcr = float(
        np.mean(librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length))
    )
    crest = float(np.max(np.abs(y)) / (rms + 1e-8))

    stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    centroid = float(np.mean(librosa.feature.spectral_centroid(S=stft_mag, sr=sr, n_fft=n_fft)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr, n_fft=n_fft)))
    rolloff = float(
        np.mean(librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, n_fft=n_fft, roll_percent=0.85))
    )
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=stft_mag, power=2.0)))

    return {
        "audio_rms": rms,
        "audio_zcr": zcr,
        "crest_factor": crest,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_rolloff": rolloff,
        "spectral_flatness": flatness,
    }


def _extract_single_recording(
    key: str,
    wav_path: str,
    target_sr: int | None,
) -> dict[str, Any]:
    audio, used_sr, native_sr = load_audio_resampled(wav_path, target_sr=target_sr)
    feats = extract_signal_features(audio, used_sr)
    return {
        "filename": key,
        "native_sample_rate": native_sr,
        "sample_rate": used_sr,
        "recording_duration": float(len(audio) / used_sr) if used_sr > 0 else float("nan"),
        **feats,
    }


def extract_recording_features_batch(
    wav_paths: dict[str, Path | str],
    target_sr: int | None = 4000,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Extract recording-level features in parallel for ``{filename: wav_path}``."""
    items = [(key, str(path)) for key, path in wav_paths.items()]
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_extract_single_recording)(key, path, target_sr) for key, path in items
    )
    return pd.DataFrame(rows)


def compute_band_energy_shares(y: np.ndarray, sr: int) -> dict[str, float]:
    """Compute Welch PSD energy percentages across physiological respiratory bands."""
    if len(y) < 32 or sr <= 0:
        return dict.fromkeys(BAND_ENERGY_COLUMNS, float("nan"))

    y_centered = np.asarray(y, dtype=np.float64) - float(np.mean(y))
    nperseg = min(len(y_centered), max(256, min(4096, sr // 2)))
    freqs, psd = welch(y_centered, fs=sr, nperseg=nperseg)
    total_power = float(np.sum(psd))
    if total_power <= 0.0:
        return dict.fromkeys(BAND_ENERGY_COLUMNS, 0.0)

    def _pct(mask: np.ndarray) -> float:
        return float(np.sum(psd[mask]) / total_power * 100.0)

    return {
        "energy_pct_lt_80hz": _pct(freqs < 80.0),
        "energy_pct_80_200hz": _pct((freqs >= 80.0) & (freqs < 200.0)),
        "energy_pct_200_400hz": _pct((freqs >= 200.0) & (freqs < 400.0)),
        "energy_pct_400_1000hz": _pct((freqs >= 400.0) & (freqs < 1000.0)),
        "energy_pct_1000_2000hz": _pct((freqs >= 1000.0) & (freqs <= 2000.0)),
        "energy_pct_gt_2000hz": _pct(freqs > 2000.0),
    }


def _file_sha256_prefix(path: str, prefix_len: int = 16) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()[:prefix_len]


def _extract_single_integrity(
    key: str,
    wav_path: str,
    clip_threshold: float,
    silent_rms_threshold: float,
) -> dict[str, Any]:
    info = sf.info(wav_path)
    audio, native_sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) > 0:
        abs_audio = np.abs(audio)
        peak_abs = float(np.max(abs_audio))
        clipped_ratio = float(np.mean(abs_audio >= clip_threshold))
        dc_offset = float(abs(np.mean(audio)))
        raw_rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    else:
        peak_abs = 0.0
        clipped_ratio = 0.0
        dc_offset = 0.0
        raw_rms = 0.0

    band_shares = compute_band_energy_shares(audio, int(native_sr))
    return {
        "filename": key,
        "channels": int(info.channels),
        "subtype": str(info.subtype),
        "native_sample_rate": int(native_sr),
        "recording_duration": float(info.duration),
        "peak_abs": peak_abs,
        "is_clipped": bool(peak_abs >= clip_threshold),
        "clipped_ratio": clipped_ratio,
        "dc_offset": dc_offset,
        "raw_rms": raw_rms,
        "is_near_silent": bool(raw_rms < silent_rms_threshold),
        "sha256_prefix": _file_sha256_prefix(wav_path),
        **band_shares,
    }


def extract_audio_integrity_batch(
    wav_paths: dict[str, Path | str],
    n_jobs: int = -1,
    clip_threshold: float = 0.99,
    silent_rms_threshold: float = 1e-4,
) -> pd.DataFrame:
    """Audit raw WAV headers, clipping, DC offset, silence, exact duplicates, and band energy."""
    items = [(key, str(path)) for key, path in wav_paths.items()]
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_extract_single_integrity)(key, path, clip_threshold, silent_rms_threshold)
        for key, path in items
    )
    return pd.DataFrame(rows)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * float(np.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def summarize_numeric(series: pd.Series) -> pd.DataFrame:
    """Compute a standardized Polish descriptive statistics table (classical + robust)."""
    clean = series.dropna().astype(float)
    q1 = float(np.percentile(clean, 25))
    med = float(clean.median())
    q3 = float(np.percentile(clean, 75))
    iqr = q3 - q1
    mad = float(stats.median_abs_deviation(clean, scale="normal"))
    trim5 = float(stats.trim_mean(clean, proportiontocut=0.05))
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    n_outliers = int(((clean < lower_fence) | (clean > upper_fence)).sum())
    pct_outliers = (n_outliers / len(clean) * 100.0) if len(clean) > 0 else 0.0

    rows = [
        ("Liczba próbek (n)", f"{len(clean):,}".replace(",", " ")),
        ("Średnia", f"{clean.mean():.4f}"),
        ("Średnia ucięta 5%", f"{trim5:.4f}"),
        ("Odchylenie standardowe (SD)", f"{clean.std():.4f}"),
        ("Kwartyl 1. (Q1)", f"{q1:.4f}"),
        ("Mediana", f"{med:.4f}"),
        ("Kwartyl 3. (Q3)", f"{q3:.4f}"),
        ("Rozstęp międzykwartylowy (IQR)", f"{iqr:.4f}"),
        ("MAD (skalowane)", f"{mad:.4f}"),
        ("Outliery (1,5\u00d7IQR)", f"{n_outliers:,} ({pct_outliers:.2f}%)".replace(",", " ")),
        ("Min", f"{clean.min():.4f}"),
        ("Max", f"{clean.max():.4f}"),
        ("Skośność", f"{float(stats.skew(clean)):.4f}"),
        ("Kurtoza (Fisher)", f"{float(stats.kurtosis(clean)):.4f}"),
    ]
    return pd.DataFrame(rows, columns=["Metryka", "Wartość"])


def outlier_sensitivity_table(
    df: pd.DataFrame,
    feature_map: dict[str, str],
) -> pd.DataFrame:
    """Compare classical vs robust location/scale, IQR outlier burden, and log1p skew sensitivity."""
    rows: list[dict[str, Any]] = []
    for col, title in feature_map.items():
        if col not in df.columns:
            continue
        clean = df[col].dropna().astype(float)
        if clean.empty:
            continue
        q1 = float(np.percentile(clean, 25))
        med = float(clean.median())
        q3 = float(np.percentile(clean, 75))
        iqr = q3 - q1
        mad = float(stats.median_abs_deviation(clean, scale="normal"))
        trim5 = float(stats.trim_mean(clean, proportiontocut=0.05))
        n_out = int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum())
        pct_out = n_out / len(clean) * 100.0
        skew_raw = float(stats.skew(clean))
        kurt_raw = float(stats.kurtosis(clean))
        if float(clean.min()) >= 0.0:
            log_vals = np.log1p(clean.to_numpy())
            skew_log = f"{float(stats.skew(log_vals)):.2f}"
            kurt_log = f"{float(stats.kurtosis(log_vals)):.2f}"
        else:
            skew_log = "—"
            kurt_log = "—"

        rows.append(
            {
                "Zmienna": title,
                "n": len(clean),
                "Średnia ± SD": f"{clean.mean():.4f} ± {clean.std():.4f}",
                "Śr. ucięta 5%": round(trim5, 4),
                "Mediana (IQR)": f"{med:.4f} ({iqr:.4f})",
                "MAD": round(mad, 4),
                "Outliery IQR [n (%)]": f"{n_out:,} ({pct_out:.1f}%)".replace(",", " "),
                "Skośność (raw → log1p)": f"{skew_raw:.2f} → {skew_log}",
                "Kurtoza (raw → log1p)": f"{kurt_raw:.2f} → {kurt_log}",
            }
        )
    return pd.DataFrame(rows)


def _format_p(p_val: float) -> str:
    if np.isnan(p_val):
        return "nan"
    if p_val < 0.001:
        return "< 0.001"
    return f"{p_val:.4f}"


def _welch_anova(groups: list[np.ndarray]) -> tuple[float, float]:
    """One-way Welch's ANOVA (unequal variances) for k >= 2 independent groups."""
    k = len(groups)
    if k < 2:
        return float("nan"), float("nan")
    ns = np.array([len(g) for g in groups], dtype=float)
    means = np.array([float(np.mean(g)) for g in groups], dtype=float)
    variances = np.array(
        [float(np.var(g, ddof=1)) if len(g) > 1 else 0.0 for g in groups], dtype=float
    )
    if np.any(ns < 2) or np.any(variances <= 0.0):
        return float("nan"), float("nan")

    weights = ns / variances
    w_sum = float(np.sum(weights))
    weighted_mean = float(np.sum(weights * means) / w_sum)
    numerator = float(np.sum(weights * (means - weighted_mean) ** 2)) / (k - 1)
    lambda_term = float(np.sum(((1.0 - weights / w_sum) ** 2) / (ns - 1.0)))
    denom = 1.0 + (2.0 * (k - 2.0) / (k * k - 1.0)) * lambda_term
    f_welch = numerator / denom
    df2 = (k * k - 1.0) / (3.0 * lambda_term) if lambda_term > 0.0 else float("inf")
    p_welch = float(stats.f.sf(f_welch, k - 1, df2))
    return float(f_welch), p_welch


def _rank_biserial_delong_ci(
    g1: np.ndarray,
    g0: np.ndarray,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Compute exact rank-biserial correlation r_rb (g1 vs g0) and 95% DeLong CI."""
    n1 = len(g1)
    n0 = len(g0)
    if n1 < 2 or n0 < 2:
        return float("nan"), float("nan"), float("nan")

    combined = np.concatenate([g1, g0])
    ranks_all = stats.rankdata(combined)
    ranks_1 = stats.rankdata(g1)
    ranks_0 = stats.rankdata(g0)

    v10 = (ranks_all[:n1] - ranks_1) / float(n0)
    v01 = 1.0 - (ranks_all[n1:] - ranks_0) / float(n1)
    theta = float(np.mean(v10))
    var_theta = float(np.var(v10, ddof=1)) / float(n1) + float(np.var(v01, ddof=1)) / float(n0)
    r_rb = 2.0 * theta - 1.0
    se_r = 2.0 * float(np.sqrt(max(0.0, var_theta)))
    ci_low = max(-1.0, r_rb - z * se_r)
    ci_high = min(1.0, r_rb + z * se_r)
    return r_rb, ci_low, ci_high


def compare_groups_stats(
    df: pd.DataFrame,
    group_col: str,
    feature_map: dict[str, str],
    group_order: list[Any] | None = None,
) -> pd.DataFrame:
    """Compare acoustic features across 2+ groups with Levene, Welch ANOVA, Kruskal, effect sizes, CI, and BH-FDR."""
    unique_groups = (
        group_order if group_order is not None else sorted(df[group_col].dropna().unique().tolist())
    )
    is_binary = len(unique_groups) == 2

    raw_rows: list[dict[str, Any]] = []
    p_kw_list: list[float] = []
    p_mw_list: list[float] = []

    for feat_col, feat_title in feature_map.items():
        if feat_col not in df.columns:
            continue
        groups = [
            np.asarray(df.loc[df[group_col] == g, feat_col].dropna().values, dtype=float)
            for g in unique_groups
        ]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue

        f_stat, p_anova = stats.f_oneway(*groups)
        f_welch, p_welch = _welch_anova(groups)
        _, p_levene = (
            stats.levene(*groups, center="median")
            if all(len(g) >= 2 for g in groups)
            else (float("nan"), float("nan"))
        )
        h_stat, p_kruskal = stats.kruskal(*groups)

        all_data = np.concatenate(groups)
        n_total = len(all_data)
        k_groups = len(groups)
        grand_mean = float(np.mean(all_data))
        ss_total = float(np.sum((all_data - grand_mean) ** 2))
        ss_between = float(sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups))
        eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
        eps_sq = (
            max(0.0, (float(h_stat) - k_groups + 1.0) / (n_total - k_groups))
            if n_total > k_groups
            else 0.0
        )

        row: dict[str, Any] = {
            "Cecha akustyczna": feat_title,
            "p (Levene)": _format_p(float(p_levene)),
            "F (ANOVA)": round(float(f_stat), 2),
            "p (ANOVA)": _format_p(float(p_anova)),
            "F (Welch)": round(float(f_welch), 2) if not np.isnan(f_welch) else float("nan"),
            "p (Welch)": _format_p(float(p_welch)),
            "η²": round(eta_sq, 4),
            "H (Kruskal)": round(float(h_stat), 2),
            "p (Kruskal)": _format_p(float(p_kruskal)),
            "_p_kw_raw": float(p_kruskal),
            "ε²": round(eps_sq, 4),
        }
        p_kw_list.append(float(p_kruskal))

        if is_binary and len(groups) == 2:
            g0, g1 = groups[0], groups[1]
            u_stat, p_mw = stats.mannwhitneyu(g1, g0, alternative="two-sided")
            r_rb, ci_lo, ci_hi = _rank_biserial_delong_ci(g1, g0)
            row["U (Mann-Whitney)"] = round(float(u_stat), 1)
            row["p (MW)"] = _format_p(float(p_mw))
            row["_p_mw_raw"] = float(p_mw)
            row["r_rb (kierunek 1 vs 0)"] = round(r_rb, 4)
            row["r_rb 95% CI"] = f"[{ci_lo:+.3f}, {ci_hi:+.3f}]" if not np.isnan(ci_lo) else "—"
            p_mw_list.append(float(p_mw))

        raw_rows.append(row)

    if not raw_rows:
        return pd.DataFrame()

    _, p_kw_fdr, _, _ = multipletests(p_kw_list, method="fdr_bh")
    p_mw_fdr = multipletests(p_mw_list, method="fdr_bh")[1] if p_mw_list else None

    for idx, row in enumerate(raw_rows):
        row["p_FDR (Kruskal)"] = _format_p(float(p_kw_fdr[idx]))
        row.pop("_p_kw_raw", None)
        if p_mw_fdr is not None:
            row["p_FDR (MW)"] = _format_p(float(p_mw_fdr[idx]))
            row.pop("_p_mw_raw", None)

    result = pd.DataFrame(raw_rows)
    if is_binary and "p_FDR (MW)" in result.columns:
        cols = [
            "Cecha akustyczna",
            "p (Levene)",
            "F (ANOVA)",
            "p (ANOVA)",
            "F (Welch)",
            "p (Welch)",
            "η²",
            "H (Kruskal)",
            "p (Kruskal)",
            "p_FDR (Kruskal)",
            "ε²",
            "U (Mann-Whitney)",
            "p (MW)",
            "p_FDR (MW)",
            "r_rb (kierunek 1 vs 0)",
            "r_rb 95% CI",
        ]
    else:
        cols = [
            "Cecha akustyczna",
            "p (Levene)",
            "F (ANOVA)",
            "p (ANOVA)",
            "F (Welch)",
            "p (Welch)",
            "η²",
            "H (Kruskal)",
            "p (Kruskal)",
            "p_FDR (Kruskal)",
            "ε²",
        ]
    return result[cols]


def posthoc_pairwise_mw(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    group_order: list[Any] | None = None,
) -> pd.DataFrame:
    """Run all-pairs Mann-Whitney U post-hoc tests with BH-FDR and rank-biserial 95% CI."""
    unique_groups = (
        group_order if group_order is not None else sorted(df[group_col].dropna().unique().tolist())
    )
    rows: list[dict[str, Any]] = []
    p_raw: list[float] = []
    for i in range(len(unique_groups)):
        for j in range(i + 1, len(unique_groups)):
            ga_name, gb_name = unique_groups[i], unique_groups[j]
            ga = np.asarray(
                df.loc[df[group_col] == ga_name, value_col].dropna().values, dtype=float
            )
            gb = np.asarray(
                df.loc[df[group_col] == gb_name, value_col].dropna().values, dtype=float
            )
            if len(ga) < 2 or len(gb) < 2:
                continue
            u_stat, p_val = stats.mannwhitneyu(ga, gb, alternative="two-sided")
            r_rb, ci_lo, ci_hi = _rank_biserial_delong_ci(ga, gb)
            p_raw.append(float(p_val))
            rows.append(
                {
                    "Para (A vs B)": f"{ga_name} vs {gb_name}",
                    "Mediana A": round(float(np.median(ga)), 4),
                    "Mediana B": round(float(np.median(gb)), 4),
                    "U": round(float(u_stat), 1),
                    "p": _format_p(float(p_val)),
                    "r_rb (A vs B)": round(r_rb, 4),
                    "r_rb 95% CI": f"[{ci_lo:+.3f}, {ci_hi:+.3f}]",
                }
            )
    if not rows:
        return pd.DataFrame()
    _, p_fdr, _, _ = multipletests(p_raw, method="fdr_bh")
    for idx, row in enumerate(rows):
        row["p_FDR"] = _format_p(float(p_fdr[idx]))
    return pd.DataFrame(rows)[
        [
            "Para (A vs B)",
            "Mediana A",
            "Mediana B",
            "U",
            "p",
            "p_FDR",
            "r_rb (A vs B)",
            "r_rb 95% CI",
        ]
    ]


def _permutation_chi2_p(
    row_values: np.ndarray,
    col_values: np.ndarray,
    observed_chi2: float,
    n_resamples: int = 5000,
    seed: int = 42,
) -> float:
    """Monte Carlo permutation p-value for Pearson chi-square under small expected counts."""
    rng = np.random.default_rng(seed)
    _, r_inv = np.unique(row_values, return_inverse=True)
    _, c_inv = np.unique(col_values, return_inverse=True)
    n_r = int(r_inv.max()) + 1
    n_c = int(c_inv.max()) + 1
    row_totals = np.bincount(r_inv, minlength=n_r).astype(float)
    col_totals = np.bincount(c_inv, minlength=n_c).astype(float)
    n_total = float(len(r_inv))
    expected = np.outer(row_totals, col_totals) / n_total

    exceed = 0
    for _ in range(n_resamples):
        perm_c = rng.permutation(c_inv)
        table = np.bincount(r_inv * n_c + perm_c, minlength=n_r * n_c).reshape(n_r, n_c)
        chi2_perm = float(np.sum((table - expected) ** 2 / expected))
        if chi2_perm >= observed_chi2 - 1e-12:
            exceed += 1
    return float((exceed + 1) / (n_resamples + 1))


def contingency_summary_table(
    df: pd.DataFrame,
    specs: list[tuple[str, str, str]],
    n_resamples: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run chi-square (with permutation fallback when E_min < 5), Cramér's V, and BH-FDR."""
    rows: list[dict[str, Any]] = []
    p_raw_list: list[float] = []

    for label, row_col, col_col in specs:
        sub = df[[row_col, col_col]].dropna()
        ct = pd.crosstab(sub[row_col], sub[col_col])
        chi2, p_chi2, dof, expected = stats.chi2_contingency(ct)
        n_total = int(ct.to_numpy().sum())
        min_dim = min(ct.shape) - 1
        cramers_v = (
            float(np.sqrt(chi2 / (n_total * min_dim))) if n_total > 0 and min_dim > 0 else 0.0
        )
        min_exp = float(np.min(expected))

        if min_exp < 5.0:
            p_perm = _permutation_chi2_p(
                sub[row_col].to_numpy(),
                sub[col_col].to_numpy(),
                float(chi2),
                n_resamples=n_resamples,
                seed=seed,
            )
            p_used = p_perm
            note = f"E_min={min_exp:.2f} < 5 (test permutacyjny)"
        else:
            p_used = float(p_chi2)
            note = f"OK (E_min={min_exp:.1f})"

        p_raw_list.append(p_used)
        rows.append(
            {
                "Zależność": label,
                "n": n_total,
                "χ²": round(float(chi2), 2),
                "df": int(dof),
                "p": _format_p(p_used),
                "V Craméra": round(cramers_v, 3),
                "Założenia (E_min)": note,
            }
        )

    if not rows:
        return pd.DataFrame()

    _, p_fdr, _, _ = multipletests(p_raw_list, method="fdr_bh")
    for idx, row in enumerate(rows):
        row["p_FDR"] = _format_p(float(p_fdr[idx]))

    return pd.DataFrame(rows)[
        ["Zależność", "n", "χ²", "df", "p", "p_FDR", "V Craméra", "Założenia (E_min)"]
    ]


def target_classification_profile(
    df: pd.DataFrame,
    label_cols: list[str],
    level_name: str,
    label_names: dict[str, str] | None = None,
    structurally_missing_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize binary (any_anomaly) and multi-label target balance, Wilson 95% CI, pos_weight, and co-occurrence.

    Supports nullable boolean / float columns with structural missing values (``pd.NA`` / ``NaN``):
    prevalence, Wilson 95% CI, ``pos_weight``, and pairwise co-occurrence are computed strictly over
    annotated (non-null) observations so unannotated labels are never treated as ``0``.
    """
    names = label_names or {}
    n_total = len(df)
    bool_mat = df[label_cols].astype("boolean")
    observed_mat = bool_mat.fillna(False).astype(int)
    active_count = observed_mat.sum(axis=1)
    any_anom = (active_count > 0).astype(int)
    multi_anom = (active_count >= 2).astype(int)

    rows: list[dict[str, Any]] = []

    def _add_row(task: str, label: str, k_pos: int, n_denom: int) -> None:
        pct = (k_pos / n_denom * 100.0) if n_denom > 0 else 0.0
        lo, hi = wilson_ci(k_pos, n_denom)
        pos_w = round((n_denom - k_pos) / k_pos, 2) if k_pos > 0 else float("inf")
        rows.append(
            {
                "Poziom": level_name,
                "Zadanie": task,
                "Etykieta / Metryka": label,
                "Pozytywne (k)": k_pos,
                "Razem (n)": n_denom,
                "Udział (%)": round(pct, 2),
                "95% CI Wilsona (%)": f"[{lo * 100:.2f}%, {hi * 100:.2f}%]",
                "pos_weight (neg/pos)": pos_w,
            }
        )

    _add_row("Binarne", "Obecność dowolnej patologii", int(any_anom.sum()), n_total)
    for col in label_cols:
        valid = bool_mat[col].dropna()
        n_valid = len(valid)
        n_missing = n_total - n_valid
        label = names.get(col, col)
        if n_missing > 0:
            label = f"{label} (zaadnotowane; NA={n_missing:,})".replace(",", " ")
        _add_row("Multi-label", label, int(valid.astype(int).sum()), n_valid)

    rows.extend(
        {
            "Poziom": level_name,
            "Zadanie": "Multi-label",
            "Etykieta / Metryka": f"{names.get(miss_col, miss_col)} (BRAK ADNOTACJI ≠ 0)",
            "Pozytywne (k)": None,
            "Razem (n)": n_total,
            "Udział (%)": None,
            "95% CI Wilsona (%)": "Strukturalny brak etykiety",
            "pos_weight (neg/pos)": None,
        }
        for miss_col in structurally_missing_cols or []
    )

    _add_row("Multi-label", "Współwystępowanie (≥ 2 etykiety)", int(multi_anom.sum()), n_total)
    label_cardinality = float(active_count.mean()) if n_total > 0 else 0.0
    label_density = label_cardinality / len(label_cols) if label_cols else 0.0
    rows.append(
        {
            "Poziom": level_name,
            "Zadanie": "Metryka zbioru",
            "Etykieta / Metryka": f"Label cardinality / density (L={len(label_cols)})",
            "Pozytywne (k)": None,
            "Razem (n)": n_total,
            "Udział (%)": round(label_cardinality, 4),
            "95% CI Wilsona (%)": f"density = {label_density:.4f}",
            "pos_weight (neg/pos)": None,
        }
    )

    co_rows: list[dict[str, Any]] = []
    for i in range(len(label_cols)):
        for j in range(i + 1, len(label_cols)):
            c1, c2 = label_cols[i], label_cols[j]
            valid_pair = bool_mat[[c1, c2]].dropna()
            n_pair = len(valid_pair)
            v1 = valid_pair[c1].to_numpy(dtype=int)
            v2 = valid_pair[c2].to_numpy(dtype=int)
            both = int(np.sum((v1 == 1) & (v2 == 1)))
            union = int(np.sum((v1 == 1) | (v2 == 1)))
            jaccard = both / union if union > 0 else 0.0
            phi = (
                float(np.corrcoef(v1, v2)[0, 1])
                if n_pair > 0 and np.std(v1) > 0 and np.std(v2) > 0
                else float("nan")
            )
            co_rows.append(
                {
                    "Poziom": level_name,
                    "Para etykiet": f"{names.get(c1, c1)} \u00d7 {names.get(c2, c2)}",
                    "Współwystąpienia (k)": both,
                    "Udział (%)": round(both / n_pair * 100.0, 2) if n_pair > 0 else 0.0,
                    "Jaccard": round(jaccard, 4),
                    "Korelacja φ": round(phi, 4) if not np.isnan(phi) else float("nan"),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(co_rows)


def cluster_dependence_summary(
    df: pd.DataFrame,
    cluster_col: str,
    feature_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify hierarchical clustering, top-unit concentration, ICC(1), and effective sample size."""
    sub = df.dropna(subset=[cluster_col]).copy()
    sizes = sub.groupby(cluster_col).size().sort_values(ascending=False)
    n_records = len(sub)
    n_clusters = len(sizes)
    top_k = max(1, int(np.ceil(0.05 * n_clusters)))
    top5_share = float(sizes.iloc[:top_k].sum() / n_records * 100.0) if n_records > 0 else 0.0
    k0 = (
        float((n_records - np.sum(sizes.to_numpy(dtype=float) ** 2) / n_records) / (n_clusters - 1))
        if n_clusters > 1
        else 1.0
    )

    hierarchy_df = pd.DataFrame(
        [
            ("Liczba rekordów (N)", f"{n_records:,}".replace(",", " ")),
            (f"Niezależne jednostki ({cluster_col})", f"{n_clusters:,}".replace(",", " ")),
            ("Mediana rekordów / jednostkę", f"{float(sizes.median()):.1f}"),
            ("IQR rekordów / jednostkę", f"{float(stats.iqr(sizes)):.1f}"),
            ("Maks. rekordów / jednostkę", f"{int(sizes.max()):,}".replace(",", " ")),
            ("Efektywna wielkość klastra (k₀)", f"{k0:.2f}"),
            (f"Udział top 5% jednostek (n={top_k})", f"{top5_share:.2f}%"),
        ],
        columns=["Metryka hierarchii", "Wartość"],
    )

    icc_rows: list[dict[str, Any]] = []
    for col, title in feature_map.items():
        if col not in sub.columns:
            continue
        valid = sub[[cluster_col, col]].dropna()
        grouped = [
            g[col].to_numpy(dtype=float) for _, g in valid.groupby(cluster_col) if len(g) > 0
        ]
        n_c = len(grouped)
        n_obs = len(valid)
        if n_c < 2 or n_obs <= n_c:
            continue

        grand_mean = float(valid[col].mean())
        ss_between = float(sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in grouped))
        ss_within = float(sum(float(np.sum((g - float(np.mean(g))) ** 2)) for g in grouped))
        ms_between = ss_between / (n_c - 1)
        ms_within = ss_within / (n_obs - n_c)
        k0_feat = float((n_obs - sum(len(g) ** 2 for g in grouped) / n_obs) / (n_c - 1))
        denom = ms_between + (k0_feat - 1.0) * ms_within
        icc = max(0.0, (ms_between - ms_within) / denom) if denom > 0.0 else 0.0
        design_effect = 1.0 + max(0.0, k0_feat - 1.0) * icc
        n_eff = n_obs / design_effect if design_effect > 0.0 else float(n_obs)

        icc_rows.append(
            {
                "Cecha akustyczna": title,
                "N": n_obs,
                "Klastry": n_c,
                "ICC(1)": round(icc, 3),
                "Efekt projektu (DEFF)": round(design_effect, 2),
                "Efektywne N_eff": round(n_eff, 1),
                "Redukcja N (%)": round((1.0 - n_eff / n_obs) * 100.0, 1),
            }
        )

    return hierarchy_df, pd.DataFrame(icc_rows)


def compare_groups_clustered(
    df: pd.DataFrame,
    cluster_col: str,
    group_col: str,
    feature_map: dict[str, str],
    group_order: list[Any] | None = None,
    group_agg: str = "first",
) -> pd.DataFrame:
    """Aggregate numeric features to independent cluster units before running group comparisons."""
    feat_cols = [c for c in feature_map if c in df.columns]
    agg_dict: dict[str, Any] = {group_col: group_agg, **dict.fromkeys(feat_cols, "mean")}
    clustered = (
        df.dropna(subset=[cluster_col, group_col])
        .groupby(cluster_col, as_index=False)
        .agg(agg_dict)
    )
    return compare_groups_stats(clustered, group_col, feature_map, group_order=group_order)


def _compute_single_psd(
    wav_path: str,
    target_sr: int,
    nperseg: int,
    preprocessor: Callable[[np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    audio, used_sr, _ = load_audio_resampled(wav_path, target_sr=target_sr)
    if preprocessor is not None:
        audio = np.asarray(preprocessor(audio), dtype=np.float32)
    audio_centered = audio.astype(np.float64) - float(np.mean(audio))
    seg = min(len(audio_centered), nperseg)
    freqs, psd = welch(audio_centered, fs=used_sr, nperseg=seg, nfft=nperseg)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-12))
    return freqs, psd_db


def compute_group_psd_summary(
    df: pd.DataFrame,
    wav_path_col: str,
    group_col: str,
    group_order: list[Any],
    target_sr: int = 4000,
    nperseg: int = 512,
    max_per_group: int = 250,
    preprocessor: Callable[[np.ndarray], np.ndarray] | None = None,
    seed: int = 42,
    n_jobs: int = -1,
) -> tuple[np.ndarray, dict[Any, dict[str, Any]]]:
    """Compute median and IQR Welch PSD curves (in dB) per group on whole recordings."""
    rng = np.random.default_rng(seed)
    freqs_ref: np.ndarray | None = None
    summary: dict[Any, dict[str, Any]] = {}

    for grp in group_order:
        sub = df[df[group_col] == grp]
        if sub.empty:
            continue
        if len(sub) > max_per_group:
            picked = rng.choice(sub.index.to_numpy(), size=max_per_group, replace=False)
            sub = sub.loc[picked]

        paths = [str(p) for p in sub[wav_path_col]]
        if preprocessor is None:
            results = Parallel(n_jobs=n_jobs)(
                delayed(_compute_single_psd)(p, target_sr, nperseg, None) for p in paths
            )
        else:
            results = [_compute_single_psd(p, target_sr, nperseg, preprocessor) for p in paths]

        freqs_ref = results[0][0]
        psd_mat = np.vstack([r[1] for r in results])
        summary[grp] = {
            "n": len(results),
            "median": np.median(psd_mat, axis=0),
            "q25": np.percentile(psd_mat, 25, axis=0),
            "q75": np.percentile(psd_mat, 75, axis=0),
        }

    if freqs_ref is None:
        return np.empty(0, dtype=np.float64), {}
    return freqs_ref, summary


def collect_provenance_info(
    dataset_name: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Collect reproducibility metadata (versions, git revision, seed, analysis status)."""
    git_rev = "unknown"
    git_bin = shutil.which("git")
    if git_bin is not None:
        try:
            completed = subprocess.run(  # noqa: S603
                [git_bin, "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                git_rev = completed.stdout.strip()
        except OSError:
            git_rev = "unknown"

    packages = [
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "scikit-learn",
        "librosa",
        "soundfile",
        "matplotlib",
        "seaborn",
    ]
    pkg_versions = []
    for pkg in packages:
        try:
            pkg_versions.append(f"{pkg}=={importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            pkg_versions.append(f"{pkg}==?")

    rows = [
        ("Zbiór danych", dataset_name),
        ("Data analizy", date.today().isoformat()),
        ("Status analizy", "Eksploracyjna / hipotezotwórcza (brak wnioskowania przyczynowego)"),
        (
            "Modyfikacja surowych danych",
            "Nie (odczyt wyłącznie read-only; bufory pochodne w .cache/)",
        ),
        ("Ziarno losowe (seed)", str(seed)),
        ("Rewizja Git", git_rev),
        ("Python", platform.python_version()),
        ("Biblioteki", ", ".join(pkg_versions)),
    ]
    return pd.DataFrame(rows, columns=["Parametr", "Wartość"])

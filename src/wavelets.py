"""Multi-resolution DWT and Wavelet Packet (WPD) acoustic feature extraction.

Designed for 4 kHz respiratory audio (Nyquist = 2000 Hz):
- 5-level DWT decomposes into physiological octaves:
  D1 (1000-2000 Hz), D2 (500-1000 Hz), D3 (250-500 Hz), D4 (125-250 Hz), D5 (62.5-125 Hz).
- 3-level WPD (frequency-ordered) provides 8 uniform 250 Hz subbands across 0-2000 Hz.
"""

from __future__ import annotations

import numpy as np
import pywt

_EPS = 1e-12


def _shannon_energy_entropy(values: np.ndarray) -> float:
    """Normalized Shannon entropy in [0, 1] of squared coefficient energy distribution."""
    n = values.size
    if n <= 1:
        return 0.0
    energy = values * values
    total = float(np.sum(energy))
    if total <= _EPS:
        return 0.0
    probs = energy / total
    nonzero = probs[probs > 0.0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    return entropy / float(np.log(n))


def _clipped_excess_kurtosis(values: np.ndarray, clip_max: float = 500.0) -> float:
    """Excess kurtosis clipped to [-3, clip_max] for numerical safety against digital clicks."""
    if values.size < 4:
        return 0.0
    centered = values - float(np.mean(values))
    var = float(np.mean(centered * centered))
    if var <= _EPS:
        return 0.0
    m4 = float(np.mean(centered**4))
    kurt = (m4 / (var * var)) - 3.0
    return float(np.clip(kurt, -3.0, clip_max))


def _mad_scale(values: np.ndarray) -> float:
    med = float(np.median(values))
    return 1.4826 * float(np.median(np.abs(values - med)))


def _peak_to_mad(values: np.ndarray, percentile: float = 99.5, clip_max: float = 200.0) -> float:
    if values.size == 0:
        return 0.0
    abs_v = np.abs(values)
    p_val = float(np.percentile(abs_v, percentile))
    scale = _mad_scale(values)
    if scale <= _EPS:
        rms = float(np.sqrt(np.mean(values * values)))
        if rms <= _EPS:
            return 0.0
        return float(np.clip(p_val / rms, 0.0, clip_max))
    return float(np.clip(p_val / scale, 0.0, clip_max))


def _spike_rate(values: np.ndarray, k_sigma: float = 4.0) -> float:
    if values.size == 0:
        return 0.0
    scale = _mad_scale(values)
    if scale <= _EPS:
        return 0.0
    med = float(np.median(values))
    return float(np.mean(np.abs(values - med) > (k_sigma * scale)))


def _detail_zcr(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    signs = values >= 0.0
    return float(np.mean(signs[1:] != signs[:-1]))


class WaveletFeatureExtractor:
    """Extract 55 multi-resolution DWT (38) + WPD (17) features prefixed with ``wvt_``."""

    def __init__(
        self,
        wavelet: str = "db4",
        dwt_level: int = 5,
        wpd_level: int = 3,
        include_dwt: bool = True,
        include_wpd: bool = True,
    ) -> None:
        if not include_dwt and not include_wpd:
            raise ValueError("At least one of include_dwt or include_wpd must be True.")
        if dwt_level < 1 or wpd_level < 1:
            raise ValueError("dwt_level and wpd_level must be >= 1.")
        self.wavelet = str(wavelet)
        self.dwt_level = int(dwt_level)
        self.wpd_level = int(wpd_level)
        self.include_dwt = bool(include_dwt)
        self.include_wpd = bool(include_wpd)
        # Validate wavelet name eagerly and compute minimum length for warning-free decomposition.
        wav = pywt.Wavelet(self.wavelet)
        max_lvl = max(
            self.dwt_level if self.include_dwt else 1,
            self.wpd_level if self.include_wpd else 1,
        )
        self._min_signal_len = int((wav.dec_len - 1) * (2**max_lvl))

    @property
    def cache_tag(self) -> str:
        """Deterministic filesystem-safe identifier for cache and experiment keys."""
        parts = [f"wvt_{self.wavelet}"]
        if self.include_dwt:
            parts.append(f"l{self.dwt_level}")
        if self.include_wpd:
            parts.append(f"wp{self.wpd_level}")
        return "_".join(parts)

    def config_dict(self) -> dict[str, int | str | bool]:
        """Plain JSON-serialisable configuration dictionary."""
        return {
            "wavelet": self.wavelet,
            "dwt_level": self.dwt_level,
            "wpd_level": self.wpd_level,
            "include_dwt": self.include_dwt,
            "include_wpd": self.include_wpd,
        }

    def _pad_if_short(self, signal: np.ndarray) -> np.ndarray:
        if signal.size >= self._min_signal_len:
            return signal
        pad_len = self._min_signal_len - signal.size
        if signal.size > 1:
            return np.asarray(np.pad(signal, (0, pad_len), mode="reflect"), dtype=np.float64)
        return np.asarray(np.pad(signal, (0, pad_len), mode="edge"), dtype=np.float64)

    def _extract_dwt(self, signal: np.ndarray) -> dict[str, float]:
        coeffs = pywt.wavedec(signal, self.wavelet, level=self.dwt_level, mode="symmetric")
        # Order details from D1 (highest frequency: 1000-2000 Hz) to D_L (lowest detail).
        details = [np.asarray(c, dtype=np.float64) for c in reversed(coeffs[1:])]
        energies = np.array([float(np.sum(d * d)) for d in details], dtype=np.float64)
        total_energy = float(np.sum(energies))

        features: dict[str, float] = {}
        rel_energies = (
            energies / total_energy if total_energy > _EPS else np.zeros_like(energies)
        )
        for level_idx, (detail, energy, rel_e) in enumerate(
            zip(details, energies, rel_energies, strict=True), start=1
        ):
            prefix = f"wvt_d{level_idx}"
            features[f"{prefix}_rel_energy"] = float(rel_e)
            features[f"{prefix}_log_energy"] = float(
                np.log10((energy / max(detail.size, 1)) + _EPS)
            )
            features[f"{prefix}_entropy"] = _shannon_energy_entropy(detail)
            features[f"{prefix}_kurtosis"] = _clipped_excess_kurtosis(detail)
            features[f"{prefix}_p995_mad"] = _peak_to_mad(detail, percentile=99.5)
            features[f"{prefix}_spike_rate"] = _spike_rate(detail, k_sigma=4.0)
            features[f"{prefix}_zcr"] = _detail_zcr(detail)

        # Global band energy entropy across detail octaves.
        nz = rel_energies[rel_energies > 0.0]
        if nz.size > 0 and self.dwt_level > 1:
            band_ent = float(-np.sum(nz * np.log(nz)) / np.log(self.dwt_level))
        else:
            band_ent = 0.0
        features["wvt_dwt_band_entropy"] = band_ent

        # Scale-invariant log energy ratios across physiological zones.
        if self.dwt_level >= 5:
            e_hf = float(energies[0] + energies[1])  # D1 + D2 (500-2000 Hz)
            e_mid = float(energies[2])  # D3 (250-500 Hz)
            e_lf = float(energies[3] + energies[4])  # D4 + D5 (62.5-250 Hz)
        else:
            e_hf = float(energies[0])
            e_mid = float(energies[min(1, len(energies) - 1)])
            e_lf = float(energies[-1])
        features["wvt_ratio_hf_lf"] = float(np.log10((e_hf + _EPS) / (e_lf + _EPS)))
        features["wvt_ratio_mid_lf"] = float(np.log10((e_mid + _EPS) / (e_lf + _EPS)))
        return features

    def _extract_wpd(self, signal: np.ndarray) -> dict[str, float]:
        wp = pywt.WaveletPacket(
            data=signal,
            wavelet=self.wavelet,
            mode="symmetric",
            maxlevel=self.wpd_level,
        )
        nodes = wp.get_level(self.wpd_level, order="freq")
        band_arrays = [np.asarray(node.data, dtype=np.float64) for node in nodes]
        energies = np.array([float(np.sum(b * b)) for b in band_arrays], dtype=np.float64)
        total_energy = float(np.sum(energies))
        rel_energies = (
            energies / total_energy if total_energy > _EPS else np.zeros_like(energies)
        )

        features: dict[str, float] = {}
        for idx, (band, rel_e) in enumerate(zip(band_arrays, rel_energies, strict=True)):
            features[f"wvt_wpd_b{idx}_rel_energy"] = float(rel_e)
            features[f"wvt_wpd_b{idx}_p99_mad"] = _peak_to_mad(band, percentile=99.0)

        nz = rel_energies[rel_energies > 0.0]
        n_bands = len(band_arrays)
        if nz.size > 0 and n_bands > 1:
            wpd_ent = float(-np.sum(nz * np.log(nz)) / np.log(n_bands))
        else:
            wpd_ent = 0.0
        features["wvt_wpd_band_entropy"] = wpd_ent
        return features

    def __call__(self, audio: np.ndarray, sample_rate: int) -> dict[str, float]:
        del sample_rate  # Multi-resolution decomposition operates at the signal's sampling rate.
        signal = np.asarray(audio, dtype=np.float64)
        if signal.ndim != 1:
            raise ValueError("Audio signal must be one-dimensional.")
        if signal.size == 0:
            signal = np.zeros(self._min_signal_len, dtype=np.float64)
        else:
            signal = self._pad_if_short(signal)

        features: dict[str, float] = {}
        if self.include_dwt:
            features.update(self._extract_dwt(signal))
        if self.include_wpd:
            features.update(self._extract_wpd(signal))
        return features

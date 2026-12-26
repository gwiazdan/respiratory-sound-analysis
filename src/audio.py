from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pywt
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

LimiterMode = Literal["none", "envelope", "tanh", "clip"]
_VALID_LIMITERS: tuple[LimiterMode, ...] = ("none", "envelope", "tanh", "clip")


def _format_tag_number(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _envelope_limit(
    y: np.ndarray,
    ceiling: float,
    win_len: int,
    kernel: np.ndarray,
) -> np.ndarray:
    """Zero-phase lookahead gain-curve limiter guaranteeing |out| <= ceiling everywhere.

    Uses symmetric minimum-gain dilation of width ``win_len = 2*H + 1`` followed by
    convolution with a unit-sum Hann window of the exact same support. Because
    ``min_gain[n - m] <= raw_gain[n]`` for all ``|m| <= H`` (including edge-padded
    boundaries), their convex combination strictly satisfies ``gain[n] * |y[n]| <= ceiling``
    while remaining C1-smooth and identity (``gain = 1``) outside peak neighbourhoods.
    """
    abs_y = np.abs(y)
    if abs_y.size == 0 or float(np.max(abs_y)) <= ceiling:
        return y
    raw_gain = np.where(abs_y > ceiling, ceiling / np.maximum(abs_y, 1e-12), 1.0)
    min_gain = minimum_filter1d(raw_gain, size=win_len, mode="nearest")
    half = win_len // 2
    smooth_gain = np.convolve(np.pad(min_gain, half, mode="edge"), kernel, mode="valid")
    return np.asarray(y * smooth_gain, dtype=np.float64)


@runtime_checkable
class AudioNormalizer(Protocol):
    """Protocol shared by per-recording audio loudness normalizers."""

    sr: int

    @property
    def cache_tag(self) -> str:
        """Deterministic filesystem-safe identifier for cache and result directories."""
        ...

    def config_dict(self) -> dict[str, int | float | str | None]:
        """Plain JSON-serialisable parameter dictionary for checkpoints and logs."""
        ...

    def __call__(self, y: np.ndarray) -> np.ndarray:
        """Return the normalized 1D float32 signal."""
        ...


class _BaseAudioNormalizer:
    """Shared zero-phase high-pass filter and configurable peak limiter."""

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        target_rms: float = 0.05,
        limiter: LimiterMode | None = None,
        soft_knee: float | None = None,
        ceiling: float | None = 0.99,
        lookahead_ms: float = 20.0,
        max_gain: float = 1e4,
    ) -> None:
        self.sr = int(sr)
        self.f_hp = float(f_hp)
        self.target_rms = float(target_rms)
        self.max_gain = float(max_gain)
        if self.max_gain <= 0.0:
            raise ValueError("max_gain must be strictly positive.")

        resolved_limiter: LimiterMode
        if limiter is None:
            resolved_limiter = "tanh" if soft_knee is not None else "none"
        else:
            if limiter not in _VALID_LIMITERS:
                raise ValueError(f"limiter must be one of {_VALID_LIMITERS}, got {limiter!r}.")
            resolved_limiter = limiter
        self.limiter: LimiterMode = resolved_limiter

        self.soft_knee: float | None = None
        self.ceiling: float | None = None
        self.lookahead_ms: float | None = None
        self._env_win_len: int = 0
        self._env_kernel: np.ndarray | None = None

        if self.limiter == "none":
            if soft_knee is not None:
                raise ValueError("soft_knee cannot be set when limiter='none'.")
        elif self.limiter == "clip":
            if soft_knee is not None:
                raise ValueError("soft_knee cannot be set when limiter='clip'.")
            if ceiling is None or float(ceiling) <= 0.0:
                raise ValueError("ceiling must be strictly positive when limiter='clip'.")
            self.ceiling = float(ceiling)
        elif self.limiter == "tanh":
            if ceiling is None or float(ceiling) <= 0.0:
                raise ValueError("ceiling must be strictly positive when limiter='tanh'.")
            self.ceiling = float(ceiling)
            knee = 0.5 if soft_knee is None else float(soft_knee)
            if not (0.0 < knee < self.ceiling):
                raise ValueError(
                    "soft_knee must satisfy 0 < soft_knee < ceiling when limiter='tanh'."
                )
            self.soft_knee = knee
        elif self.limiter == "envelope":
            if soft_knee is not None:
                raise ValueError("soft_knee cannot be set when limiter='envelope'.")
            if ceiling is None or float(ceiling) <= 0.0:
                raise ValueError("ceiling must be strictly positive when limiter='envelope'.")
            if float(lookahead_ms) <= 0.0:
                raise ValueError("lookahead_ms must be strictly positive when limiter='envelope'.")
            self.ceiling = float(ceiling)
            self.lookahead_ms = float(lookahead_ms)
            win_len = max(3, round(self.sr * (self.lookahead_ms / 1000.0)) | 1)
            kernel = np.hanning(win_len + 2)[1:-1]
            self._env_win_len = win_len
            self._env_kernel = np.asarray(kernel / kernel.sum(), dtype=np.float64)

        self.sos_hp = butter(4, self.f_hp, btype="highpass", fs=self.sr, output="sos")
        # Minimum length required by scipy.signal.sosfiltfilt (3 * (2 * n_sections + 1)).
        self._min_filter_len = 3 * (2 * len(self.sos_hp) + 1) + 1

    def _base_config_dict(self) -> dict[str, int | float | str | None]:
        return {
            "sr": self.sr,
            "f_hp": self.f_hp,
            "target_rms": self.target_rms,
            "limiter": self.limiter,
            "soft_knee": self.soft_knee,
            "ceiling": self.ceiling,
            "lookahead_ms": self.lookahead_ms,
            "max_gain": self.max_gain,
        }

    def _limiter_tag_suffix(self) -> str:
        if self.limiter == "none":
            return "_nolim"
        suffix = ""
        if self.limiter == "tanh" and self.soft_knee is not None:
            suffix += f"_sk{_format_tag_number(self.soft_knee)}"
        elif self.limiter == "envelope" and self.lookahead_ms is not None:
            suffix += f"_env{_format_tag_number(self.lookahead_ms)}"
        if self.ceiling is not None and not np.isclose(self.ceiling, 0.99):
            suffix += f"_c{_format_tag_number(self.ceiling)}"
        return suffix

    def _limit(self, y: np.ndarray) -> np.ndarray:
        """Apply the configured peak limiter (none, zero-phase envelope, tanh, or hard clip)."""
        if self.limiter == "none":
            return y
        ceiling = self.ceiling
        if ceiling is None:
            return y
        if self.limiter == "clip":
            return np.asarray(np.clip(y, -ceiling, ceiling))
        if self.limiter == "envelope":
            if self._env_kernel is None:
                return y
            return _envelope_limit(y, ceiling, self._env_win_len, self._env_kernel)
        knee = self.soft_knee
        if knee is None:
            return np.asarray(np.clip(y, -ceiling, ceiling))
        abs_y = np.abs(y)
        over = abs_y > knee
        if not np.any(over):
            return y
        out = y.copy()
        headroom = ceiling - knee
        out[over] = np.sign(y[over]) * (
            knee + headroom * np.tanh((abs_y[over] - knee) / headroom)
        )
        return out

    def _prepare_highpass(self, y: np.ndarray) -> tuple[np.ndarray, bool]:
        audio = np.asarray(y, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("Sygnał audio musi być tablicą jednowymiarową.")
        if audio.size == 0:
            return audio.copy(), True
        if audio.size >= self._min_filter_len:
            y_clean = np.asarray(sosfiltfilt(self.sos_hp, audio), dtype=np.float64)
        else:
            y_clean = audio.astype(np.float64) - float(np.mean(audio))
        return y_clean, False

    def _scale_and_limit(self, y_clean: np.ndarray, ref_level: float) -> np.ndarray:
        gain = min(self.target_rms / (ref_level + 1e-12), self.max_gain)
        return np.asarray(self._limit(y_clean * gain), dtype=np.float32)


def _trimmed_frame_rms(
    signal: np.ndarray,
    frame_len: int,
    p_low: float = 30.0,
    p_high: float = 85.0,
) -> float:
    num_frames = len(signal) // frame_len
    if num_frames == 0:
        return float(np.sqrt(np.mean(signal**2)))
    frames = signal[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    # Exclude digital-silence / dropout frames using a scale-invariant p95 floor so
    # recordings with long zero-padded sections do not collapse the gain denominator.
    p95 = float(np.percentile(frame_rms, 95.0))
    active = frame_rms[frame_rms > 1e-3 * p95]
    pool = active if len(active) > 0 else frame_rms
    lo, hi = np.percentile(pool, [p_low, p_high])
    valid_frames = pool[(pool >= lo) & (pool <= hi)]
    return float(np.mean(valid_frames)) if len(valid_frames) > 0 else float(np.mean(pool))


def _robust_mad_scale(signal: np.ndarray) -> tuple[float, float]:
    med = float(np.median(signal))
    mad = float(np.median(np.abs(signal - med)))
    sigma = 1.4826 * mad
    if sigma < 1e-12:
        sigma = float(np.sqrt(np.mean((signal - med) ** 2)))
    return med, sigma


class AudioPreprocessor(_BaseAudioNormalizer):
    """Zero-phase 80 Hz high-pass filter, 100-400 Hz band-RMS normalisation, and optional limiting.

    Removes sub-acoustic rumble / DC offset and brings recordings from heterogeneous
    stethoscopes onto a common working amplitude scale. Defaults to ``limiter="none"``
    (zero harmonic distortion for float32/float16 classifiers), while ``limiter="envelope"``
    provides a zero-phase lookahead gain-curve limiter for bounded ``[-ceiling, ceiling]``
    denoiser inputs.
    """

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        f_low: float = 100.0,
        f_high: float = 400.0,
        target_rms: float = 0.025,
        frame_ms: float = 50.0,
        limiter: LimiterMode | None = None,
        soft_knee: float | None = None,
        ceiling: float | None = 0.99,
        lookahead_ms: float = 20.0,
        max_gain: float = 1e4,
    ) -> None:
        super().__init__(
            sr=sr,
            f_hp=f_hp,
            target_rms=target_rms,
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
            max_gain=max_gain,
        )
        self.f_low = float(f_low)
        self.f_high = float(f_high)
        self.frame_ms = float(frame_ms)
        self.frame_len = max(1, int(self.sr * (self.frame_ms / 1000.0)))
        self.sos_band = butter(
            4, [self.f_low, self.f_high], btype="bandpass", fs=self.sr, output="sos"
        )
        self._min_filter_len = 3 * (2 * max(len(self.sos_hp), len(self.sos_band)) + 1) + 1

    def config_dict(self) -> dict[str, int | float | str | None]:
        """Plain JSON-serialisable parameter dictionary for checkpoints and logs."""
        return {
            "sr": self.sr,
            "f_hp": self.f_hp,
            "f_low": self.f_low,
            "f_high": self.f_high,
            "target_rms": self.target_rms,
            "frame_ms": self.frame_ms,
            "limiter": self.limiter,
            "soft_knee": self.soft_knee,
            "ceiling": self.ceiling,
            "lookahead_ms": self.lookahead_ms,
            "max_gain": self.max_gain,
        }

    @property
    def cache_tag(self) -> str:
        """Deterministic filesystem-safe identifier for cache and result directories."""
        tag = (
            f"pre_hp{_format_tag_number(self.f_hp)}"
            f"_b{_format_tag_number(self.f_low)}-{_format_tag_number(self.f_high)}"
            f"_rms{_format_tag_number(self.target_rms)}"
            f"_f{_format_tag_number(self.frame_ms)}"
        )
        return tag + self._limiter_tag_suffix()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        audio = np.asarray(y, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("Sygnał audio musi być tablicą jednowymiarową.")
        if audio.size == 0:
            return audio.copy()

        if audio.size >= self._min_filter_len:
            y_clean = np.asarray(sosfiltfilt(self.sos_hp, audio), dtype=np.float64)
            y_band = np.asarray(sosfiltfilt(self.sos_band, y_clean), dtype=np.float64)
        else:
            # Ultra-short clip: remove DC offset so gain estimation remains well-defined.
            y_clean = audio.astype(np.float64) - float(np.mean(audio))
            y_band = y_clean

        band_rms = _trimmed_frame_rms(y_band, self.frame_len, p_low=30.0, p_high=85.0)
        return self._scale_and_limit(y_clean, band_rms)


class FullBandRMSPreprocessor(_BaseAudioNormalizer):
    """HP 80 Hz + full-band (80-2000 Hz) trimmed-frame RMS normalisation and optional limiting."""

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        target_rms: float = 0.05,
        frame_ms: float = 50.0,
        p_low: float = 30.0,
        p_high: float = 85.0,
        limiter: LimiterMode | None = None,
        soft_knee: float | None = None,
        ceiling: float | None = 0.99,
        lookahead_ms: float = 20.0,
        max_gain: float = 1e4,
    ) -> None:
        super().__init__(
            sr=sr,
            f_hp=f_hp,
            target_rms=target_rms,
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
            max_gain=max_gain,
        )
        self.frame_ms = float(frame_ms)
        self.p_low = float(p_low)
        self.p_high = float(p_high)
        self.frame_len = max(1, int(self.sr * (self.frame_ms / 1000.0)))

    def config_dict(self) -> dict[str, int | float | str | None]:
        return {
            "method": "fullband_rms",
            **self._base_config_dict(),
            "frame_ms": self.frame_ms,
            "p_low": self.p_low,
            "p_high": self.p_high,
        }

    @property
    def cache_tag(self) -> str:
        tag = (
            f"pre_hp{_format_tag_number(self.f_hp)}"
            f"_fb_rms{_format_tag_number(self.target_rms)}"
            f"_f{_format_tag_number(self.frame_ms)}"
        )
        return tag + self._limiter_tag_suffix()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        y_clean, is_empty = self._prepare_highpass(y)
        if is_empty:
            return np.asarray(y_clean, dtype=np.float32)
        fb_rms = _trimmed_frame_rms(y_clean, self.frame_len, p_low=self.p_low, p_high=self.p_high)
        return self._scale_and_limit(y_clean, fb_rms)


class RobustMADPreprocessor(_BaseAudioNormalizer):
    """HP 80 Hz + frame-free sample-level Median/MAD normalisation and optional limiting."""

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        target_rms: float = 0.05,
        limiter: LimiterMode | None = None,
        soft_knee: float | None = None,
        ceiling: float | None = 0.99,
        lookahead_ms: float = 20.0,
        max_gain: float = 1e4,
    ) -> None:
        super().__init__(
            sr=sr,
            f_hp=f_hp,
            target_rms=target_rms,
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
            max_gain=max_gain,
        )

    def config_dict(self) -> dict[str, int | float | str | None]:
        return {"method": "robust_mad", **self._base_config_dict()}

    @property
    def cache_tag(self) -> str:
        tag = f"pre_hp{_format_tag_number(self.f_hp)}_mad_rms{_format_tag_number(self.target_rms)}"
        return tag + self._limiter_tag_suffix()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        y_clean, is_empty = self._prepare_highpass(y)
        if is_empty:
            return np.asarray(y_clean, dtype=np.float32)
        med, sigma = _robust_mad_scale(y_clean)
        return self._scale_and_limit(y_clean - med, sigma)


class GatedLoudnessPreprocessor(_BaseAudioNormalizer):
    """HP 80 Hz + ITU-R BS.1770-style two-stage gated block loudness adapted to 4 kHz."""

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        target_rms: float = 0.05,
        block_ms: float = 400.0,
        hop_ms: float = 100.0,
        abs_gate_db: float = -70.0,
        rel_gate_db: float = -10.0,
        limiter: LimiterMode | None = None,
        soft_knee: float | None = None,
        ceiling: float | None = 0.99,
        lookahead_ms: float = 20.0,
        max_gain: float = 1e4,
    ) -> None:
        super().__init__(
            sr=sr,
            f_hp=f_hp,
            target_rms=target_rms,
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
            max_gain=max_gain,
        )
        self.block_ms = float(block_ms)
        self.hop_ms = float(hop_ms)
        self.abs_gate_db = float(abs_gate_db)
        self.rel_gate_db = float(rel_gate_db)
        self.block_len = max(1, int(self.sr * (self.block_ms / 1000.0)))
        self.hop_len = max(1, int(self.sr * (self.hop_ms / 1000.0)))

    def config_dict(self) -> dict[str, int | float | str | None]:
        return {
            "method": "gated_loudness",
            **self._base_config_dict(),
            "block_ms": self.block_ms,
            "hop_ms": self.hop_ms,
            "abs_gate_db": self.abs_gate_db,
            "rel_gate_db": self.rel_gate_db,
        }

    @property
    def cache_tag(self) -> str:
        tag = (
            f"pre_hp{_format_tag_number(self.f_hp)}"
            f"_lufs_rms{_format_tag_number(self.target_rms)}"
            f"_w{_format_tag_number(self.block_ms)}"
        )
        return tag + self._limiter_tag_suffix()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        y_clean, is_empty = self._prepare_highpass(y)
        if is_empty:
            return np.asarray(y_clean, dtype=np.float32)

        sq = y_clean**2
        if len(sq) < self.block_len:
            gated_rms = float(np.sqrt(np.mean(sq)))
            return self._scale_and_limit(y_clean, gated_rms)

        # Exact O(N) block mean-square via prefix sums.
        cumsum = np.concatenate(([0.0], np.cumsum(sq)))
        starts = np.arange(0, len(sq) - self.block_len + 1, self.hop_len)
        block_power = (cumsum[starts + self.block_len] - cumsum[starts]) / self.block_len
        if float(np.max(block_power)) <= 1e-12:
            return np.zeros_like(y_clean, dtype=np.float32)

        block_db = 10.0 * np.log10(np.maximum(block_power, 1e-12))
        stage1 = block_db > self.abs_gate_db
        if not np.any(stage1):
            # Fallback for ultra-quiet stethoscopes below -70 dBFS: keep top 30 dB active blocks.
            stage1 = block_db > (float(np.max(block_db)) - 30.0)
        ungated_power = float(np.mean(block_power[stage1]))
        rel_threshold_db = 10.0 * np.log10(max(ungated_power, 1e-12)) + self.rel_gate_db
        stage2 = stage1 & (block_db > rel_threshold_db)
        active_power = float(np.mean(block_power[stage2])) if np.any(stage2) else ungated_power
        gated_rms = float(np.sqrt(max(active_power, 0.0)))
        return self._scale_and_limit(y_clean, gated_rms)


class SlowEnvelopeAGCPreprocessor(_BaseAudioNormalizer):
    """HP 80 Hz + slow zero-phase RMS envelope AGC (1 s window) with scale-invariant floor."""

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        target_rms: float = 0.05,
        window_ms: float = 1000.0,
        floor_percentile: float = 25.0,
        limiter: LimiterMode | None = None,
        soft_knee: float | None = None,
        ceiling: float | None = 0.99,
        lookahead_ms: float = 20.0,
        max_gain: float = 1e4,
    ) -> None:
        super().__init__(
            sr=sr,
            f_hp=f_hp,
            target_rms=target_rms,
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
            max_gain=max_gain,
        )
        self.window_ms = float(window_ms)
        self.floor_percentile = float(floor_percentile)
        self.window_len = max(1, int(self.sr * (self.window_ms / 1000.0)))

    def config_dict(self) -> dict[str, int | float | str | None]:
        return {
            "method": "slow_envelope_agc",
            **self._base_config_dict(),
            "window_ms": self.window_ms,
            "floor_percentile": self.floor_percentile,
        }

    @property
    def cache_tag(self) -> str:
        tag = (
            f"pre_hp{_format_tag_number(self.f_hp)}"
            f"_agc_rms{_format_tag_number(self.target_rms)}"
            f"_w{_format_tag_number(self.window_ms)}"
        )
        return tag + self._limiter_tag_suffix()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        y_clean, is_empty = self._prepare_highpass(y)
        if is_empty:
            return np.asarray(y_clean, dtype=np.float32)

        win = min(self.window_len, len(y_clean))
        env_power = uniform_filter1d(y_clean**2, size=win, mode="reflect")
        env_rms = np.sqrt(np.maximum(env_power, 0.0))
        if float(np.max(env_rms)) <= 1e-12:
            return np.zeros_like(y_clean, dtype=np.float32)

        floor = max(
            float(np.percentile(env_rms, self.floor_percentile)),
            0.05 * float(np.median(env_rms)),
            1e-12,
        )
        gain_t = np.minimum(self.target_rms / np.maximum(env_rms, floor), self.max_gain)
        return np.asarray(self._limit(y_clean * gain_t), dtype=np.float32)


class WaveletSubbandPreprocessor(_BaseAudioNormalizer):
    """HP 80 Hz + soft-clamped DWT octave subband loudness equalization and optional limiting.

    Partially compensates frequency-dependent stethoscope transfer functions (e.g., high-band
    rolloff above 400 Hz) via bounded per-octave DWT gain (``alpha`` damping + ``±max_band_gain_db``
    clamp) without amplifying silent noise floors, followed by trimmed full-band RMS scaling.
    """

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        target_rms: float = 0.05,
        wavelet: str = "db4",
        level: int = 5,
        max_band_gain_db: float = 9.0,
        alpha: float = 0.5,
        frame_ms: float = 50.0,
        limiter: LimiterMode | None = None,
        soft_knee: float | None = None,
        ceiling: float | None = 0.99,
        lookahead_ms: float = 20.0,
        max_gain: float = 1e4,
    ) -> None:
        super().__init__(
            sr=sr,
            f_hp=f_hp,
            target_rms=target_rms,
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
            max_gain=max_gain,
        )
        self.wavelet = str(wavelet)
        self.level = int(level)
        self.max_band_gain_db = float(max_band_gain_db)
        self.alpha = float(alpha)
        self.frame_ms = float(frame_ms)
        self.frame_len = max(1, int(self.sr * (self.frame_ms / 1000.0)))
        if self.level < 1:
            raise ValueError("level must be >= 1.")
        if self.max_band_gain_db < 0.0:
            raise ValueError("max_band_gain_db must be >= 0.")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError("alpha must be in [0, 1].")

    def config_dict(self) -> dict[str, int | float | str | None]:
        return {
            "method": "wavelet_subband",
            **self._base_config_dict(),
            "wavelet": self.wavelet,
            "level": self.level,
            "max_band_gain_db": self.max_band_gain_db,
            "alpha": self.alpha,
            "frame_ms": self.frame_ms,
        }

    @property
    def cache_tag(self) -> str:
        tag = (
            f"pre_hp{_format_tag_number(self.f_hp)}"
            f"_dwtsub_{self.wavelet}_l{self.level}"
            f"_g{_format_tag_number(self.max_band_gain_db)}"
            f"_a{_format_tag_number(self.alpha)}"
            f"_rms{_format_tag_number(self.target_rms)}"
        )
        return tag + self._limiter_tag_suffix()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        y_clean, is_empty = self._prepare_highpass(y)
        if is_empty:
            return np.asarray(y_clean, dtype=np.float32)

        max_level = int(pywt.dwt_max_level(len(y_clean), self.wavelet))
        eff_level = min(self.level, max_level)
        if eff_level < 1:
            fb_rms = _trimmed_frame_rms(y_clean, self.frame_len)
            return self._scale_and_limit(y_clean, fb_rms)

        coeffs = pywt.wavedec(y_clean, self.wavelet, level=eff_level, mode="symmetric")
        # coeffs = [cA_L, cD_L, ..., cD_1]; index i in 0..eff_level-1 corresponds to level j = eff_level - i.
        # Divide coefficient MAD by sqrt(2**j) (Parseval scaling) to obtain time-domain subband RMS scale.
        detail_scales = [
            _robust_mad_scale(detail)[1] / (2.0 ** ((eff_level - i) / 2.0))
            for i, detail in enumerate(coeffs[1:])
        ]

        # Reference scale from the vesicular breath range (D4: 125-250 Hz, D3: 250-500 Hz).
        if eff_level >= 4:
            # In coeffs[1:]: D_j is at index (eff_level - j).
            s_d4 = detail_scales[eff_level - 4]
            s_d3 = detail_scales[eff_level - 3]
            s_ref = float(np.sqrt(0.5 * (s_d4**2 + s_d3**2)))
        else:
            s_ref = float(np.median(detail_scales))

        if s_ref <= 1e-12:
            return np.zeros_like(y_clean, dtype=np.float32)

        max_lin = 10.0 ** (self.max_band_gain_db / 20.0)
        noise_floor = 1e-4 * s_ref
        eq_coeffs: list[np.ndarray] = [coeffs[0]]
        for detail, scale in zip(coeffs[1:], detail_scales, strict=True):
            if scale > noise_floor and self.alpha > 0.0 and self.max_band_gain_db > 0.0:
                gain_band = float(
                    np.clip((s_ref / (scale + 1e-12)) ** self.alpha, 1.0 / max_lin, max_lin)
                )
                eq_coeffs.append(detail * gain_band)
            else:
                eq_coeffs.append(detail)

        y_eq = np.asarray(
            pywt.waverec(eq_coeffs, self.wavelet, mode="symmetric")[: len(y_clean)],
            dtype=np.float64,
        )
        fb_rms = _trimmed_frame_rms(y_eq, self.frame_len)
        return self._scale_and_limit(y_eq, fb_rms)


def default_preprocessor() -> AudioPreprocessor:
    """Canonical classifier/EDA AudioPreprocessor (4 kHz, HP 80 Hz, 100-400 Hz RMS -> 0.025, no limiter)."""
    return AudioPreprocessor(limiter="none")


def denoising_preprocessor() -> AudioPreprocessor:
    """Canonical denoiser AudioPreprocessor (4 kHz, HP 80 Hz, 100-400 Hz RMS -> 0.025, 20 ms envelope limiter to 0.99)."""
    return AudioPreprocessor(limiter="envelope", ceiling=0.99, lookahead_ms=20.0)


def build_normalization_suite(
    limiter: LimiterMode = "none",
    *,
    soft_knee: float | None = None,
    ceiling: float | None = 0.99,
    lookahead_ms: float = 20.0,
) -> dict[str, AudioNormalizer]:
    """Return the 6 blind per-recording loudness normalizers compared in notebook 07b."""
    return {
        "band_rms_soft (baseline)": AudioPreprocessor(
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
        ),
        "fullband_rms_soft": FullBandRMSPreprocessor(
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
        ),
        "mad_soft": RobustMADPreprocessor(
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
        ),
        "gated_lufs_soft": GatedLoudnessPreprocessor(
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
        ),
        "agc_soft": SlowEnvelopeAGCPreprocessor(
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
        ),
        "dwt_subband_soft": WaveletSubbandPreprocessor(
            limiter=limiter,
            soft_knee=soft_knee,
            ceiling=ceiling,
            lookahead_ms=lookahead_ms,
        ),
    }

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def _format_tag_number(value: float) -> str:
    return f"{value:g}".replace(".", "p")


class AudioPreprocessor:
    """Zero-phase 80 Hz high-pass filter, 100-400 Hz band-RMS normalisation, and soft limiting.

    Removes sub-acoustic rumble / DC offset and brings recordings from heterogeneous
    stethoscopes onto a common working amplitude scale while preserving short high-amplitude
    impulses (such as fine and coarse crackles) via a C1-smooth ``tanh`` soft-knee limiter.
    """

    def __init__(
        self,
        sr: int = 4000,
        f_hp: float = 80.0,
        f_low: float = 100.0,
        f_high: float = 400.0,
        target_rms: float = 0.05,
        frame_ms: float = 50.0,
        soft_knee: float | None = 0.3,
        ceiling: float = 0.99,
        max_gain: float = 1e4,
    ) -> None:
        self.sr = int(sr)
        self.f_hp = float(f_hp)
        self.f_low = float(f_low)
        self.f_high = float(f_high)
        self.target_rms = float(target_rms)
        self.frame_ms = float(frame_ms)
        self.soft_knee = None if soft_knee is None else float(soft_knee)
        self.ceiling = float(ceiling)
        self.max_gain = float(max_gain)
        if self.ceiling <= 0.0:
            raise ValueError("ceiling must be strictly positive.")
        if self.soft_knee is not None and not (0.0 < self.soft_knee < self.ceiling):
            raise ValueError("soft_knee must satisfy 0 < soft_knee < ceiling when set.")
        if self.max_gain <= 0.0:
            raise ValueError("max_gain must be strictly positive.")

        self.frame_len = max(1, int(self.sr * (self.frame_ms / 1000.0)))
        self.sos_hp = butter(4, self.f_hp, btype="highpass", fs=self.sr, output="sos")
        self.sos_band = butter(
            4, [self.f_low, self.f_high], btype="bandpass", fs=self.sr, output="sos"
        )
        # Minimum length required by scipy.signal.sosfiltfilt (3 * (2 * n_sections + 1)).
        self._min_filter_len = 3 * (2 * max(len(self.sos_hp), len(self.sos_band)) + 1) + 1

    def config_dict(self) -> dict[str, int | float | None]:
        """Plain JSON-serialisable parameter dictionary for checkpoints and logs."""
        return {
            "sr": self.sr,
            "f_hp": self.f_hp,
            "f_low": self.f_low,
            "f_high": self.f_high,
            "target_rms": self.target_rms,
            "frame_ms": self.frame_ms,
            "soft_knee": self.soft_knee,
            "ceiling": self.ceiling,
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
        if self.soft_knee is not None:
            tag += f"_sk{_format_tag_number(self.soft_knee)}"
        if not np.isclose(self.ceiling, 0.99):
            tag += f"_c{_format_tag_number(self.ceiling)}"
        return tag

    def _limit(self, y: np.ndarray) -> np.ndarray:
        """Apply hard clipping (soft_knee=None) or a C1-smooth tanh soft-knee limiter."""
        if self.soft_knee is None:
            return np.clip(y, -self.ceiling, self.ceiling)
        abs_y = np.abs(y)
        over = abs_y > self.soft_knee
        if not np.any(over):
            return y
        out = y.copy()
        headroom = self.ceiling - self.soft_knee
        out[over] = np.sign(y[over]) * (
            self.soft_knee + headroom * np.tanh((abs_y[over] - self.soft_knee) / headroom)
        )
        return out

    def __call__(self, y: np.ndarray) -> np.ndarray:
        audio = np.asarray(y, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("Sygnał audio musi być tablicą jednowymiarową.")
        if audio.size == 0:
            return audio.copy()

        if audio.size >= self._min_filter_len:
            y_clean = sosfiltfilt(self.sos_hp, audio)
            y_band = sosfiltfilt(self.sos_band, y_clean)
        else:
            # Ultra-short clip: remove DC offset so gain estimation remains well-defined.
            y_clean = audio - float(np.mean(audio))
            y_band = y_clean

        num_frames = len(y_band) // self.frame_len
        if num_frames == 0:
            band_rms = float(np.sqrt(np.mean(y_band**2)))
        else:
            frames = y_band[: num_frames * self.frame_len].reshape(num_frames, self.frame_len)
            frame_rms = np.sqrt(np.mean(frames**2, axis=1))
            p30, p85 = np.percentile(frame_rms, 30), np.percentile(frame_rms, 85)
            valid_frames = frame_rms[(frame_rms >= p30) & (frame_rms <= p85)]
            band_rms = (
                float(np.mean(valid_frames)) if len(valid_frames) > 0 else float(np.mean(frame_rms))
            )

        gain = min(self.target_rms / (band_rms + 1e-12), self.max_gain)
        y_norm = self._limit(y_clean * gain)
        return np.asarray(y_norm, dtype=np.float32)


def default_preprocessor() -> AudioPreprocessor:
    """Canonical project-wide AudioPreprocessor (4 kHz, HP 80 Hz, 100-400 Hz RMS -> 0.05, tanh soft-knee 0.3)."""
    return AudioPreprocessor()

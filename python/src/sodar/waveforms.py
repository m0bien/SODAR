"""Real-valued (speaker-ready) transmit waveforms."""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import tukey

from .config import SodarConfig


def _chirp(cfg: SodarConfig, n: int) -> np.ndarray:
    t = np.arange(n) / cfg.fs
    k = (cfg.f_stop - cfg.f_start) / (n / cfg.fs)
    return np.cos(2 * np.pi * (cfg.f_start * t + 0.5 * k * t**2))


def _noise(cfg: SodarConfig, n: int) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / cfg.fs)
    lo, hi = sorted((cfg.f_start, cfg.f_stop))
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n)
    return x / np.max(np.abs(x))


def pulse(cfg: SodarConfig) -> np.ndarray:
    """One transmit pulse, scaled to cfg.amplitude, with tapered edges so the speaker does not click."""
    n = cfg.pulse_samples
    x = _noise(cfg, n) if cfg.waveform == "noise" else _chirp(cfg, n)
    return cfg.amplitude * x * tukey(n, 0.1)


def pulse_train(cfg: SodarConfig, n_frames: int) -> np.ndarray:
    """n_frames PRIs, each holding one pulse followed by silence (no silence for fmcw)."""
    frame = np.zeros(cfg.pri_samples)
    p = pulse(cfg)
    frame[: len(p)] = p
    return np.tile(frame, n_frames)


def frames_to_transmit(cfg: SodarConfig, warmup: int) -> int:
    """Frames to play for one CPI: warm-up (absorbs device latency) + CPI + 2 tail frames (the matched filter reads one PRI past the last lag)."""
    return warmup + cfg.n_pulses + 2

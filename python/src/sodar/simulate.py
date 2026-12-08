"""Simulated microphone signal: direct speaker-to-mic path, static clutter, moving targets and noise.

It produces what `audio.record_cpi` would record, so the same processing runs on both.
Motion uses the stop-and-hop approximation: each pulse sees the target at a fixed range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SodarConfig
from .waveforms import pulse


@dataclass(frozen=True)
class Target:
    range_m: float               # range at the first transmitted pulse
    velocity_mps: float = 0.0    # radial speed, positive = moving away
    strength: float = 1.0        # relative reflectivity

    def range_at(self, t_s: float) -> float:
        return self.range_m + self.velocity_mps * t_s


def _add_delayed(buf: np.ndarray, x: np.ndarray, delay: float) -> None:
    """Add x into buf starting at a fractional sample delay (FFT phase-ramp interpolation)."""
    i = int(np.floor(delay))
    frac = delay - i
    n = len(x) + 16
    nfft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(x, nfft)
    spec *= np.exp(-2j * np.pi * np.fft.rfftfreq(nfft) * frac)
    y = np.fft.irfft(spec, nfft)[:n]
    if i >= len(buf):
        return
    end = min(len(buf), i + n)
    buf[i:end] += y[: end - i]


def echo_amplitude(range_m: float, strength: float = 1.0) -> float:
    """Spherical spreading out and back (1/R^2), scaled so a 1 m target is about -26 dB below a 1.0 direct path."""
    return 0.05 * strength / max(range_m, 0.05) ** 2


def simulate_rx(
    cfg: SodarConfig,
    targets: list[Target],
    n_frames: int,
    *,
    clutter: list[Target] = (),
    direct_path_gain: float = 1.0,
    latency_samples: int = 0,
    noise_std: float = 1e-3,
    clock_drift_ppm: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Microphone samples for n_frames transmitted PRIs (same length as the transmit signal).

    clock_drift_ppm: the mic clock runs this much slower than the speaker clock, so every path
    arrives a little later each pulse (separate playback and recording devices).
    """
    rng = rng or np.random.default_rng(1)
    p = pulse(cfg)
    P = cfg.pri_samples
    out = np.zeros(n_frames * P)

    for m in range(n_frames):
        t_m = m * cfg.pri_s
        start = m * P * (1 + clock_drift_ppm * 1e-6) + latency_samples
        # direct path: one-way speaker-to-mic distance
        _add_delayed(out, direct_path_gain * p, start + cfg.direct_path_m / cfg.c * cfg.fs)
        for obj in (*clutter, *targets):
            r = obj.range_at(t_m)
            _add_delayed(out, echo_amplitude(r, obj.strength) * p, start + 2 * r / cfg.c * cfg.fs)

    out += noise_std * rng.standard_normal(len(out))
    return out

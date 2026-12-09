"""Signal processing chain: matched filter -> alignment -> clutter removal -> range-Doppler map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, fftshift, ifft, next_fast_len
from scipy.signal import hilbert
from scipy.signal.windows import hann

from .config import SodarConfig
from .waveforms import pulse


@dataclass
class RangeDoppler:
    power: np.ndarray            # (n_doppler, n_range) linear power, zero speed in the middle row
    range_m: np.ndarray          # (n_range,)
    velocity_mps: np.ndarray     # (n_doppler,) positive = moving away
    profiles: np.ndarray         # (n_pulses, n_range) complex range profiles before clutter removal
    direct_path_bin: int         # direct-path bin used as range zero (latency mod PRI)
    direct_path_db: float        # direct-path peak, dB relative to the median of the mean profile
    arrivals: np.ndarray | None = None   # strength of each arrival over the PRI (see fold_pulses)
    measured_direct_path_bin: int = -1   # what this CPI measured (differs from the above when a locked value was passed in)

    def power_db(self, floor_db: float = -60.0) -> np.ndarray:
        p = 10 * np.log10(self.power + 1e-30)
        return np.maximum(p - p.max(), floor_db)


def matched_filter(cfg: SodarConfig, rx: np.ndarray) -> np.ndarray:
    """Complex (analytic) correlation of rx with the transmit pulse; output index = lag in samples."""
    ref = pulse(cfg)
    ref_a = hilbert(ref) * hann(len(ref), sym=False)   # window lowers range sidelobes
    rx_a = hilbert(rx)
    nfft = next_fast_len(len(rx) + len(ref))
    y = ifft(fft(rx_a, nfft) * np.conj(fft(ref_a, nfft)))
    return y[: len(rx)] / np.sum(np.abs(ref_a) ** 2)


def fold_pulses(cfg: SodarConfig, y: np.ndarray, skip_pulses: int) -> np.ndarray:
    """Mean |y| over pulses, per sample of the PRI: how strong each arrival is."""
    P = cfg.pri_samples
    frames = y[skip_pulses * P:]
    n = len(frames) // P
    if n < 1:
        raise ValueError("recording too short for the requested warm-up")
    return np.abs(frames[: n * P]).reshape(n, P).mean(axis=0)


def find_direct_path(cfg: SodarConfig, y: np.ndarray, skip_pulses: int,
                     within_db: float = 3.0, lookback_m: float = 0.25) -> tuple[int, float]:
    """Fold |y| modulo the PRI and return the direct-path bin and its prominence in dB.

    The direct path is the *earliest* strong arrival, not necessarily the strongest: a second speaker
    (stereo) or a reflector right next to the mic can be as loud. So take the strongest peak, then
    step back to the earliest local peak within `within_db` of it, up to `lookback_m` of extra path.
    """
    P = cfg.pri_samples
    folded = fold_pulses(cfg, y, skip_pulses)
    k_max = int(np.argmax(folded))
    thresh = folded[k_max] * 10 ** (-within_db / 20)
    k = k_max
    for back in range(1, int(lookback_m / cfg.c * cfg.fs) + 1):
        j = (k_max - back) % P
        if folded[j] >= thresh and folded[j] >= folded[(j - 1) % P] and folded[j] >= folded[(j + 1) % P]:
            k = j
    return k, float(20 * np.log10((folded[k] + 1e-30) / (np.median(folded) + 1e-30)))


def _peak_positions(y: np.ndarray, centres: np.ndarray, search: int) -> np.ndarray:
    """Sub-sample position of the strongest |y| peak within +/-search of each centre (parabolic fit)."""
    idx = centres[:, None] + np.arange(-search, search + 1)[None, :]
    mag = np.abs(y[idx])
    j = np.clip(np.argmax(mag, axis=1), 1, 2 * search - 1)
    rows = np.arange(len(centres))
    a, b, c = mag[rows, j - 1], mag[rows, j], mag[rows, j + 1]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-30, 0.5 * (a - c) / np.where(den == 0, 1, den), 0.0)
    return centres - search + j + np.clip(off, -0.5, 0.5)


def _extract_rows(y: np.ndarray, starts: np.ndarray, P: int, pad: int = 16) -> np.ndarray:
    """Rows y[s : s+P] for fractional starts s, using FFT phase-ramp interpolation."""
    L = P + 2 * pad
    i0 = np.floor(starts).astype(int)
    frac = starts - i0
    seg = y[(i0 - pad)[:, None] + np.arange(L)[None, :]]
    ramp = np.exp(2j * np.pi * np.fft.fftfreq(L)[None, :] * frac[:, None])
    seg = np.fft.ifft(np.fft.fft(seg, axis=1) * ramp, axis=1)
    return seg[:, pad: pad + P]


def remove_clutter(x: np.ndarray, method: str) -> np.ndarray:
    """Suppress static returns along slow time (axis 0).

    "mean":   subtract the average (notch at zero speed only).
    "linear": subtract a straight-line fit (also removes slow drift, wider notch).
    "none":   keep everything.
    """
    if method == "none":
        return x
    if method == "mean":
        return x - x.mean(axis=0, keepdims=True)
    if method == "linear":
        m = x.shape[0]
        t = np.arange(m) - (m - 1) / 2
        basis = np.stack([np.ones(m), t / np.linalg.norm(t) * np.sqrt(m)], axis=1) / np.sqrt(m)  # orthonormal
        return x - basis @ (basis.T @ x)
    raise ValueError(f"unknown clutter removal {method!r}")


def range_doppler(
    cfg: SodarConfig,
    rx: np.ndarray,
    skip_pulses: int = 0,
    clutter_removal: str = "mean",
    reference_direct_path: bool = True,
    direct_path_bin: int | None = None,
    track_direct_path: bool = True,
) -> RangeDoppler:
    """Full chain on one CPI of microphone samples.

    skip_pulses: leading PRIs to discard (warm-up while audio latency settles).
    clutter_removal: see remove_clutter.
    reference_direct_path: divide every pulse by its direct-path sample. Speaker and mic gain/phase
    drift (automatic gain control, separate device clocks) affects every echo the same way, so this
    removes it; without it static objects leak into the speed bins next to zero.
    direct_path_bin: use this range-zero bin instead of the one measured here (live mode locks it).
    track_direct_path: find the direct path in every pulse (to a fraction of a sample, smoothed by a
    straight-line fit) and align each pulse on it. This removes clock drift between separate speaker
    and mic devices, which otherwise slides every echo a few samples per CPI.
    """
    P = cfg.pri_samples
    y = matched_filter(cfg, rx)

    # Range zero: the direct path arrives after (latency + d0/c). Start each frame there.
    k_meas, dp_db = find_direct_path(cfg, y, skip_pulses)
    k_dp = k_meas if direct_path_bin is None else int(direct_path_bin) % P
    start = skip_pulses * P + k_dp
    m = min(cfg.n_pulses, (len(y) - start) // P)
    if m < 4:
        raise ValueError(f"only {m} full pulses after alignment; record more frames")
    if track_direct_path:
        search, pad = 8, 16
        margin = search + pad + 1
        yp = np.pad(y, margin)
        centres = start + margin + P * np.arange(m)
        found = _peak_positions(yp, centres, search)
        fit = np.polyval(np.polyfit(np.arange(m), found, 1), np.arange(m))
        profiles = _extract_rows(yp, fit, P, pad)
    else:
        profiles = y[start: start + m * P].reshape(m, P)

    # bin 0 = direct path = one-way distance d0, i.e. "radar range" d0/2
    range_m = np.arange(P) * cfg.range_bin_m + cfg.direct_path_m / 2

    x = profiles
    if reference_direct_path:
        ref = profiles[:, 0]
        x = profiles * (np.abs(ref).mean() / np.where(ref == 0, 1, ref))[:, None]
    x = remove_clutter(x, clutter_removal)
    rd = fftshift(fft(x * hann(m, sym=False)[:, None], axis=0), axes=0)
    fd = fftshift(np.fft.fftfreq(m, d=cfg.pri_s))
    velocity = -fd * cfg.c / (2 * cfg.fc)   # receding target -> growing delay -> negative phase rate
    # flip rows so speed increases with row index (fftshift order is descending after the sign change)
    power = (np.abs(rd) ** 2)[::-1]
    velocity = velocity[::-1]

    return RangeDoppler(
        power=power,
        range_m=range_m,
        velocity_mps=velocity,
        profiles=profiles,
        direct_path_bin=k_dp,
        direct_path_db=dp_db,
        arrivals=fold_pulses(cfg, y, skip_pulses),
        measured_direct_path_bin=k_meas,
    )

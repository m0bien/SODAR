"""2-D cell-averaging CFAR and peak picking on the range-Doppler map."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from .config import SodarConfig
from .processing import RangeDoppler


@dataclass(frozen=True)
class Detection:
    range_m: float
    velocity_mps: float
    snr_db: float      # cell power over the CFAR noise estimate
    power_db: float = 0.0   # cell power over the median of the whole map
    extra: dict = field(default_factory=dict, compare=False, hash=False)   # for add-ons (e.g. sodar_angle)


def ca_cfar_2d(power: np.ndarray, guard: tuple[int, int], train: tuple[int, int], pfa: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (hit mask, noise estimate). Doppler wraps around; range edges are mirrored."""
    gd, gr = guard
    td, tr = train
    hd, hr = gd + td, gr + tr
    kernel = np.ones((2 * hd + 1, 2 * hr + 1))
    kernel[td: td + 2 * gd + 1, tr: tr + 2 * gr + 1] = 0
    n_train = kernel.sum()

    padded = np.pad(power, ((hd, hd), (0, 0)), mode="wrap")
    padded = np.pad(padded, ((0, 0), (hr, hr)), mode="reflect")
    noise = fftconvolve(padded, kernel, mode="valid") / n_train
    noise = np.maximum(noise, 1e-30)

    alpha = n_train * (pfa ** (-1.0 / n_train) - 1.0)
    return power > alpha * noise, noise


def detect(cfg: SodarConfig, rd: RangeDoppler, max_detections: int = 10) -> list[Detection]:
    hits, noise = ca_cfar_2d(rd.power, cfg.cfar_guard, cfg.cfar_train, cfg.cfar_pfa)

    in_range = (rd.range_m >= cfg.min_range_m) & (rd.range_m <= cfg.max_range_m)
    hits &= in_range[None, :]
    zero = int(np.argmin(np.abs(rd.velocity_mps)))
    hits[max(0, zero - cfg.min_speed_bins): zero + cfg.min_speed_bins + 1, :] = False

    # keep one peak per target: local maxima over about one range-resolution cell and +/-2 Doppler bins
    cell = max(3, int(round(cfg.range_resolution_m / cfg.range_bin_m)) * 2 + 1)
    peaks = hits & (rd.power == maximum_filter(rd.power, size=(5, cell), mode=("wrap", "nearest")))

    floor = np.median(rd.power) + 1e-30
    di, ri = np.nonzero(peaks)
    # ghosts: a moving person's reflections off walls and desk appear at other ranges, moving the same way but weaker
    keep = np.ones(len(di), dtype=bool)
    away = rd.velocity_mps[di] > 0
    for side in (away, ~away):
        if side.any():
            keep &= ~side | (rd.power[di, ri] >= rd.power[di[side], ri[side]].max() * 10 ** (-cfg.weak_echo_db / 10))
    di, ri = di[keep], ri[keep]

    order = np.argsort(rd.power[di, ri])[::-1][:max_detections]
    return [
        Detection(
            range_m=float(rd.range_m[r]),
            velocity_mps=float(rd.velocity_mps[d]),
            snr_db=float(10 * np.log10(rd.power[d, r] / noise[d, r])),
            power_db=float(10 * np.log10(rd.power[d, r] / floor)),
        )
        for d, r in zip(di[order], ri[order])
    ]

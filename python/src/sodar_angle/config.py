"""Settings of the two-speaker add-on, kept apart from the base radar's SodarConfig."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from sodar import SodarConfig


@dataclass(frozen=True)
class AngleConfig:
    spacing_m: float = 0.52      # distance between the two speakers
    mic_offset_m: float = 0.08   # microphone behind the middle of the line between the speakers
    right_gain: float = 2.0      # the upper band reaches the microphone weaker, so the right speaker plays louder
    alpha_xy: float = 0.12       # smoothing of a track's position per frame (about 1 s)

    def validate(self) -> "AngleConfig":
        if self.spacing_m <= 0 or self.mic_offset_m < 0 or self.right_gain <= 0 or not 0 < self.alpha_xy <= 1:
            raise ValueError("spacing must be > 0, mic offset >= 0, right gain > 0, alpha_xy in (0, 1]")
        return self

    def band_configs(self, cfg: SodarConfig) -> tuple[SodarConfig, SodarConfig]:
        """One mono configuration per speaker: left plays the lower half of cfg's band, right the upper half."""
        if cfg.waveform == "fmcw":
            raise ValueError("two speakers need a pulsed waveform (lfm or noise)")
        lo, hi = sorted((cfg.f_start, cfg.f_stop))
        mid = 0.5 * (lo + hi)
        d = math.hypot(self.spacing_m / 2, self.mic_offset_m)
        return (replace(cfg, f_start=lo, f_stop=mid, direct_path_m=d).validate(),
                replace(cfg, f_start=mid, f_stop=hi, direct_path_m=d,
                        amplitude=min(1.0, cfg.amplitude * self.right_gain)).validate())

    def summary(self, cfg: SodarConfig) -> str:
        left, right = self.band_configs(cfg)
        return "\n".join([
            f"speakers            left {left.f_start/1e3:g}-{left.f_stop/1e3:g} kHz, right {right.f_start/1e3:g}-"
            f"{right.f_stop/1e3:g} kHz (range resolution {100*left.range_resolution_m:.1f} cm each)",
            f"geometry            speakers {100*self.spacing_m:.0f} cm apart, mic {100*self.mic_offset_m:.0f} cm "
            f"behind their middle",
            f"max speed           +/-{min(left.max_velocity_mps, right.max_velocity_mps):.2f} m/s (right speaker's band)",
        ])

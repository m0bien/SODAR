"""Radar configuration and the quantities derived from it."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

WAVEFORMS = ("lfm", "fmcw", "noise")


@dataclass(frozen=True)
class SodarConfig:
    # Audio device
    fs: int = 48_000                 # sample rate (Hz)
    amplitude: float = 0.5           # playback amplitude (full scale = 1)

    # Waveform
    waveform: str = "lfm"            # lfm (pulsed chirp), fmcw (chirp fills the PRI), noise (band-limited burst)
    f_start: float = 8_000.0         # Hz
    f_stop: float = 16_000.0         # Hz
    pulse_s: float = 2e-3            # pulse length (ignored for fmcw: the sweep fills the PRI)
    pri_samples: int = 640           # pulse repetition interval in samples (13.3 ms at 48 kHz)
    n_pulses: int = 32               # pulses per coherent processing interval (CPI)
    seed: int = 0                    # seed of the noise waveform (it must repeat every pulse)

    # Environment and geometry
    temperature_c: float = 25.0
    direct_path_m: float = 0.10      # speaker-to-microphone distance, used to calibrate range zero

    # Detection
    cfar_guard: tuple[int, int] = (3, 8)     # (Doppler bins, range bins) each side
    cfar_train: tuple[int, int] = (6, 24)    # (Doppler bins, range bins) each side
    cfar_pfa: float = 1e-6
    min_range_m: float = 0.20        # ignore detections closer than this (speaker/mic leakage)
    weak_echo_db: float = 10.0       # ignore echoes this much weaker than the strongest one moving the same way (ghosts)
    min_speed_bins: int = 1          # ignore detections within this many speed bins of zero (static residue)

    # ----- derived -----
    @property
    def c(self) -> float:
        """Speed of sound in air (m/s)."""
        return 331.3 * math.sqrt(1.0 + self.temperature_c / 273.15)

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_start + self.f_stop)

    @property
    def bandwidth(self) -> float:
        return abs(self.f_stop - self.f_start)

    @property
    def wavelength(self) -> float:
        return self.c / self.fc

    @property
    def pulse_samples(self) -> int:
        if self.waveform == "fmcw":
            return self.pri_samples
        return int(round(self.pulse_s * self.fs))

    @property
    def pri_s(self) -> float:
        return self.pri_samples / self.fs

    @property
    def prf(self) -> float:
        return 1.0 / self.pri_s

    @property
    def cpi_s(self) -> float:
        return self.n_pulses * self.pri_s

    @property
    def range_bin_m(self) -> float:
        return self.c / (2.0 * self.fs)

    @property
    def range_resolution_m(self) -> float:
        return self.c / (2.0 * self.bandwidth)

    @property
    def max_range_m(self) -> float:
        """Unambiguous range: echoes from farther away fold back into the next PRI."""
        return self.c * self.pri_s / 2.0

    @property
    def max_velocity_mps(self) -> float:
        """Unambiguous radial speed (either direction)."""
        return self.wavelength * self.prf / 4.0

    @property
    def velocity_resolution_mps(self) -> float:
        return self.wavelength / (2.0 * self.cpi_s)

    def with_(self, **changes) -> "SodarConfig":
        return replace(self, **changes)

    def validate(self) -> "SodarConfig":
        if self.waveform not in WAVEFORMS:
            raise ValueError(f"waveform must be one of {WAVEFORMS}, got {self.waveform!r}")
        nyq = self.fs / 2
        if not (0 < self.f_start < nyq and 0 < self.f_stop < nyq):
            raise ValueError(f"f_start and f_stop must be between 0 and fs/2 = {nyq:g} Hz")
        if self.bandwidth <= 0:
            raise ValueError("f_start and f_stop must differ")
        if self.pulse_samples < 8:
            raise ValueError("pulse is too short")
        if self.pulse_samples > self.pri_samples:
            raise ValueError("pulse must not be longer than the PRI")
        if self.n_pulses < 4:
            raise ValueError("need at least 4 pulses per CPI")
        return self

    def summary(self) -> str:
        return "\n".join([
            f"waveform            {self.waveform}  {self.f_start/1e3:g}-{self.f_stop/1e3:g} kHz, "
            f"{self.pulse_samples} samples ({1e3*self.pulse_samples/self.fs:.2f} ms)",
            f"PRI / PRF           {1e3*self.pri_s:.2f} ms / {self.prf:.1f} Hz",
            f"CPI                 {self.n_pulses} pulses = {self.cpi_s:.2f} s",
            f"speed of sound      {self.c:.1f} m/s at {self.temperature_c:g} C",
            f"range resolution    {100*self.range_resolution_m:.1f} cm (bin {1000*self.range_bin_m:.1f} mm)",
            f"max range           {self.max_range_m:.2f} m",
            f"max speed           +/-{self.max_velocity_mps:.2f} m/s",
            f"speed resolution    {100*self.velocity_resolution_mps:.1f} cm/s",
        ])

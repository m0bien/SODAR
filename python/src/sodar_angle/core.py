"""Two speakers, one microphone: where is a target across the room?

The left speaker (left audio channel) plays the lower half of the band and the right speaker the upper half, at
the same time. The microphone hears both; matched filtering on each half separates them (about 12-23 dB on the
test PC), and each half runs through the base radar's mono chain (sodar.stream.LiveProcessor) as its own radar.

An echo's "range" is half its path: speaker -> target -> microphone. A target off to one side is nearer one
speaker, so the two ranges differ, by up to half the speaker spacing. Two ranges and the known geometry give
the target's position (x across, y forward). Echoes are paired by speed and range.

Coordinates: origin midway between the speakers, x towards the right speaker, y forwards into the room.
Positions go in Detection.extra["xy"]; the right speaker's map in Frame.extra["rd_right"].
"""

from __future__ import annotations

import numpy as np

from sodar import SodarConfig
from sodar.detection import Detection
from sodar.simulate import _add_delayed, echo_amplitude
from sodar.stream import Frame, LiveProcessor
from sodar.waveforms import pulse

from .config import AngleConfig

MAX_SPEED_DIFF = 0.10      # m/s: the two echoes of one target move alike
PAIR_RANGE_SLACK = 0.06    # m: on top of half the spacing, for measurement error


def positions(acfg: AngleConfig) -> dict[str, tuple[float, float]]:
    s = acfg.spacing_m / 2
    return {"left": (-s, 0.0), "right": (s, 0.0), "mic": (0.0, -acfg.mic_offset_m)}


def transmit_frame(cfg: SodarConfig, acfg: AngleConfig) -> np.ndarray:
    """One PRI for the (left, right) audio channels: shape (pri_samples, 2)."""
    out = np.zeros((cfg.pri_samples, 2))
    for ch, c in enumerate(acfg.band_configs(cfg)):
        p = pulse(c)
        out[: len(p), ch] = p
    return out


def locate(acfg: AngleConfig, r_left: float, r_right: float, tol_m: float = 0.03) -> tuple[float, float] | None:
    """Position (x, y) in front of the speakers whose echo ranges are r_left and r_right, or None if no point fits."""
    pos = positions(acfg)
    L, R, M = (np.array(pos[k]) for k in ("left", "right", "mic"))
    want = 2 * np.array([r_left, r_right])
    p = np.array([0.0, max(0.5 * (r_left + r_right), 0.15)])
    for _ in range(30):
        dl, dr, dm = p - L, p - R, p - M
        nl, nr, nm = (max(np.linalg.norm(v), 1e-9) for v in (dl, dr, dm))
        f = np.array([nl + nm, nr + nm]) - want
        J = np.array([dl / nl + dm / nm, dr / nr + dm / nm])
        try:
            step = np.linalg.solve(J, f)
        except np.linalg.LinAlgError:
            return None
        p = p - np.clip(step, -0.3, 0.3)
        p[1] = max(p[1], 0.02)               # stay in front of the speakers
        if np.max(np.abs(step)) < 1e-6:
            break
    dl, dr, dm = (np.linalg.norm(p - q) for q in (L, R, M))
    if max(abs(dl + dm - want[0]), abs(dr + dm - want[1])) > 2 * tol_m:
        return None
    return float(p[0]), float(p[1])


def pair(acfg: AngleConfig, left: list[Detection], right: list[Detection]) -> list[Detection]:
    """Join each target's left and right echoes into one detection with a position; keep the rest without one."""
    max_dr = acfg.spacing_m / 2 + PAIR_RANGE_SLACK
    options = sorted(
        (((d.range_m - e.range_m) / max_dr) ** 2 + ((d.velocity_mps - e.velocity_mps) / MAX_SPEED_DIFF) ** 2, i, j)
        for i, d in enumerate(left) for j, e in enumerate(right)
        if abs(d.range_m - e.range_m) <= max_dr and abs(d.velocity_mps - e.velocity_mps) <= MAX_SPEED_DIFF)
    out, used_l, used_r = [], set(), set()
    for _, i, j in options:
        if i in used_l or j in used_r:
            continue
        d, e = left[i], right[j]
        xy = locate(acfg, d.range_m, e.range_m)
        if xy is None:
            continue
        used_l.add(i)
        used_r.add(j)
        out.append(Detection(0.5 * (d.range_m + e.range_m), 0.5 * (d.velocity_mps + e.velocity_mps),
                             max(d.snr_db, e.snr_db), max(d.power_db, e.power_db),
                             extra={"xy": xy, "range_diff_m": d.range_m - e.range_m}))
    out += [d for i, d in enumerate(left) if i not in used_l]
    out += [e for j, e in enumerate(right) if j not in used_r]
    return out


class AngleProcessor:
    """Same interface as sodar.stream.LiveProcessor; runs one per speaker band on the same microphone samples."""

    def __init__(self, cfg: SodarConfig, acfg: AngleConfig, **kw):
        self.cfg, self.acfg = cfg, acfg
        self.parts = [LiveProcessor(c, **kw) for c in acfg.band_configs(cfg)]
        self.window = self.parts[0].window
        self.warmup = self.parts[0].warmup

    def push(self, mic: np.ndarray) -> None:
        for p in self.parts:
            p.push(mic)

    @property
    def samples_seen(self) -> int:
        return self.parts[0].samples_seen

    @property
    def relocks(self) -> int:
        return sum(p.relocks for p in self.parts)

    def latest(self) -> Frame | None:
        left, right = (p.latest() for p in self.parts)
        if left is None or right is None:
            return None
        return Frame(left.rd, pair(self.acfg, left.detections, right.detections), left.end_sample,
                     left.relocked or right.relocked,
                     extra={"rd_right": right.rd,
                            # the watchdog looks at the weaker speaker: both must be heard
                            "direct_path_db": min(left.rd.direct_path_db, right.rd.direct_path_db)})


class PositionFilter:
    """Smoothed position per confirmed track (the base tracker follows range and speed only).

    Each frame a track takes the placed detections inside its gate, weighted like the tracker weights them, and
    moves its position part of the way there (alpha_xy): single detections jump by tens of cm across the room.
    """

    GATE_RANGE_M, GATE_SPEED_MPS = 0.35, 0.25

    def __init__(self, acfg: AngleConfig, trail_len: int = 40):
        self.alpha = acfg.alpha_xy
        self.trail_len = trail_len
        self.xy: dict[int, tuple[float, float]] = {}
        self.trails: dict[int, list[tuple[float, float]]] = {}

    def update(self, tracks, dets: list[Detection]) -> dict[int, tuple[float, float]]:
        placed = [d for d in dets if "xy" in d.extra]
        live = {tr.id for tr in tracks}
        for k in [k for k in self.xy if k not in live]:
            del self.xy[k], self.trails[k]
        for tr in tracks:
            near = [d for d in placed if abs(d.range_m - tr.range_m) <= self.GATE_RANGE_M
                    and abs(d.velocity_mps - tr.velocity_mps) <= self.GATE_SPEED_MPS]
            if not near:
                continue
            g = [((d.range_m - tr.range_m) / self.GATE_RANGE_M) ** 2
                 + ((d.velocity_mps - tr.velocity_mps) / self.GATE_SPEED_MPS) ** 2 for d in near]
            w = np.exp(-2 * np.array(g))
            x = float(np.dot(w, [d.extra["xy"][0] for d in near]) / w.sum())
            y = float(np.dot(w, [d.extra["xy"][1] for d in near]) / w.sum())
            if tr.id in self.xy:
                x0, y0 = self.xy[tr.id]
                x, y = x0 + self.alpha * (x - x0), y0 + self.alpha * (y - y0)
            self.xy[tr.id] = (x, y)
            trail = self.trails.setdefault(tr.id, [])
            trail.append((x, y))
            del trail[:-self.trail_len]
        return dict(self.xy)


def simulate(cfg: SodarConfig, acfg: AngleConfig, targets, n_frames: int, *, latency_samples: int = 0,
             noise_std: float = 1e-3, rng: np.random.Generator | None = None) -> np.ndarray:
    """Microphone samples with both speakers playing. targets: (x, y, vx, vy, strength) at the first pulse."""
    rng = rng or np.random.default_rng(1)
    P = cfg.pri_samples
    out = np.zeros(n_frames * P)
    pos = positions(acfg)
    M = np.array(pos["mic"])
    for name, c in zip(("left", "right"), acfg.band_configs(cfg)):
        p, T = pulse(c), np.array(pos[name])
        for m in range(n_frames):
            start, t = m * P + latency_samples, m * cfg.pri_s
            _add_delayed(out, p, start + np.linalg.norm(T - M) / cfg.c * cfg.fs)
            for x, y, vx, vy, s in targets:
                q = np.array([x + vx * t, y + vy * t])
                path = np.linalg.norm(q - T) + np.linalg.norm(q - M)
                _add_delayed(out, echo_amplitude(path / 2, s) * p, start + path / cfg.c * cfg.fs)
    return out + noise_std * rng.standard_normal(len(out))

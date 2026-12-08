"""Tracking: turn flickering detections into steady targets, ideally one per person.

Confirmation. Live frames overlap heavily: each processes the last 0.43 s CPI, about 30 times a second.
An event lasting D seconds (a click, a cough, a door) shows up for D + CPI seconds, in dozens of frames, so
counting frames would confirm it. Confirmation is counted in *time* instead: the detections must span
CPI + `min_event_s` and be present in at least `confirm_ratio` of the frames.

One target per person. Head, body and legs echo separately, each at a slightly different range and speed.
Tentative tracks use a narrow gate, so noise rarely confirms. A confirmed target uses a wide gate and takes *all*
detections inside it as its own, following their average (nearest ones count most). Other tracks
inside that area, moving alike, are merged into the older target. Reflections via a wall appear further away
and still show as separate targets.

Turning round. At the turn the speed passes through zero, where the radar is blind. A confirmed target that is
not detected slows to a stop in prediction and is kept for `coast_s`. While unseen it accepts a
detection nearby at any speed, so it continues in the new direction with the same id.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .detection import Detection


@dataclass
class TrackerConfig:
    # tentative tracks
    gate_range_m: float = 0.10       # association gate, range
    gate_speed_mps: float = 0.12     # association gate, speed
    min_event_s: float = 0.5         # shortest movement reported as a target; track must last CPI + this
    confirm_ratio: float = 0.6       # ...and be detected in this share of frames over that time
    drop_after_s: float = 0.5        # delete a tentative track not detected for this long
    # confirmed targets
    body_range_m: float = 0.35       # echoes this close in range...
    body_speed_mps: float = 0.25     # ...and in speed belong to the same target
    coast_s: float = 1.5             # keep a target this long without detections
    slow_down_s: float = 0.25        # time constant of the predicted slow-down while not detected
    turn_after_s: float = 0.1        # not detected for this long: accept a new direction
    keep_ratio: float = 0.1          # drop if detected in less than this share of the last coast_s
    # smoothing (1 = take each measurement as is)
    alpha_range: float = 0.4
    alpha_speed: float = 0.3


@dataclass
class Track:
    id: int
    range_m: float
    velocity_mps: float
    born_s: float
    last_hit_s: float
    snr_db: float
    confirmed: bool = False
    history: list[tuple[float, bool]] = field(default_factory=list)   # (time, detected)
    trail: list[tuple[float, float]] = field(default_factory=list)     # (range, speed) for plotting

    def hit_ratio(self, since_s: float) -> float:
        recent = [hit for t, hit in self.history if t >= since_s]
        return sum(recent) / len(recent) if recent else 0.0


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None, cpi_s: float = 0.43, trail_len: int = 40):
        self.cfg = cfg or TrackerConfig()
        self.confirm_s = cpi_s + self.cfg.min_event_s
        self.tracks: list[Track] = []
        self.trail_len = trail_len
        self._next_id = 1               # ids are given to every tentative track, for diagnostics
        self._t_last: float | None = None
        self.events: list[str] = []      # "confirmed"/"lost"/"merged" messages from the last update

    @property
    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.confirmed]

    def _distance(self, tr: Track, range_m: float, speed: float, t_s: float) -> float | None:
        """Normalised squared distance of a measurement from a (predicted) track, or None outside its gate."""
        c = self.cfg
        gr, gv = (c.body_range_m, c.body_speed_mps) if tr.confirmed else (c.gate_range_m, c.gate_speed_mps)
        dr, dv = abs(range_m - tr.range_m) / gr, abs(speed - tr.velocity_mps) / gv
        if tr.confirmed and t_s - tr.last_hit_s > c.turn_after_s:
            dv = min(dv, 1.0)            # unseen, perhaps turning round: any speed will do
        return None if dr > 1 or dv > 1 else dr * dr + dv * dv

    def _hit(self, tr: Track, dets: list[Detection], weights: list[float], t_s: float) -> None:
        c, w = self.cfg, sum(weights)
        r = sum(k * d.range_m for k, d in zip(weights, dets)) / w
        v = sum(k * d.velocity_mps for k, d in zip(weights, dets)) / w
        tr.range_m += c.alpha_range * (r - tr.range_m)
        tr.velocity_mps += c.alpha_speed * (v - tr.velocity_mps)
        tr.last_hit_s, tr.snr_db = t_s, max(d.snr_db for d in dets)
        tr.history.append((t_s, True))

    def _associate(self, t_s: float, detections: list[Detection]) -> set[int]:
        """Give detections to tracks; returns the indices of those used."""
        used: set[int] = set()
        hit_ids: set[int] = set()

        # confirmed targets first: each detection goes to its nearest target, which averages all it gets
        mine: dict[int, list[tuple[Detection, float]]] = {}
        for j, d in enumerate(detections):
            near = [(g, tr.id) for tr in self.confirmed
                    if (g := self._distance(tr, d.range_m, d.velocity_mps, t_s)) is not None]
            if near:
                g, tid = min(near)
                mine.setdefault(tid, []).append((d, math.exp(-2 * g)))
                used.add(j)
        for tr in self.confirmed:
            if tr.id in mine:
                self._hit(tr, [d for d, _ in mine[tr.id]], [w for _, w in mine[tr.id]], t_s)
                hit_ids.add(tr.id)

        # tentative tracks: greedy nearest neighbour, one detection each
        pairs = sorted((g, tr.id, j) for tr in self.tracks if not tr.confirmed
                       for j, d in enumerate(detections) if j not in used
                       if (g := self._distance(tr, d.range_m, d.velocity_mps, t_s)) is not None)
        by_id = {tr.id: tr for tr in self.tracks}
        for _, tid, j in pairs:
            if tid not in hit_ids and j not in used:
                hit_ids.add(tid)
                used.add(j)
                self._hit(by_id[tid], [detections[j]], [1.0], t_s)

        for tr in self.tracks:
            if tr.id not in hit_ids:
                tr.history.append((t_s, False))
        return used

    def _merge(self, t_s: float) -> None:
        """Fold tracks that sit inside an older confirmed target, moving alike, into that target."""
        keep: list[Track] = []
        # confirmed before tentative, oldest first
        for tr in sorted(self.tracks, key=lambda x: (not x.confirmed, x.born_s, x.id)):
            owner = next((k for k in keep if k.confirmed
                          and self._distance(k, tr.range_m, tr.velocity_mps, t_s) is not None), None)
            if owner is None:
                keep.append(tr)
            elif tr.confirmed:
                self.events.append(f"track {tr.id} merged into {owner.id}")
        self.tracks = keep

    def update(self, t_s: float, detections: list[Detection]) -> list[Track]:
        """Feed one frame's detections at time t_s (seconds). Returns the confirmed tracks."""
        c = self.cfg
        dt = 0.0 if self._t_last is None else max(0.0, t_s - self._t_last)
        self._t_last = t_s
        self.events = []

        for tr in self.tracks:           # predict; an unseen confirmed target slows to a stop
            if tr.confirmed and t_s - tr.last_hit_s > c.turn_after_s:
                tr.velocity_mps *= math.exp(-dt / c.slow_down_s)
            tr.range_m += tr.velocity_mps * dt

        used = self._associate(t_s, detections)

        # leftovers start tentative tracks, unless they sit inside an existing gate (a second peak of the same object)
        for j, d in enumerate(detections):
            if j in used or any(self._distance(tr, d.range_m, d.velocity_mps, t_s) is not None for tr in self.tracks):
                continue
            self.tracks.append(Track(self._next_id, d.range_m, d.velocity_mps, t_s, t_s, d.snr_db,
                                     history=[(t_s, True)]))
            self._next_id += 1

        # merge before confirming, so a duplicate echo is absorbed and never announced
        self._merge(t_s)
        for tr in self.tracks:
            if (not tr.confirmed and tr.last_hit_s == t_s and t_s - tr.born_s >= self.confirm_s
                    and tr.hit_ratio(t_s - self.confirm_s) >= c.confirm_ratio):
                if any(k.confirmed and self._distance(k, tr.range_m, tr.velocity_mps, t_s) is not None
                       for k in self.tracks if k is not tr):
                    continue             # a target confirmed in this same frame covers it; merged next frame
                tr.confirmed = True
                self.events.append(f"track {tr.id} confirmed at {tr.range_m:.2f} m, {tr.velocity_mps:+.2f} m/s")

        keep = []
        window = max(self.confirm_s, c.coast_s)
        for tr in self.tracks:
            tr.history = [(t, h) for t, h in tr.history if t >= t_s - window]
            tr.trail.append((tr.range_m, tr.velocity_mps))
            del tr.trail[:-self.trail_len]
            unseen = t_s - tr.last_hit_s
            if tr.confirmed:
                # the ratio stops stray false alarms from keeping a departed target alive
                gone = unseen > c.coast_s or (tr.history[0][0] <= t_s - 0.9 * c.coast_s
                                              and tr.hit_ratio(t_s - c.coast_s) < c.keep_ratio)
                if gone:
                    self.events.append(f"track {tr.id} lost at {tr.range_m:.2f} m")
            else:
                gone = unseen > c.drop_after_s
            if not gone:
                keep.append(tr)
        self.tracks = keep
        return self.confirmed

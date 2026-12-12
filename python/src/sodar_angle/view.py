"""The room seen from above: speakers, microphone, targets with trails. Its own window, next to the base map."""

from __future__ import annotations

import time

from .config import AngleConfig
from .core import positions


class RoomView:
    def __init__(self, acfg: AngleConfig, reach_m: float, max_tracks: int = 8, fps: float = 8.0):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        self.ax = ax
        self.min_dt = 1.0 / fps          # a second window costs drawing time: redraw it less often
        self._last = 0.0
        pos = positions(acfg)
        for name in ("left", "right"):
            ax.plot(*pos[name], "s", color="k", ms=10)
            ax.annotate(f"{name}\nspeaker", pos[name], xytext=(0, -24), textcoords="offset points", ha="center",
                        fontsize=8)
        ax.plot(*pos["mic"], "^", color="tab:blue", ms=9)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-0.3, reach_m + 0.1)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("across (m), + = towards the right speaker")
        ax.set_ylabel("forward (m)")
        self.title = ax.set_title("room, seen from above (experimental)")
        (self.raw,) = ax.plot([], [], "x", color="0.5", ms=5)
        (self.marks,) = ax.plot([], [], "o", color="red", ms=11)
        self.trails = [ax.plot([], [], "-", color="red", lw=1, alpha=0.6)[0] for _ in range(max_tracks)]
        self.labels = [ax.text(0, 0, "", color="red", fontsize=10, fontweight="bold") for _ in range(max_tracks)]

    def show_window(self) -> None:
        self.fig.canvas.manager.set_window_title("SODAR angle add-on: room")
        self.fig.show()

    def update(self, dets, xy: dict, trails: dict, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and now - self._last < self.min_dt:
            return
        self._last = now
        if not self.plt.fignum_exists(self.fig.number):
            return                       # its window was closed; the radar goes on
        placed = [d.extra["xy"] for d in dets if "xy" in d.extra]
        self.raw.set_data([p[0] for p in placed], [p[1] for p in placed])
        ids = list(xy)[: len(self.trails)]
        self.marks.set_data([xy[i][0] for i in ids], [xy[i][1] for i in ids])
        for k, (ln, tx) in enumerate(zip(self.trails, self.labels)):
            if k < len(ids):
                i = ids[k]
                ln.set_data([p[0] for p in trails[i]], [p[1] for p in trails[i]])
                tx.set_position((xy[i][0] + 0.06, xy[i][1] + 0.04))
                tx.set_text(str(i))
            else:
                ln.set_data([], [])
                tx.set_text("")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def save(self, path) -> None:
        self.fig.savefig(path, dpi=110)

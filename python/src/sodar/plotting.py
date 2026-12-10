"""Range-Doppler map and range profile plots."""

from __future__ import annotations

import numpy as np

from .config import SodarConfig
from .detection import Detection
from .processing import RangeDoppler


class SodarView:
    """Two panels: range-Doppler map (with detections) and the mean range profile. Call update() per frame.

    The colour scale is fixed (dB above the map's median, i.e. above the noise floor) and the range
    profile is relative to the direct path, so the picture does not flicker when the strongest echo
    changes from frame to frame. Only the changing artists are redrawn (blitting) when the backend allows it.
    """

    def __init__(self, cfg: SodarConfig, dynamic_range_db: float = 40.0, blit: bool = True):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.cfg = cfg
        self.dr = dynamic_range_db
        self.fig, (self.ax_rd, self.ax_rp) = plt.subplots(
            2, 1, figsize=(9, 7), gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True
        )
        self.blit = blit and getattr(self.fig.canvas, "supports_blit", False)
        self.img = None
        self.marks = None
        self.raw = None
        self.trails = []
        self.labels = []
        self.max_tracks = 8
        self.line = None
        self.title = None
        self._bg = None
        self.stop = False        # set on Ctrl+C or when the window closes
        self.fig.canvas.mpl_connect("close_event", lambda _e: setattr(self, "stop", True))

    def _first_draw(self, r, v, db, profile) -> None:
        self.img = self.ax_rd.imshow(
            db, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=self.dr,
            extent=(r[0], r[-1], v[0], v[-1]), interpolation="nearest", animated=self.blit,
        )
        self.fig.colorbar(self.img, ax=self.ax_rd, label="dB above noise floor")
        self.ax_rd.set_xlabel("range (m)")
        self.ax_rd.set_ylabel("speed (m/s), + = moving away")
        self.ax_rd.axhline(0, color="w", lw=0.5, alpha=0.4)
        (self.raw,) = self.ax_rd.plot([], [], "x", color="w", ms=6, mew=1, alpha=0.6, animated=self.blit)
        (self.marks,) = self.ax_rd.plot([], [], "o", mfc="none", mec="red", ms=12, mew=2, animated=self.blit)
        for _ in range(self.max_tracks):
            (ln,) = self.ax_rd.plot([], [], "-", color="red", lw=1, alpha=0.7, animated=self.blit)
            tx = self.ax_rd.text(0, 0, "", color="red", fontsize=10, fontweight="bold", animated=self.blit)
            self.trails.append(ln)
            self.labels.append(tx)
        (self.line,) = self.ax_rp.plot(r, profile, animated=self.blit)
        self.ax_rp.set_xlim(r[0], r[-1])
        self.ax_rp.set_ylim(-70, 3)
        self.ax_rp.set_xlabel("range (m)")
        self.ax_rp.set_ylabel("echo vs direct path (dB)")
        self.ax_rp.grid(True, alpha=0.3)
        self.title = self.ax_rd.set_title(" ", animated=self.blit)
        if self.blit:
            self.fig.canvas.draw()
            self._bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
            self.fig.canvas.mpl_connect("resize_event", self._on_resize)

    def _on_stop(self, _event=None) -> None:
        self.stop = True
        self.stop_button.label.set_text("Stopped")
        self.fig.canvas.draw_idle()

    def _on_resize(self, _event) -> None:
        self._bg = None

    def _artists(self):
        return [self.img, self.raw, self.marks, *self.trails, *self.labels, self.title]

    def update(self, rd: RangeDoppler, dets: list[Detection], title: str = "", tracks=None) -> None:
        """Draw one frame (see _draw). Does nothing once the window has been closed, even mid-draw."""
        if self.stop:
            return
        try:
            self._draw(rd, dets, title, tracks)
        except Exception:
            if not (self.stop or not self.plt.fignum_exists(self.fig.number)):
                raise

    def _draw(self, rd: RangeDoppler, dets: list[Detection], title: str = "", tracks=None) -> None:
        """Show the map. Without `tracks`, detections are circled. With `tracks` (confirmed tracks from
        tracking.Tracker), raw detections are small crosses and only the tracks are circled, with id and trail."""
        keep = rd.range_m <= self.cfg.max_range_m
        r = rd.range_m[keep]
        p = rd.power[:, keep]
        db = np.clip(10 * np.log10(p / (np.median(p) + 1e-30) + 1e-30), 0, self.dr)
        mean_prof = np.abs(rd.profiles[:, keep]).mean(axis=0)
        profile = 20 * np.log10(mean_prof / (mean_prof[0] + 1e-30) + 1e-12)

        if self.img is None:
            self._first_draw(r, rd.velocity_mps, db, profile)
        self.img.set_data(db)
        self.line.set_ydata(profile)
        if tracks is None:
            self.raw.set_data([], [])
            self.marks.set_data([d.range_m for d in dets], [d.velocity_mps for d in dets])
            shown = []
        else:
            self.raw.set_data([d.range_m for d in dets], [d.velocity_mps for d in dets])
            shown = list(tracks)[: self.max_tracks]
            self.marks.set_data([t.range_m for t in shown], [t.velocity_mps for t in shown])
        for i, (ln, tx) in enumerate(zip(self.trails, self.labels)):
            if i < len(shown):
                tr = shown[i]
                ln.set_data([p[0] for p in tr.trail], [p[1] for p in tr.trail])
                tx.set_position((tr.range_m + 0.04, tr.velocity_mps + 0.03))
                tx.set_text(f"{tr.id}: {tr.range_m:.2f} m")
            else:
                ln.set_data([], [])
                tx.set_text("")
        self.title.set_text(title or f"{len(dets)} detection(s)")

        if not self.blit:
            self.fig.canvas.draw_idle()
            return
        canvas = self.fig.canvas
        if self._bg is None:
            canvas.draw()       # animated artists are left out of a normal draw
            self._bg = canvas.copy_from_bbox(self.fig.bbox)
        canvas.restore_region(self._bg)
        for a in self._artists():
            self.ax_rd.draw_artist(a)
        self.ax_rp.draw_artist(self.line)
        canvas.blit(self.fig.bbox)

    def save(self, path: str) -> None:
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if getattr(self, "stop_button", None) is not None:
            self.stop_button.ax.set_visible(False)       # a button in a saved picture would be confusing
        for a in [*self._artists(), self.line]:
            if a is not None:
                a.set_animated(False)
        self.fig.savefig(path, dpi=120)

    def pause(self, seconds: float = 0.001) -> bool:
        """Let the GUI process events; returns False once the window has been closed."""
        if self.stop or not self.plt.fignum_exists(self.fig.number):
            return False
        self.fig.canvas.flush_events() if self.blit else self.plt.pause(seconds)
        return not self.stop and self.plt.fignum_exists(self.fig.number)

    def show_window(self) -> None:
        """Open the window, with a Stop button that ends the run like Ctrl+C (recordings are closed properly)."""
        from matplotlib.widgets import Button

        self.fig.get_layout_engine().set(rect=(0, 0, 1, 0.95))     # a strip at the top for the button
        ax = self.fig.add_axes((0.88, 0.955, 0.11, 0.037))
        # same colour on hover: a hover redraw would otherwise flash the blitted picture
        self.stop_button = Button(ax, "Stop", color="#f2d0cc", hovercolor="#f2d0cc")
        self.stop_button.label.set_fontweight("bold")
        self.stop_button.on_clicked(self._on_stop)
        self.plt.show(block=False)
        self.plt.pause(0.05)

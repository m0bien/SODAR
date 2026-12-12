"""Command line: python -m sodar_angle {info,live,replay}."""

from __future__ import annotations

import argparse
import contextlib
import csv
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from sodar.cli import add_live_options, add_radar_options, config_from_args, ctrl_c_stops, run_live

from .config import AngleConfig
from .core import AngleProcessor, PositionFilter, transmit_frame

ADDON = "sodar_angle"


def _angle_config(args) -> AngleConfig:
    changes = {k: getattr(args, k) for k in ("spacing_m", "mic_offset_m", "right_gain")
               if getattr(args, k, None) is not None}
    return AngleConfig(**changes).validate()


def _save_paths(path: str) -> tuple[str, str]:
    p = Path(path)
    return str(p), str(p.with_name(p.stem + "_room" + p.suffix))


def recorded_angle_config(meta: dict) -> AngleConfig:
    """The add-on's settings stored with a recording. Also reads recordings from before the add-on was split
    out of the base radar (their radar settings held speakers=2 and the geometry)."""
    if meta.get("addon") == ADDON:
        return AngleConfig(**meta["angle"])
    old = meta.get("config", {})
    if old.get("speakers") == 2:
        return AngleConfig(spacing_m=old["speaker_spacing_m"], mic_offset_m=old["mic_offset_m"],
                           right_gain=old.get("right_gain", 2.0))
    raise ValueError("not recorded with the angle add-on (python -m sodar_angle live --record)")


def cmd_info(args) -> None:
    cfg, acfg = config_from_args(args), _angle_config(args)
    print(cfg.summary())
    print(acfg.summary(cfg))


def cmd_live(args) -> None:
    from sodar.plotting import SodarView

    from .view import RoomView

    cfg, acfg = config_from_args(args), _angle_config(args)
    try:
        acfg.band_configs(cfg)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    print(cfg.summary())
    print(acfg.summary(cfg))
    print("\nExperimental: the across position is not calibrated yet.")
    print("Close the radar window, press its Stop button or Ctrl+C to stop.")
    view = SodarView(cfg)
    room = RoomView(acfg, cfg.max_range_m)
    room.show_window()
    view.show_window()
    pf = PositionFilter(acfg)

    def on_frame(t, frame, tracks):
        xy = pf.update(tracks, frame.detections)
        room.update(frame.detections, xy, pf.trails)

    with ctrl_c_stops(view):
        run_live(args, cfg, view, proc=AngleProcessor(cfg, acfg), transmit=transmit_frame(cfg, acfg),
                 on_frame=on_frame, meta={"addon": ADDON, "angle": asdict(acfg)},
                 replay_cmd=f"python -m {ADDON} replay")
    if args.save:
        main_png, room_png = _save_paths(args.save)
        view.save(main_png)
        room.save(room_png)
        print(f"saved {main_png} and {room_png}")


def cmd_replay(args) -> None:
    from sodar.recording import apply_settings, load, replay_frames
    from sodar.tracking import Tracker, TrackerConfig

    try:
        x, cfg, meta = load(args.file)
        cfg, tcfg = apply_settings(cfg, TrackerConfig(), args.set)
        acfg = recorded_angle_config(meta)
        # the geometry can be corrected after the fact; what the speakers played cannot
        acfg = replace(acfg, **{k: getattr(args, k) for k in ("spacing_m", "mic_offset_m")
                                if getattr(args, k) is not None}).validate()
        mic = x[:, meta["channel"]]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"error: {e}")
    print(f"{args.file}: {len(x) / cfg.fs:.1f} s, recorded {meta['started']}")
    print(acfg.summary(cfg))

    room = None
    if not args.fast:
        from .view import RoomView
        room = RoomView(acfg, cfg.max_range_m, fps=15)
        room.show_window()
    tracker, pf = Tracker(tcfg, cpi_s=cfg.cpi_s), PositionFilter(acfg)
    rows, n, placed, start = [], 0, 0, None
    frame = None
    with ctrl_c_stops(room) if room else contextlib.nullcontext():
        for frame in replay_frames(cfg, mic, AngleProcessor(cfg, acfg)):
            t = frame.end_sample / cfg.fs
            tracks = tracker.update(t, frame.detections)
            xy = pf.update(tracks, frame.detections)
            n += 1
            placed += any("xy" in d.extra for d in frame.detections)
            for tr in tracks:
                p = xy.get(tr.id)
                rows.append((f"{t:.3f}", tr.id, f"{tr.range_m:.4f}", f"{tr.velocity_mps:.4f}",
                             "" if p is None else f"{p[0]:.4f}", "" if p is None else f"{p[1]:.4f}"))
            if args.verbose:
                for e in tracker.events:
                    print(f"[{t:7.2f} s] {e}")
            if room is None:
                continue
            if getattr(room, "stop", False) or not room.plt.fignum_exists(room.fig.number):
                break
            now = time.perf_counter()
            start = now - t / args.speed if start is None else start
            room.update(frame.detections, xy, pf.trails)
            room.plt.pause(max(0.001, min(start + t / args.speed - time.perf_counter(), 0.5)))
    if not n:
        raise SystemExit("error: the recording is too short to process")
    print(f"{n} frames, both speakers' echoes paired in {100 * placed / n:.0f}% of them")
    if args.tracks:
        Path(args.tracks).parent.mkdir(parents=True, exist_ok=True)
        with open(args.tracks, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(("time_s", "id", "range_m", "speed_mps", "x_m", "y_m"))
            w.writerows(rows)
        print(f"saved {len(rows)} track points to {args.tracks}")
    if args.save and frame is not None:
        if room is None:
            from .view import RoomView
            room = RoomView(acfg, cfg.max_range_m)
            room.update(frame.detections, pf.xy, pf.trails, force=True)
        room.save(args.save)
        print(f"saved {args.save}")


def _angle_options(sp) -> None:
    g = sp.add_argument_group("two-speaker geometry (measure once with a tape)")
    g.add_argument("--spacing", dest="spacing_m", type=float, help="distance between the speakers (m), default 0.52")
    g.add_argument("--mic-offset", dest="mic_offset_m", type=float,
                   help="mic distance behind the middle of the line between the speakers (m), default 0.08")
    g.add_argument("--right-gain", dest="right_gain", type=float, help="right speaker's level vs the left, default 2")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="sodar_angle",
                                description="SODAR add-on: position across the room with two speakers (experimental).")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("info", help="show the settings")
    add_radar_options(sp)
    _angle_options(sp)
    sp.set_defaults(fn=cmd_info)

    sp = sub.add_parser("live", help="run with both speakers and the microphone")
    add_radar_options(sp)
    add_live_options(sp)
    _angle_options(sp)
    sp.set_defaults(fn=cmd_live)

    sp = sub.add_parser("replay", help="replay a recording made with this add-on")
    sp.add_argument("file")
    _angle_options(sp)
    sp.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="change a detection or tracker setting of the base radar; repeatable")
    sp.add_argument("--fast", action="store_true", help="no window; process as fast as possible")
    sp.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    sp.add_argument("--tracks", metavar="FILE", help="save the targets over time (with x, y) to this CSV")
    sp.add_argument("-v", "--verbose", action="count", default=0, help="print track events")
    sp.add_argument("--save", help="save the room picture to this PNG")
    sp.set_defaults(fn=cmd_replay)

    args = p.parse_args(argv)
    if getattr(args, "speed", 1.0) <= 0:
        p.error("--speed must be above 0")
    args.fn(args)

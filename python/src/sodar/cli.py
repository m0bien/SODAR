"""Command line: python -m sodar {info,devices,simulate,live,capture,replay}."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import signal
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from .config import WAVEFORMS, SodarConfig
from .detection import detect
from .processing import range_doppler
from .simulate import Target, simulate_rx
from .waveforms import frames_to_transmit

WEAK_DIRECT_PATH_DB = 8.0   # below this the direct path is not reliably found (normally 14-19 dB)


def config_from_args(args) -> SodarConfig:
    changes = {k: getattr(args, k) for k in ("waveform", "f_start", "f_stop", "pulse_s", "pri_samples",
                                              "n_pulses", "temperature_c", "direct_path_m", "amplitude")
               if getattr(args, k, None) is not None}
    return SodarConfig(**changes).validate()


_config = config_from_args


def _device(text):
    if text is None:
        return None
    parts = [int(p) if p.strip().isdigit() else p for p in text.split(",")]
    return parts[0] if len(parts) == 1 else tuple(parts)


def _target(text: str) -> Target:
    vals = [float(v) for v in text.split(",")]
    return Target(*vals)


def _print_dets(dets) -> None:
    if not dets:
        print("  no detections")
    for d in dets:
        print(f"  range {d.range_m:6.3f} m   speed {d.velocity_mps:+6.3f} m/s   SNR {d.snr_db:5.1f} dB")


def cmd_info(args) -> None:
    print(_config(args).summary())


def cmd_devices(args) -> None:
    from .audio import list_devices
    print(list_devices())


def cmd_simulate(args) -> None:
    cfg = _config(args)
    targets = [_target(t) for t in args.target] or [Target(1.0, 0.2), Target(1.4, -0.3, 2.0)]
    clutter = [_target(t) for t in args.clutter] if args.clutter else [Target(0.6, 0, 3), Target(1.8, 0, 5)]
    rx = simulate_rx(cfg, targets, frames_to_transmit(cfg, args.warmup), clutter=clutter,
                     latency_samples=args.latency, noise_std=args.noise)
    rd = range_doppler(cfg, rx, skip_pulses=args.warmup)
    dets = detect(cfg, rd)
    t_mid = (args.warmup + cfg.n_pulses / 2) * cfg.pri_s
    print("simulated targets (range at mid-CPI):")
    for t in targets:
        print(f"  range {t.range_at(t_mid):6.3f} m   speed {t.velocity_mps:+6.3f} m/s")
    print(f"latency recovered: {rd.direct_path_bin} (mod PRI), expected "
          f"{round(args.latency + cfg.direct_path_m / cfg.c * cfg.fs) % cfg.pri_samples}")
    print("detections:")
    _print_dets(dets)
    if args.save or args.show:
        from .plotting import SodarView
        view = SodarView(cfg, blit=False)
        view.update(rd, dets, f"simulation, {cfg.waveform}")
        if args.save:
            view.save(args.save)
            print(f"saved {args.save}")
        if args.show:
            view.plt.show()


def _live_blocking(args, cfg, view) -> None:
    from .audio import record_cpi

    n = 0
    while args.frames == 0 or n < args.frames:
        t0 = time.perf_counter()
        rx = record_cpi(cfg, warmup=args.warmup, device=_device(args.device), api=args.api)
        rd = range_doppler(cfg, rx, skip_pulses=args.warmup)
        dets = detect(cfg, rd)
        view.update(rd, dets, f"CPI {n}: {len(dets)} detection(s), direct path {rd.direct_path_db:.0f} dB, "
                              f"{time.perf_counter() - t0:.2f} s")
        if args.verbose:
            print(f"CPI {n}:")
            _print_dets(dets)
        n += 1
        if not view.pause():
            break


def lost_signal_message(db: float, speaker: str, exclusive: bool) -> str:
    """Why the mic may not be hearing the chirps, most likely cause first."""
    from .audio import is_headphones

    msg = f"direct path lost ({db:.0f} dB): the mic cannot hear the chirps from '{speaker}'. "
    if is_headphones(speaker):
        return msg + "These are headphones; disconnect them or choose a loudspeaker with --device (see: sodar devices)."
    if not exclusive:
        return msg + ("Check the volume. Windows may also be filtering the mic on this audio path: turn off "
                      "'Audio enhancements' for the microphone in Sound settings.")
    return msg + "Check that the speaker volume is up and neither the speaker nor the mic is muted."


def run_live(args, cfg, view, proc=None, transmit=None, on_frame=None, meta=None,
             replay_cmd: str = "python -m sodar replay") -> None:
    """The streaming live loop. Add-ons pass their own processor (push/latest), transmit PRI (see AudioStreamer),
    on_frame(t, frame, tracks) called every frame, and meta stored with a recording."""
    from .stream import AudioStreamer, LiveProcessor
    from .tracking import Tracker

    proc = LiveProcessor(cfg) if proc is None else proc
    tracker = Tracker(cpi_s=cfg.cpi_s)
    n, fps, t_last = 0, 0.0, time.perf_counter()
    weak_since, next_warning = None, 0.0
    if args.record is None:
        rec_ctx = contextlib.nullcontext()
    else:
        from .recording import Recorder, default_path
        try:
            rec_ctx = Recorder(args.record or default_path(), cfg, note=args.note, keep_speech=args.keep_speech)
        except FileExistsError as e:
            raise SystemExit(f"error: {e}")
        rec_ctx.meta.update(meta or {})
    with rec_ctx as rec, AudioStreamer(cfg, proc, device=_device(args.device), api=args.api, recorder=rec,
                                       transmit=transmit) as audio:
        print(f"audio: {audio.description}")
        if audio.warning:
            print(f"WARNING: {audio.warning}")
        if rec is not None:
            rec.meta["audio"] = audio.description
            print(f"recording to {rec.path}")
        while args.frames == 0 or n < args.frames:
            frame = proc.latest()
            if frame is None:
                if not view.pause(0.005):
                    break
                time.sleep(0.003)
                continue
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-3) if n else 0.0
            t_last = now
            rd, dets = frame.rd, frame.detections
            t = frame.end_sample / cfg.fs
            tracks = tracker.update(t, dets)
            if on_frame is not None:
                on_frame(t, frame, tracks)
            dp_db = frame.direct_path_db
            # watchdog: without a clear direct path there is no range zero and the map is meaningless
            weak_since = (weak_since if weak_since is not None else t) if dp_db < WEAK_DIRECT_PATH_DB else None
            lost = weak_since is not None and t - weak_since > 1.0
            if lost and t >= next_warning:
                print(f"[{t:7.2f} s] WARNING: {lost_signal_message(dp_db, audio.speaker, audio.exclusive)}")
                next_warning = t + 30.0
            title = (f"{len(tracks)} target(s)   {fps:4.1f} fps   direct path {dp_db:.0f} dB   "
                     f"dropouts {audio.dropouts}")
            if rec is not None:
                title += f"   REC {rec.seconds:.0f} s" if rec.error is None else "   RECORDING FAILED"
                rec.meta["dropouts"] = audio.dropouts
            if lost:
                title = f"NO DIRECT PATH: mic not hearing the speaker   ({dp_db:.0f} dB)"
            view.update(rd, dets, title, tracks=None if args.no_tracking else tracks)
            if args.verbose:
                for e in tracker.events:
                    print(f"[{t:7.2f} s] {e}")
                if args.verbose > 1:
                    for d in dets:
                        print(f"[{t:7.2f} s]   detection {d.range_m:6.3f} m {d.velocity_mps:+6.3f} m/s {d.snr_db:5.1f} dB")
            n += 1
            if not view.pause():
                break
    print(f"{n} frames, about {fps:.1f} fps, {audio.dropouts} audio dropouts, {getattr(proc, 'relocks', 0)} range-zero relocks, "
          f"{tracker._next_id - 1} tracks started")
    if rec is not None:
        if rec.error is not None:
            print(f"WARNING: recording stopped after {rec.seconds:.1f} s: {rec.error}")
        elif rec.frames:
            print(f"recorded {rec.seconds:.1f} s. Replay it with:\n  {replay_cmd} \"{rec.path}\"")


_live_stream = run_live


@contextlib.contextmanager
def ctrl_c_stops(view):
    """Ctrl+C ends the loop between frames. A KeyboardInterrupt inside a Tk redraw surfaces as a TclError."""
    old = signal.signal(signal.SIGINT, lambda *_: setattr(view, "stop", True))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)


_ctrl_c_stops = ctrl_c_stops


def cmd_live(args) -> None:
    from .plotting import SodarView

    if args.record is not None and args.blocking:
        raise SystemExit("error: --record does not work with --blocking")
    cfg = _config(args)
    print(cfg.summary())
    print("\nClose the plot window or press Ctrl+C to stop.")
    view = SodarView(cfg, blit=not args.blocking)
    view.show_window()
    with _ctrl_c_stops(view):
        (_live_blocking if args.blocking else _live_stream)(args, cfg, view)
    if args.save:
        view.save(args.save)
        print(f"saved {args.save}")


def cmd_capture(args) -> None:
    from .audio import record_cpi
    cfg = _config(args)
    rx = record_cpi(cfg, warmup=args.warmup, device=_device(args.device), api=args.api)
    np.savez_compressed(args.out, rx=rx, warmup=args.warmup, config=json.dumps(asdict(cfg)))
    print(f"saved {len(rx)} samples to {args.out}; peak {20*np.log10(np.abs(rx).max()+1e-12):.1f} dBFS")


def _replay_recording(args) -> None:
    from .recording import apply_settings, load, replay_frames
    from .tracking import Tracker, TrackerConfig

    try:
        x, cfg, meta = load(args.file)
        cfg, tcfg = apply_settings(cfg, TrackerConfig(), args.set)
        mic = x[:, meta["channel"] if args.channel is None else args.channel]
    except (OSError, ValueError, IndexError) as e:
        raise SystemExit(f"error: {e}")
    if meta.get("addon"):
        raise SystemExit(f"error: {args.file} was recorded with the {meta['addon']} add-on; replay it with:\n"
                         f"  python -m {meta['addon']} replay \"{args.file}\"")
    print(f"{args.file}: {len(x) / cfg.fs:.1f} s, {x.shape[1]} channel(s), recorded {meta['started']}"
          + (f", \"{meta['note']}\"" if meta.get("note") else ""))
    if args.set:
        print("changed: " + ", ".join(args.set))

    view = None
    if not args.fast:
        from .plotting import SodarView
        view = SodarView(cfg)
        view.show_window()
    tracker = Tracker(tcfg, cpi_s=cfg.cpi_s)
    n = n_dets = shown = most = 0
    ids, db, rows = set(), [], []
    frame = tracks = None
    start = None
    with _ctrl_c_stops(view) if view else contextlib.nullcontext():
        for frame in replay_frames(cfg, mic):
            t = frame.end_sample / cfg.fs
            tracks = tracker.update(t, frame.detections)
            n += 1
            n_dets += len(frame.detections)
            shown += bool(tracks)
            most = max(most, len(tracks))
            ids |= {tr.id for tr in tracks}
            db.append(frame.rd.direct_path_db)
            rows += [(f"{t:.3f}", tr.id, f"{tr.range_m:.4f}", f"{tr.velocity_mps:.4f}", f"{tr.snr_db:.1f}",
                      int(tr.last_hit_s == t)) for tr in tracks]
            if args.verbose:
                for e in tracker.events:
                    print(f"[{t:7.2f} s] {e}")
            if view is None:
                continue
            now = time.perf_counter()
            start = now - t / args.speed if start is None else start
            ahead = start + t / args.speed - now
            if ahead > -0.05:            # otherwise drawing is too slow: skip this picture, not the processing
                view.update(frame.rd, frame.detections,
                            f"REPLAY {t:.1f} / {len(x) / cfg.fs:.1f} s   {len(tracks)} target(s)   "
                            f"direct path {frame.rd.direct_path_db:.0f} dB", tracks=tracks)
            if not view.pause():
                break
            time.sleep(max(0.0, min(ahead, 0.5)))
    if not n:
        raise SystemExit("error: the recording is too short to process")
    print(f"{n} frames: {n_dets / n:.2f} detections per frame, target shown in {100 * shown / n:.0f}% of frames, "
          f"{len(ids)} target id(s), at most {most} at once, direct path {np.median(db):.0f} dB")
    if args.tracks:
        Path(args.tracks).parent.mkdir(parents=True, exist_ok=True)
        with open(args.tracks, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(("time_s", "id", "range_m", "speed_mps", "snr_db", "detected"))
            w.writerows(rows)
        print(f"saved {len(rows)} track points to {args.tracks}")
    if args.save:
        if view is None or view.stop:
            from .plotting import SodarView
            view = SodarView(cfg, blit=False)
            view.update(frame.rd, frame.detections, f"replay, {n} frames", tracks=tracks)
        view.save(args.save)
        print(f"saved {args.save}")


def cmd_replay(args) -> None:
    if not args.file.lower().endswith(".npz"):
        return _replay_recording(args)
    data = np.load(args.file)
    stored = json.loads(str(data["config"]))
    names = {f.name for f in fields(SodarConfig)}
    cfg = SodarConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in stored.items() if k in names})
    rd = range_doppler(cfg, data["rx"], skip_pulses=int(data["warmup"]))
    dets = detect(cfg, rd)
    print(f"direct path at bin {rd.direct_path_bin}, {rd.direct_path_db:.1f} dB above median")
    _print_dets(dets)
    if args.save or args.show:
        from .plotting import SodarView
        view = SodarView(cfg, blit=False)
        view.update(rd, dets, f"replay {args.file}")
        if args.save:
            view.save(args.save)
        if args.show:
            view.plt.show()


def add_radar_options(sp) -> None:
    g = sp.add_argument_group("radar settings (defaults: python -m sodar info)")
    g.add_argument("--waveform", choices=WAVEFORMS)
    g.add_argument("--f-start", dest="f_start", type=float, help="Hz")
    g.add_argument("--f-stop", dest="f_stop", type=float, help="Hz")
    g.add_argument("--pulse", dest="pulse_s", type=float, help="pulse length in seconds")
    g.add_argument("--pri", dest="pri_samples", type=int, help="PRI in samples")
    g.add_argument("--pulses", dest="n_pulses", type=int, help="pulses per CPI")
    g.add_argument("--temperature", dest="temperature_c", type=float, help="deg C")
    g.add_argument("--mic-distance", dest="direct_path_m", type=float, help="speaker-to-mic distance (m)")
    g.add_argument("--amplitude", type=float, help="playback level, 0-1")
    sp.add_argument("--warmup", type=int, default=16, help="PRIs played before each CPI (covers device latency)")


def add_live_options(sp) -> None:
    """Options of the streaming live loop (run_live)."""
    sp.add_argument("--device", help="input,output device (index or name); default: the API's default devices")
    sp.add_argument("--api", choices=("wasapi", "mme"), default="wasapi",
                    help="audio path: wasapi = exclusive mode, bypasses Windows voice processing (default); mme = shared")
    sp.add_argument("--frames", type=int, default=0, help="stop after this many display frames (0 = until closed)")
    sp.add_argument("--save", help="save the last plot to this PNG")
    sp.add_argument("--record", nargs="?", const="", metavar="FILE",
                    help="save the session for replay; without FILE: recordings/sodar_DATE_TIME.wav in the project")
    sp.add_argument("--note", default="", help="text stored with the recording")
    sp.add_argument("--keep-speech", action="store_true",
                    help="record the full sound; normally everything well below the chirps (speech) is filtered out")
    sp.add_argument("-v", "--verbose", action="count", default=0,
                    help="print track events (confirmed/lost); -vv also prints every detection")
    sp.add_argument("--no-tracking", action="store_true", help="circle every detection instead of confirmed tracks")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="sodar", description="Sound radar with a PC speaker and microphone.")
    sub = p.add_subparsers(dest="cmd", required=True)

    radar_opts = add_radar_options

    sp = sub.add_parser("info", help="show the radar settings and what they give")
    radar_opts(sp); sp.set_defaults(fn=cmd_info)

    sp = sub.add_parser("devices", help="list audio devices")
    sp.set_defaults(fn=cmd_devices)

    sp = sub.add_parser("simulate", help="run the processing on a simulated scene")
    radar_opts(sp)
    sp.add_argument("--target", action="append", default=[], metavar="R,V[,S]",
                    help="moving target: range m, speed m/s (+ away), strength; repeatable")
    sp.add_argument("--clutter", action="append", default=[], metavar="R,0[,S]", help="static object; repeatable")
    sp.add_argument("--latency", type=int, default=2500, help="simulated device latency in samples")
    sp.add_argument("--noise", type=float, default=1e-3, help="noise standard deviation")
    sp.add_argument("--save", help="save the plot to this PNG")
    sp.add_argument("--show", action="store_true", help="open the plot window")
    sp.set_defaults(fn=cmd_simulate)

    sp = sub.add_parser("live", help="run with the speaker and microphone")
    radar_opts(sp)
    add_live_options(sp)
    sp.add_argument("--blocking", action="store_true", help="old mode: play and process one CPI at a time")
    sp.set_defaults(fn=cmd_live)

    sp = sub.add_parser("capture", help="record one CPI to a .npz file for later replay")
    radar_opts(sp)
    sp.add_argument("out")
    sp.add_argument("--device")
    sp.add_argument("--api", choices=("wasapi", "mme"), default="wasapi")
    sp.set_defaults(fn=cmd_capture)

    sp = sub.add_parser("replay", help="replay a recording (.wav), or process one captured CPI (.npz)")
    sp.add_argument("file")
    sp.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="change a detection or tracker setting, e.g. cfar_pfa=1e-8 or coast_s=2; repeatable")
    sp.add_argument("--fast", action="store_true", help="no window; process as fast as possible")
    sp.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    sp.add_argument("--channel", type=int, help="microphone channel to use (0 or 1)")
    sp.add_argument("--tracks", metavar="FILE", help="save the targets over time to this CSV")
    sp.add_argument("-v", "--verbose", action="count", default=0, help="print track events")
    sp.add_argument("--save")
    sp.add_argument("--show", action="store_true")
    sp.set_defaults(fn=cmd_replay)

    args = p.parse_args(argv)
    if getattr(args, "speed", 1.0) <= 0:
        p.error("--speed must be above 0")
    args.fn(args)

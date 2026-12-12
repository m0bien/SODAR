"""Record a live session to disk and replay it through the same processing.

A recording is two files: NAME.wav (24-bit, every microphone channel) and NAME.json (radar settings, devices,
note). The WAV opens in any audio program, or in MATLAB with audioread.

Privacy: a microphone also hears speech. By default everything below 3/4 of the lowest chirp frequency (6 kHz
with the default chirp) is filtered out before saving, which leaves speech unintelligible and the radar band intact.

Replay uses a fixed frame step, so the same file and settings always give the same result.
"""

from __future__ import annotations

import json
import queue
import threading
import wave
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.signal import butter, sosfilt

from .config import SodarConfig
from .stream import Frame, LiveProcessor
from .tracking import TrackerConfig

FORMAT = 1
STEP_PULSES = 2          # replay: one frame every 2 PRIs (37.5 per second), close to the live display

# settings that describe the received side, so they can be changed after recording
REPLAY_FIELDS = ("n_pulses", "temperature_c", "direct_path_m", "cfar_guard", "cfar_train", "cfar_pfa",
                 "min_range_m", "min_speed_bins", "weak_echo_db")


def default_path(now: datetime | None = None) -> Path:
    """recordings/sodar_DATE_TIME.wav in the project folder (or the current folder if installed elsewhere)."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").exists():
        root = Path.cwd()
    return root / "recordings" / f"sodar_{(now or datetime.now()):%Y%m%d_%H%M%S}.wav"


def _to_int24(x: np.ndarray) -> bytes:
    i = np.round(np.clip(x, -1.0, 1.0) * 8388607).astype("<i4")
    return i.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


class Recorder:
    """Writes microphone blocks to disk from its own thread, so the audio callback never waits. Context manager."""

    def __init__(self, path, cfg: SodarConfig, note: str = "", keep_speech: bool = False):
        self.path = Path(path).with_suffix(".wav")
        self.json_path = self.path.with_suffix(".json")
        for p in (self.path, self.json_path):
            if p.exists():
                raise FileExistsError(f"{p} already exists; choose another name")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.frames = 0
        self.error: Exception | None = None
        self._cut = None if keep_speech else 0.75 * min(cfg.f_start, cfg.f_stop)
        self.meta = dict(format=FORMAT, started=datetime.now().isoformat(timespec="seconds"), note=note,
                         config=asdict(cfg), highpass_hz=self._cut, channel=0)
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def seconds(self) -> float:
        return self.frames / self.cfg.fs

    def push(self, block: np.ndarray) -> None:
        """Called from the audio thread with (samples, channels)."""
        if self.error is None:
            self._q.put(np.array(block, dtype=np.float32))

    def _run(self) -> None:
        wav, sos, state = None, None, None
        try:
            while (x := self._q.get()) is not None:
                if wav is None:
                    wav = wave.open(str(self.path), "wb")
                    wav.setnchannels(x.shape[1])
                    wav.setsampwidth(3)
                    wav.setframerate(self.cfg.fs)
                    if self._cut:
                        sos = butter(8, self._cut, "highpass", fs=self.cfg.fs, output="sos")
                        state = np.zeros((len(sos), 2, x.shape[1]))
                if sos is not None:
                    x, state = sosfilt(sos, x, axis=0, zi=state)
                wav.writeframes(_to_int24(x))       # also keeps the header valid if the program crashes
                self.frames += len(x)
        except Exception as e:
            self.error = e
        finally:
            if wav is not None:
                wav.close()

    def _write_json(self) -> None:
        self.json_path.write_text(json.dumps(self.meta, indent=2), encoding="utf8")

    def __enter__(self) -> "Recorder":
        self._write_json()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._q.put(None)
        self._thread.join()
        self.meta["seconds"] = round(self.seconds, 3)
        self._write_json()


def load(path) -> tuple[np.ndarray, SodarConfig, dict]:
    """Return (samples as (n, channels) floats, radar settings, metadata) of a recording."""
    path = Path(path).with_suffix(".wav")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if meta.get("format") != FORMAT:
        raise ValueError(f"unsupported recording format {meta.get('format')!r}")
    names = {f.name for f in fields(SodarConfig)}
    cfg = SodarConfig(**{k: tuple(v) if isinstance(v, list) else v
                         for k, v in meta["config"].items() if k in names}).validate()
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 3 or w.getframerate() != cfg.fs:
            raise ValueError(f"{path} is not a SODAR recording (expected 24-bit, {cfg.fs} Hz)")
        ch = w.getnchannels()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.uint8).reshape(-1, 3)
    wide = np.zeros((len(raw), 4), dtype=np.uint8)
    wide[:, 1:] = raw                                # top 3 bytes of an int32, so the sign comes out right
    x = wide.view("<i4").reshape(-1, ch).astype(np.float32) / 2147483648.0
    return x, cfg, meta


def apply_settings(cfg: SodarConfig, tcfg: TrackerConfig, settings: list[str]) -> tuple[SodarConfig, TrackerConfig]:
    """Apply NAME=VALUE changes to the receive-side radar settings and the tracker settings."""
    tracker_names = [f.name for f in fields(TrackerConfig)]
    for item in settings:
        name, sep, text = item.partition("=")
        if not sep or name not in (*REPLAY_FIELDS, *tracker_names):
            raise ValueError(f"cannot set {item!r}. Use NAME=VALUE with one of: "
                             f"{', '.join((*REPLAY_FIELDS, *tracker_names))}")
        target = cfg if name in REPLAY_FIELDS else tcfg
        old = getattr(target, name)
        try:
            value = tuple(int(v) for v in text.split(",")) if isinstance(old, tuple) else type(old)(text)
        except ValueError:
            raise ValueError(f"bad value in {item!r} (the current value is {old})") from None
        if isinstance(old, tuple) and len(value) != len(old):
            raise ValueError(f"{name} needs {len(old)} comma-separated numbers")
        if target is cfg:
            cfg = replace(cfg, **{name: value})
        else:
            tcfg = replace(tcfg, **{name: value})
    return cfg.validate(), tcfg


def replay_frames(cfg: SodarConfig, mic: np.ndarray, proc=None) -> Iterator[Frame]:
    """Run one microphone channel through the live processing (default LiveProcessor), a fixed step at a time."""
    proc = LiveProcessor(cfg) if proc is None else proc
    step = STEP_PULSES * cfg.pri_samples
    for i in range(0, len(mic), step):
        proc.push(mic[i: i + step])
        frame = proc.latest()
        if frame is not None:
            yield frame

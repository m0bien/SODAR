"""Continuous live radar: one full-duplex audio stream plus a sliding-window processor.

The speaker plays the pulse train without gaps. The microphone samples go into a ring buffer.
Whenever the display is ready for a new frame, the processor takes the most recent CPI from the
buffer and runs the usual chain on it. CPIs overlap, so the display refreshes as fast as
processing and drawing allow; it does not wait for a fresh CPI each time.

Input and output run in the same stream with the same sample clock, so mic sample k and speaker
sample k are a fixed latency apart for the whole session. Windows are cut on PRI boundaries of
that shared counter, so the direct path stays in the same range bin from one update to the next.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from .config import SodarConfig
from .detection import Detection, detect
from .processing import RangeDoppler, range_doppler
from .waveforms import pulse_train


class RingBuffer:
    """Single-writer (audio thread) / single-reader float ring buffer with an absolute sample counter."""

    def __init__(self, capacity: int):
        self.buf = np.zeros(capacity, dtype=np.float32)
        self.cap = capacity
        self.total = 0           # samples written since start
        self.lock = threading.Lock()

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).ravel()
        with self.lock:
            n = len(x)
            if n >= self.cap:
                x, skipped = x[-self.cap:], n - self.cap
            else:
                skipped = 0
            i = (self.total + skipped) % self.cap
            first = min(len(x), self.cap - i)
            self.buf[i: i + first] = x[:first]
            self.buf[: len(x) - first] = x[first:]
            self.total += n

    def latest_aligned(self, n: int, align: int) -> tuple[np.ndarray, int] | None:
        """The last n samples ending on a multiple of `align` (counted from the start), and that end index."""
        with self.lock:
            end = self.total - self.total % align
            start = end - n
            if start < 0 or start < self.total - self.cap:
                return None
            idx = np.arange(start, end) % self.cap
            return self.buf[idx].astype(np.float64), end


@dataclass
class Frame:
    rd: RangeDoppler
    detections: list[Detection]
    end_sample: int          # stream position of the window end
    relocked: bool           # range zero was re-calibrated on this frame
    extra: dict = field(default_factory=dict)    # for add-ons; "direct_path_db" overrides the watchdog's value

    @property
    def direct_path_db(self) -> float:
        return self.extra.get("direct_path_db", self.rd.direct_path_db)


class LiveProcessor:
    """Feeds on microphone chunks (push) and returns the newest processed CPI on demand (latest)."""

    def __init__(self, cfg: SodarConfig, warmup_s: float = 0.3, relock_after: int = 30, tolerance_bins: int = 8,
                 hold_db: float = 6.0, vote_frames: int = 30):
        self.cfg = cfg
        P = cfg.pri_samples
        self.window = (cfg.n_pulses + 2) * P            # CPI + tail for the matched filter
        self.ring = RingBuffer(4 * self.window)
        self.warmup = int(np.ceil(warmup_s * cfg.fs / P)) * P
        self.relock_after = relock_after
        self.tolerance = tolerance_bins
        self.locked_bin: int | None = None
        self.hold_db = hold_db
        self.vote_frames = vote_frames
        self._votes: list[int] = []
        self._mismatch = 0
        self._last_end = -1
        self.relocks = 0

    def push(self, mic: np.ndarray) -> None:
        self.ring.write(mic)

    @property
    def samples_seen(self) -> int:
        return self.ring.total

    def _update_lock(self, measured: int, arrivals: np.ndarray) -> bool:
        """Keep range zero on one arrival of the chirp; returns True when it moves to another one.

        Several arrivals can be almost equally strong (speaker, desk, wall), so the one measured in a single frame
        flips between them. The first frames vote. After that range zero follows its own arrival (clock drift)
        as long as that is within `hold_db` of the strongest, and moves only after `relock_after` weak frames in
        a row (audio dropout, or something moved).
        """
        P = self.cfg.pri_samples
        near = lambda a, b: abs((a - b + P // 2) % P - P // 2) <= self.tolerance

        if len(self._votes) < self.vote_frames:
            self._votes.append(measured)
            counts = [sum(near(a, b) for b in self._votes) for a in self._votes]
            # most votes wins; the latest vote of the winning group is the freshest position
            best = max(range(len(counts)), key=lambda i: (counts[i], i))
            moved = self.locked_bin is None or not near(self._votes[best], self.locked_bin)
            self.locked_bin = self._votes[best]
            return moved

        # the arrival range zero is on: the strongest local peak close to the last position
        idx = (self.locked_bin + np.arange(-4, 5)) % P
        peak = (arrivals[idx] >= arrivals[(idx - 1) % P]) & (arrivals[idx] >= arrivals[(idx + 1) % P])
        if peak.any():
            k = int(idx[np.argmax(np.where(peak, arrivals[idx], -1.0))])
            if arrivals[k] >= arrivals.max() * 10 ** (-self.hold_db / 20):
                self.locked_bin, self._mismatch = k, 0
                return False
        self._mismatch += 1
        if self._mismatch >= self.relock_after:
            moved = not near(measured, self.locked_bin)
            self.locked_bin, self._mismatch = measured, 0
            self.relocks += moved
            return moved
        return False

    def latest(self) -> Frame | None:
        """Process the most recent CPI, or return None if nothing new has arrived since the last call."""
        if self.ring.total < self.warmup + self.window:
            return None
        got = self.ring.latest_aligned(self.window, self.cfg.pri_samples)
        if got is None:
            return None
        rx, end = got
        if end == self._last_end:
            return None
        self._last_end = end
        rd = range_doppler(self.cfg, rx, skip_pulses=0, direct_path_bin=self.locked_bin)
        relocked = self._update_lock(rd.measured_direct_path_bin, rd.arrivals)
        if relocked and rd.direct_path_bin != self.locked_bin:
            rd = range_doppler(self.cfg, rx, skip_pulses=0, direct_path_bin=self.locked_bin)
        return Frame(rd, detect(self.cfg, rd), end, relocked)


class AudioStreamer:
    """Opens a full-duplex sounddevice stream that plays the pulse train forever and feeds the processor.

    Use as a context manager. `device` is None (the API's defaults) or (input, output). `api` is "wasapi"
    (exclusive mode; bypasses Windows voice processing, which otherwise cancels the chirps within seconds)
    or "mme". If WASAPI cannot be opened it falls back to MME and sets `warning`.
    """

    def __init__(self, cfg: SodarConfig, processor, device=None, channel: int = 0,
                 blocksize: int = 0, latency: str | float = "low", api: str = "wasapi",
                 recorder=None, transmit: np.ndarray | None = None):
        """processor: anything with push(mic samples), e.g. LiveProcessor. transmit: one PRI to play over and
        over, shape (pri_samples,) for the first output channel or (pri_samples, channels); default the pulse."""
        self.cfg = cfg
        self.proc = processor
        self.recorder = recorder        # recording.Recorder, or None
        self.device = device
        self.api = api
        self.description = ""
        self.speaker = ""
        self.exclusive = False
        self.warning = ""
        self.channel = channel
        self.blocksize = blocksize
        self.latency = latency
        tx = pulse_train(cfg, 1) if transmit is None else np.asarray(transmit)
        self.frame = (tx if tx.ndim == 2 else tx[:, None]).astype(np.float32)
        if len(self.frame) != cfg.pri_samples:
            raise ValueError("transmit must be one PRI long")
        self.phase = 0
        self.dropouts = 0
        self.stream = None

    def _callback(self, indata, outdata, frames, time, status):
        if status:
            self.dropouts += 1
        P = self.cfg.pri_samples
        n = self.frame.shape[1]
        outdata[:, :n] = self.frame[(self.phase + np.arange(frames)) % P]
        if outdata.shape[1] > n:
            outdata[:, n:] = 0
        self.phase = (self.phase + frames) % P
        if self.recorder is not None:
            self.recorder.push(indata)
        self.proc.push(indata[:, self.channel])

    def __enter__(self) -> "AudioStreamer":
        import sounddevice as sd

        from .audio import open_args

        def open_(api):
            a = open_args(self.device, api, self.cfg.fs)
            self.speaker = a["speaker"]
            self.exclusive = a["extra_settings"] is not None
            self.description = a["description"]
            return sd.Stream(
                samplerate=self.cfg.fs, channels=(max(a["channels"][0], self.channel + 1), a["channels"][1]),
                dtype="float32", device=a["device"], blocksize=self.blocksize, latency=self.latency,
                extra_settings=a["extra_settings"], callback=self._callback,
            )

        try:
            self.stream = open_(self.api)
        except sd.PortAudioError as e:
            if self.api != "wasapi" or self.device is not None:
                raise
            self.warning = (f"WASAPI exclusive failed ({e}); using MME. Windows voice processing may cancel the "
                            "chirps: turn off 'Audio enhancements' for the microphone in Sound settings.")
            self.stream = open_("mme")
        if self.stream.channels[1] < self.frame.shape[1]:
            self.stream.close()
            raise SystemExit(f"the speaker device has {self.stream.channels[1]} output channel(s); "
                             f"{self.frame.shape[1]} needed")
        self.stream.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()

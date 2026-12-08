"""Synchronised play-and-record through the PC speaker and microphone.

`sounddevice.playrec` drives output and input from one stream, so the delay between them is
fixed within a call. That delay (device latency) is unknown, so `processing.range_doppler`
measures it from the direct speaker-to-mic path every CPI.

Audio path. On Windows the default (MME, shared) path runs the microphone through the system's voice
processing: echo cancellation and noise suppression. Those treat the chirps as speaker echo and remove
them within a few seconds, so the direct path disappears and range zero is lost. WASAPI in exclusive
mode bypasses that processing, so `open_args` picks it by default.
"""

from __future__ import annotations

import re

import numpy as np

from .config import SodarConfig
from .waveforms import frames_to_transmit, pulse_train

DEFAULT_WARMUP = 16  # PRIs played before the CPI; must exceed the device latency (16 x 13.3 ms = 213 ms)


def _sd():
    try:
        import sounddevice as sd
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Live mode needs the sounddevice package: pip install sounddevice") from e
    return sd


def list_devices() -> str:
    sd = _sd()
    return f"{sd.query_devices()}\n\ndefault (input, output): {sd.default.device}"


API_NAMES = {"wasapi": "Windows WASAPI", "mme": "MME"}


_HEADPHONES = re.compile(r"headphone|headset|hands-?free|bluetooth|bthhfenum|earbud|airpod", re.I)


def is_headphones(name: str) -> bool:
    """Headphones and Bluetooth devices: the mic cannot hear them, and Bluetooth often has no 48 kHz mode."""
    return bool(_HEADPHONES.search(name))


def pick_device(devices, hostapi: int, kind: str, default: int, fs: float) -> int | None:
    """Index of the device to use: the API's default unless it is headphones/Bluetooth, then the first other
    device (preferring one that runs at fs). If nothing else exists, the default; None if there is none."""
    by_index = {d["index"]: d for d in devices}
    if default in by_index and not is_headphones(by_index[default]["name"]):
        return default
    ok = [d for d in devices if d["hostapi"] == hostapi and d[f"max_{kind}_channels"] > 0
          and not is_headphones(d["name"]) and "Sound Mapper" not in d["name"]]
    ok.sort(key=lambda d: d["default_samplerate"] != fs)
    if ok:
        return ok[0]["index"]
    return default if default in by_index else None


def open_args(device=None, api: str = "wasapi", fs: float = 48000) -> dict:
    """Stream arguments for sounddevice: device pair, channel counts and host-API settings.

    device: None (the chosen API's default devices, skipping headphones and Bluetooth) or (input, output) as indices or names.
    api: "wasapi" (exclusive mode, bypasses Windows voice processing) or "mme" (system default path).
    If the devices end up on WASAPI, exclusive mode is requested. Returns a dict with keys device,
    channels (input, output), extra_settings, speaker (name) and description.
    """
    sd = _sd()
    if device is None:
        for i, h in enumerate(sd.query_hostapis()):
            if h["name"] == API_NAMES[api]:
                pair = tuple(pick_device(list(sd.query_devices()), i, kind, h[f"default_{kind}_device"], fs)
                             for kind in ("input", "output"))
                if None not in pair:
                    device = pair
    if device is None:
        device = tuple(sd.default.device)
    elif not isinstance(device, (tuple, list)):
        device = (device, device)
    din, dout = (sd.query_devices(d, kind) for d, kind in zip(device, ("input", "output")))
    host = sd.query_hostapis(din["hostapi"])["name"]
    extra = None
    if host == API_NAMES["wasapi"]:
        ws = sd.WasapiSettings(exclusive=True)
        extra = (ws, ws)
    return dict(device=(din["index"], dout["index"]),
                channels=(min(din["max_input_channels"], 2), min(dout["max_output_channels"], 2)),
                extra_settings=extra,
                speaker=dout["name"].strip(),
                description=f"{host}{' exclusive' if extra else ''}: mic [{din['index']}] {din['name'].strip()}, "
                            f"speaker [{dout['index']}] {dout['name'].strip()}")


def record_cpi(cfg: SodarConfig, warmup: int = DEFAULT_WARMUP, device=None, channel: int = 0,
               api: str = "wasapi") -> np.ndarray:
    """Play one CPI (plus warm-up and tail) and return the microphone samples, same length as the transmit signal.

    device, api: see open_args.
    """
    sd = _sd()
    a = open_args(device, api, cfg.fs)
    tx = pulse_train(cfg, frames_to_transmit(cfg, warmup)).astype(np.float32)
    out = np.zeros((len(tx), a["channels"][1]), dtype=np.float32)
    out[:, 0] = tx
    rx = sd.playrec(out, samplerate=cfg.fs, channels=max(a["channels"][0], channel + 1), device=a["device"],
                    extra_settings=a["extra_settings"], blocking=True)
    return rx[:, channel].astype(np.float64)

import json

import numpy as np
import pytest

from sodar import SodarConfig, Target, simulate_rx
from sodar.cli import main
from sodar.recording import Recorder, apply_settings, load, replay_frames
from sodar.tracking import TrackerConfig


def record(path, x, cfg=SodarConfig(), **kw):
    with Recorder(path, cfg, **kw) as rec:
        for i in range(0, len(x), 480):
            rec.push(x[i: i + 480])
    assert rec.error is None
    return rec


@pytest.fixture(scope="module")
def walk(tmp_path_factory):
    cfg = SodarConfig(direct_path_m=0.12)
    mic = simulate_rx(cfg, [Target(0.7, 0.15, 2)], 400, clutter=[Target(1.0, 0, 4)], latency_samples=900) * 0.5
    path = tmp_path_factory.mktemp("rec") / "walk.wav"
    record(path, np.stack([mic, np.zeros_like(mic)], axis=1), cfg, note="test walk")
    return path


def test_round_trip_keeps_samples_channels_and_settings(tmp_path):
    cfg = SodarConfig(f_start=9000, n_pulses=24, cfar_guard=(2, 6))
    x = np.random.default_rng(0).uniform(-0.9, 0.9, (5000, 2))
    x[:2] = [[1.5, -1.5], [1e-5, -1e-5]]             # overload is clipped; tiny values survive
    record(tmp_path / "a.wav", x, cfg, keep_speech=True, note="hello")
    y, cfg2, meta = load(tmp_path / "a.wav")
    assert cfg2 == cfg and meta["note"] == "hello"
    np.testing.assert_allclose(y, np.clip(x, -1, 1), atol=3e-7)


def test_speech_is_filtered_out_but_chirps_are_not(tmp_path):
    t = np.arange(48000) / 48000
    x = 0.3 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 12000 * t)
    record(tmp_path / "a.wav", x[:, None])
    y = load(tmp_path / "a.wav")[0][8000:, 0]
    level = lambda f: 2 * abs(np.mean(y * np.exp(-2j * np.pi * f * t[8000:])))
    assert level(1000) < 1e-5
    assert level(12000) == pytest.approx(0.3, rel=0.02)


def test_never_overwrites_a_recording(tmp_path):
    record(tmp_path / "a.wav", np.zeros((480, 1)))
    with pytest.raises(FileExistsError):
        Recorder(tmp_path / "a.wav", SodarConfig())


def test_file_is_readable_while_still_recording(tmp_path):
    # i.e. after a crash: nothing has been closed yet
    with Recorder(tmp_path / "a.wav", SodarConfig()) as rec:
        rec.push(np.zeros((48000, 2)))
        for _ in range(200):
            if rec.frames:
                break
            rec._thread.join(0.01)
        assert rec.frames == 48000
        assert json.loads(rec.json_path.read_text())["config"]["fs"] == 48000
        n, channels = load(rec.path)[0].shape
        assert n > 40000 and channels == 2


def test_replay_finds_the_target_and_repeats_exactly(walk):
    x, cfg, _ = load(walk)
    runs = [[f.detections for f in replay_frames(cfg, x[:, 0])] for _ in range(2)]
    assert runs[0] == runs[1] and len(runs[0]) > 100
    assert np.mean([any(abs(d.velocity_mps - 0.15) < 0.05 for d in ds) for ds in runs[0]]) > 0.95


def test_replay_command_writes_tracks_and_settings_take_effect(walk, tmp_path, capsys):
    out = tmp_path / "sub" / "t.csv"
    main(["replay", str(walk), "--fast", "--tracks", str(out)])
    assert "1 target id(s)" in capsys.readouterr().out
    rows = np.genfromtxt(out, delimiter=",", names=True)
    assert np.all(np.abs(rows["speed_mps"] - 0.15) < 0.05) and rows["range_m"][-1] > rows["range_m"][0] + 0.3
    main(["replay", str(walk), "--fast", "--set", "min_event_s=60"])
    assert "0 target id(s)" in capsys.readouterr().out


def test_settings():
    cfg, tcfg = apply_settings(SodarConfig(), TrackerConfig(), ["cfar_pfa=1e-8", "cfar_guard=2,5", "coast_s=2"])
    assert cfg.cfar_pfa == 1e-8 and cfg.cfar_guard == (2, 5) and tcfg.coast_s == 2.0
    for bad in ("f_start=1000", "nonsense=1", "coast_s", "coast_s=abc", "cfar_guard=1"):   # f_start was transmitted
        with pytest.raises(ValueError):
            apply_settings(SodarConfig(), TrackerConfig(), [bad])

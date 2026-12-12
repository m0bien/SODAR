"""The sodar_angle add-on (two speakers, position across the room)."""

from dataclasses import asdict

import numpy as np
import pytest

from sodar import SodarConfig
from sodar.detection import Detection
from sodar.recording import Recorder
from sodar.tracking import Tracker
from sodar_angle import AngleConfig, AngleProcessor, locate, pair, positions, transmit_frame
from sodar_angle.cli import main as angle_main
from sodar_angle.core import PositionFilter, simulate

CFG = SodarConfig()
ACFG = AngleConfig(spacing_m=0.52, mic_offset_m=0.08)


def ranges(acfg, x, y):
    pos = {k: np.array(v) for k, v in positions(acfg).items()}
    q = np.array([x, y])
    m = np.linalg.norm(q - pos["mic"])
    return [(np.linalg.norm(q - pos[s]) + m) / 2 for s in ("left", "right")]


@pytest.mark.parametrize("x,y", [(0, 1), (-0.8, 1.2), (0.6, 0.5), (1.0, 2.0), (-0.3, 0.3)])
def test_locate_inverts_the_geometry(x, y):
    assert locate(ACFG, *ranges(ACFG, x, y)) == pytest.approx((x, y), abs=1e-4)


def test_impossible_ranges_give_no_position():
    assert locate(ACFG, 1.0, 1.4) is None           # differ by more than half the spacing


def test_each_speaker_plays_its_own_half_of_the_band():
    tx = transmit_frame(CFG, ACFG)
    f = np.fft.rfftfreq(len(tx), 1 / CFG.fs)
    for ch, (lo, hi) in enumerate(((8000, 12000), (12000, 16000))):
        spec = np.abs(np.fft.rfft(tx[:, ch])) ** 2
        assert spec[(f > lo) & (f < hi)].sum() > 0.9 * spec.sum()          # a 2 ms chirp spreads a little
        other = (f > hi + 1000) | (f < lo - 1000)
        assert spec[other].sum() < 0.03 * spec.sum()                      # under -15 dB in the other band


def test_fmcw_is_refused():
    with pytest.raises(ValueError):
        ACFG.band_configs(SodarConfig(waveform="fmcw"))


def test_pairing_joins_echoes_that_move_alike():
    x, y = 0.5, 1.0
    rl, rr = ranges(ACFG, x, y)
    left = [Detection(rl, 0.2, 20), Detection(1.9, -0.3, 15)]
    right = [Detection(rr, 0.21, 18), Detection(0.4, 0.3, 12)]
    out = pair(ACFG, left, right)
    placed = [d for d in out if "xy" in d.extra]
    assert len(placed) == 1 and placed[0].extra["xy"][0] == pytest.approx(x, abs=1e-3)
    assert len(out) == 3                               # the two loners are kept, without a position


@pytest.fixture(scope="module")
def diagonal():
    start, vel = (-0.5, 0.7), (0.12, 0.18)             # moves across and away
    mic = simulate(CFG, ACFG, [(*start, *vel, 2.0)], 75 * 6, latency_samples=900, rng=np.random.default_rng(0))
    return mic, start, vel


def truth(t, start, vel):
    mid = t - CFG.cpi_s / 2 - 900 / CFG.fs - 2 * CFG.pri_s     # middle of the CPI, on the target's clock
    return start[0] + vel[0] * mid, start[1] + vel[1] * mid


def test_moving_target_is_placed_across_the_room_and_tracked(diagonal):
    mic, start, vel = diagonal
    proc, tk, pf = AngleProcessor(CFG, ACFG), Tracker(cpi_s=CFG.cpi_s), PositionFilter(ACFG)
    raw, tracked = [], []
    for i in range(0, len(mic), 1280):
        proc.push(mic[i: i + 1280])
        f = proc.latest()
        if f is None:
            continue
        t = f.end_sample / CFG.fs
        assert f.direct_path_db == min(f.rd.direct_path_db, f.extra["rd_right"].direct_path_db)
        tx, ty = truth(t, start, vel)
        raw += [np.hypot(d.extra["xy"][0] - tx, d.extra["xy"][1] - ty) for d in f.detections if "xy" in d.extra]
        tracks = tk.update(t, f.detections)
        tracked += [np.hypot(x - tx, y - ty) for x, y in pf.update(tracks, f.detections).values()]
    assert len(tracked) > 50
    assert np.median(raw) < 0.07, np.median(raw)
    # the smoothed position lags a little behind a target that keeps moving across
    assert np.median(tracked) < 0.12, np.median(tracked)


def test_position_filter_drops_lost_tracks():
    class T:
        def __init__(self, id_, r, v):
            self.id, self.range_m, self.velocity_mps = id_, r, v

    pf = PositionFilter(ACFG)
    d = Detection(1.0, 0.2, 20, extra={"xy": (0.3, 0.9)})
    assert pf.update([T(1, 1.0, 0.2)], [d]) == {1: (0.3, 0.9)}
    assert pf.update([], [d]) == {} and pf.trails == {}


def test_record_and_replay_with_the_addon(diagonal, tmp_path, capsys):
    mic = diagonal[0]
    path = tmp_path / "walk.wav"
    with Recorder(path, CFG) as rec:
        rec.meta.update(addon="sodar_angle", angle=asdict(ACFG))
        for i in range(0, len(mic), 480):
            rec.push(np.stack([mic[i: i + 480], np.zeros(len(mic[i: i + 480]))], axis=1) * 0.5)
    angle_main(["replay", str(path), "--fast", "--tracks", str(tmp_path / "t.csv")])
    out = capsys.readouterr().out
    assert "paired" in out and (tmp_path / "t.csv").read_text().splitlines()[0].endswith("x_m,y_m")
    # the base radar refuses it and says how to replay it
    from sodar.cli import main
    with pytest.raises(SystemExit, match="sodar_angle replay"):
        main(["replay", str(path), "--fast"])

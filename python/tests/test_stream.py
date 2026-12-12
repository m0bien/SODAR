import numpy as np
import pytest

from sodar import SodarConfig, Target, simulate_rx
from sodar.stream import LiveProcessor, RingBuffer


def feed(proc, rx, rng, lo=64, hi=1500):
    """Push rx in random-sized chunks like an audio callback; collect every frame produced."""
    frames, i = [], 0
    while i < len(rx):
        n = int(rng.integers(lo, hi))
        proc.push(rx[i: i + n])
        i += n
        f = proc.latest()
        if f is not None:
            frames.append(f)
    return frames


def test_ring_buffer_wraps_and_aligns():
    rb = RingBuffer(1000)
    data = np.arange(3333, dtype=np.float32)
    for chunk in np.array_split(data, 17):
        rb.write(chunk)
    x, end = rb.latest_aligned(600, 100)
    assert end == 3300
    np.testing.assert_array_equal(x, np.arange(2700, 3300))
    assert rb.latest_aligned(1200, 100) is None      # older than the buffer holds


def test_ring_buffer_chunk_larger_than_capacity():
    rb = RingBuffer(100)
    rb.write(np.arange(250, dtype=np.float32))
    x, end = rb.latest_aligned(50, 10)
    np.testing.assert_array_equal(x, np.arange(200, 250))


def test_streaming_tracks_moving_target_with_locked_range_zero():
    cfg = SodarConfig()
    latency = 3100
    t = Target(0.9, 0.15)
    rx = simulate_rx(cfg, [t], 150, clutter=[Target(0.6, 0, 3), Target(1.7, 0, 5)], latency_samples=latency)
    proc = LiveProcessor(cfg)
    frames = feed(proc, rx, np.random.default_rng(0))

    assert len(frames) > 60                       # many overlapping frames, not one per CPI
    expected_bin = round(latency + cfg.direct_path_m / cfg.c * cfg.fs) % cfg.pri_samples
    assert abs(proc.locked_bin - expected_bin) <= 1
    assert proc.relocks == 0
    assert all(f.rd.direct_path_bin == proc.locked_bin for f in frames)

    P, N = cfg.pri_samples, cfg.n_pulses
    lat_total = latency + cfg.direct_path_m / cfg.c * cfg.fs
    hits = 0
    for f in frames[5:]:
        row0 = (f.end_sample - proc.window) // P - int(lat_total // P)
        want = t.range_at((row0 + N / 2) * cfg.pri_s)
        ok = [d for d in f.detections if abs(d.range_m - want) < 0.03 and abs(d.velocity_mps - t.velocity_mps) < 0.05]
        hits += bool(ok)
        assert all(abs(d.velocity_mps) > 0.02 for d in f.detections)   # no static clutter
    assert hits >= 0.95 * len(frames[5:])


def test_streaming_relocks_after_audio_dropout():
    cfg = SodarConfig()
    rx = simulate_rx(cfg, [Target(1.0, 0.2)], 200, latency_samples=500)
    rx = np.concatenate([rx[:60_000], rx[60_300:]])          # input lost 300 samples
    proc = LiveProcessor(cfg, relock_after=3)
    frames = feed(proc, rx, np.random.default_rng(1), lo=300, hi=700)

    assert proc.relocks == 1
    first, last = frames[0].rd.direct_path_bin, frames[-1].rd.direct_path_bin
    assert (first - last) % cfg.pri_samples == pytest.approx(300, abs=1)


def test_nothing_returned_before_warmup_or_without_new_data():
    cfg = SodarConfig()
    proc = LiveProcessor(cfg)
    proc.push(np.zeros(proc.window))
    assert proc.latest() is None                  # still warming up
    proc.push(np.zeros(proc.warmup + cfg.pri_samples))
    assert proc.latest() is not None
    assert proc.latest() is None                  # no new samples since


def test_streaming_follows_clock_drift_without_relocking():
    cfg = SodarConfig()
    rx = simulate_rx(cfg, [Target(1.0, 0.15)], 300, clutter=[Target(0.7, 0, 5)], latency_samples=800,
                     clock_drift_ppm=150)
    proc = LiveProcessor(cfg)
    frames = feed(proc, rx, np.random.default_rng(2))
    assert proc.relocks == 0
    drift = (frames[-1].rd.direct_path_bin - frames[0].rd.direct_path_bin) % cfg.pri_samples
    assert drift > 3                                   # range zero moved with the clock ...
    assert all(abs(d.velocity_mps) > 0.02 for f in frames for d in f.detections)   # ... and clutter stayed removed


def test_stream_plus_tracker_confirms_real_target_and_rejects_transients():
    from sodar.tracking import Tracker

    cfg = SodarConfig()
    n_frames, lat = 600, 1200                       # 8 s of audio
    t_axis = np.arange(n_frames * cfg.pri_samples) / cfg.fs
    walker = Target(0.6, 0.12)                      # real target, there the whole time
    rx = simulate_rx(cfg, [walker], n_frames, clutter=[Target(1.0, 0, 4)], latency_samples=lat,
                     clock_drift_ppm=100)
    # disturbance 1: a strong reflector that moves for only 0.3 s
    burst = simulate_rx(cfg, [Target(1.6, -0.3, 4)], n_frames, direct_path_gain=0, noise_std=0,
                        latency_samples=lat, clock_drift_ppm=100)
    rx += burst * ((t_axis > 3.0) & (t_axis < 3.3))
    # disturbance 2: a click
    k = int(5.5 * cfg.fs)
    rx[k: k + 4] += 0.8

    proc, tk = LiveProcessor(cfg), Tracker(cpi_s=cfg.cpi_s)
    transient_dets, confirmed_ids = 0, set()
    for f in feed(proc, rx, np.random.default_rng(3)):
        t = f.end_sample / cfg.fs
        if 3.0 < t < 6.5:
            transient_dets += sum(1 for d in f.detections if abs(d.range_m - 0.6 - 0.12 * t) > 0.15)
        for tr in tk.update(t, f.detections):
            confirmed_ids.add(tr.id)
            assert abs(tr.velocity_mps - 0.12) < 0.06, tr
            assert abs(tr.range_m - walker.range_at(t - cfg.cpi_s / 2)) < 0.1, (t, tr)

    assert transient_dets > 5           # the disturbances did produce raw detections ...
    assert len(confirmed_ids) == 1      # ... but only the real target was ever confirmed, under one id


def test_watchdog_threshold_separates_heard_and_silenced_mic():
    # Windows voice processing can cancel the chirps; the mic then hears only noise and there is no direct path.
    from sodar.cli import WEAK_DIRECT_PATH_DB
    from sodar.config import SodarConfig
    from sodar.processing import range_doppler
    from sodar.simulate import simulate_rx
    from sodar.waveforms import frames_to_transmit

    cfg = SodarConfig()
    n = frames_to_transmit(cfg, 4)
    heard = range_doppler(cfg, simulate_rx(cfg, [], n, rng=np.random.default_rng(0)), skip_pulses=4)
    silenced = range_doppler(cfg, simulate_rx(cfg, [], n, direct_path_gain=0.0, rng=np.random.default_rng(0)),
                             skip_pulses=4)
    assert heard.direct_path_db > WEAK_DIRECT_PATH_DB > silenced.direct_path_db


def arrivals(cfg, *peaks):
    """Arrival strengths over one PRI: (bin, level) peaks on a low floor."""
    a = np.full(cfg.pri_samples, 0.01)
    for k, level in peaks:
        for o, s in ((-1, 0.5), (0, 1.0), (1, 0.5)):
            a[(k + o) % cfg.pri_samples] = level * s
    return a


def test_range_zero_stays_on_one_of_two_similar_arrivals():
    cfg = SodarConfig()
    proc = LiveProcessor(cfg)
    rng = np.random.default_rng(0)
    for i in range(400):
        k = (620 + i // 8) % cfg.pri_samples                     # slow drift, wrapping round the PRI
        lv = rng.uniform(0.6, 1.0)                               # the first arrival fades in and out
        a = arrivals(cfg, (k, lv), (k + 65, 1.0))
        proc._update_lock(k if lv > 0.71 else (k + 65) % cfg.pri_samples, a)
        if i > 30:
            assert proc.locked_bin == k, i
    assert proc.relocks == 0


def test_range_zero_moves_when_its_arrival_disappears():
    cfg = SodarConfig()
    proc = LiveProcessor(cfg, relock_after=10)
    for _ in range(40):
        proc._update_lock(100, arrivals(cfg, (100, 1.0)))
    for _ in range(9):
        proc._update_lock(160, arrivals(cfg, (160, 1.0)))
    assert proc.locked_bin == 100                                # a short upset is ignored
    proc._update_lock(160, arrivals(cfg, (160, 1.0)))
    assert proc.locked_bin == 160 and proc.relocks == 1


def test_weak_echo_moving_the_same_way_is_ignored():
    from dataclasses import replace

    from sodar import detect, range_doppler

    cfg = SodarConfig()
    # strength chosen against 1/R^4 spreading: the second echo is about 17 dB weaker
    weak = Target(1.6, 0.2, 0.36)
    seen = lambda c, v: any(abs(d.range_m - 1.6) < 0.2 and abs(d.velocity_mps - v) < 0.06 for d in detect(c, rd))
    rd = range_doppler(cfg, simulate_rx(cfg, [Target(1.0, 0.2, 1.0), weak], 60), skip_pulses=8)
    assert not seen(cfg, 0.2)
    assert seen(replace(cfg, weak_echo_db=60.0), 0.2)
    # moving the other way, it is a separate object and stays
    rd = range_doppler(cfg, simulate_rx(cfg, [Target(1.0, 0.2, 1.0), replace(weak, velocity_mps=-0.2)], 60), skip_pulses=8)
    assert seen(cfg, -0.2)


def test_streamer_plays_a_given_transmit_frame_on_several_channels():
    from sodar.stream import AudioStreamer, Frame, LiveProcessor

    cfg = SodarConfig()
    tx = np.zeros((cfg.pri_samples, 2))
    tx[:5, 1] = 0.5
    s = AudioStreamer(cfg, LiveProcessor(cfg), transmit=tx)
    out = np.ones((cfg.pri_samples, 3), np.float32)
    s._callback(np.zeros((cfg.pri_samples, 1), np.float32), out, cfg.pri_samples, None, None)
    assert np.all(out[:, 0] == 0) and np.all(out[:5, 1] == 0.5) and np.all(out[:, 2] == 0)
    with pytest.raises(ValueError):
        AudioStreamer(cfg, LiveProcessor(cfg), transmit=np.zeros(10))

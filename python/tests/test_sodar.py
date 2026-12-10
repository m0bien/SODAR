import numpy as np
import pytest

from sodar import SodarConfig, Target, detect, range_doppler, simulate_rx
from sodar.detection import ca_cfar_2d
from sodar.waveforms import frames_to_transmit, pulse, pulse_train

WARMUP = 16


def run(cfg, targets, clutter=(), latency=2500, noise=1e-3, seed=1):
    rx = simulate_rx(cfg, targets, frames_to_transmit(cfg, WARMUP), clutter=list(clutter),
                     latency_samples=latency, noise_std=noise, rng=np.random.default_rng(seed))
    rd = range_doppler(cfg, rx, skip_pulses=WARMUP)
    return rd, detect(cfg, rd)


def mid_cpi_range(cfg, t: Target) -> float:
    return t.range_at((WARMUP + cfg.n_pulses / 2) * cfg.pri_s)


def match(dets, cfg, t, dr=0.03, dv=0.05):
    want = mid_cpi_range(cfg, t)
    return [d for d in dets if abs(d.range_m - want) < dr and abs(d.velocity_mps - t.velocity_mps) < dv]


# ---------- config and waveforms ----------

def test_derived_quantities():
    cfg = SodarConfig()
    assert cfg.c == pytest.approx(346.1, abs=0.2)
    assert cfg.range_resolution_m == pytest.approx(cfg.c / 16_000)
    assert cfg.max_range_m == pytest.approx(cfg.c * 640 / 48_000 / 2)
    assert cfg.max_velocity_mps == pytest.approx(cfg.wavelength * 75 / 4)


@pytest.mark.parametrize("bad", [dict(waveform="sine"), dict(f_stop=30_000), dict(pulse_s=0.1), dict(n_pulses=2)])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        SodarConfig(**bad).validate()


@pytest.mark.parametrize("waveform", ["lfm", "fmcw", "noise"])
def test_waveform_is_real_in_band_and_bounded(waveform):
    cfg = SodarConfig(waveform=waveform)
    p = pulse(cfg)
    assert p.dtype.kind == "f" and len(p) == cfg.pulse_samples
    assert np.abs(p).max() <= cfg.amplitude + 1e-9
    spec = np.abs(np.fft.rfft(p, 8192)) ** 2
    f = np.fft.rfftfreq(8192, 1 / cfg.fs)
    in_band = spec[(f >= cfg.f_start - 1000) & (f <= cfg.f_stop + 1000)].sum()
    assert in_band / spec.sum() > 0.95


def test_pulse_train_length_and_silence():
    cfg = SodarConfig()
    tx = pulse_train(cfg, 3)
    assert len(tx) == 3 * cfg.pri_samples
    assert np.all(tx[cfg.pulse_samples: cfg.pri_samples] == 0)


# ---------- processing chain ----------

@pytest.mark.parametrize("latency", [0, 37, 640, 2500, 7000])
def test_latency_is_recovered_from_direct_path(latency):
    cfg = SodarConfig()
    rd, _ = run(cfg, [], latency=latency)
    expected = round(latency + cfg.direct_path_m / cfg.c * cfg.fs) % cfg.pri_samples
    assert abs(rd.direct_path_bin - expected) <= 1


@pytest.mark.parametrize("waveform", ["lfm", "fmcw", "noise"])
def test_two_moving_targets_found_and_static_clutter_removed(waveform):
    cfg = SodarConfig(waveform=waveform)
    targets = [Target(1.0, 0.2), Target(1.4, -0.3, 2.0)]
    clutter = [Target(0.6, 0, 3), Target(1.8, 0, 5)]
    _, dets = run(cfg, targets, clutter)
    # Known limitation: with the noise waveform, range migration biases speed low (~20%) until keystone is added.
    dv = 0.08 if waveform == "noise" else 0.05
    for t in targets:
        assert match(dets, cfg, t, dv=dv), f"missed {t} in {dets}"
    assert not [d for d in dets if abs(d.velocity_mps) < 0.02], f"static clutter detected: {dets}"


def test_velocity_sign_approaching_is_negative():
    cfg = SodarConfig()
    _, dets = run(cfg, [Target(1.2, -0.25)])
    assert dets and dets[0].velocity_mps == pytest.approx(-0.25, abs=0.04)


@pytest.mark.parametrize("r", [0.4, 0.8, 1.5, 2.0])
def test_range_accuracy_across_scene(r):
    cfg = SodarConfig()
    t = Target(r, 0.1)
    _, dets = run(cfg, [t])
    assert match(dets, cfg, t, dr=0.02), dets


def test_speed_of_sound_follows_temperature():
    # Simulate at 35 C but process assuming 15 C: ranges shrink by c(15)/c(35).
    hot, cold = SodarConfig(temperature_c=35), SodarConfig(temperature_c=15)
    t = Target(1.5, 0.1)
    rx = simulate_rx(hot, [t], frames_to_transmit(hot, WARMUP), latency_samples=1000)
    d_cold = detect(cold, range_doppler(cold, rx, skip_pulses=WARMUP))[0]
    d_hot = detect(hot, range_doppler(hot, rx, skip_pulses=WARMUP))[0]
    assert d_hot.range_m == pytest.approx(mid_cpi_range(hot, t), abs=0.02)
    assert d_cold.range_m < d_hot.range_m - 0.03


def test_no_targets_gives_few_false_alarms():
    cfg = SodarConfig()
    counts = [len(run(cfg, [], [Target(1.0, 0, 3)], seed=s)[1]) for s in range(5)]
    assert sum(counts) <= 1, counts


def test_recording_too_short_is_reported():
    cfg = SodarConfig()
    with pytest.raises(ValueError):
        range_doppler(cfg, np.zeros(5 * cfg.pri_samples), skip_pulses=WARMUP)


def test_cfar_on_white_noise_respects_pfa():
    rng = np.random.default_rng(0)
    power = rng.exponential(size=(64, 2000))
    hits, _ = ca_cfar_2d(power, (2, 4), (6, 16), 1e-3)
    assert hits.mean() < 3e-3
    power[30, 1000] = 200.0
    hits, _ = ca_cfar_2d(power, (2, 4), (6, 16), 1e-3)
    assert hits[30, 1000]


def test_mic_gain_drift_is_removed_by_direct_path_reference():
    # Webcam mics apply automatic gain control; the whole recording swells and fades.
    cfg = SodarConfig()
    t = Target(1.1, 0.25)
    n = frames_to_transmit(cfg, WARMUP)
    rx = simulate_rx(cfg, [t], n, clutter=[Target(0.7, 0, 5), Target(1.6, 0, 5)], latency_samples=900)
    rx *= 1 + 0.3 * np.sin(2 * np.pi * 1.3 * np.arange(len(rx)) / cfg.fs)
    dets = detect(cfg, range_doppler(cfg, rx, skip_pulses=WARMUP))
    assert match(dets, cfg, t)
    assert len(dets) == 1, dets


@pytest.mark.parametrize("ppm", [-200, 125, 300])
def test_clock_drift_between_speaker_and_mic_is_tracked(ppm):
    cfg = SodarConfig()
    t = Target(1.1, 0.2)
    clutter = [Target(0.5, 0, 1.5), Target(0.9, 0, 5), Target(1.5, 0, 8)]   # all well below the direct path
    n = frames_to_transmit(cfg, WARMUP)
    rx = simulate_rx(cfg, [t], n, clutter=clutter, latency_samples=1500, clock_drift_ppm=ppm)
    dets = detect(cfg, range_doppler(cfg, rx, skip_pulses=WARMUP))
    assert match(dets, cfg, t)
    assert len(dets) == 1, dets
    # without per-pulse alignment the drifting clutter is not removed cleanly
    rd_raw = range_doppler(cfg, rx, skip_pulses=WARMUP, track_direct_path=False)
    rd_trk = range_doppler(cfg, rx, skip_pulses=WARMUP)
    z = np.argmin(np.abs(rd_trk.velocity_mps))
    near = slice(z - 2, z + 3)
    assert rd_trk.power[near].sum() / rd_trk.power.sum() < 0.5 * rd_raw.power[near].sum() / rd_raw.power.sum()


def test_range_zero_is_earliest_strong_arrival_not_loudest():
    # A second path 17 cm longer and 1 dB louder than the direct path (second speaker or a reflector at the mic).
    cfg = SodarConfig()
    t = Target(1.2, 0.2)
    second = Target((cfg.direct_path_m + 0.17) / 2, 0, strength=1.12 * ((cfg.direct_path_m + 0.17) / 2) ** 2 / 0.05)
    rx = simulate_rx(cfg, [t], frames_to_transmit(cfg, WARMUP), clutter=[second], latency_samples=700)
    rd = range_doppler(cfg, rx, skip_pulses=WARMUP)
    expected = round(700 + cfg.direct_path_m / cfg.c * cfg.fs) % cfg.pri_samples
    assert abs(rd.direct_path_bin - expected) <= 1
    assert match(detect(cfg, rd), cfg, t)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_stop_button_ends_the_run_and_is_left_out_of_saved_pictures(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from sodar.plotting import SodarView

    cfg = SodarConfig()
    rd = range_doppler(cfg, simulate_rx(cfg, [Target(1.0, 0.2)], 40), skip_pulses=4)
    view = SodarView(cfg)
    view.show_window()
    view.update(rd, [])
    assert view.pause()
    view.stop_button._observers.process("clicked", None)       # what a click does
    assert view.stop and not view.pause()
    view.save(tmp_path / "a.png")
    assert not view.stop_button.ax.get_visible()
    view.plt.close(view.fig)

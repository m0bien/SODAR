import numpy as np

from sodar.detection import Detection
from sodar.tracking import Tracker

FPS = 30.0


def frames(seconds):
    return [i / FPS for i in range(int(seconds * FPS))]


def det(r, v, snr=15.0):
    return Detection(r, v, snr)


def test_steady_target_confirms_after_confirm_time_with_one_id():
    tk = Tracker()
    first_confirmed = None
    for t in frames(3):
        conf = tk.update(t, [det(0.8 + 0.2 * t, 0.2)])
        if conf and first_confirmed is None:
            first_confirmed = t
    assert first_confirmed is not None
    assert tk.confirm_s <= first_confirmed <= tk.confirm_s + 0.1
    assert len(tk.confirmed) == 1 and tk.confirmed[0].id == 1
    assert abs(tk.confirmed[0].range_m - (0.8 + 0.2 * frames(3)[-1])) < 0.03


def test_events_shorter_than_min_event_are_never_confirmed():
    # An event lasting D s shows up in overlapping CPIs for D + CPI s (0.4 s -> 0.83 s, about 25 frames).
    tk = Tracker()
    for t in frames(3):
        dets = [det(1.2, -0.1)] if 0.5 <= t < 0.5 + 0.4 + 0.43 else []
        assert tk.update(t, dets) == []


def test_event_longer_than_min_event_is_confirmed():
    tk = Tracker()
    confirmed = False
    for t in frames(3):
        dets = [det(1.2, -0.1)] if 0.5 <= t < 0.5 + 0.7 + 0.43 else []
        confirmed |= bool(tk.update(t, dets))
    assert confirmed


def test_random_false_alarms_never_confirm():
    rng = np.random.default_rng(0)
    tk = Tracker()
    for t in frames(20):
        n = rng.poisson(0.5)
        dets = [det(rng.uniform(0.2, 2.3), rng.uniform(-0.5, 0.5)) for _ in range(n)]
        assert tk.update(t, dets) == []


def test_target_with_missed_detections_still_confirms_and_survives_short_gaps():
    rng = np.random.default_rng(1)
    tk = Tracker()
    for t in frames(4):
        dets = [det(1.0 - 0.1 * t + rng.normal(0, 0.01), -0.1)] if rng.random() < 0.75 else []
        tk.update(t, dets)
    assert len(tk.confirmed) == 1


def test_track_is_dropped_after_target_disappears():
    tk = Tracker()
    for t in frames(2):
        tk.update(t, [det(1.5, 0.0 + 0.1)])
    assert tk.confirmed
    t0 = frames(2)[-1]
    lost = []
    for i in range(1, 60):
        tk.update(t0 + i / FPS, [])
        lost += [e for e in tk.events if "lost" in e]
        if i == 30:
            assert tk.confirmed              # still held 1 s later
    assert not tk.tracks and len(lost) == 1


def test_two_targets_keep_separate_ids_and_split_peaks_do_not_spawn_tracks():
    tk = Tracker()
    for t in frames(3):
        a = det(0.6 + 0.15 * t, 0.15)
        b = det(1.9 - 0.25 * t, -0.25)
        split = det(a.range_m + 0.03, 0.15)      # a second peak of target a
        tk.update(t, [a, split, b])
    ids = sorted(tr.id for tr in tk.confirmed)
    assert len(ids) == 2
    assert len(tk.tracks) == 2


def test_prediction_uses_speed_sign_moving_away_increases_range():
    tk = Tracker()
    tk.update(0.0, [det(1.0, 0.3)])
    tk.update(0.5, [])
    assert abs(tk.tracks[0].range_m - 1.15) < 1e-9


def person(rng, r, v):
    """Four body parts at slightly different ranges and speeds, each detected 80% of the time; none near zero speed."""
    parts = [det(r + dr + rng.normal(0, 0.01), v + dv) for dr, dv in ((0, 0), (0.08, 0.06), (0.17, -0.05), (0.25, 0.08))]
    return [d for d in parts if abs(d.velocity_mps) > 0.06 and rng.random() < 0.8]


def confirmed_ids(tk, scene, seconds):
    ids, now = set(), []
    for t in frames(seconds):
        now = tk.update(t, scene(t))
        ids |= {tr.id for tr in now}
    return ids, now


def test_one_person_with_several_echoes_is_one_target():
    rng = np.random.default_rng(2)
    ids, now = confirmed_ids(Tracker(), lambda t: person(rng, 0.6 + 0.25 * t, 0.25), 4)
    assert len(ids) == 1 and len(now) == 1


def test_two_people_apart_stay_two_targets():
    rng = np.random.default_rng(3)
    ids, now = confirmed_ids(
        Tracker(), lambda t: person(rng, 0.4 + 0.15 * t, 0.15) + person(rng, 1.4 + 0.15 * t, 0.15), 3)
    assert len(ids) == 2 and len(now) == 2


def test_target_keeps_its_id_when_it_turns_round():
    # in from 1.7 m at 0.3 m/s, slowing down, a stop of 0.4 s, then back out
    def motion(t):
        if t < 3:
            return 1.7 - 0.3 * t, -0.3
        if t < 3.4:
            return 0.8, 0.0
        return 0.8 + 0.3 * (t - 3.4), 0.3

    for seed in range(10):
        rng = np.random.default_rng(seed)
        tk = Tracker()
        ids, now = confirmed_ids(tk, lambda t: person(rng, *motion(t)) if not 3 <= t < 3.4 else [], 6)
        assert len(ids) == 1 and len(now) == 1, (seed, ids)
        assert now[0].velocity_mps > 0.2
        assert abs(now[0].range_m - motion(frames(6)[-1])[0]) < 0.3


def test_unseen_target_stops_instead_of_running_on():
    tk = Tracker()
    for t in frames(2):
        tk.update(t, [det(2.0 - 0.4 * t, -0.4)])
    r0 = tk.confirmed[0].range_m
    for i in range(1, 40):
        tk.update(frames(2)[-1] + i / FPS, [])
    assert r0 - 0.2 < tk.confirmed[0].range_m < r0      # at full speed it would have moved 0.5 m


def test_occasional_false_alarms_do_not_keep_a_departed_target():
    tk = Tracker()
    for t in frames(2):
        tk.update(t, [det(1.0, 0.1)])
    for i in range(1, 120):
        tk.update(frames(2)[-1] + i / FPS, [det(1.05, 0.1)] if i % 25 == 0 else [])
    assert not tk.confirmed

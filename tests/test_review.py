"""Discriminating fixtures from the independent stream review."""

from dataclasses import replace

import numpy as np

from neurorelay import Controller, Limits, Model
from study.recordings import Run
from study.replay import after_loss, interval, play, recovery


def fixture(n):
    m = Model(
        np.zeros(1),
        np.ones(1),
        np.ones((1, 1)),
        np.zeros(1),
        np.ones((1, 1)),
        np.array([0, 1]),
    )
    x = np.resize(np.array([0, 2], np.uint8), (n, 1))
    x[500:] += 2
    run = Run(
        "sim",
        "20200102",
        x,
        x.astype(float),
        np.ones(n, bool),
        np.zeros(n, bool),
        np.arange(n) / 50,
        ("a",),
    )
    return m, run


def clock(n, index, delay):
    ticks = np.full(n, 1000000)
    ticks[index] = delay
    times = iter(np.column_stack((np.zeros(n, dtype=int), ticks)).ravel().tolist())
    return lambda: next(times)


def test_residual_harm_is_not_a_change_in_normalization():
    m, r = fixture(1500)
    c = Controller(m, "no_request")
    for row in r.x[:500]:
        c.push(row)
    before = c.active
    for row in r.x[500:1000]:
        c.push(row)
    after = c.active
    r.y[:1000] = after(r.x[:1000])
    r.y[1000:] = before(r.x[1000:])
    out = play(r, Controller(m, "full_fit"), timer=clock(1500, 0, 0))
    assert out.stats["committed"] == 1 and out.stats["commit_harm"] == 0
    assert abs(out.windows[1]["commit_delta"]) < 1e-9
    assert out.windows[1]["harm_delta"] < -0.1


def test_gap_drains_queue_and_does_not_cancel_future_schedules():
    m, r = fixture(16000)
    r.clock[720:] += 4
    out = play(r, Controller(m, "periodic"), timer=clock(16000, 719, 50_000_000))
    assert out.stats["deadline_misses"] == 1
    assert [i["start"] for i in out.stats["ledger"]] == [0, 15220]
    assert out.stats["calibration_s"] == 40
    assert out.stats["occupied_s"] == 30


def test_no_retroactive_acquisition_when_request_is_late():
    m, r = fixture(1610)
    c = Controller(m, "threshold", limits=Limits(0.01, 0.01, 0.01))
    out = play(r, c, timer=clock(1610, 499, 50_000_000))
    assert out.stats["ledger"][0]["ineligible_bins"] == 2
    assert out.stats["labels"] == 898
    assert out.stats["calibration_s"] == 20


def test_only_complete_interval_blocks_count():
    _, r = fixture(4001)
    i = interval(r, r.y, r.y)
    assert i["scored"] == 4 and i["r2"] is None and i["tail_bins"] == 1
    assert interval(replace(r, clock=r.clock), r.y, r.y)["scored"] == 4


def test_initial_qualification_is_distinct_from_recovery():
    rows = [
        dict(start=i * 500, end=(i + 1) * 500, quality=score, service_bins=500)
        for i, score in enumerate([0.9, 0.9, -0.3, -0.3, -0.3, -0.3])
    ]
    assert recovery(rows, 0, 0.4, 3000) == dict(recovered=True, seconds=20)
    assert after_loss(rows, 0.4, 3000) == dict(
        loss_at=1500, recovered=False, seconds=30
    )

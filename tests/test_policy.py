from dataclasses import replace

import numpy as np
import pytest

from neurorelay import Controller, Limits, fit
from neurorelay.__main__ import example
from neurorelay.adaptation import Moments
from neurorelay.controller import POLICIES, WINDOW
from study.recordings import Run, check_runs, validate_manifest
from study.replay import PaidLabels, common, deliver, play, recovery


def dataset(n=3200):
    train, (x, y, mask) = example()
    return fit([train]), Run(
        "sim",
        "20200102",
        np.resize(x, (n, 8)).astype(np.uint8),
        np.resize(y, (n, 2)),
        np.resize(mask, n),
        np.zeros(n, bool),
        np.arange(n) / 50,
        ("a", "b"),
    )


def test_dandi_manifest_and_independence():
    validate_manifest()
    _, r = dataset()
    with pytest.raises(ValueError):
        check_runs([r, r])
    earlier = replace(r, key="20200101")
    check_runs([earlier, r])
    for other in [
        earlier,
        replace(r, dataset="other"),
        replace(r, targets=("b", "a")),
        replace(r, channel_key="different"),
    ]:
        with pytest.raises(ValueError):
            check_runs([earlier, other])


def test_request_complete_denied_and_truncated():
    m, r = dataset(1220)
    for allowed in (True, False):
        c = Controller(m, "fixed")
        out = play(r, c, labels=allowed)
        assert out.stats["calibration_s"] == 20
        assert out.stats["occupied_s"] == 20
        assert out.stats["unfilled_s"] == 0
        assert c.occupied == 1000
        assert c.labels == (
            int(r.mask[:450].sum() + r.mask[500:950].sum()) if allowed else 0
        )
        assert [a["released"] for a in out.stats["releases"]] == [500, 1000]
        assert out.windows[-1]["quality"] is None
        assert c.closed
        with pytest.raises(RuntimeError):
            c.push(r.x[0])
    m, short = dataset(675)
    s = play(short, Controller(m, "fixed")).stats
    assert (
        s["occupied_s"] == 13.5 and s["unfilled_s"] == 6.5 and s["calibration_s"] == 20
    )
    assert s["ledger"][0]["status"] == "truncated" and s["service_r2"] is None


def test_no_free_feedback_and_no_future():
    m, r = dataset(1800)
    unpaid = PaidLabels(r, np.zeros(len(r.x), bool), np.ones(len(r.x), bool), True)
    unpaid.now = 500
    with pytest.raises(RuntimeError):
        unpaid(0, 450)
    c = Controller(m, "running")
    for row in r.x:
        c.push(row, feedback=lambda *_: pytest.fail("unexpected feedback"))
    d = Controller(m, "fixed")
    for row in r.x[:499]:
        d.push(row)
    with pytest.raises(ValueError):
        d.push(r.x[499], feedback=lambda *_: (np.array([450]), r.y[:1]))


def test_prefix_and_label_mutation_invariance():
    m, r = dataset(2600)
    altered_x = r.x.copy()
    altered_x[1400:] = 0
    altered_y = r.y.copy()
    altered_y[~r.mask] = 1e6
    altered_y[450:500] = 1e6
    altered_y[950:] = 1e6

    def execute(x, y):
        c = Controller(m, "fixed")

        def gate(a, b):
            k = np.flatnonzero(r.mask[a:b]) + a
            return k, y[k]

        return np.array([c.push(u, feedback=gate).prediction for u in x]), c.requests

    actual, log = execute(r.x, r.y)
    changed, otherlog = execute(altered_x, altered_y)
    np.testing.assert_array_equal(actual[:1400], changed[:1400])
    assert log == otherlog
    changed, _ = execute(r.x, altered_y)
    np.testing.assert_array_equal(actual, changed)


def test_paid_candidate_is_reverted_or_retained_after_independent_audit():
    m, r = dataset(1250)
    for favorable in [False, True]:
        c = Controller(m, "fixed")

        def gate(a, b):
            # Only previously presented features. Deliberately choose audit outcomes.
            if a == 0:
                label = c.active(c.z[: b - a]) + 10
            else:
                label = (c.active if favorable else c.saved)(c.z[: b - a])
            return np.arange(a, b), label

        updates = [c.push(row, feedback=gate).event for row in r.x]
        assert updates[499]["action"] == "recalibrate"
        assert updates[999]["action"] == ("accept" if favorable else "rollback")
        assert c.charged_seconds == 20 and c.labels == 900


def test_timing_and_gaps():
    m, r = dataset(2400)
    clock = r.clock.copy()
    clock[720:] += 4
    out = play(replace(r, clock=clock), Controller(m, "fixed"), fault="timing")
    assert out.stats["ledger"][0]["status"] == "interrupted"
    assert out.stats["occupied_s"] == 14.4
    assert out.stats["calibration_s"] == 20
    assert out.stats["abstentions"] == 60
    assert out.windows[2]["break_before"]
    assert out.stats["downtime_s"] >= 14.4
    assert not recovery(
        [
            dict(start=0, end=500, quality=0.7, service_bins=500),
            dict(start=500, end=1000, quality=0.7, service_bins=500, break_before=True),
        ],
        0,
        0.4,
        1000,
    )["recovered"]


def test_injected_conditions_do_not_pollute_recordings():
    _, r = dataset()
    original = r.x.copy()
    loss, p, _ = deliver(r, "loss")
    perm, _, _ = deliver(r, "swap")
    burst, _, _ = deliver(r, "burst")
    late, on, _ = deliver(r, "timing")
    assert p.all() and (loss[500:1500].sum(0) == 0).sum() == 2
    np.testing.assert_array_equal(perm.sum(1), original.sum(1))
    assert burst.max() >= 12
    assert (late[~on] == 0).all() and (~on).sum() == 60
    np.testing.assert_array_equal(r.x, original)


def test_all_policies_and_explicit_unknowns():
    m, r = dataset()
    limits = Limits(0.01, 0.01, 0.01, 0.2)
    outcomes = []
    for name in POLICIES:
        c = Controller(m, name, limits=limits, ordinal=2)
        o = play(r, c)
        outcomes.append(o)
        a = o.stats
        assert a["requests"] == int(
            name not in ("running", "align", "retain", "odd", "no_request")
        )
        assert a["bins"] == sum(row["end"] - row["start"] for row in o.windows)
        assert a["updates"] >= a["harmful"] + a["unknown"]
        assert a["occupied_s"] <= a["calibration_s"]
        assert a["occupied_s"] <= a["downtime_s"]
    common(r, outcomes)
    assert len({o.stats["common_bins"] for o in outcomes}) == 1
    with pytest.raises(ValueError):
        Controller(m, "oracle")
    z = np.zeros((WINDOW, m.weight.shape[0]))
    moments = Moments(m)
    moments.observe(z)
    assert np.isfinite(moments.transform(1, 0.3)(z)).all()


def test_bad_sample_and_closure():
    m, r = dataset()
    c = Controller(m)
    assert not c.push(None).available
    assert not c.push(np.full(m.channels, np.nan)).available
    with pytest.raises(ValueError):
        c.push(np.zeros(2))
    c.close()
    c.close()
    assert c.abstentions == 2 and c.t == 2

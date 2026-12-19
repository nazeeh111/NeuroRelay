"""Matched controls must differ only through their paid corrections and service."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from neurorelay import Model, open_session
from neurorelay.alternatives import Nonlinear
from neurorelay.handoff import ClippedMLP
from study.feedback import ARMS, compare
from study.feedback_analysis import characterize, meets, validate
from study.recordings import Run
from study.replay import play


def example(n=2000):
    x = np.resize(np.array([1, 2, 4], np.uint8), (n, 1))
    return Run(
        "sim",
        "20201201",
        x,
        np.full((n, 1), 5.0),
        np.ones(n, bool),
        np.zeros(n, bool),
        np.arange(n) / 50,
        ("a",),
    )


def model(policy):
    prior = Model(
        np.zeros(1),
        np.ones(1),
        np.zeros((1, 1)),
        np.zeros(1),
        np.ones((1, 1)),
        np.array([0, 1]),
    )
    zero = Nonlinear(np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), np.zeros(1))
    return ClippedMLP(prior, zero, policy)


@pytest.mark.parametrize("audit_target,status", [(5, "accepted"), (-5, "reverted")])
def test_refresh_and_correct_residual_baseline(audit_target, status):
    r = example()
    r.x[500:1000] += 9
    r.y[500:1000] = audit_target
    r.y[1000:] += np.sin(np.arange(1000))[:, None]
    fixed = play(r, model("fixed"), keep_offline=True, audit_base=True)
    unpaid = play(r, model("no_request"), keep_offline=True, audit_base=True)
    assert fixed.stats["ledger"][0]["status"] == status
    assert fixed.windows[1]["audit_refresh"]
    assert fixed.stats["calibration_s"] == 20
    for a, b in zip(fixed.base_history, unpaid.base_history):
        np.testing.assert_array_equal(a.center, b.center)
        np.testing.assert_array_equal(a.scale, b.scale)
    if status == "reverted":
        np.testing.assert_array_equal(fixed.offline[1000:], unpaid.offline[1000:])
    else:
        assert np.all(fixed.offline[1000:] > 0)
        if fixed.valid[1000:1500].all():
            assert fixed.windows[1]["commit_delta"] > 0


def test_seven_policies_share_the_released_weights_and_transform(monkeypatch):
    # Exact quotas require on-time eligibility. Use a deterministic clock
    # in this fixture only. The recorded runner always measures wall time.
    monkeypatch.setattr("study.feedback.play", partial(play, timer=lambda: 0))
    d = Path("results/m1a")
    rng = np.random.default_rng(920)
    n = 2511
    r = Run(
        "m1a",
        "20121017",
        rng.integers(1, 4, (n, 64), dtype=np.uint8),
        rng.normal(size=(n, 16)),
        np.ones(n, bool),
        np.zeros(n, bool),
        np.arange(n) / 50,
        tuple(str(k) for k in range(16)),
        json.loads((d / "decoder.json").read_text())["order"],
    )
    out = compare(r, d, True)
    assert tuple(out) == ARMS
    report = json.loads((d / "report.json").read_text())
    report.update(results=[v.stats for v in out.values()], test=[r.audit()])
    for row in report["results"]:
        validate(row, r.dataset, report["learning"])
    analysis = characterize(report)
    # A single date and an unpopulated comparison can never certify timing.
    assert not meets(analysis["pairs"]["no_request_minus_fixed"])
    assert not meets(analysis["pairs"]["matched_minus_cap_delayed"], timing=True)
    assert not meets(None, timing=True)
    damaged = {**out["relay"].stats, "base_checks": 4}
    with pytest.raises(ValueError, match="boundary"):
        validate(damaged, r.dataset, report["learning"])
    assert out["no_request"].stats["requests"] == 0
    for k in ("fixed", "delayed"):
        assert out[k].stats["labels"] == 900
        assert out["cap_" + k].stats["labels"] == 75
    assert all(v.stats["base_checks"] == 5 for v in out.values())
    prior = open_session(d, decoder="startup", handoff="continue")
    old = play(r, prior, keep_offline=True)
    np.testing.assert_array_equal(out["no_request"].offline, old.offline)
    with pytest.raises(ValueError, match="unsupported clipped"):
        open_session(d, decoder="clipped", policy="retain")


def test_a_missing_animal_or_identical_start_cannot_prove_better_timing():
    from copy import deepcopy

    v = {
        "mean": 0.04,
        "interval": [0.02, 0.06],
        "subjects": dict.fromkeys("CJMT", 0.04),
    }
    costs = {
        k: {"mean": 0}
        for k in ("service", "availability", "occupied_s", "calibration_s")
    }
    case = dict(
        files=9,
        same_start=2,
        animals=list("CJMT"),
        within_budget=True,
        effects=dict(r2=deepcopy(v), offline_r2=deepcopy(v), **costs),
    )
    assert meets(case, pooled=True, timing=True)
    without_j = deepcopy(case)
    without_j["animals"].remove("J")
    for k in ("r2", "offline_r2"):
        del without_j["effects"][k]["subjects"]["J"]
    assert not meets(without_j, pooled=True, timing=True)
    identical = deepcopy(case)
    identical["same_start"] = 9
    assert not meets(identical, pooled=True, timing=True)
    case["effects"]["offline_r2"].update(mean=0.0, interval=[0.0, 0.0])
    assert not meets(case, pooled=True, timing=True)


def test_commit_uses_refreshed_nonconstant_base_on_the_same_third_block():
    from study.replay import r2

    r = example(1500)
    r.x[500:1000] += 9
    r.y[:, 0] = 18 + np.sin(np.arange(1500))
    head = Nonlinear(
        np.ones((1, 1)), np.full(1, 4.0), np.ones((1, 1)), np.full(1, -4.0)
    )

    def replay(policy):
        return play(
            r,
            ClippedMLP(model(policy).model, head, policy),
            timer=lambda: 0,
            keep_offline=True,
            audit_base=True,
        )

    paid = replay("fixed")
    baseline = replay("no_request")
    assert paid.stats["ledger"][0]["status"] == "accepted"
    mask = r.mask[1000:]

    def score(values):
        return r2(r.y[1000:], values, mask)

    actual = score(paid.offline[1000:])
    expected = actual - score(baseline.offline[1000:])
    old = paid.base_history[0](r.x[1000:].astype(float))
    assert abs(expected - (actual - score(old))) > 0.02
    assert paid.windows[1]["commit_delta"] == pytest.approx(expected)


def test_late_clipped_request_bills_all_time_and_withholds_already_arrived_row():
    r = example(2600)
    elapsed = np.full(len(r.x), 1000, dtype=int)
    elapsed[1499] = 25_000_000
    ticks = iter(np.column_stack([np.zeros_like(elapsed), elapsed]).ravel().tolist())
    v = play(r, model("delayed"), timer=lambda: next(ticks)).stats
    assert v["requests"] == 1 and v["calibration_s"] == v["occupied_s"] == 20
    assert v["request_late_bins"] == v["deadline_misses"] == 1
    assert v["ledger"][0]["fit_labels"] == 449
    assert v["ledger"][0]["audit_labels"] == 450
    assert v["labels"] == 899 and v["downtime_s"] == pytest.approx(20.02)

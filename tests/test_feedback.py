"""Matched controls must differ only through their paid corrections and service."""

import json
from pathlib import Path

import numpy as np
import pytest

from neurorelay import Model, open_session
from neurorelay.alternatives import Nonlinear
from neurorelay.handoff import ClippedMLP
from study.feedback import ARMS, compare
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


def test_seven_policies_share_the_released_weights_and_transform():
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

"""The comparison must freeze exactly what the last valid startup bin used."""

import json
from pathlib import Path

import numpy as np
import pytest

from neurorelay import Limits, Model, open_session
from neurorelay.alternatives import Nonlinear
from neurorelay.handoff import HandoffMLP
from study.handoff import check_reference, compare
from study.recordings import Run
from study.replay import play
from study.transition import transition


def small(mode):
    prior = Model(
        np.zeros(1),
        np.ones(1),
        np.ones((1, 1)),
        np.zeros(1),
        np.eye(1),
        np.array([0, 1]),
    )
    head = Nonlinear(np.ones((1, 1)), np.zeros(1), np.ones((1, 1)), np.zeros(1))
    return HandoffMLP(prior, head, mode, limits=Limits(1e6, 1e6, 1e6))


def test_old_head_can_be_unchanged_while_the_effective_transform_changes():
    for mode in ["switch", "hold", "continue"]:
        net = small(mode)
        for _ in range(499):
            net.push([0])
        row = net.push([250])
        assert row.prediction[0] == 4
        assert row.event["changed"] == (mode != "hold")
        tick = net.push([10])
        if mode == "switch":
            assert tick.prediction[0] == 10 and row.event["action"] == "end_startup"
        elif mode == "hold":
            assert tick.prediction[0] == 4
        else:
            center = 250 / 510
            scale = np.sqrt((250**2 + 10) / 510 - center**2)
            assert tick.prediction[0] == pytest.approx((10 - center) / scale)
        for _ in range(499):
            net.push([0])
        if mode == "hold":
            assert net.push([10]).prediction[0] == 10
        net.interrupt()
        assert net.startup_rule is None and not net.holding
        assert net.push([10]).prediction[0] == 4


def test_no_paid_or_unrelated_control_can_be_substituted():
    with pytest.raises(ValueError, match="without requests"):
        open_session(".", decoder="startup", policy="fixed", handoff="switch")
    with pytest.raises(ValueError, match="without requests"):
        open_session(".", decoder="ridge", handoff="continue")
    with pytest.raises(ValueError, match="unknown startup"):
        small("other")


@pytest.mark.parametrize("fault", ["natural", "timing", "endpoint", "burst"])
def test_actual_checkpoint_replays_hold_and_reference_without_any_feedback(fault):
    d = Path("results/m2")

    def original():
        return open_session(d, decoder="startup", policy="no_request")

    rng = np.random.default_rng(2265)
    n = 1751
    x = rng.integers(0, 4, size=(n, 96), dtype=np.uint8)
    y = rng.normal(size=(n, 2))
    r = Run(
        "m2",
        "20201124",
        x,
        y,
        np.ones(n, bool),
        np.zeros(n, bool),
        np.arange(n) / 50,
        ("x", "y"),
        channel_key=json.loads((d / "decoder.json").read_text())["order"],
    )
    a = compare(r, d, True, fault)
    assert all(v.stats["requests"] == 0 and v.stats["labels"] == 0 for v in a.values())
    reference = play(r, original(), fault=fault, keep_offline=True)
    np.testing.assert_array_equal(reference.offline, a["switch"].offline)
    assert a["hold"].windows[0]["harm_delta"] is None
    if fault == "natural":
        baseline = transition(r, original())
        check_reference(baseline, a)
        switch = a["switch"]
        if switch.valid[500:1000].all():
            assert switch.windows[0]["harm_delta"] == pytest.approx(
                baseline[-1], abs=1e-6
            )
        # Absent labels must stay unknown, not a free negative or zero.
        r.mask[500:1000] = False
        assert transition(r, original())[-3:] == [None, None, None]

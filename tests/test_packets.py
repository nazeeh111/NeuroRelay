from dataclasses import replace

import numpy as np
import pytest

from neurorelay import Controller, PacketGuard, fit
from neurorelay.__main__ import example
from study.analyze import audit_row
from study.recordings import Run
from study.replay import deliver, play


def simulation():
    train, (x, y, mask) = example()
    r = Run(
        "m2",
        "20200102Run1",
        x.astype(np.uint8),
        y,
        mask,
        np.zeros(len(x), bool),
        np.arange(len(x)) * 0.02,
        ("v1", "v2"),
    )
    return fit([train]), r


def test_guard_is_stateless_for_prediction_and_preserves_missing():
    model, r = simulation()
    g = PacketGuard(model)
    assert g(None) is None
    x = r.x[3].copy()
    x[:] = 120
    y = g(x)
    assert np.all(x == 120)
    assert np.array_equal(y, g.center)
    assert g.packets == 1 and g.channels == 8
    with pytest.raises(ValueError):
        g(np.full(8, 1024))
    g = PacketGuard(model)
    out = play(r, Controller(model, "no_request"), packet_guard=g, fault="burst")
    assert out.stats["repaired_bins"] >= 200
    assert out.stats["repaired_values"] == sum(
        a["repaired_values"] for a in out.windows
    )
    assert out.stats["requests"] == 0
    audit_row(out.stats)


def test_m2_bin_end_alignment():
    model, r = simulation()
    new, valid, origin = deliver(r, "endpoint")
    assert not valid[0] and valid[1:].all() and origin == 0
    np.testing.assert_array_equal(new[1:], r.x[:-1])
    out = play(r, Controller(model, "fixed"), fault="endpoint")
    assert out.stats["abstentions"] == 1
    assert out.stats["calibration_s"] == 20
    assert out.stats["labels"] == int(r.mask[1:450].sum() + r.mask[500:950].sum())
    np.testing.assert_array_equal(out.pred[0], model.intercept)
    audit_row(out.stats)
    with pytest.raises(ValueError):
        deliver(replace(r, dataset="m1a"), "endpoint")

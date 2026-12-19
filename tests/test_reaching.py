import numpy as np
import pytest

from neurorelay import open_session
from study.probe import groups, parts
from study.reaching import in_trials, match_clock


def test_release_accounting():
    groups_by_task = groups()
    assert len({k[0] for k in groups_by_task}) == 4
    assert sum(len(v) - 2 for v in groups_by_task.values()) == 97
    for k, assets in groups_by_task.items():
        assert [parts(a) for a in assets] == sorted(parts(a) for a in assets)


def test_ties_and_missing_labels_are_not_interpolated():
    t = np.array([0, 0.01, 0.02, 0.02, 0.03, 0.05, 0.06, 0.07, 0.08])
    grid, ids, n = match_clock(t)
    np.testing.assert_allclose(grid, [0.02, 0.04, 0.06, 0.08])
    np.testing.assert_array_equal(n, [2, 0, 1, 1])
    np.testing.assert_array_equal(ids[n == 1], [6, 8])
    with pytest.raises(ValueError):
        match_clock([0, 0.1])
    np.testing.assert_array_equal(
        in_trials(grid, np.array([0.02, 0.04]), np.array([0.05, 0.08])),
        [True, True, True, False],
    )


def test_startup_is_causal_and_joins_running_baseline():
    rng = np.random.default_rng(4)
    sample = rng.poisson(1.1, size=(1208, 96))
    a = open_session("results/m2", decoder="mlp")
    b = open_session("results/m2", decoder="startup")

    def forward(c, x):
        return np.stack([c.push(row).prediction for row in x])

    pa = forward(a, sample)
    pb = forward(b, sample)
    assert not np.allclose(pa[:500], pb[:500])
    np.testing.assert_array_equal(pa[500:], pb[500:])
    b.interrupt()
    np.testing.assert_array_equal(pb[:200], forward(b, sample[:200]))
    assert b.charged_seconds == 0

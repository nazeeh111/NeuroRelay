import numpy as np

from neurorelay import fit
from neurorelay.__main__ import example
from neurorelay.alternatives import MLP, Kalman, Nonlinear, fit_kalman
from study.partition import fingerprint, split


def test_split():
    for name, counts in [("m1a", (2, 5)), ("m1b", (2, 6)), ("m2", (4, 9))]:
        train, test = split(name)
        assert (len(train), len(test)) == counts
        assert not any("minival" in x["path"] for x in train + test)


def test_classical_models_and_mlp():
    train, (x, _, _) = example()
    model = fit([train], penalty=0.0)
    assert fingerprint(model) == fingerprint(fit([train], penalty=0.0))
    head = Nonlinear(
        np.eye(len(model.mean)),
        np.zeros_like(model.mean),
        model.weight,
        model.intercept,
    )
    for predictor in (MLP(model, head), Kalman(fit_kalman([train]))):
        first = predictor.push(x[0]).prediction
        for row in x[1:602]:
            assert np.isfinite(predictor.push(row).prediction).all()
        predictor.interrupt()
        np.testing.assert_allclose(first, predictor.push(x[0]).prediction)


def test_policy_is_portable_between_readouts():
    from neurorelay import Controller
    from study.recordings import Run
    from study.replay import play

    train, (x, y, mask) = example()
    model = fit([train])
    head = Nonlinear(
        np.eye(len(model.mean)),
        np.zeros_like(model.mean),
        model.weight,
        model.intercept,
    )
    run = Run(
        "sim",
        "20201231",
        x,
        y,
        mask,
        np.zeros(len(x), bool),
        np.arange(len(x)) * 0.02,
        ("a", "b"),
    )
    for policy in ("fixed", "relay", "no_request", "full_fit"):
        m = play(run, MLP(model, head, policy))
        plain = play(run, Controller(model, policy))
        assert m.stats["requests"] == plain.stats["requests"]
        assert m.stats["labels"] == plain.stats["labels"]
        assert m.stats["occupied_s"] == plain.stats["occupied_s"]


def test_interval_does_not_overstate_short_followup():
    from study.recordings import Run
    from study.replay import interval

    x, y, mask = next(example())
    run = Run(
        "sim",
        "20201231",
        x,
        y,
        mask,
        np.zeros(len(x), bool),
        np.arange(len(x)) * 0.02,
        ("a", "b"),
    )
    assert interval(run, y, y)["r2"] is None
    n = 7111
    y = np.resize(y, (n, 2))
    run = Run(
        "sim",
        "20201231",
        np.resize(x, (n, 8)),
        y,
        np.ones(n, bool),
        np.zeros(n, bool),
        np.arange(n) * 0.02,
        ("a", "b"),
    )
    out = interval(run, y, y)
    assert out["r2"] == [1.0, 1.0] and out["relay_difference"] == [0.0, 0.0]


def test_public_model_api(tmp_path):
    from pathlib import Path
    from shutil import copyfile

    import pytest

    from neurorelay import open_session

    directory = Path("results/m2")
    if not directory.exists():
        pytest.skip("not built yet")
    counts = np.zeros(96, np.uint8)
    for name in ("ridge", "kalman", "mlp"):
        active = open_session(directory, decoder=name, cohort="m2")
        assert active.push(counts).prediction.shape == (2,)
    with pytest.raises(ValueError):
        open_session(directory, cohort="m1a")
    with pytest.raises(ValueError):
        open_session(directory, channel_key="wrong-order")
    for f in ("decoder.json", "receipt.json", "decoder.npz"):
        copyfile(directory / f, tmp_path / f)
    with (tmp_path / "decoder.npz").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        open_session(tmp_path)

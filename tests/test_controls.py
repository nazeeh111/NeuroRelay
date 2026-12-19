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

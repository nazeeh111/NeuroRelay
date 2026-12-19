import numpy as np

from neurorelay import Model, Stream, fit
from neurorelay.__main__ import demo, example
from neurorelay.decoder import bank


def test_batch_parity_reset_and_checkpoint(tmp_path):
    train, (x, _, _) = example()
    model = fit([train])
    path = tmp_path / "decoder.npz"
    model.save(path)
    d = Stream(Model.load(path))
    np.testing.assert_allclose(
        bank(x), np.array([d.features(row) for row in x]), atol=1e-12
    )
    d.reset()
    np.testing.assert_allclose(d.predict(x[0]), Stream(model).predict(x[0]))


def test_masked_labels_are_invisible():
    x, y, mask = next(example())
    m = fit([(x, y, mask)])
    y[~mask] = np.nan
    np.testing.assert_array_equal(m.weight, fit([(x, y, mask)]).weight)


def test_example():
    r = demo()
    assert r["calibration_seconds"] == r["downtime_seconds"] == 5
    assert r["post_calibration_r2"] > 0.95

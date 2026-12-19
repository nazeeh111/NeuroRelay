from pathlib import Path

import numpy as np
import pytest

from study.identity import pair, summarize
from study.recordings import Run


def test_identity_compares_every_predicted_bin_and_every_eligible_index():
    import json

    folder = Path("results/m2")
    meta = json.loads((folder / "decoder.json").read_text())
    n = 2237
    rng = np.random.default_rng(73)
    r = Run(
        "m2",
        "20201124Run1",
        rng.integers(8, 12, size=(n, 96), dtype=np.uint8),
        rng.normal(size=(n, 2)),
        np.ones(n, bool),
        np.zeros(n, bool),
        np.arange(n) / 50,
        ("x", "y"),
        channel_key=meta["order"],
    )
    ordinary, capped = (pair(r, folder, cap) for cap in (False, True))
    assert ordinary[0] == ordinary[1] == [1500, 737, 450, 0, "truncated"]
    assert capped[0] == capped[1] == [1500, 737, 50, 0, "truncated"]
    s = summarize([[r.dataset, r.key, n, ordinary, capped]])["all_capped"]
    assert s["calibration_s"] == 40 and s["labels"] == 100
    assert s["predictions_compared"] == n
    assert s["occupied_s"] == pytest.approx(29.48)
    assert s["unfilled_s"] == pytest.approx(10.52)

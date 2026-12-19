"""Real first-to-second-date rehearsal, kept out of the test set."""

import json
from pathlib import Path

from neurorelay import Controller, Model, fit
from neurorelay.controller import TUNED_LAGS, TUNED_PENALTY

from .partition import checkpoint, fingerprint, prepare, setup, training_rows
from .recordings import check_runs
from .replay import common, play


def main():
    train, assets, limits = setup("m1a", rehearsal=True)
    model = fit(training_rows(train), lags=TUNED_LAGS, penalty=TUNED_PENALTY)
    meta = checkpoint(model, limits, train, "private/rehearsal")
    restored = Model.load("private/rehearsal/decoder.npz")
    assert fingerprint(restored) == meta["parameters_sha256"]
    test = prepare("m1a", assets[0])
    check_runs(train + [test])
    results = [
        play(test, Controller(restored, p, limits=limits))
        for p in ("running", "relay", "fixed")
    ]
    common(test, results)
    assert results[-1].stats["calibration_s"] == results[-1].stats["occupied_s"] == 20
    data = dict(
        transition=[train[-1].key, test.key],
        model=meta,
        tests=[r.stats for r in results],
    )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/smoke.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

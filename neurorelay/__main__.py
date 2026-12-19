"""Offline checks, with no external data or services."""

import argparse
import json

import numpy as np

from .controller import Controller
from .decoder import DT, bank, fit


def example():
    """Two artificial runs, identical tuning with a firing-rate shift."""
    rng = np.random.default_rng(14)
    w = rng.normal(size=(8, 2))
    for change in [0, 0.55]:
        x = rng.poisson(0.9 + change, size=(1500, 8))
        y = (bank(x)[:, :8] - 0.9 - change) @ w
        yield x, y, np.arange(len(x)) % 7 != 0


def demo():
    train, (x, y, mask) = example()
    model = fit([train])
    decoder = Controller(model, "fixed")
    delivered = 0

    def paid(start, stop):
        nonlocal delivered
        ids = np.flatnonzero(mask[start:stop]) + start
        delivered += len(ids)
        return ids, y[ids]

    available = []
    predictions = []
    for i, row in enumerate(x):
        frame = decoder.push(row, feedback=paid)
        if not frame.calibrating and frame.available and mask[i]:
            available.append(i)
            predictions.append(frame.prediction)
    decoder.close()
    target = y[available]
    score = (
        1
        - np.square(np.asarray(predictions) - target).sum()
        / np.square(target - target.mean(0)).sum()
    )
    return dict(
        source="synthetic",
        sessions=2,
        policy=decoder.policy,
        requests=len(decoder.requests),
        calibration_seconds=decoder.charged_seconds,
        labels=delivered,
        downtime_seconds=decoder.occupied * DT,
        post_calibration_r2=float(score),
        ledger=decoder.requests,
    )


def main():
    parser = argparse.ArgumentParser(prog="neurorelay")
    parser.add_argument("operation", choices=["demo"])
    parser.parse_args()
    print(json.dumps(demo(), indent=2))


if __name__ == "__main__":
    main()

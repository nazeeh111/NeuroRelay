"""Offline checks, with no external data or services."""

import argparse
import json

import numpy as np

from .decoder import DT, Stream, bank, fit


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
    decoder = Stream(model)
    duration = 250
    before = []
    # A single fixed request starting at the session boundary. No retroactive labels.
    for t in range(duration):
        pred = decoder.predict(x[t])
        if mask[t]:
            before.append(y[t] - pred)
    bias = np.mean(before, axis=0)
    predictions = np.stack([decoder.predict(u) + bias for u in x[duration:]])
    selection = mask[duration:]
    target = y[duration:][selection]
    score = (
        1
        - np.square(predictions[selection] - target).sum()
        / np.square(target - target.mean(0)).sum()
    )
    return dict(
        source="synthetic",
        sessions=2,
        requests=1,
        calibration_seconds=duration * DT,
        labels=len(before),
        downtime_seconds=duration * DT,
        post_calibration_r2=float(score),
    )


def main():
    parser = argparse.ArgumentParser(prog="neurorelay")
    parser.add_argument("operation", choices=["demo"])
    parser.parse_args()
    print(json.dumps(demo(), indent=2))


if __name__ == "__main__":
    main()

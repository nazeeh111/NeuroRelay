"""Small development search. Date two is never a replay test date."""

import json
from pathlib import Path

import numpy as np

from neurorelay import fit
from neurorelay.adaptation import Moments, Readout, residual
from neurorelay.decoder import bank

from .recordings import check_runs, files, load

LAGS = [(0, 3, 8, 16, 30), (0, 3, 6, 9, 12, 16, 22, 30), (0, 3, 8, 16, 30, 50)]
MIXES = [(0.0, 0.0), (0.6, 0.0), (0.85, 0.0), (1.0, 0.0), (1.0, 0.3), (1.0, 0.7)]
PENALTIES = [0.01, 0.08, 0.4, 1.0]
PATCH = [1.0, 4.0, 16.0, 64.0]


def score(t, p):
    return round(
        float(1 - np.square(t - p).sum() / np.square(t - t.mean(axis=0)).sum()), 6
    )


def main():
    train, test = [load("m1a", a) for a in files("m1a")[:2]]
    check_runs([train, test])
    x, y, mask = test.rows(752)
    grid = []
    for lags in LAGS:
        for penalty in PENALTIES:
            model = fit([train.rows(906)], lags=lags, penalty=penalty)
            z = (bank(x, lags) - model.mean) / model.scale
            moments = Moments(model)
            pred = np.empty((len(MIXES), len(z), y.shape[1]))
            active = [Readout(model.weight, model.intercept)] * len(MIXES)
            for i in range(0, len(z), 500):
                u = z[i : i + 500]
                for j, a in enumerate(active):
                    pred[j, i : i + len(u)] = a(u)
                moments.observe(u)
                active = [moments.transform(*mix) for mix in MIXES]
            grid.append(
                dict(
                    lags=lags,
                    penalty=penalty,
                    scores=[score(y[mask], p[mask]) for p in pred],
                )
            )
    best = max(grid, key=lambda row: row["scores"][3])
    model = fit([train.rows(906)], lags=best["lags"], penalty=best["penalty"])
    z = (bank(x, best["lags"]) - model.mean) / model.scale
    trials = []
    attempts = 0
    moments = Moments(model)
    for i in range(0, len(z) - 1499, 1500):
        moments.observe(z[i : i + 500])
        a = moments.transform(1.0, 0.0)
        attempts += 1
        m = mask[i + 500 : i + 1000]
        v = mask[i + 1000 : i + 1500]
        if m.sum() >= 50 and v.sum() >= 25:
            z1 = z[i + 500 : i + 1000][m]
            y1 = y[i + 500 : i + 1000][m]
            z2 = z[i + 1000 : i + 1500][v]
            y2 = y[i + 1000 : i + 1500][v]
            denom = max(float(np.square(a(z2) - y2).sum()), 1e-10)
            trials.append(
                [
                    float(
                        np.square(a.plus(residual(z1, y1, a, p))(z2) - y2).sum() / denom
                    )
                    for p in PATCH
                ]
            )
        moments.observe(z[i + 500 : i + 1000])
        moments.observe(z[i + 1000 : i + 1500])
    report = dict(
        train=train.key,
        development=test.key,
        grid=grid,
        mixes=MIXES,
        choice=best,
        patches=PATCH,
        attempts=attempts,
        development_seconds=attempts * 20,
        usable=len(trials),
        median_mse_ratio=np.median(trials, axis=0).tolist(),
        mean_mse_ratio=np.mean(trials, axis=0).tolist(),
    )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/tune.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

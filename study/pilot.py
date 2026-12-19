"""Descriptive first-date pilot. No policy search or later replay labels."""

import json
from pathlib import Path

import numpy as np

from neurorelay import fit
from neurorelay.decoder import bank

from .recordings import files, load


def describe(x):
    if not len(x):
        return {}
    return {
        str(k): round(float(np.percentile(x, k)), 6)
        for k in (0, 5, 10, 25, 50, 75, 90, 95, 99, 100)
    }


def main():
    r = load("m1a", files("m1a")[0])
    cut = int(len(r.x) * 0.65)
    model = fit([r.rows(end=cut)])
    x, y, mask = r.rows(cut)
    z = (bank(x) - model.mean) / model.scale
    p = z @ model.weight + model.intercept
    c = model.channels
    pilot = dict(input=r.audit(), training_bins=cut, windows={})
    for sec in [4, 6, 10, 15, 20, 30]:
        w = 50 * sec
        rows = []
        for i in range(0, len(x) - w + 1, w):
            u = z[i : i + w, :c]
            v = mask[i : i + w]
            t = y[i : i + w][v]
            mse = np.square(p[i : i + w][v] - t).sum()
            sst = np.square(t - t.mean(0)).sum() if v.any() else 0
            rows.append(
                dict(
                    usable=int(v.sum()),
                    mean=float(np.linalg.norm(u.mean(0)) / np.sqrt(c)),
                    spread=float(
                        np.linalg.norm(u.std(0) - np.sqrt(model.cov.diagonal()))
                        / np.sqrt(c)
                    ),
                    corr=float(
                        np.linalg.norm(np.cov(u.T) - model.cov)
                        / np.linalg.norm(model.cov)
                    ),
                    r2=1 - mse / sst if sst > 0 and v.sum() >= 50 else None,
                )
            )
        pilot["windows"][sec] = dict(
            count=len(rows),
            **{k: describe([v[k] for v in rows if v[k] is not None]) for k in rows[0]},
        )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/pilot.json").write_text(
        json.dumps(pilot, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(pilot, indent=2))


if __name__ == "__main__":
    main()

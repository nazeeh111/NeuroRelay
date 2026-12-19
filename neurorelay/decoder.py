"""Causal filter bank and regularized linear readout. All time axes run forward."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

DT = 0.02
# Disjoint boxcar histories. No centering or padding with future values.
LAGS = (0, 3, 8, 16, 30)


def bank(x, lags=LAGS):
    """Batch equivalent of Stream.features for an uninterrupted, unpadded run."""
    x = np.asarray(x, dtype=np.float64)
    sums = np.zeros((len(x) + lags[-1], x.shape[1]))
    np.cumsum(x, axis=0, out=sums[lags[-1] :])
    t = np.arange(len(x)) + lags[-1]
    return np.concatenate(
        [(sums[t - a] - sums[t - b]) / (b - a) for a, b in zip(lags, lags[1:])], axis=1
    )


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    intercept: np.ndarray
    cov: np.ndarray
    lags: np.ndarray

    @property
    def channels(self):
        return self.mean.size // (len(self.lags) - 1)

    def save(self, path):
        """Write numerical parameters only. Do not store training examples."""
        with Path(path).open("wb") as handle:
            np.savez_compressed(
                handle, **{k.name: getattr(self, k.name) for k in fields(self)}
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            names = {k.name for k in fields(cls)}
            if set(f.files) != names:
                raise ValueError("unexpected checkpoint members")
            model = cls(**{k: f[k] for k in names})
        d = model.mean.size
        if (
            model.mean.shape != (d,)
            or model.scale.shape != (d,)
            or d < 1
            or model.lags.ndim != 1
            or len(model.lags) < 2
            or model.lags[0] != 0
            or model.lags.dtype.kind != "i"
            or np.any(np.diff(model.lags) <= 0)
            or model.lags[-1] > 1000
            or d % (len(model.lags) - 1)
            or model.intercept.ndim != 1
            or model.weight.shape != (d, model.intercept.size)
            or model.cov.shape != (model.channels, model.channels)
            or np.any(model.scale <= 0)
            or any(not np.isfinite(getattr(model, k)).all() for k in names)
        ):
            raise ValueError("invalid checkpoint")
        return model


def fit(runs, *, penalty=0.08, lags=LAGS):
    """Fit a common ridge readout on (spikes, targets, permission mask) runs.

    Each run starts with empty temporal history. Only masked rows may supervise.
    The covariance of the first filter is a reference for online drift tests.
    """
    xs, ys, stats = [], [], []
    for spikes, targets, mask in runs:
        x = bank(spikes, lags)
        mask = np.asarray(mask, bool)
        if not np.isfinite(x).all() or not np.isfinite(targets[mask]).all():
            raise ValueError("nonfinite training observation")
        xs.append(x[mask])
        ys.append(targets[mask])
        stats.append(x)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if not len(y):
        raise ValueError("no permitted training targets")
    s = np.concatenate(stats)
    mu = s.mean(axis=0)
    sd = s.std(axis=0).clip(min=0.025)
    c = x.shape[1] // (len(lags) - 1)
    cov = np.atleast_2d(np.cov(((s[:, :c] - mu[:c]) / sd[:c]).T))
    z = (x - mu) / sd
    z0 = z.mean(axis=0)
    y0 = y.mean(axis=0)
    z -= z0
    g = z.T @ z + np.eye(z.shape[1]) * (penalty * len(z))
    if penalty < 0:
        raise ValueError("negative ridge penalty")
    w = (
        np.linalg.solve(g, z.T @ (y - y0))
        if penalty
        else np.linalg.lstsq(g, z.T @ (y - y0), rcond=1e-10)[0]
    )
    return Model(mu, sd, w, y0 - z0 @ w, cov, np.asarray(lags))


class Stream:
    """One mutable filter per stream. Recreate or reset at a recording boundary."""

    def __init__(self, model):
        self.model = model
        self.lags = model.lags
        self.widths = np.repeat(np.diff(self.lags), model.channels)
        self.reset()

    def reset(self):
        self.ring = np.zeros((int(self.lags[-1]) + 1, self.model.channels))
        self.cursor = 0
        self._indices = np.array(
            [(i - self.lags) % len(self.ring) for i in range(len(self.ring))]
        )

    def features(self, spikes):
        """Return this bin's unstandardized features after ingesting its counts."""
        last = self.cursor
        self.cursor = (self.cursor + 1) % len(self.ring)
        np.add(self.ring[last], spikes, out=self.ring[self.cursor])
        taps = self.ring[self._indices[self.cursor]]
        return (taps[:-1] - taps[1:]).ravel() / self.widths

    def predict(self, spikes):
        m = self.model
        return ((self.features(spikes) - m.mean) / m.scale) @ m.weight + m.intercept

"""Block boundaries change a linear readout, never its history of predictions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Limits:
    mean: float = 0.290968
    spread: float = 0.569064
    covariance: float = 1.933727
    floor: float = 0.373470

    def __post_init__(self):
        v = (self.mean, self.spread, self.covariance)
        if min(v) <= 0 or not np.isfinite([*v, self.floor]).all():
            raise ValueError("invalid drift limits")


def distance(z, reference, limits):
    """Use only standardized values of the shortest lag band."""
    c = len(reference)
    u = z[:, :c]
    diff = np.cov(u.T) - reference
    dm = np.linalg.norm(u.mean(axis=0)) / np.sqrt(c)
    ds = np.linalg.norm(u.std(axis=0) - np.sqrt(reference.diagonal())) / np.sqrt(c)
    dc = np.linalg.norm(diff) / max(np.linalg.norm(reference), 1e-9)
    ratios = (dm / limits.mean, ds / limits.spread, dc / limits.covariance)
    return tuple(float(v) for v in ratios)


def root(cov, inv=False):
    eig, v = np.linalg.eigh(0.7 * cov + 0.3 * np.eye(len(cov)))
    return (v * np.maximum(eig, 0.30) ** (-0.5 if inv else 0.5)) @ v.T


@dataclass(frozen=True)
class Readout:
    w: np.ndarray
    b: np.ndarray

    def __call__(self, z):
        return z @ self.w + self.b

    def plus(self, other):
        return Readout(self.w + other.w, self.b + other.b)


class Moments:
    """Past-block exponential moments with a pooled-training prior."""

    def __init__(self, model):
        self.model = model
        self.n = 0
        self.mean = np.zeros_like(model.mean)
        self.second = np.ones_like(model.mean)
        self.cross = model.cov.copy()
        self.color = root(model.cov)

    def observe(self, z, memory=12):
        c = self.model.channels
        self.n += 1
        gain = 1 / (min(self.n, memory) + 0.25)
        self.mean += gain * (z.mean(0) - self.mean)
        self.second += gain * ((z * z).mean(0) - self.second)
        self.cross += gain * ((z[:, :c].T @ z[:, :c]) / len(z) - self.cross)

    def transform(self, mix, align, layer=None):
        """Fold each lag's affine transform into the readout once per update."""
        m = self.model
        c = m.channels
        scale = np.sqrt(np.maximum(self.second - self.mean**2, 0.12)).clip(max=4.0)
        gain = 1 + mix * (1 / scale - 1)
        bias = -mix * self.mean / scale
        w, b = (m.weight, m.intercept) if layer is None else layer
        if align:
            corr = (self.cross - np.outer(self.mean[:c], self.mean[:c])) / np.outer(
                scale[:c], scale[:c]
            )
            transform = (1 - align) * np.eye(c) + align * root(
                corr, inv=True
            ) @ self.color
            w = (transform @ w.reshape(-1, c, w.shape[-1])).reshape(w.shape)
        return Readout(gain[:, None] * w, b + bias @ w)


def residual(z, y, baseline, penalty):
    """Residual least squares with an explicitly shrunk intercept and weights."""
    residuals = y - baseline(z)
    features = np.column_stack((z, np.ones(len(z)) * 2))
    gram = features.T @ features
    gram.flat[:: len(gram) + 1] += penalty * len(z)
    beta = np.linalg.solve(gram, features.T @ residuals)
    return Readout(beta[:-1], 2 * beta[-1])

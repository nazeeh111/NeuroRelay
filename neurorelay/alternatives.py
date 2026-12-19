"""Small CPU alternatives using exactly the same count stream and resets."""

from dataclasses import dataclass

import numpy as np

from .adaptation import Limits
from .controller import Controller, Step


@dataclass(frozen=True)
class Nonlinear:
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray

    def __call__(self, z):
        return np.maximum(0, z @ self.a + self.b) @ self.c + self.d

    def plus(self, other):
        return Patched(self, other)


@dataclass(frozen=True)
class Patched:
    head: Nonlinear
    patch: object

    def __call__(self, z):
        return self.head(z) + self.patch(z)

    def plus(self, other):
        return Patched(self.head, self.patch.plus(other))


class MLP(Controller):
    """One hidden layer with the same policy and exposures as the ridge arm."""

    def __init__(self, model, head, policy="running", *, limits=Limits(), ordinal=1):
        self.head = head
        super().__init__(model, policy, limits=limits, ordinal=ordinal)

    def _reset_state(self):
        super()._reset_state()
        self.active = self.mapping = self.head

    def _transform(self, mix):
        layer = self.moments.transform(1.0, mix, (self.head.a, self.head.b))
        return Nonlinear(layer.w, layer.b, self.head.c, self.head.d)


class Passive:
    """Common accounting interface for predictors without feedback."""

    calibrating = False
    charged_seconds = 0.0
    labels = 0
    occupied = 0
    active = None

    def __init__(self, fallback, limits):
        self.fallback = fallback
        self.limits = limits
        self.abstentions = 0
        self.requests = []
        self.closed = False
        self.t = 0
        self.interrupt()

    def push(self, counts, *, feedback=None):
        if self.closed:
            raise RuntimeError("recording is closed")
        self.t += 1
        if counts is None:
            self.abstentions += 1
            self.interrupt()
            return Step(self.fallback.copy(), False, False, None)
        return Step(self.predict(counts), True, False, None)

    def close(self):
        self.closed = True


class Kalman(Passive):
    """Steady-state linear Gaussian filter with dynamics fitted on adjacent labels."""

    policy = "kalman"

    def __init__(self, parameters, limits=Limits()):
        self.mean, self.transition, self.gain, self.center = parameters
        super().__init__(self.mean, limits)

    def interrupt(self):
        self.state = np.zeros_like(self.mean)

    def predict(self, counts):
        self.state = self.transition @ self.state + self.gain @ (counts - self.center)
        return self.mean + self.state


def fit_kalman(runs):
    """Fit y[t]=F y[t-1]+e; x[t]=H y[t]+v. Never join disjoint trials."""
    prev = []
    nxt = []
    ys = []
    xs = []
    for x, y, mask in runs:
        ok = mask[1:] & mask[:-1]
        prev.append(y[:-1][ok])
        nxt.append(y[1:][ok])
        xs.append(x[mask])
        ys.append(y[mask])
    x, y = np.concatenate(xs), np.concatenate(ys)
    center = x.mean(0)
    mean = y.mean(0)
    u, v = np.concatenate(prev) - mean, np.concatenate(nxt) - mean
    if not len(u):
        raise ValueError("need adjacent training labels")
    f = np.linalg.lstsq(u, v, rcond=1e-7)[0].T
    h = np.linalg.lstsq(y - mean, x - center, rcond=1e-7)[0].T
    q = np.atleast_2d(np.cov((v - u @ f.T).T))
    r = np.atleast_2d(np.cov((x - center - (y - mean) @ h.T).T))
    r += np.eye(len(r)) * max(float(np.trace(r) / len(r)) * 0.05, 1e-7)
    p = np.atleast_2d(np.cov(y.T))
    for _ in range(200):
        ahead = f @ p @ f.T + q
        k = np.linalg.solve(h @ ahead @ h.T + r, h @ ahead).T
        p = ahead - k @ h @ ahead
        p = (p + p.T) / 2
    return mean, (np.eye(len(mean)) - k @ h) @ f, k, center


class StartupMLP(MLP):
    """Use preceding samples during the first block, then ordinary MLP normalization."""

    def __init__(self, model, head, policy="running", *, limits=Limits(), ordinal=1):
        super().__init__(model, head, policy, limits=limits, ordinal=ordinal)

    def _reset_state(self):
        super()._reset_state()
        self.n_prior = 10
        self.total = np.zeros_like(self.model.mean)
        self.total2 = np.full_like(self.model.mean, 10.0)

    def _predict(self, z):
        if self.moments.n:
            return self.active(z)
        mean = self.total / self.n_prior
        sd = np.sqrt(np.maximum(self.total2 / self.n_prior - mean**2, 0.12))
        p = self.head(np.clip((z - mean) / sd, -4.0, 4.0))
        self.total += z
        self.total2 += z * z
        self.n_prior += 1
        return p

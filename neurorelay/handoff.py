"""Request-free alternatives for leaving startup. No test labels or clock lookahead."""

from dataclasses import dataclass

import numpy as np

from .adaptation import Limits
from .alternatives import Nonlinear, StartupMLP

HANDOFFS = ("switch", "hold", "continue")


@dataclass(frozen=True)
class ScaledHead:
    """An immutable snapshot of the mapping used for a single input."""

    head: Nonlinear
    center: np.ndarray
    scale: np.ndarray

    def __call__(self, z):
        return self.head(np.clip((z - self.center) / self.scale, -4.0, 4.0))


class HandoffMLP(StartupMLP):
    """Keep a reference to the last effective mapping for counterfactual scoring."""

    def __init__(self, model, head, handoff, *, limits=Limits()):
        if handoff not in HANDOFFS:
            raise ValueError("unknown startup handoff")
        self.handoff = handoff
        super().__init__(model, head, "no_request", limits=limits)

    def _reset_state(self):
        super()._reset_state()
        self.startup_rule = None
        self.holding = False

    def _predict(self, z):
        if self.moments.n:
            return self.active(z)
        center = self.total / self.n_prior
        scale = np.sqrt(np.maximum(self.total2 / self.n_prior - center**2, 0.12))
        self.startup_rule = ScaledHead(self.head, center, scale)
        result = self.startup_rule(z)
        self.total += z
        self.total2 += z * z
        self.n_prior += 1
        return result

    def _unlabeled(self, raw, ok):
        if self.handoff == "continue":
            if not ok:
                return "retain"
            m = self.moments
            if m.n == 1:
                # Use all preceding valid observations including the last input.
                m.mean[:] = self.total / self.n_prior
                m.second[:] = self.total2 / self.n_prior
            scale = np.sqrt(np.maximum(m.second - m.mean**2, 0.12))
            self.mapping = self.active = ScaledHead(self.head, m.mean.copy(), scale)
            self.normalized = True
            return "normalize"

        # The underlying decision and moment history stay identical in both
        # arms. Holding affects only predictions on the following block.
        resume = self.holding
        if resume:
            self.active = self.mapping
            self.holding = False
        action = super()._unlabeled(raw, ok)
        if self.handoff == "hold" and ok and self.moments.n == 1:
            self.holding = True
            self.active = self.startup_rule
            return "hold"
        if resume and action == "retain":
            return "resume"
        return action

    def _boundary(self, feedback):
        starting = self.moments.n == 0
        event = super()._boundary(feedback)
        if starting and self.moments.n:
            # The old map includes normalization and clipping. The last
            # effective rule also exists when the underlying head was retained.
            event["startup_boundary"] = True
            event["changed"] = self.active is not self.startup_rule
            if event["action"] == "retain":
                event["action"] = event["neural_action"] = "end_startup"
        return event

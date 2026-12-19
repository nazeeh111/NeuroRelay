"""Online state machine. It has no session length, scoring mask or future reader."""

from dataclasses import dataclass

import numpy as np

from .adaptation import Limits, Moments, Readout, distance, residual
from .decoder import DT, Stream

WINDOW = 500
RESERVATION = 2 * WINDOW
EMBARGO = 50
TUNED_LAGS = (0, 3, 8, 16, 30, 50)
TUNED_PENALTY = 1.0
POLICIES = (
    "retain",
    "running",
    "align",
    "fixed",
    "periodic",
    "threshold",
    "cusum",
    "half",
    "odd",
    "relay",
    "no_request",
    "no_align",
    "unguarded",
    "full_fit",
)


@dataclass(frozen=True)
class Step:
    prediction: np.ndarray
    available: bool
    calibrating: bool
    event: dict | None


def _peak(ratios):
    return max(ratios)


class Controller:
    """One recording. Feed one count vector per tick, or None for a lost packet.

    A request reserves the *following* 1,000 bins. feedback(start, stop) may
    return (indices, labels) only at a paid block boundary, with a 50-bin
    withholding period. Indices are absolute in this recording. No rows means
    no label. Closing or interrupting a stream cannot erase a reservation.
    """

    def __init__(self, model, policy="relay", *, limits=Limits(), ordinal=1):
        if policy not in (*POLICIES, "delayed") or ordinal < 1:
            raise ValueError("unknown policy or invalid recording ordinal")
        self.model = model
        self.fallback = model.intercept
        self.limits = limits
        self.policy = policy
        self.ordinal = ordinal
        self.t = 0
        self.next_due = 15000
        self.closed = False
        self.requests = []
        self.occupied = 0
        self.abstentions = 0
        self.labels = 0
        self.base = Readout(model.weight, model.intercept)
        self.filter = Stream(model)
        self.z = np.zeros((WINDOW, len(model.mean)))
        self.valid = np.zeros(WINDOW, bool)
        self.zero = np.zeros(model.channels)
        self._reset_state()
        if (
            policy in ("fixed", "periodic", "full_fit")
            or (policy == "half" and ordinal % 2 == 0)
            or (policy == "odd" and ordinal % 2 == 1)
        ):
            self._request("scheduled start")

    def _reset_state(self):
        self.filter.reset()
        self.moments = Moments(self.model)
        self.mapping = self.base
        self.active = self.base
        self.patch = self.proposal = self.saved = self.first = None
        self.phase = None
        self.pos = 0
        self.streak = 0
        self.cusum = 0.0
        self.normalized = False

    @property
    def calibrating(self):
        return self.phase is not None

    @property
    def charged_seconds(self):
        return len(self.requests) * RESERVATION * DT

    def _request(self, reason):
        if self.calibrating:
            raise RuntimeError("overlapping calibration request")
        self.phase = "fit"
        self.requests.append(
            dict(
                start=self.t,
                stop=self.t + RESERVATION,
                reason=reason,
                charged_s=RESERVATION * DT,
                observed=0,
                fit_labels=0,
                audit_labels=0,
                status="pending",
            )
        )

    def _trigger(self, raw, corrected, ok):
        if self.policy == "periodic" and self.t >= self.next_due:
            self.next_due = (self.t // 15000 + 1) * 15000
            return "five minute schedule"
        if self.policy == "delayed" and not self.requests and self.t >= 1500:
            return "30 second schedule"
        if self.requests or not ok:
            return None
        if self.policy == "threshold" and _peak(raw) > 1:
            return "raw limit crossed"
        if self.policy == "cusum":
            self.cusum = max(0.0, self.cusum + _peak(corrected) - 0.9)
            if self.cusum > 0.65:
                return "cumulative excess above 0.65"
        if self.policy in ("relay", "no_align", "unguarded"):
            # First estimate normalization, then seek a persistent excess on
            # future windows measured against the *previous* moments.
            if self.moments.n > 1 and _peak(corrected) > 1 and _peak(raw) > 1:
                self.streak += 1
            else:
                self.streak = 0
            if self.streak >= 2 and self.t <= 3000:
                return "two persistent excesses in first minute"
        return None

    def _transform(self, mix):
        return self.moments.transform(1.0, mix)

    def _unlabeled(self, raw, ok):
        if not ok or self.policy == "retain":
            return "retain"
        adaptive = self.policy not in ("running", "align")
        if adaptive and not self.normalized and _peak(raw) <= 0.65:
            return "retain"
        mix = 0.0
        if self.policy == "align" or (
            adaptive and self.policy != "no_align" and raw[2] > 1
        ):
            mix = 0.30
        self.mapping = self._transform(mix)
        self.normalized = True
        self.active = (
            self.mapping if self.patch is None else self.mapping.plus(self.patch)
        )
        return "align" if mix else "normalize"

    def _paid_rows(self, feedback):
        start, stop = self.t - WINDOW, self.t - EMBARGO
        if feedback is None:
            return self.z[:0], np.empty((0, len(self.model.intercept)))
        indices, labels = feedback(start, stop)
        idx, targets = np.asarray(indices), np.asarray(labels, dtype=float)
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or targets.shape != (len(idx), len(self.model.intercept))
            or not np.isfinite(targets).all()
            or np.any(idx < start)
            or np.any(idx >= stop)
            or np.any(idx[1:] <= idx[:-1])
        ):
            raise ValueError("invalid feedback for paid interval")
        ix = idx.astype(int) - start
        keep = self.valid[ix]
        self.labels += int(keep.sum())
        return self.z[ix[keep]], targets[keep]

    def _supervised(self, feedback, action):
        item = self.requests[-1]
        x, y = self._paid_rows(feedback)
        if self.phase == "fit":
            item["fit_labels"] = len(x)
            self.phase = "audit"
            if self.policy == "full_fit":
                self.first = (x.copy(), y.copy())
                return action
            if len(x) >= 50:
                self.saved = self.active
                self.proposal = residual(x, y, self.saved, 64.0)
                self.active = self.saved.plus(self.proposal)
                return "recalibrate"
            return action
        item["audit_labels"] = len(x)
        if self.policy == "full_fit":
            x, y = (np.concatenate((a, b)) for a, b in zip(self.first, (x, y)))
            self.first = None
            if len(x) >= 50:
                update = residual(x, y, self.active, 64.0)
                self.patch = update
                self.active = self.active.plus(update)
                item["status"] = "accepted_all"
                action = "recalibrate"
            else:
                item["status"] = "insufficient_fit"
        elif self.proposal is None:
            item["status"] = "insufficient_fit"
        else:
            ratio = None
            if len(x) >= 25:
                old = np.square(self.saved(x) - y).sum()
                new = np.square(self.active(x) - y).sum()
                ratio = float(new / max(old, 1e-12)) if old > 1e-12 else None
            item["audit_ratio"] = ratio
            if self.policy == "unguarded" or (ratio is not None and ratio < 0.98):
                self.patch = (
                    self.proposal
                    if self.patch is None
                    else self.patch.plus(self.proposal)
                )
                item["status"] = "accepted"
                action = "accept"
            else:
                self.active = self.saved
                item["status"] = "insufficient_audit" if ratio is None else "reverted"
                action = "rollback"
        self.phase = self.saved = self.proposal = None
        return action

    def _boundary(self, feedback):
        previous = self.active
        ok = int(self.valid.sum()) >= 450
        u = self.z[self.valid]
        raw = corrected = None
        action = "retain"
        if ok:
            raw = distance(u, self.model.cov, self.limits)
            m = self.moments
            c = self.model.channels
            sd = np.sqrt(np.maximum(m.second[:c] - m.mean[:c] ** 2, 0.12)).clip(max=4.0)
            corrected = distance(
                (u[:, :c] - m.mean[:c]) / sd, self.model.cov, self.limits
            )
            m.observe(u)
        else:
            self.streak = 0
        phase = self.phase
        if phase != "audit" or self.proposal is None:
            action = self._unlabeled(raw, ok)
        reason = None
        neural_action = action
        if phase:
            action = self._supervised(feedback, action)
        else:
            reason = self._trigger(raw, corrected, ok)
            if reason:
                self._request(reason)
        return dict(
            start=self.t - WINDOW,
            end=self.t,
            action=action,
            neural_action=neural_action,
            changed=previous is not self.active,
            raw=raw,
            corrected=corrected,
            phase=phase,
            request=reason,
            valid=int(self.valid.sum()),
            streak=self.streak,
        )

    def _predict(self, z):
        return self.active(z)

    def push(self, counts, *, feedback=None):
        """Consume a bin, predict, and only then service a boundary if due."""
        if self.closed:
            raise RuntimeError("recording is closed")
        valid = counts is not None
        if valid:
            counts = np.asarray(counts)
            if counts.shape != (self.model.channels,):
                raise ValueError("unexpected channel shape")
            if counts.dtype != np.uint8:
                valid = bool(
                    np.isfinite(counts).all()
                    and counts.min() >= 0
                    and counts.max() <= 255
                )
        if not valid:
            self.abstentions += 1
        z = (
            self.filter.features(counts if valid else self.zero) - self.model.mean
        ) / self.model.scale
        prediction = self._predict(z) if valid else self.model.intercept.copy()
        paid = self.calibrating
        if paid:
            self.occupied += 1
            self.requests[-1]["observed"] += 1
        self.z[self.pos] = z
        self.valid[self.pos] = valid
        self.t += 1
        self.pos += 1
        event = None
        if self.pos == WINDOW:
            self.pos = 0
            event = self._boundary(feedback)
        return Step(prediction, valid, paid, event)

    def interrupt(self):
        """Invalidate all transient state on an external recording gap."""
        if self.closed:
            raise RuntimeError("recording is closed")
        if self.calibrating:
            self.requests[-1]["status"] = "interrupted"
        self._reset_state()

    def close(self):
        if self.closed:
            return
        if self.calibrating:
            self.requests[-1]["status"] = "truncated"
            if self.proposal is not None:
                self.active = self.saved
        self.phase = None
        self.closed = True

"""A chronological feeder and a separate retrospective scorer.

Only the feeder calls push(). No quality measure is available during a replay.
Predictions, features and permitted target vectors never leave the process.
"""

from dataclasses import dataclass
from time import perf_counter_ns, process_time_ns

import numpy as np

from neurorelay.controller import EMBARGO, RESERVATION, WINDOW
from neurorelay.decoder import DT, bank

FAULTS = ("loss", "swap", "burst", "timing")


def deliver(r, fault):
    """The programmed interval is independent of any neural or label value."""
    n, c = r.x.shape
    present = np.ones(n, bool)
    if fault == "natural":
        return r.x, present, 0
    if fault not in (*FAULTS, "endpoint", "sparse", "mild"):
        raise ValueError("unknown injection")
    if fault == "endpoint":
        if r.dataset != "m2" or len(r.breaks()) or not n:
            raise ValueError("endpoint check requires continuous M2")
        aligned = np.zeros_like(r.x)
        aligned[1:] = r.x[:-1]
        present[0] = False
        return aligned, present, 0
    a, b = min(WINDOW, n), min(3 * WINDOW, n)
    x = r.x.copy()
    rng = np.random.default_rng(882)
    permutation = rng.permutation(c)
    if fault == "loss":
        x[a:b, permutation[: c // 4]] = 0
    elif fault == "swap":
        x[a:b] = x[a:b, permutation]
    elif fault == "burst":
        x[a:b:5, permutation[: c // 8]] = 12
    elif fault == "sparse":
        x[a:b:7, permutation[: c // 16]] = 8
    elif fault == "mild":
        x[a:b:5, permutation[: c // 8]] = 4
    elif fault == "timing":
        # Six packets per two seconds arrive 120 ms late, past playout.
        present[a:b] = np.arange(b - a) % 100 >= 6
        x[~present] = 0
    return x, present, b


def r2(y, p, mask, minimum=2):
    if mask.sum() < minimum:
        return None
    t = y[mask]
    sst = np.square(t - t.mean(0)).sum()
    return float(1 - np.square(t - p[mask]).sum() / sst) if sst > 1e-12 else None


def sse_ratio(y, p, mask):
    score = r2(y, p, mask)
    return None if score is None else 1 - score


class PaidLabels:
    """The only route for online feedback. An unpaid query fails closed."""

    def __init__(self, run, occupancy, present, enabled, quota=None):
        self.run = run
        self.occupancy = occupancy
        self.present = present
        self.eligible = np.ones(len(present), bool)
        self.enabled = enabled
        if quota is not None and quota != (50, 25):
            raise ValueError("unrecognized release quota")
        self.quota = quota
        self.now = 0
        self.last = 0
        self.count = 0
        self.calls = []

    def __call__(self, start, stop):
        if (
            start < self.last
            or self.now != start + WINDOW
            or stop != self.now - EMBARGO
            or not self.occupancy[start : self.now].all()
        ):
            raise RuntimeError("unpaid, repeated or future feedback")
        self.last = self.now
        if self.enabled:
            rows = (
                np.flatnonzero(
                    self.run.mask[start:stop]
                    & self.present[start:stop]
                    & self.eligible[start:stop]
                )
                + start
            )
        else:
            rows = np.array([], dtype=int)
        if self.quota is not None:
            if len(self.calls) >= len(self.quota):
                raise ValueError("the capped experiment has one reservation")
            count = self.quota[len(self.calls)]
            if len(rows) > count:
                # Determine positions at the end of the paid half. No y access yet.
                rows = rows[np.linspace(0, len(rows) - 1, count, dtype=int)]
        self.count += len(rows)
        self.calls.append(
            dict(start=start, stop=stop, released=self.now, count=len(rows))
        )
        return rows, self.run.y[rows]


@dataclass
class Outcome:
    stats: dict
    windows: list
    pred: np.ndarray
    service: np.ndarray
    valid: np.ndarray
    offline: np.ndarray | None = None
    base_history: tuple | None = None


def recovery(rows, start, floor, n):
    streak = 0
    for row in rows:
        if row["end"] <= start:
            continue
        if row.get("break_before"):
            streak = 0
        quality = row["quality"]
        if (
            row["start"] >= start
            and quality is not None
            and quality >= floor
            and row["service_bins"] == WINDOW
        ):
            streak += 1
            if streak == 2:
                return dict(recovered=True, seconds=round((row["end"] - start) * DT, 4))
        else:
            streak = 0
    return dict(recovered=False, seconds=round((n - start) * DT, 4))


def after_loss(rows, floor, n):
    first = next(
        (v for v in rows if v["quality"] is not None and v["quality"] < floor), None
    )
    if first is None:
        return None
    return dict(loss_at=first["end"], **recovery(rows, first["end"], floor, n))


def play(
    r,
    engine,
    *,
    fault="natural",
    labels=True,
    name=None,
    timer=perf_counter_ns,
    packet_guard=None,
    quota=None,
    keep_offline=False,
    audit_base=False,
):
    x, present, origin = deliver(r, fault)
    n = len(x)
    if packet_guard is not None:
        x = x.copy()
        repaired = np.zeros(n, np.int32)
    paid = np.zeros(n, bool)
    output = np.zeros(n, bool)
    predictions = np.empty_like(r.y, dtype=np.float64)
    latency = np.empty(n, dtype=np.int64)
    queued = np.empty(n, dtype=np.int64)
    arrival = np.rint((r.clock - r.clock[0]) * 1e9).astype(np.int64).tolist()
    completion = 0
    ready = 0
    gate = PaidLabels(r, paid, present, labels, quota=quota)
    boundaries = set(r.breaks())
    events = []
    bases = [] if audit_base else None
    candidate = None
    commits = []
    previous = engine.active
    # Time only stream work. Extra CPU for bookkeeping in the feeder is
    # included in process totals. Explicit offline scoring starts below.
    start_cpu = process_time_ns()
    for i, counts in enumerate(x):
        start = timer()
        if i in boundaries:
            engine.interrupt()
            previous = engine.active
        gate.now = i + 1
        paid[i] = engine.calibrating
        if paid[i] and arrival[i] < ready:
            gate.eligible[i] = False
        if packet_guard is not None and present[i]:
            before = packet_guard.channels
            x[i] = packet_guard(counts)
            repaired[i] = packet_guard.channels - before
            counts = x[i]
        result = engine.push(counts if present[i] else None, feedback=gate)
        elapsed = timer() - start
        latency[i] = elapsed
        completion = max(completion, arrival[i]) + elapsed
        queued[i] = completion - arrival[i]
        if result.event is not None and result.event["request"]:
            ready = completion
            engine.requests[-1]["response_ms"] = queued[i].item() / 1e6
        predictions[i] = result.prediction
        output[i] = result.available
        if result.calibrating != paid[i]:
            raise AssertionError("reservation changed retroactively")
        if result.event is not None:
            if result.event["action"] == "recalibrate":
                candidate = engine.saved
                if engine.policy == "full_fit":
                    # Full fit has no previous patch. Isolate the paid change
                    # against the just-updated, label-free normalization.
                    commits.append((result.event, engine.mapping, engine.active))
            if result.event["action"] == "accept" and candidate is not None:
                unchanged = (
                    engine.mapping if result.event.get("audit_refresh") else candidate
                )
                commits.append((result.event, unchanged, engine.active))
            if audit_base:
                bases.append(engine.mapping)
            if result.event.get("startup_boundary"):
                previous = engine.startup_rule
            events.append((result.event, previous, engine.active))
            previous = engine.active
    engine.close()
    cpu = (process_time_ns() - start_cpu) * 1e-9
    if (
        int(paid.sum()) != engine.occupied
        or int((~output).sum()) != engine.abstentions
        or sum(a["observed"] for a in engine.requests) != engine.occupied
        or gate.count != engine.labels
        or not np.isfinite(predictions).all()
    ):
        raise AssertionError("stream accounting error")
    if any(
        a["observed"] > RESERVATION or a["status"] == "pending" for a in engine.requests
    ):
        raise AssertionError("invalid final reservation ledger")

    # All remaining code is audit or outcome scoring. No live object receives it.
    ms = latency / 1e6
    # Deadline misses propagate on a sequential worker until the queue drains.
    late = queued > 20_000_000
    for item in engine.requests:
        a = item["start"]
        item["ineligible_bins"] = int((~gate.eligible[a : a + item["observed"]]).sum())
    valid = output & ~late
    service = valid & ~paid
    scored = predictions.copy()
    scored[~valid] = engine.fallback
    by_start = {e["start"]: e for e, _, _ in events}
    rows = []
    for left, right in r.segments():
        for a in range(left, right, WINDOW):
            b = min(a + WINDOW, right)
            block = slice(a, b)
            event = by_start.get(a)
            if event is None:
                event = dict(
                    start=a,
                    end=b,
                    action="incomplete",
                    changed=False,
                    raw=None,
                    corrected=None,
                    phase=None,
                    request=None,
                    valid=int(output[block].sum()),
                    streak=0,
                )
            mask = r.mask[block]
            quality = (
                r2(r.y[block], scored[block], mask, 50) if b - a == WINDOW else None
            )
            rows.append(
                {
                    **event,
                    "break_before": a in boundaries,
                    "quality": quality,
                    "permitted": int(mask.sum()),
                    "occupied": int(paid[block].sum()),
                    "abstained": int((~output[block]).sum()),
                    "late": int(late[block].sum()),
                    "service_bins": int(service[block].sum()),
                    "harm_delta": None,
                }
            )
    # Counterfactual on identical following inputs, no crossing a boundary.
    harm = []
    action_counts = {}
    rows_by_start = {row["start"]: row for row in rows}
    accepted = []
    if any(ev["changed"] for ev, _, _ in events):
        use_context = hasattr(engine, "previous_predictions")
        if not use_context:
            model = engine.model
            z = np.concatenate(
                [bank(x[left:h], model.lags) for left, h in r.segments()]
            )
            z = (z - model.mean) / model.scale
        comparisons = [
            (ev, old, new, False) for ev, old, new in events if ev["changed"]
        ]
        comparisons.extend((ev, old, new, True) for ev, old, new in commits)
        for ev, old, new, audit in comparisons:
            gap = ev["end"]
            h = gap + WINDOW
            delta = None
            follow = rows_by_start.get(gap)
            if (
                follow
                and follow["end"] == h
                and gap not in boundaries
                and valid[gap:h].all()
                and r.mask[gap:h].sum() >= 50
            ):
                if use_context:
                    frozen = engine.previous_predictions(x, gap, old)
                else:
                    frozen = old(z[gap:h])
                    np.testing.assert_allclose(
                        new(z[gap:h]), predictions[gap:h], atol=1e-7, rtol=1e-6
                    )
                before = r2(r.y[gap:h], frozen, r.mask[gap:h])
                after = r2(r.y[gap:h], predictions[gap:h], r.mask[gap:h])
                if before is not None and after is not None:
                    delta = after - before
            if audit:
                rows_by_start[ev["start"]]["commit_delta"] = delta
                accepted.append(delta)
                continue
            rows_by_start[ev["start"]]["harm_delta"] = delta
            harm.append(delta)
            counts = action_counts.setdefault(
                ev["action"], dict(total=0, unknown=0, harmful=0)
            )
            counts["total"] += 1
            counts["unknown"] += int(delta is None)
            counts["harmful"] += int(delta is not None and delta < -0.02)
    # Drift flags use neural data only. Quality flags are retrospective.
    floor = engine.limits.floor
    blind = {}
    for key in ("raw", "corrected"):
        normal = [v for v in rows if v[key] is not None and max(v[key]) <= 1]
        known = [v for v in normal if v["quality"] is not None]
        bad = [v for v in known if v["quality"] < floor]
        negative = [v for v in known if v["quality"] < 0]
        drops = [
            v["start"]
            for i, v in enumerate(rows)
            if i
            and v[key] is not None
            and max(v[key]) <= 1
            and v["quality"] is not None
            and v["quality"] < floor
            and not v["break_before"]
            and rows[i - 1]["quality"] is not None
            and rows[i - 1]["quality"] >= floor
        ]
        blind[key] = dict(
            crossings=len(drops),
            first_crossing=drops[0] if drops else None,
            normal=len(normal),
            scorable=len(known),
            degraded=len(bad),
            negative=len(negative),
            worst=min((v["quality"] for v in bad), default=None),
            worst_start=min(bad, key=lambda v: v["quality"])["start"] if bad else None,
        )
    seconds = n * DT
    reserved = engine.charged_seconds
    down = (~service).sum() * DT
    error = sse_ratio(r.y, scored, r.mask)
    tail = np.percentile(ms, [50, 95, 99, 99.9, 100])
    cost = None if error is None else float(down + reserved + cpu + seconds * error)
    harmed = sum(v is not None and v < -0.02 for v in harm)
    unknown = harm.count(None)
    section = slice(WINDOW, 3 * WINDOW)
    stats = dict(
        initial_r2=r2(r.y[:WINDOW], scored[:WINDOW], r.mask[:WINDOW]),
        later_r2=r2(r.y[WINDOW:], scored[WINDOW:], r.mask[WINDOW:]),
        later_offline_r2=r2(r.y[WINDOW:], predictions[WINDOW:], r.mask[WINDOW:]),
        request_late_bins=int((~gate.eligible).sum()),
        queued_p99_ms=float(np.percentile(queued, 99) / 1e6),
        queued_max_ms=float(np.max(queued) / 1e6),
        after_loss=after_loss(rows, floor, n),
        exposure_bins=int(len(x[section])),
        exposure_r2=r2(r.y[section], scored[section], r.mask[section]),
        post_exposure_r2=r2(
            r.y[3 * WINDOW :], scored[3 * WINDOW :], r.mask[3 * WINDOW :]
        ),
        committed=len(accepted),
        commit_harm=sum(v is not None and v < -0.02 for v in accepted),
        commit_unknown=accepted.count(None),
        policy=name or engine.policy,
        run=r.key,
        cohort=r.dataset,
        fault=fault,
        bins=n,
        permitted=int(r.mask.sum()),
        scored_abstentions=int((~valid & r.mask).sum()),
        abstentions=int((~output).sum()),
        deadline_misses=int(late.sum()),
        missing=int((~valid).sum()),
        service_bins=int(service.sum()),
        duration_s=seconds,
        requests=len(engine.requests),
        calibration_s=reserved,
        occupied_s=engine.occupied * DT,
        unfilled_s=round(reserved - engine.occupied * DT, 6),
        downtime_s=float(down),
        labels=engine.labels,
        availability=float(valid.mean()),
        service=float(service.mean()),
        r2=r2(r.y, scored, r.mask),
        offline_r2=r2(r.y, predictions, r.mask),
        service_r2=r2(r.y, scored, r.mask & service),
        cpu_s=cpu,
        cpu_ms=cpu * 1e3 / n,
        cost_s=cost,
        latency_ms=dict(zip(["p50", "p95", "p99", "p999", "max"], map(float, tail))),
        update_max_ms=max(
            (float(ms[e["end"] - 1]) for e, _, _ in events if e["changed"]),
            default=None,
        ),
        updates=len(harm),
        harmful=harmed,
        unknown=unknown,
        by_action=action_counts,
        harm_fraction_bounds=[harmed / len(harm), (harmed + unknown) / len(harm)]
        if harm
        else None,
        recovery=recovery(rows, origin, floor, n),
        windows=len(rows),
        scored_windows=sum(v["quality"] is not None for v in rows),
        blind=blind,
        ledger=engine.requests,
        releases=gate.calls,
    )
    if packet_guard is not None:
        for row in rows:
            patch = repaired[row["start"] : row["end"]]
            row.update(
                repaired_bins=int(np.count_nonzero(patch)),
                repaired_values=int(patch.sum()),
            )
        stats.update(
            repaired_bins=packet_guard.packets, repaired_values=packet_guard.channels
        )
        if sum(a["repaired_values"] for a in rows) != packet_guard.channels:
            raise ValueError("packet counters crossed a recording boundary")
    return Outcome(
        stats,
        rows,
        scored,
        service,
        valid,
        predictions if keep_offline else None,
        tuple(bases) if audit_base else None,
    )


def common(run, outcomes):
    """Pair on the same bins. Do not allow selective abstention to improve primary R²."""
    shared = run.mask & np.logical_and.reduce([o.service for o in outcomes])
    for o in outcomes:
        o.stats["common_r2"] = r2(run.y, o.pred, shared)
        o.stats["common_bins"] = int(shared.sum())


def interval(run, pred, relay):
    """Exploratory paired bootstrap of contiguous 20 s blocks within a file.

    Never resample bins independently. Labels contribute to this audit only.
    """
    blocks = []
    for a, b in run.segments():
        for i in range(a, b - 999, 1000):
            ids = np.flatnonzero(run.mask[i : min(i + 1000, b)]) + i
            t = run.y[ids]
            blocks.append(
                [
                    len(t),
                    np.square(t).sum(),
                    np.square(t - pred[ids]).sum(),
                    np.square(t - relay[ids]).sum(),
                    *t.sum(0),
                ]
            )
    data = np.asarray(blocks)
    count = int(np.sum(data[:, 0] > 0)) if blocks else 0
    info = dict(
        tail_bins=len(run.x) - 1000 * len(data),
        blocks=len(data),
        scored=count,
        r2=None,
        relay_difference=None,
    )
    if count < 5:
        return info
    rng = np.random.default_rng(2049)
    samples = (
        rng.multinomial(len(data), np.full(len(data), 1 / len(data)), size=1000) @ data
    )
    sst = samples[:, 1] - np.square(samples[:, 4:]).sum(1) / np.maximum(
        samples[:, 0], 1
    )
    ok = sst > 1e-12
    if ok.sum() >= 950:
        info["r2"] = np.percentile(1 - samples[ok, 2] / sst[ok], [2.5, 97.5]).tolist()
        info["relay_difference"] = np.percentile(
            (samples[ok, 2] - samples[ok, 3]) / sst[ok], [2.5, 97.5]
        ).tolist()
    return info

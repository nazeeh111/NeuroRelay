"""Deterministic same-start audit on natural prefixes, without a performance clock.

The gate sees only past permitted records. Predictions and release indices
are compared in memory and are never included in the report.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from neurorelay import open_session

from .analyze import SOURCES, require
from .dose import QUOTA
from .ledger import records
from .partition import prepare, split
from .reaching import groups, load_reaching
from .replay import PaidLabels

PREFIX = 4000
FIELDS = ("start", "seen", "fit", "audit", "status")


def prefix(run, directory, policy, cap):
    engine = open_session(
        directory,
        decoder="clipped",
        policy=policy,
        cohort=run.dataset,
        channel_key=run.channel_key,
    )
    n = min(len(run.x), PREFIX)
    paid = np.zeros(n, bool)
    present = np.ones(n, bool)
    gate = PaidLabels(run, paid, present, True, quota=QUOTA if cap else None)
    used = []

    def request(start, stop):
        indices, labels = gate(start, stop)
        used.append(indices.copy())
        return indices, labels

    predictions = []
    for i, x in enumerate(run.x[:n]):
        paid[i] = engine.calibrating
        gate.now = i + 1
        result = engine.push(x, feedback=request)
        require(result.available and result.calibrating == paid[i], "noncausal service")
        predictions.append(result.prediction)
    engine.close()
    require(
        len(engine.requests) <= 1
        and int(paid.sum()) == engine.occupied
        and gate.count == engine.labels,
        "incorrect exposure",
    )
    if not engine.requests:
        item = [None, 0, 0, 0, "none"]
    else:
        entry = engine.requests[0]
        require(
            engine.charged_seconds == 20 and entry["status"] != "pending",
            "unpriced request",
        )
        item = [
            entry["start"],
            entry["observed"],
            entry["fit_labels"],
            entry["audit_labels"],
            entry["status"],
        ]
        require(
            entry["start"] <= 3000
            and entry["observed"] == min(1000, len(run.x) - entry["start"]),
            "shortened audit",
        )
    return item, np.stack(predictions), paid, used


def pair(run, directory, cap):
    require(not len(run.breaks()), "gapped file")
    a, x, u, idx = prefix(run, directory, "relay", cap)
    b, y, v, jdx = prefix(run, directory, "delayed", cap)
    require(b[0] == 1500, "scheduled time")
    if a[0] == b[0]:
        require(a == b and np.array_equal(u, v), "same-time service changed")
        require(
            len(idx) == len(jdx)
            and all(np.array_equal(i, j) for i, j in zip(idx, jdx)),
            "different paid rows",
        )
        np.testing.assert_array_equal(x, y)
    else:
        np.testing.assert_array_equal(x[:2000], y[:2000])
    return [a, b]


def summarize(rows):
    totals = {}
    for name, index in (("ordinary", 3), ("capped", 4)):
        for group in ("falcon", "cursor", "all"):
            selected = [
                r
                for r in rows
                if group == "all" or (r[0] in SOURCES) == (group == "falcon")
            ]
            pairs = [r[index] for r in selected]
            starts = Counter(
                "same" if a[0] == b[0] else "skipped" if a[0] is None else "different"
                for a, b in pairs
            )
            paid = [item for p in pairs for item in p if item[0] is not None]
            occupied = sum(v[1] for v in paid)
            totals[group + "_" + name] = dict(
                files=len(pairs),
                predictions_compared=sum(
                    r[2] for r in selected if r[index][0][0] == r[index][1][0]
                ),
                starts=dict(starts),
                requests=len(paid),
                calibration_s=20 * len(paid),
                occupied_s=occupied / 50,
                unfilled_s=(len(paid) * 1000 - occupied) / 50,
                labels=sum(v[2] + v[3] for v in paid),
                truncated=sum(v[-1] == "truncated" for v in paid),
            )
    return totals


def main():
    root = Path("results")
    checks = []
    for k in (*SOURCES, *sorted(groups())):
        ext = k not in SOURCES
        directory = root / "reaching" / k if ext else root / k
        _, source = records(directory)
        assets = groups()[k][2:] if ext else split(k)[1]
        require(len(assets) == len(source["test"]), "changed inventory")
        for asset, expected in zip(assets, source["test"]):
            if ext:
                r, meta = load_reaching(asset)
                require(source["source_audit"][r.key] == meta, "changed layout")
            else:
                r = prepare(k, asset)
            require(expected == r.audit(), "different recording")
            entries = [pair(r, directory, cap) for cap in (False, True)]
            require(entries[0][0][0] == entries[1][0][0], "dose modified start")
            checks.append([k, r.key, min(len(r.x), PREFIX), *entries])
        print(k, len(checks), flush=True)
    require(len(checks) == 117, "missing recording")
    result = dict(
        columns=["series", "file", "ticks", "ordinary", "capped"],
        arms=["relay", "delayed"],
        request_fields=list(FIELDS),
        rows=checks,
        summary=summarize(checks),
    )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/identity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

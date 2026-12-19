"""Publish comparable recording aggregates and a full analytic request inventory."""

import argparse
import csv
import gzip
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .analyze import DRAWS, SOURCES, _indices, audit_row, require
from .evidence import digest, read
from .probe import groups

COUNT = dict(
    study=820,
    reaching=2522,
    paired=160,
    stress=320,
    guard=352,
    transfer=1067,
    dose=936,
    refit=120,
    handoff=618,
    feedback=819,
)
SUM_FIELDS = (
    "requests",
    "calibration_s",
    "occupied_s",
    "unfilled_s",
    "downtime_s",
    "labels",
    "bins",
    "permitted",
    "abstentions",
    "deadline_misses",
    "missing",
    "updates",
    "harmful",
    "unknown",
    "committed",
    "commit_harm",
    "commit_unknown",
    "cpu_s",
    "cost_s",
)
DATE_FIELDS = (
    "r2",
    "calibration_s",
    "occupied_s",
    "downtime_s",
    "labels",
    "availability",
    "service",
    "harmful",
    "unknown",
    "abstentions",
    "deadline_misses",
    "call_p99_ms",
    "cpu_ms",
    "cost_s",
)


def records(folder):
    receipt = read(folder / "receipt.json")
    path = folder / "report.json"
    b = (
        path.read_bytes()
        if path.is_file()
        else gzip.decompress((folder / "report.json.gz").read_bytes())
    )
    require(digest(b) == receipt["files"]["report.json"], "mismatched outcome receipt")
    return receipt["run"], json.loads(b)


def inputs(root):
    for stage, keys in (("study", SOURCES), ("reaching", sorted(groups()))):
        for name in keys:
            run, report = records(
                root / name if stage == "study" else root / stage / name
            )
            for row in report["results"]:
                yield stage, run, name, row["family"], row
    for name in SOURCES:
        run, report = records(root / "refit" / name)
        for row in report["results"]:
            yield (
                "refit",
                run,
                name,
                "startup" if row["family"] == "mlp" else "spint",
                row,
            )
    for stage in (
        "paired",
        "stress",
        "guard",
        "transfer",
        "dose",
        "handoff",
        "feedback",
    ):
        run, reports = records(root / stage)
        for name, table in reports.items():
            if stage == "dose":
                for family, rows in table["results"].items():
                    for row in rows:
                        yield stage, run, name, family, row
            else:
                for row in table:
                    yield (
                        stage,
                        run,
                        name,
                        "clipped"
                        if stage == "feedback"
                        else "startup"
                        if row["family"] == "mlp"
                        else row["family"],
                        row,
                    )


def harm_basis(stage, family, policy):
    """These counterfactuals do not define one common pooled rate."""
    if stage in ("handoff", "feedback"):
        return "effective_startup"
    if family == "startup" or policy == "mlp_startup":
        return "static_startup_head"
    if family == "spint":
        return "previous_context"
    return "previous_mapping"


def flatten(stage, run, key, family, v):
    audit_row(v)
    require(v["cohort"] == key, "mismatched outcome")
    z = dict(
        stage=stage,
        execution=run,
        series=key,
        source_subject={"m1a": "L", "m1b": "X", "m2": "N"}.get(key, key[0]),
        recording=v["run"],
        date=v["run"][:8],
        model=family,
        policy=v["policy"],
        harm_basis=harm_basis(stage, family, v["policy"]),
        condition=v["fault"],
    )
    z.update({k: v[k] for k in SUM_FIELDS})
    z.update(
        {
            k: v[k]
            for k in (
                "r2",
                "offline_r2",
                "service_r2",
                "common_r2",
                "common_bins",
                "duration_s",
                "availability",
                "service",
                "scored_abstentions",
                "cpu_ms",
                "setup_cpu_s",
                "queued_p99_ms",
                "queued_max_ms",
                "compute_ok",
                "request_late_bins",
                "windows",
                "scored_windows",
            )
        }
    )
    require(z["r2"] is not None, "undefined recording quality")
    # First-block metrics were added after the original FALCON experiment.
    z.update(initial_r2=v.get("initial_r2"), later_r2=v.get("later_r2"))
    iv = v["interval"]
    ci = iv["r2"] or (None, None)
    z.update(
        r2_low=ci[0],
        r2_high=ci[1],
        scored_blocks=iv["scored"],
        partial_tail_bins=iv["tail_bins"],
    )
    fixed = v["calibration_s"] + v["downtime_s"] + v["cpu_s"]
    z.update(
        cost_low_s=None if ci[1] is None else fixed + v["duration_s"] * (1 - ci[1]),
        cost_high_s=None if ci[0] is None else fixed + v["duration_s"] * (1 - ci[0]),
    )
    for q, value in v["latency_ms"].items():
        z[f"call_{q}_ms"] = value
    for method in ("raw", "corrected"):
        for m in ("normal", "scorable", "degraded", "negative", "crossings"):
            z[method + "_" + m] = v["blind"][method][m]
    injected = v["fault"] not in ("natural", "endpoint")
    recovery = v["recovery"] if injected else v["after_loss"]
    z.update(
        recovery_origin="exposure_end" if injected else "first_degraded_window_end",
        recovered=None if recovery is None else recovery["recovered"],
        recovery_or_followup_s=None if recovery is None else recovery["seconds"],
        repaired_bins=v.get("repaired_bins"),
        repaired_values=v.get("repaired_values"),
        fit_labels=sum(a["fit_labels"] for a in v["ledger"]),
        audit_or_second_labels=sum(a["audit_labels"] for a in v["ledger"]),
    )
    statuses = Counter(a["status"] for a in v["ledger"])
    for status in (
        "accepted",
        "accepted_all",
        "reverted",
        "insufficient_fit",
        "insufficient_audit",
        "truncated",
        "interrupted",
    ):
        z[status] = statuses.pop(status, 0)
    require(not statuses, "unexpected request disposition")
    return z


def recovery_bounds(rows):
    cases = [r for r in rows if r["recovered"] is not None]
    recovered = [r["recovery_or_followup_s"] for r in cases if r["recovered"]]
    lower = [r["recovery_or_followup_s"] for r in cases]
    upper = recovered + [math.inf] * (len(cases) - len(recovered))
    limit = statistics.median(upper) if upper else None
    return dict(
        affected=len(cases),
        recovered=len(recovered),
        censored=len(cases) - len(recovered),
        median_recovered_only=statistics.median(recovered) if recovered else None,
        median_lower=statistics.median(lower) if lower else None,
        median_upper=limit if limit != math.inf else None,
        unbounded=limit == math.inf,
    )


@lru_cache(maxsize=12)
def frequencies(n):
    indices = _indices(n)[0]
    counts = np.empty((DRAWS, n))
    for i in range(n):
        counts[:, i] = (indices == i).sum(1)
    return counts / n


def totals(rows):
    out = {k: sum(r[k] for r in rows) for k in SUM_FIELDS}
    require(
        abs(out["calibration_s"] - out["occupied_s"] - out["unfilled_s"]) < 1e-5,
        "unreconciled reservations",
    )
    return dict(
        comparisons=len(rows),
        recordings=len({(r["series"], r["recording"]) for r in rows}),
        intervals=sum(r["r2_low"] is not None for r in rows),
        compute_exceptions=sum(not r["compute_ok"] for r in rows),
        **out,
    )


def by_series(rows):
    mapping = defaultdict(list)
    for r in rows:
        mapping[r["date"]].append([r[k] for k in DATE_FIELDS])
    x = np.array([np.mean(mapping[k], axis=0) for k in sorted(mapping)])
    if not np.isfinite(x).all():
        raise ValueError("invalid session estimate")
    days = len(x)
    summary = dict(zip(DATE_FIELDS, x.mean(0).tolist()))
    if days >= 3:
        cis = np.percentile(frequencies(days) @ x, [2.5, 97.5], axis=0).T.tolist()
        intervals = dict(zip(DATE_FIELDS, cis))
    else:
        intervals = None
    return dict(
        totals=totals(rows),
        recovery_s=recovery_bounds(rows),
        dates=days,
        date_means=summary,
        paired_date_intervals=intervals,
    )


def main(root):
    stages = defaultdict(list)
    groups_ = defaultdict(list)
    unique = set()
    all_rows = []
    for stage, run, name, family, row in inputs(root):
        z = flatten(stage, run, name, family, row)
        group = "/".join((stage, name, z["condition"], family, z["policy"]))
        ident = group + "/" + z["recording"]
        require(ident not in unique, "duplicate recording")
        unique.add(ident)
        stages[stage].append(z)
        groups_[group].append(z)
        all_rows.append(z)
    require({k: len(v) for k, v in stages.items()} == COUNT, "incomplete results")
    out = {
        "total": totals(all_rows),
        "stages": {stage: totals(rows) for stage, rows in stages.items()},
        "by_harm_basis": {
            basis: totals([v for v in all_rows if v["harm_basis"] == basis])
            for basis in sorted({v["harm_basis"] for v in all_rows})
        },
        "series": {},
    }
    require(out["total"]["recordings"] == 117, "missing recording")
    print(out["total"], flush=True)
    for group, rows in sorted(groups_.items()):
        out["series"][group] = by_series(rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(all_rows)
    data = stream.getvalue().encode("utf-8")
    require(
        len(list(csv.DictReader(io.StringIO(data.decode())))) == len(unique),
        "failed table readback",
    )
    (root / "session-metrics.csv.gz").write_bytes(
        gzip.compress(data, compresslevel=6, mtime=0)
    )
    (root / "accounting.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    main(parser.parse_args().results)

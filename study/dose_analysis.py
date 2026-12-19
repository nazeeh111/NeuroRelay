"""Audit the strict pilot-sized exposure and distinguish full from selected pairs."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from .analyze import (
    SOURCES,
    aggregate,
    audit_row,
    date_means,
    paired,
    require,
    summarize_days,
)
from .dose import ARMS, MODELS
from .evidence import verify_windows
from .external_analysis import animal_summary
from .followup import import_data
from .paired_analysis import inputs
from .probe import groups


def complete(row):
    return (
        row["requests"] == 1
        and row["occupied_s"] == 20
        and row["ledger"][0]["fit_labels"] == 50
        and row["ledger"][0]["audit_labels"] == 25
    )


def start(row):
    return row["ledger"][0]["start"] if row["ledger"] else None


def compare(x, y):
    require([v["run"] for v in x] == [v["run"] for v in y], "selected file mismatch")
    out = {
        k: paired(x, y, k)
        for k in (
            "r2",
            "offline_r2",
            "service",
            "availability",
            "cpu_ms",
            "cost_s",
            "calibration_s",
            "occupied_s",
            "labels",
        )
    }
    out["same_start"] = sum(
        start(i) == start(j) and start(i) is not None for i, j in zip(x, y)
    )
    out["shared"] = summarize_days(
        date_means(
            y,
            lambda v: (
                None if v["shared_arm"] is None else v["shared_relay"] - v["shared_arm"]
            ),
        )
    )
    out["max_same_time_offline_gap"] = max(
        (
            abs(i["offline_r2"] - j["offline_r2"])
            for i, j in zip(x, y)
            if start(i) == start(j) and start(i) is not None
        ),
        default=None,
    )
    out["skipped_offline"] = summarize_days(
        date_means(
            [
                dict(run=i["run"], delta=i["offline_r2"] - j["offline_r2"])
                for i, j in zip(x, y)
                if not i["requests"] and j["requests"]
            ],
            "delta",
        )
        or None
    )
    out["files"] = len(x)
    return out


def summarize(rows, report):
    by = defaultdict(list)
    for row in rows:
        audit_row(row)
        require(
            row["fault"] == "natural" and row["requests"] <= 1 and row["labels"] <= 75,
            "bad capped arm",
        )
        for req in row["ledger"]:
            require(
                req["fit_labels"] <= 50 and req["audit_labels"] <= 25, "exceeded cap"
            )
        by[row["policy"]].append(row)
    require(set(by) == set(ARMS), "unexpected policies")
    totals = {}
    for arm, series in by.items():
        require(
            [(x["run"], x["bins"], x["permitted"]) for x in series]
            == [(r["run"], r["bins"], r["permitted"]) for r in report["test"]],
            "wrong session coverage",
        )
        require(
            all(r["cohort"] == report["cohort"] for r in series), "subject mismatch"
        )
        totals[arm] = aggregate(series, report["learning"])
        totals[arm].update(
            full_dose=sum(map(complete, series)),
            short_dose=sum(r["requests"] == 1 and not complete(r) for r in series),
            start_bins=dict(Counter(str(start(v)) for v in series)),
        )
    contrasts = {}
    matched = {}
    for y in ("fixed", "delayed", "no_request"):
        a = by["relay"]
        b = by[y]
        contrasts[y] = compare(a, b)
        if y == "no_request":
            require(not any(r["requests"] for r in b), "unexpected payment")
            continue
        which = [i for i, (v, w) in enumerate(zip(a, b)) if complete(v) and complete(w)]
        if which:
            match = compare([a[i] for i in which], [b[i] for i in which])
            match["retained"] = [a[i]["run"] for i in which]
            require(
                all(
                    match[k]["mean"] == 0
                    for k in ("labels", "calibration_s", "occupied_s")
                ),
                "unmatched spend",
            )
            matched[y] = match
        else:
            matched[y] = None
    return dict(totals=totals, full=contrasts, matched=matched)


def run(root):
    ledger, raw = inputs(root / "dose")
    results = json.loads(raw["report.json"])
    traces = json.loads(raw["windows.json"])
    del raw
    require(set(results) == set(SOURCES) | set(groups()), "unexpected cohort")
    output = {"run": ledger["run"], "groups": {}, "external": {}}
    size = 0
    for k, study in results.items():
        if k in SOURCES:
            d = json.loads((root / k / "report.json").read_text())
        else:
            d = json.loads(
                gzip.decompress((root / "reaching" / k / "report.json.gz").read_bytes())
            )
        item = {"pilot": study["pilot"]}
        for name in MODELS:
            rows = study["results"][name]
            require(
                all(
                    v["family"] == ("mlp" if name == "startup" else "ridge")
                    for v in rows
                ),
                "model mismatch",
            )
            keys = {
                f"{x['run']}/natural/{p}"
                for x in d["test"]
                for p in ("relay", "delayed")
            }
            blocks = {key: traces.pop(k + "/" + name + "/" + key) for key in keys}
            verify_windows(
                {
                    **d,
                    "results": [r for r in rows if r["policy"] in ("relay", "delayed")],
                },
                blocks,
            )
            item[name] = summarize(rows, d)
            size += len(rows)
        output["groups"][k] = item
        print(k, size, flush=True)
    require(not traces and size == 936, "incomplete experiment")
    for name in MODELS:
        values = {}
        for which in ("full", "matched"):
            for control in ("fixed", "delayed", "no_request"):
                if which == "matched" and control == "no_request":
                    continue
                valid = {k: output["groups"][k][name][which][control] for k in groups()}
                valid = {k: v for k, v in valid.items() if v}
                values[which + "_minus_" + control] = (
                    dict(
                        groups=sorted(valid),
                        files=sum(v["files"] for v in valid.values()),
                        same_start=sum(v["same_start"] for v in valid.values()),
                        effects={
                            field: animal_summary(
                                {k: v[field]["mean"] for k, v in valid.items()}
                            )
                            for field in (
                                "r2",
                                "offline_r2",
                                "shared",
                                "availability",
                                "cpu_ms",
                                "cost_s",
                                "calibration_s",
                                "occupied_s",
                                "labels",
                            )
                        },
                    )
                    if valid
                    else None
                )
        output["external"][name] = values
    output["rows"] = size
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if args.source:
        import_data(args.results / "dose", args.source)
    (args.results / "dose" / "summary.json").write_text(
        json.dumps(run(args.results), indent=2, allow_nan=False) + "\n"
    )

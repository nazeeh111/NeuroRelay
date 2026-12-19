"""Validate the secondary stress and transfer experiments without source recordings."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from .analyze import SOURCES, aggregate, audit_row, paired, require
from .evidence import verify, verify_windows
from .external_analysis import summary
from .paired import CORE, EXTERNAL
from .paired_analysis import describe, inputs, package
from .probe import groups
from .replay import FAULTS


def import_data(directory, source):
    receipt, data = inputs(source)
    directory.mkdir(exist_ok=True, parents=True)
    if any(directory.iterdir()):
        require(
            inputs(directory)[0] == receipt,
            "destination contains a different experiment",
        )
        return
    for name, content in data.items():
        (directory / (name + ".gz")).write_bytes(
            gzip.compress(content, compresslevel=6, mtime=0)
        )
    (directory / "receipt.json").write_bytes((source / "receipt.json").read_bytes())


def bundles(root, stage):
    require(stage in ("stress", "transfer"), "unknown stage")
    transfer = stage == "transfer"
    cohorts = tuple(sorted(groups())) if transfer else SOURCES
    conditions = ("natural",) if transfer else FAULTS
    policies = EXTERNAL if transfer else CORE
    receipt, data = inputs(root / stage)
    reports = json.loads(data["report.json"])
    traces = json.loads(data["windows.json"])
    require(set(reports) == set(cohorts), "incomplete cohorts")
    del data
    packs = {}
    for k in cohorts:
        if transfer:
            src = verify(root / "reaching" / k, stage="reaching")
        else:
            src = verify(root / k)
        rows = reports[k]
        d = src["report"]
        ref = {v["run"]: v for v in d["results"] if v["policy"] == "mlp_startup"}
        files = {r["run"]: r for r in d["test"]}
        windows = {}
        ids = set()
        for row in rows:
            audit_row(row)
            key = row["run"]
            fault = row["fault"]
            arm = row["policy"]
            require(row["cohort"] == k and row["family"] == "mlp", "wrong model")
            require(
                row["bins"] == files[key]["bins"]
                and row["permitted"] == files[key]["permitted"],
                "recording did not match",
            )
            require(
                row["compute_ok"]
                == (
                    row["latency_ms"]["p99"] <= 2
                    and row["cpu_ms"] <= 1
                    and d["learning"]["mlp"]["within"]
                ),
                "eligibility mismatch",
            )
            ident = f"{key}/{fault}/{arm}"
            require(ident not in ids, "duplicate intervention")
            ids.add(ident)
            if arm in ("startup_running", "startup_no_request"):
                require(
                    row["requests"] == 0 and row["labels"] == 0, "unexpected request"
                )
            if transfer and arm == "startup_running":
                require(
                    abs(row["offline_r2"] - ref[key]["offline_r2"]) < 2e-5,
                    "failed to replicate running model",
                )
            if arm.removeprefix("startup_") in CORE:
                windows[ident] = traces.pop(k + "/" + ident)
        require(
            ids
            == {
                f"{run}/{fault}/startup_{name}"
                for run in files
                for fault in conditions
                for name in policies
            },
            "incomplete replay",
        )
        d.update(results=rows, stage=stage)
        verify_windows(d, windows)
        packs[k] = dict(
            receipt=receipt, checkpoint=src["receipt"], windows=windows, report=d
        )
        del src
    require(not traces, "unattributed traces")
    return packs


def stress_summary(packs, natural):
    out = {}
    for k, pack in packs.items():
        report = pack["report"]
        groups = defaultdict(lambda: defaultdict(list))
        for row in report["results"] + natural[k]["report"]["results"]:
            groups[row["fault"]][row["policy"].removeprefix("startup_")].append(row)
        out[k] = {}
        for f in FAULTS:
            changes = {}
            for name in CORE:
                current = groups[f][name]
                ref = groups["natural"][name]
                changes[name] = dict(
                    totals=aggregate(current, report["learning"]),
                    paired_delta={
                        key: paired(current, ref, key)
                        for key in (
                            "r2",
                            "offline_r2",
                            "exposure_r2",
                            "post_exposure_r2",
                            "occupied_s",
                            "calibration_s",
                            "service",
                            "cost_s",
                            "availability",
                            "downtime_s",
                        )
                    },
                )
            out[k][f] = changes
    return out


def criteria(group, name, estimates):
    base = group[name]
    fixed = group["fixed"]
    out = dict(
        scheduled=fixed["calibration_s"] - base["calibration_s"] >= 10 * base["runs"],
        occupied=fixed["occupied_s"] - base["occupied_s"] >= 10 * base["runs"],
        service=base["service"] >= fixed["service"] - 0.001,
        compute=all(group[n]["compute_ok"] for n in (name, "fixed", "running")),
    )
    for n in ("fixed", "running"):
        ds = estimates[n]["r2"]
        out["availability_" + n] = (
            base["availability"] >= group[n]["availability"] - 0.001
        )
        out["quality_" + n] = bool(
            ds["ci"] and ds["mean"] > -0.02 and ds["ci"][0] > -0.02
        )
    return dict(checks=out, meets_all=all(out.values()))


def transfer_summary(packs):
    metrics = {}
    series = {}
    for k, pack in packs.items():
        report = pack["report"]
        metrics[k] = describe(report)
        for name in ("no_request", "relay"):
            metrics[k][name + "_criteria"] = criteria(
                metrics[k]["totals"], name, metrics[k][name + "_minus"]
            )
        arms = defaultdict(list)
        for row in report["results"]:
            arms[row["policy"].removeprefix("startup_")].append(row)
        series[k] = dict(arms)
        print(k, len(report["results"]), metrics[k]["no_request_criteria"], flush=True)
    require(
        sum(len(rows["running"]) for rows in series.values()) == 97, "missing test file"
    )
    contrasts = [(a, b) for a in ("relay", "no_request") for b in EXTERNAL if a != b]
    return dict(
        groups=metrics,
        all=summary(series, contrasts),
        three_or_more_dates=summary(
            {k: rows for k, rows in series.items() if len(rows["running"]) >= 3},
            contrasts,
        ),
        initially_uninspected=summary(
            {k: series[k] for k in ("C-CO", "C-RT", "M-CO")}, contrasts
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("stress", "transfer"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    root = args.results
    if args.source:
        import_data(root / args.stage, args.source)
    packs = bundles(root, args.stage)
    print(
        sum(len(v["report"]["results"]) for v in packs.values()),
        "verified outcomes",
        flush=True,
    )
    output = (
        stress_summary(packs, package(root))
        if args.stage == "stress"
        else transfer_summary(packs)
    )
    (root / args.stage / "summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

"""Verify matched startup replays and recompute date-level effects."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze import (
    SOURCES,
    aggregate,
    audit_row,
    date_means,
    paired,
    require,
    summarize_days,
)
from .evidence import digest, read, verify, verify_windows
from .paired import ARMS

FIRST = "50519582143"
SECOND = "50520887336"
MEMBERS = ("report.json", "windows.json")


def inputs(folder):
    receipt = read(folder / "receipt.json")
    require(set(receipt["files"]) == set(MEMBERS), "paired file set")
    data = {}
    for name in MEMBERS:
        f = folder / name
        b = (
            f.read_bytes()
            if f.exists()
            else gzip.decompress((folder / (name + ".gz")).read_bytes())
        )
        require(digest(b) == receipt["files"][name], "paired checksum")
        data[name] = b
    return receipt, data


def package(root):
    receipt, data = inputs(root / "paired")
    reports = json.loads(data["report.json"])
    traces = json.loads(data["windows.json"])
    require(set(reports) == set(SOURCES), "paired population")
    reference = {(v["cohort"], v["run"]): v for v in read(root / "startup.json")}
    output = {}
    for k, rows in reports.items():
        source = verify(root / k)
        report = source["report"]
        source_receipt = source["receipt"]
        del source
        valid = {r["run"]: r for r in report["test"]}
        seen = set()
        windows = {}
        for v in rows:
            key = v["run"]
            identity = f"{key}/natural/{v['policy']}"
            require(v["fault"] == "natural" and v["cohort"] == k, "paired metadata")
            require(v["family"] == "mlp" and v["setup_cpu_s"] >= 0, "paired setup")
            require(identity not in seen, "duplicated startup replay")
            seen.add(identity)
            require(
                v["bins"] == valid[key]["bins"]
                and v["permitted"] == valid[key]["permitted"],
                "paired size",
            )
            require(
                v["compute_ok"]
                == (
                    v["latency_ms"]["p99"] <= 2
                    and v["cpu_ms"] <= 1
                    and report["learning"]["mlp"]["within"]
                ),
                "compute threshold",
            )
            if v["policy"] == "startup_running":
                require(
                    v["requests"] == 0
                    and np.isclose(
                        v["offline_r2"],
                        reference[k, key]["startup"]["offline_r2"],
                        atol=1e-7,
                        rtol=0,
                    ),
                    "unreproduced startup",
                )
            audit_row(v)
            windows[identity] = traces.pop(k + "/" + identity)
        require(
            seen == {f"{q}/natural/startup_{p}" for q in valid for p in ARMS},
            "paired arms",
        )
        report.update(stage="paired", results=rows)
        verify_windows(report, windows)
        output[k] = dict(
            report=report, windows=windows, receipt=receipt, checkpoint=source_receipt
        )
    require(not traces, "unexpected paired traces")
    return output


def collect(root, evidence):
    receipt, data = inputs(evidence / SECOND)
    old, before = inputs(evidence / FIRST)
    require(old["run"] == FIRST and receipt["run"] == SECOND, "run mismatch")
    first = json.loads(before["report.json"])
    second = json.loads(data["report.json"])
    output = {"first": old, "second": receipt, "replicates": {}}
    for k in SOURCES:

        def index(rows):
            return {(v["run"], v["policy"]): v for v in rows}

        prior, current = index(first[k]), index(second[k])
        require(
            prior.keys() == current.keys() and len(prior) == len(first[k]),
            "paired sample",
        )
        differences = [
            abs(a["offline_r2"] - current[n]["offline_r2"]) for n, a in prior.items()
        ]
        for n, a in prior.items():
            b = current[n]
            for field in (
                "labels",
                "calibration_s",
                "occupied_s",
                "releases",
                "requests",
                "committed",
            ):
                require(a[field] == b[field], "replicate change in " + field)
            for x, y in zip(a["ledger"], b["ledger"]):
                require(
                    all(
                        x[f] == y[f]
                        for f in (
                            "status",
                            "start",
                            "stop",
                            "fit_labels",
                            "audit_labels",
                        )
                    ),
                    "changed calibration",
                )
        require(max(differences) < 0.00002, "startup changed")
        output["replicates"][k] = dict(
            rows=len(prior), max_predeadline_r2_difference=max(differences)
        )
    folder = root / "paired"
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        require(inputs(folder)[0] == receipt, "different local study")
    else:
        for name, buf in data.items():
            (folder / (name + ".gz")).write_bytes(
                gzip.compress(buf, compresslevel=6, mtime=0)
            )
        (folder / "receipt.json").write_bytes(
            (evidence / SECOND / "receipt.json").read_bytes()
        )
    (folder / "repeat.json").write_text(json.dumps(output, indent=2) + "\n")


def describe(report, exclude=()):
    groups = defaultdict(list)
    for r in report["results"]:
        if r["run"][:8] not in exclude:
            groups[r["policy"].removeprefix("startup_")].append(r)
    totals = {k: aggregate(v, report["learning"]) for k, v in groups.items()}
    effects = {}
    for name in ("relay", "running", "no_request"):
        compare = {}
        for other, rows in groups.items():
            if name == other:
                continue
            compare[other] = {
                k: paired(groups[name], rows, k)
                for k in (
                    "r2",
                    "cost_s",
                    "calibration_s",
                    "occupied_s",
                    "service",
                    "downtime_s",
                    "availability",
                    "cpu_ms",
                )
            }

            def shared(r):
                item = r[name + "_shared"]
                return (
                    None
                    if None in (item["base"], item["arm"])
                    else item["base"] - item["arm"]
                )

            compare[other]["shared"] = summarize_days(date_means(rows, shared))
        effects[name + "_minus"] = compare
    return dict(totals=totals, **effects)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--evidence", type=Path)
    args = p.parse_args()
    if args.evidence:
        collect(args.results, args.evidence)
    packs = package(args.results)
    output = {k: describe(v["report"]) for k, v in packs.items()}
    output["m1a_fresh"] = describe(packs["m1a"]["report"], {"20120927", "20120928"})
    for k, v in output.items():
        print(k, {n: round(t["r2"]["mean"], 5) for n, t in v["totals"].items()})
    (args.results / "paired" / "summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

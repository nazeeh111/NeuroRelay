"""Audit latency-sensitive alignment and a separate simultaneous outlier check."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .analyze import SOURCES, aggregate, audit_row, paired, require
from .evidence import verify, verify_windows
from .followup import import_data
from .guard import CONDITIONS, ENDPOINT, PROBES
from .paired_analysis import inputs

METRICS = (
    "r2",
    "offline_r2",
    "exposure_r2",
    "post_exposure_r2",
    "cpu_ms",
    "availability",
    "service",
    "downtime_s",
    "calibration_s",
    "occupied_s",
    "cost_s",
)


def bundles(root):
    receipt, data = inputs(root / "guard")
    reports = json.loads(data["report.json"])
    traces = json.loads(data["windows.json"])
    del data
    require(set(reports) == set(SOURCES), "guard population")
    packs = {}
    for k, results in reports.items():
        src = verify(root / k)
        d = src["report"]
        files = {r["run"]: r for r in d["test"]}
        expected = {
            f"{key}/{f}/{tag}"
            for key in files
            for f in CONDITIONS
            for tag, _, _ in PROBES
        }
        if k == "m2":
            expected.update(
                f"{key}/endpoint/{tag}" for key in files for tag, _, _ in ENDPOINT
            )
        windows = {}
        for r in results:
            audit_row(r)
            v = files[r["run"]]
            ident = f"{r['run']}/{r['fault']}/{r['policy']}"
            require(ident in expected, "unrecognized record")
            expected.remove(ident)
            require(
                v["bins"] == r["bins"]
                and v["permitted"] == r["permitted"]
                and r["cohort"] == k,
                "source mismatch",
            )
            windows[ident] = traces.pop(k + "/" + ident)
            if r["fault"] != "endpoint":
                require(not (r["requests"] or r["labels"]), "supervised mitigation")
            if r["policy"] == "input_guard":
                for field in ("repaired_bins", "repaired_values"):
                    require(
                        sum(b[field] for b in windows[ident]) == r[field],
                        "inconsistent correction log",
                    )
                require(
                    0 <= r["repaired_bins"] <= r["bins"]
                    and r["repaired_bins"]
                    <= r["repaired_values"]
                    <= r["repaired_bins"] * v["channels"],
                    "bad intervention count",
                )
        require(not expected, "missing comparison")
        d.update(results=results, stage="guard")
        verify_windows(d, windows)
        packs[k] = dict(
            receipt=receipt, checkpoint=src["receipt"], report=d, windows=windows
        )
    require(not traces, "unattributed diagnostic")
    return packs


def summarize(root):
    first = json.loads(inputs(root / "paired")[1]["report.json"])
    stress = json.loads(inputs(root / "stress")[1]["report.json"])
    output = {}
    for k, pack in bundles(root).items():
        original = json.loads((root / k / "report.json").read_text())
        by = defaultdict(list)
        d = pack["report"]
        for v in d["results"]:
            by[v["fault"], v["policy"]].append(v)
        current = {}
        for fault in CONDITIONS:
            a = by[fault, "input_guard"]
            b = by[fault, "no_guard"]
            chk = None
            if fault not in ("mild", "sparse"):
                ref = first if fault == "natural" else stress
                scores = {
                    v["run"]: v["offline_r2"]
                    for v in ref[k]
                    if v["policy"] == "startup_no_request" and v["fault"] == fault
                }
                chk = max(abs(scores[v["run"]] - v["offline_r2"]) for v in b)
                require(chk < 2e-5, "natural or injected reference changed")
            current[fault] = dict(
                guard=aggregate(a, d["learning"]),
                unguarded=aggregate(b, d["learning"]),
                paired={name: paired(a, b, name) for name in METRICS},
                repaired_bins=sum(r["repaired_bins"] for r in a),
                repaired_values=sum(r["repaired_values"] for r in a),
                reference_max_difference=chk,
            )
            print(
                k,
                fault,
                current[fault]["repaired_bins"],
                current[fault]["guard"]["r2"]["mean"],
                current[fault]["unguarded"]["r2"]["mean"],
                flush=True,
            )
        if k == "m2":
            endpoint = {}
            for tag, decoder, _ in ENDPOINT:
                a = by["endpoint", tag]
                refs = first[k] if decoder == "startup" else original["results"]
                b = [v for v in refs if v["fault"] == "natural" and v["policy"] == tag]
                endpoint[tag] = dict(
                    totals=aggregate(a, d["learning"]),
                    difference={name: paired(a, b, name) for name in METRICS},
                )
                print(
                    "endpoint",
                    tag,
                    endpoint[tag]["totals"]["r2"]["mean"],
                    endpoint[tag]["difference"]["r2"]["mean"],
                    flush=True,
                )
            current["endpoint"] = endpoint
        output[k] = current
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if args.source:
        import_data(args.results / "guard", args.source)
    (args.results / "guard" / "summary.json").write_text(
        json.dumps(summarize(args.results), indent=2, allow_nan=False) + "\n"
    )

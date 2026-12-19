"""Compare the locked run with the accounting-corrected repeat, by recording."""

import argparse
import hashlib
import json
from pathlib import Path

from .analyze import SOURCES, require
from .evidence import read

FIRST = {"m1a": "50512855621", "m1b": "50512901144", "m2": "50512954562"}


def key(row):
    return row["run"], row["fault"], row["policy"]


def check(folder, target):
    previous = read(folder / "report.json")
    sha = hashlib.sha256((folder / "report.json").read_bytes()).hexdigest()
    first = read(folder / "receipt.json")
    require(sha == first["files"]["report.json"], "wrong first report digest")
    repeated = read(target / "report.json")
    rows = {key(r): r for r in previous["results"]}
    require(
        previous["train"] == repeated["train"] and previous["test"] == repeated["test"],
        "data or dates changed",
    )
    require(set(rows) == {key(r) for r in repeated["results"]}, "arm coverage changed")
    out = {}
    for r in repeated["results"]:
        old = rows[key(r)]
        name = r["policy"]
        record = out.setdefault(
            name,
            dict(
                max_delta=0.0,
                changed_requests=0,
                changed_dispositions=0,
                first_misses=0,
                repeat_misses=0,
                natural={},
            ),
        )
        a, b = old["offline_r2"], r["offline_r2"]
        if a is not None and b is not None:
            record["max_delta"] = max(record["max_delta"], abs(a - b))
        record["changed_requests"] += int(
            [e["start"] for e in old["ledger"]] != [e["start"] for e in r["ledger"]]
        )
        record["changed_dispositions"] += int(
            [e["status"] for e in old["ledger"]] != [e["status"] for e in r["ledger"]]
        )
        record["first_misses"] += old["deadline_misses"]
        record["repeat_misses"] += r["deadline_misses"]
        if r["fault"] == "natural":
            record["natural"][r["run"]] = dict(first=a, repeat=b)
    return dict(
        first=first["run"],
        source=first["code"],
        report_sha256=sha,
        corrected=read(target / "receipt.json")["run"],
        pairs=len(rows),
        policies=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path, help="Local checkout of the evidence branch")
    p.add_argument("--root", type=Path, default=Path("results"))
    args = p.parse_args()
    reports = {
        animal: check(args.evidence / FIRST[animal], args.root / animal)
        for animal in SOURCES
    }
    (args.root / "repeat.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
    for animal, x in reports.items():
        print(
            animal,
            "pairs",
            x["pairs"],
            "changed requests or actions",
            sum(
                k["changed_requests"] + k["changed_dispositions"]
                for k in x["policies"].values()
            ),
        )
        print(
            {
                k: v["max_delta"]
                for k, v in x["policies"].items()
                if v["max_delta"] > 1e-6
            }
        )

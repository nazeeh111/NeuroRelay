"""Compute between-seed sensitivities using only public aggregate refit receipts."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze import SOURCES, aggregate, audit_row, paired, require
from .evidence import read, verify_windows
from .followup import import_data
from .paired_analysis import inputs

SEEDS = (2803, 18209, 7331)


def fingerprint(path):
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as f:
        for name in sorted(f.files):
            array = np.ascontiguousarray(f[name])
            h.update(repr((name, array.shape, array.dtype.str)).encode())
            h.update(array.tobytes())
    return h.hexdigest()


def summarize(root):
    paired_original = json.loads(inputs(root / "paired")[1]["report.json"])
    reports = {}
    count = 0
    for k in SOURCES:
        src = read(root / k / "report.json")
        receipt, blobs = inputs(root / "refit" / k)
        data = json.loads(blobs["report.json"])
        require(data["cohort"] == k, "refit identity")
        verify_windows(
            {**data, "thresholds": src["thresholds"]}, json.loads(blobs["windows.json"])
        )
        expected = [(r["run"], r["bins"], r["permitted"]) for r in src["test"]]
        release = [
            v for v in src["results"] if v["fault"] == "natural"
        ] + paired_original[k]
        by = defaultdict(list)
        for r in data["results"]:
            audit_row(r)
            require(
                r["cohort"] == k
                and r["fault"] == "natural"
                and r["requests"] == r["labels"] == 0,
                "non-blind refit",
            )
            require(
                r["seed"] in SEEDS and r["family"] in ("spint", "mlp"),
                "new seed or model",
            )
            by[r["family"], r["seed"]].append(r)
            count += 1
        output = {}
        for family, tag in (("spint", "spint"), ("mlp", "startup_no_request")):
            fit = data["training"][family]
            require(
                fit["release"] == fingerprint(root / k / (family + ".npz")),
                "wrong release parameters",
            )
            entries = fit["fits"]
            require([x["seed"] for x in entries] == [SEEDS[0], *SEEDS], "seed schedule")
            require(
                all(v["steps"] == src["learning"][family]["steps"] for v in entries),
                "exposure changed",
            )
            require(
                (entries[0]["parameters"] == entries[1]["parameters"])
                == fit["within_process_match"],
                "repeat mismatch",
            )
            require(
                (entries[0]["parameters"] == fit["release"]) == fit["release_match"],
                "reference mismatch",
            )
            original = [v for v in release if v["policy"] == tag]
            stats = {}
            for seed in SEEDS:
                rows = by[family, seed]
                require(
                    [(v["run"], v["bins"], v["permitted"]) for v in rows] == expected,
                    "unaccounted session",
                )
                require(
                    all(r["policy"] == tag + "_" + str(seed) for r in rows),
                    "wrong policy tag",
                )
                t = next(v for v in entries if v["seed"] == seed)
                totals = aggregate(
                    rows, {family: t, "ridge": {"cpu_s": data["base_cpu"]}}
                )
                stats[str(seed)] = dict(
                    totals=totals,
                    release_difference=paired(rows, original, "r2"),
                    max_file_difference=max(
                        abs(u["offline_r2"] - v["offline_r2"])
                        for u, v in zip(rows, original)
                    ),
                )
            scores = [v["totals"]["r2"]["mean"] for v in stats.values()]
            output[family] = dict(
                training=fit,
                by_seed=stats,
                mean=float(np.mean(scores)),
                minimum=min(scores),
                maximum=max(scores),
            )
            print(
                k,
                family,
                fit["within_process_match"],
                fit["release_match"],
                scores,
                flush=True,
            )
        reports[k] = dict(run=receipt["run"], **output)
    require(count == 120, "refit coverage")
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--source", type=Path, nargs="*")
    args = p.parse_args()
    if args.source:
        for source in args.source:
            key = json.loads(inputs(source)[1]["report.json"])["cohort"]
            require(key in SOURCES, "unknown refit")
            import_data(args.results / "refit" / key, source)
    (args.results / "refit" / "summary.json").write_text(
        json.dumps(summarize(args.results), indent=2, allow_nan=False) + "\n"
    )

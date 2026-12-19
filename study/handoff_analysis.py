"""Audit the first effective map, the next two blocks and whole recordings."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from neurorelay.handoff import HANDOFFS

from .analyze import SOURCES, aggregate, audit_row, paired, require
from .evidence import read, verify_windows
from .external_analysis import compare as subjects
from .followup import import_data
from .handoff import conditions
from .ledger import records
from .paired_analysis import inputs
from .probe import groups

METRICS = (
    "r2",
    "offline_r2",
    "common_r2",
    "cost_s",
    "availability",
    "service",
    "cpu_ms",
    "harmful",
    "unknown",
    "downtime_s",
    "exposure_r2",
    "post_exposure_r2",
)


def close(x, y):
    if x is None or y is None:
        return x is y
    return math.isclose(x, y, abs_tol=1e-6, rel_tol=1e-6)


def bundles(root):
    receipt, data = inputs(root / "handoff")
    reports = json.loads(data["report.json"])
    traces = json.loads(data["windows.json"])
    del data
    keys = (*SOURCES, *sorted(groups()))
    require(set(reports) == set(keys), "cohort inventory")
    packs = {}
    for k in keys:
        directory = root / k if k in SOURCES else root / "reaching" / k
        _, d = records(directory)
        rows = reports[k]
        tests = {r["run"]: r for r in d["test"]}
        expected = {(n, f, a) for n in tests for f in conditions(k) for a in HANDOFFS}
        blocks = {}
        for r in rows:
            audit_row(r)
            name, f, arm = r["run"], r["fault"], r["policy"]
            require((name, f, arm) in expected and r["cohort"] == k, "row identity")
            expected.remove((name, f, arm))
            src = tests[name]
            require(
                r["bins"] == src["bins"] and r["permitted"] == src["permitted"],
                "recording mismatch",
            )
            require(
                r["requests"] == r["labels"] == r["occupied_s"] == 0,
                "unexpected exposure",
            )
            require(
                r["family"] == "mlp"
                and r["compute_ok"]
                == (
                    r["latency_ms"]["p99"] <= 2
                    and r["cpu_ms"] <= 1
                    and d["learning"]["mlp"]["within"]
                ),
                "compute threshold",
            )
            ident = f"{name}/{f}/{arm}"
            w = blocks[ident] = traces.pop(k + "/" + ident)
            require(
                w[0].get("startup_boundary") and w[0]["changed"] == (arm != "hold"),
                "startup comparison",
            )
            require(
                r["second_r2"] == w[1]["quality"] and r["third_r2"] == w[2]["quality"],
                "window mismatch",
            )
        require(not expected, "missing replays")
        d.update(results=rows, stage="handoff")
        verify_windows(d, blocks)
        packs[k] = dict(
            report=d,
            windows=blocks,
            receipt=receipt,
            checkpoint=read(directory / "receipt.json"),
        )
    require(not traces, "unassigned rows")
    return packs


def outcome_count(values):
    vals = [v for v in values if v is not None]
    return dict(
        known=len(vals),
        unknown=len(values) - len(vals),
        losses=sum(v < -0.02 for v in vals),
        gains=sum(v > 0.02 for v in vals),
    )


def transitions(w):
    """Per-boundary comparison against each arm's actual preceding rule."""
    changes = {}
    for index in (0, 1):
        b = [row[index] for row in w]
        old = [row["harm_delta"] for row in b if row["changed"]]
        changes[str(index + 1)] = dict(
            files=len(w), unchanged=len(w) - len(old), **outcome_count(old)
        )
    return changes


def block_differences(a, b):
    require([r["run"] for r in a] == [r["run"] for r in b], "unpaired files")
    comp = {}
    for key in ("second_r2", "third_r2"):
        delta = [
            x[key] - y[key] if None not in (x[key], y[key]) else None
            for x, y in zip(a, b)
        ]
        comp[key] = outcome_count(delta)
    return comp


def reconcile(root, packs):
    earlier = read(root / "transition.json")
    refs = {(z[0], z[1]): z for z in earlier["rows"]}
    require(len(refs) == len(earlier["rows"]) == 117, "transition denominator")
    for stage, keys in (("paired", SOURCES), ("transfer", sorted(groups()))):
        _, baseline = records(root / stage)
        for k in keys:
            w = packs[k]["windows"]
            rows = {
                (v["run"], v["policy"]): v
                for v in packs[k]["report"]["results"]
                if v["fault"] == "natural"
            }
            for old in baseline[k]:
                if old["policy"] != "startup_no_request":
                    continue
                n = old["run"]
                s = rows[n, "switch"]
                h = rows[n, "hold"]
                require(
                    abs(old["offline_r2"] - s["offline_r2"]) < 2e-5,
                    "old score mismatch",
                )
                t = refs.pop((k, n))
                require(close(t[4], s["second_offline_r2"]), "switch mismatch")
                effective = h["second_offline_r2"]
                require(
                    close(effective, t[4] - t[-1] if t[4] is not None else None),
                    "hold mismatch",
                )
                first, second = w[f"{n}/natural/switch"][:2]
                if second["service_bins"] == 500:
                    require(close(first["harm_delta"], t[-1]), "incorrect first harm")
                require(
                    close(h["third_r2"], s["third_r2"])
                    or s["missing"] + h["missing"] > 0,
                    "unexplained third block",
                )
    require(not refs, "unused transitions")
    for name, summary in earlier["summary"].items():
        rows = [
            v
            for v in earlier["rows"]
            if name == "all" or (v[0] in SOURCES) == (name == "falcon")
        ]
        ok = [v for v in rows if v[-1] is not None]
        flagged = [v for v in ok if v[2]]
        a = {tuple(v[:2]) for v in ok if v[-2] < -0.02}
        b = {tuple(v[:2]) for v in ok if v[-1] < -0.02}
        flags = {tuple(v[:2]) for v in flagged}
        counts = dict(
            files=len(rows),
            flagged=sum(v[2] for v in rows),
            evaluable=len(ok),
            flagged_evaluable=len(flagged),
            static_harm=len(a & flags),
            last_scale_harm=len(b),
            last_scale_harm_flagged=len(b & flags),
            newly_harmful=len(b - a),
            no_longer_harmful=len(a - b),
        )
        require(counts == summary, "transition summary mismatch")
    return earlier["summary"]


def summarize(root):
    packs = bundles(root)
    output = {"transition": reconcile(root, packs), "groups": {}}
    cursor = {}
    windows = defaultdict(list)
    for key, pack in packs.items():
        d = pack["report"]
        output["groups"][key] = {}
        for cond in conditions(key):
            by = {a: [] for a in HANDOFFS}
            for r in d["results"]:
                if r["fault"] == cond:
                    by[r["policy"]].append(r)
            if key not in SOURCES:
                cursor[key] = by
            stats = {}
            for name, rows in by.items():
                details = [
                    pack["windows"][v["run"] + "/" + cond + "/" + name] for v in rows
                ]
                if cond == "natural":
                    windows["falcon" if key in SOURCES else "cursor", name].extend(
                        details
                    )
                stats[name] = dict(
                    totals=aggregate(rows, d["learning"]),
                    boundaries=transitions(details),
                )
                if name != "switch":
                    stats[name]["minus_switch"] = {
                        metric: paired(rows, by["switch"], metric) for metric in METRICS
                    }
                    stats[name]["blocks_minus_switch"] = block_differences(
                        rows, by["switch"]
                    )
            output["groups"][key][cond] = stats
    output["boundaries"] = {
        area: {a: transitions(windows[area, a]) for a in HANDOFFS}
        for area in ("falcon", "cursor")
    }
    output["cursor_paired"] = {
        name: {metric: subjects(cursor, name, "switch", metric) for metric in METRICS}
        for name in HANDOFFS[1:]
    }
    decisions = {}
    for name in HANDOFFS[1:]:
        comparison = {k: output["groups"][k]["natural"] for k in packs}
        decisions[name] = dict(
            falcon={
                k: comparison[k][name]["minus_switch"]["r2"]["ci"][0] > 0
                for k in SOURCES
            },
            cursor=output["cursor_paired"][name]["r2"]["interval"][0] > 0,
            service=all(
                a[name]["totals"]["missing"] <= a["switch"]["totals"]["missing"]
                for a in comparison.values()
            ),
            compute=all(
                a[b]["totals"]["compute_ok"]
                for a in comparison.values()
                for b in (name, "switch")
            ),
        )
    output["decision"] = decisions
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    folder = args.results / "handoff"
    if args.source:
        import_data(folder, args.source)
    output = summarize(args.results)
    (folder / "summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(output["decision"])

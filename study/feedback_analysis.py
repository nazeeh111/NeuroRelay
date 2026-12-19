"""Reproduce all feedback contrasts from public per-file results and block records."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .analyze import SOURCES, aggregate, audit_row, paired, require
from .dose_analysis import compare, complete, start
from .evidence import read, verify_windows
from .external_analysis import animal_summary
from .feedback import ARMS, PAID
from .followup import import_data
from .ledger import records
from .paired_analysis import inputs
from .probe import groups

METRICS = (
    "r2",
    "offline_r2",
    "shared",
    "service",
    "availability",
    "cpu_ms",
    "cost_s",
    "calibration_s",
    "occupied_s",
    "labels",
    "harmful",
    "unknown",
    "missing",
    "downtime_s",
    "committed",
    "commit_harm",
)
PAIRS = (
    *(("no_request", arm) for arm in ARMS[1:]),
    ("relay", "fixed"),
    ("relay", "delayed"),
    ("cap_relay", "cap_fixed"),
    ("cap_relay", "cap_delayed"),
)


def validate(r, series, learning):
    audit_row(r)
    require(
        r["cohort"] == series and r["family"] == "mlp" and r["fault"] == "natural",
        "feedback source",
    )
    require(
        r["compute_ok"]
        == (
            r["latency_ms"]["p99"] <= 2
            and r["cpu_ms"] <= 1
            and learning["mlp"]["within"]
        ),
        "resource mismatch",
    )
    require(r["base_checks"] == r["bins"] // 500, "missing boundary check")
    name = r["policy"]
    key = name.removeprefix("cap_")
    require(name in ARMS and r["requests"] <= 1, "unknown arm")
    if name.startswith("cap_"):
        require(
            all(a["fit_labels"] <= 50 and a["audit_labels"] <= 25 for a in r["ledger"]),
            "over quota",
        )
    if key == "fixed":
        require(start(r) == 0, "late entry")
    elif key == "delayed":
        require(start(r) == 1500, "wrong scheduled time")
    elif key == "relay":
        require(start(r) is None or start(r) in range(1500, 3001, 500), "trigger clock")
    else:
        require(not (r["labels"] or r["requests"]), "unpaid feedback")


def bundles(root):
    receipt, data = inputs(root / "feedback")
    traces = json.loads(data["windows.json"])
    reports = json.loads(data["report.json"])
    del data
    require(
        len(traces) == 819 and set(reports) == set(SOURCES) | set(groups()),
        "feedback inventory",
    )
    _, previous = records(root / "handoff")
    packs = {}
    for k in (*SOURCES, *sorted(groups())):
        directory = root / k if k in SOURCES else root / "reaching" / k
        _, d = records(directory)
        tests = {v["run"]: v for v in d["test"]}
        expected = {(n, p) for n in tests for p in ARMS}
        reference = {
            v["run"]: v["offline_r2"]
            for v in previous[k]
            if v["fault"] == "natural" and v["policy"] == "continue"
        }
        windows = {}
        for row in reports[k]:
            validate(row, k, d["learning"])
            n, p = row["run"], row["policy"]
            require((n, p) in expected, "duplicate or unrecognized row")
            expected.remove((n, p))
            require(
                all(row[f] == tests[n][f] for f in ("bins", "permitted")),
                "different input",
            )
            if p == "no_request":
                require(
                    abs(reference.pop(n) - row["offline_r2"]) < 2e-5,
                    "continue not reproduced",
                )
            path = f"{n}/natural/{p}"
            windows[path] = traces.pop(k + "/" + path)
            require(windows[path][0].get("startup_boundary"), "wrong comparator")
            for block in windows[path]:
                if block["action"] in ("accept", "rollback"):
                    require(block.get("audit_refresh"), "missed base refresh")
        require(not expected and not reference, "missing file")
        d.update(stage="feedback", results=reports[k])
        verify_windows(d, windows)
        packs[k] = dict(
            receipt=receipt,
            report=d,
            windows=windows,
            checkpoint=read(directory / "receipt.json"),
        )
    require(not traces, "unused timeline")
    return packs


def contrast(by, a, b, matched=False, distinct=False):
    left, right = by[a], by[b]
    keep = [
        i
        for i, (x, y) in enumerate(zip(left, right))
        if (not matched or (complete(x) and complete(y)))
        and (not distinct or start(x) != start(y))
    ]
    if not keep:
        return None
    x = [left[i] for i in keep]
    y = [right[i] for i in keep]
    other = []
    for target in y:
        shared = target[a + "_shared"]
        require((shared["base"] is None) == (shared["arm"] is None), "shared mask")
        other.append(
            dict(target, shared_relay=shared["base"], shared_arm=shared["arm"])
        )
    result = compare(x, other)
    for key in METRICS:
        if key not in result:
            result[key] = paired(x, y, key)
    result["retained"] = [v["run"] for v in x]
    result["excluded"] = len(left) - len(keep)
    same = [
        (i, j) for i, j in zip(x, y) if start(i) is not None and start(i) == start(j)
    ]
    if same:
        same_eligibility = [
            (i, j)
            for i, j in same
            if i["releases"] == j["releases"]
            and i["request_late_bins"] == j["request_late_bins"]
        ]
        result["equal_start_audit"] = dict(
            pairs=len(same),
            same_release_counts_and_eligibility=len(same_eligibility),
            same_disposition=sum(
                i["ledger"][0]["status"] == j["ledger"][0]["status"] for i, j in same
            ),
            deadline_only=sum(
                abs(i["offline_r2"] - j["offline_r2"]) <= 1e-10
                and abs(i["r2"] - j["r2"]) > 1e-10
                for i, j in same
            ),
            largest_on_time_gap=max(abs(i["r2"] - j["r2"]) for i, j in same),
            largest_same_release_offline_gap=max(
                (abs(i["offline_r2"] - j["offline_r2"]) for i, j in same_eligibility),
                default=None,
            ),
        )
    else:
        result["equal_start_audit"] = None
    result["within_budget"] = all(r["compute_ok"] for r in (*x, *y))
    if matched:
        require(
            all(
                result[m]["mean"] == 0
                for m in ("labels", "calibration_s", "occupied_s")
            ),
            "mismatched dose",
        )
    return result


def characterize(report):
    rows = report["results"]
    by = {a: [r for r in rows if r["policy"] == a] for a in ARMS}
    totals = {}
    for arm, series in by.items():
        require(
            [r["run"] for r in series] == [r["run"] for r in report["test"]],
            "session order",
        )
        totals[arm] = aggregate(series, report["learning"])
        totals[arm]["start_bins"] = dict(Counter(str(start(v)) for v in series))
        if arm.startswith("cap_"):
            totals[arm]["full_dose"] = sum(map(complete, series))
    for name in PAID:
        require(
            list(map(start, by[name])) == list(map(start, by["cap_" + name])),
            "dose altered request time",
        )
    pairs = {a + "_minus_" + b: contrast(by, a, b) for a, b in PAIRS}
    for b in ("cap_fixed", "cap_delayed"):
        pairs["matched_minus_" + b] = contrast(by, "cap_relay", b, True)
        pairs["distinct_minus_" + b] = contrast(by, "cap_relay", b, True, True)
    return dict(totals=totals, pairs=pairs)


def external(d):
    out = {}
    for name in d["C-CO"]["pairs"]:
        available = {
            k: d[k]["pairs"][name] for k in sorted(groups()) if d[k]["pairs"][name]
        }
        out[name] = {
            "groups": list(available),
            "excluded_groups": sorted(set(groups()) - set(available)),
            "animals": sorted({k[0] for k in available}),
            "files": sum(v["files"] for v in available.values()),
            "excluded": 97 - sum(v["files"] for v in available.values()),
            "same_start": sum(v["same_start"] for v in available.values()),
            "max_same_time_offline_gap": max(
                (
                    v["max_same_time_offline_gap"]
                    for v in available.values()
                    if v["max_same_time_offline_gap"] is not None
                ),
                default=None,
            ),
            "within_budget": bool(available)
            and all(v["within_budget"] for v in available.values()),
            "effects": {
                f: animal_summary({k: v[f]["mean"] for k, v in available.items()})
                for f in METRICS
            }
            if available
            else {},
        }
    return out


def meets(pair, *, pooled=False, timing=False):
    if not pair:
        return False
    effects = pair["effects"] if pooled else pair
    if not effects:
        return False
    field = "interval" if pooled else "ci"
    lower = effects["r2"][field]
    if timing:
        if pair["same_start"] >= pair["files"]:
            return False
        if pooled and (
            set(pair["animals"]) != set("CJMT")
            or set((effects["r2"].get("subjects") or {})) != set("CJMT")
        ):
            return False
        pre = effects["offline_r2"][field]
        if not pre or pre[0] <= 0 or effects["offline_r2"]["mean"] <= 0:
            return False
    margin = 0 if timing else -0.02
    savings = 0 if timing else 10
    return bool(
        lower
        and lower[0] > margin
        and effects["r2"]["mean"] > margin
        and pair["within_budget"]
        and all(effects[k]["mean"] >= -0.001 for k in ("service", "availability"))
        and all(effects[k]["mean"] <= -savings for k in ("calibration_s", "occupied_s"))
    )


def summarize(root):
    packs = bundles(root)
    data = {k: characterize(v["report"]) for k, v in packs.items()}
    pooled = external(data)
    contrasts = ("matched_minus_cap_delayed", "distinct_minus_cap_delayed")
    timing = {
        k: all(meets(data[k]["pairs"][key], timing=True) for key in contrasts)
        for k in SOURCES
    }
    timing["cursor"] = all(
        meets(pooled[key], pooled=True, timing=True) for key in contrasts
    )
    individual = {
        k: meets(d["pairs"]["no_request_minus_fixed"]) for k, d in data.items()
    }
    totals = {
        arm: animal_summary(
            {k: data[k]["totals"][arm]["r2"]["mean"] for k in sorted(groups())}
        )
        for arm in ARMS
    }
    tests = sum(
        row["base_checks"]
        for p in packs.values()
        for row in p["report"]["results"]
        if row["policy"] != "no_request"
    )
    return dict(
        groups=data,
        cursor=pooled,
        animal_quality=totals,
        base_checks=tests,
        no_request_vs_entry=individual,
        timing_criteria=timing,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    folder = args.results / "feedback"
    if args.source:
        import_data(folder, args.source)
    output = summarize(args.results)
    (folder / "summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(
        output["base_checks"], output["no_request_vs_entry"], output["timing_criteria"]
    )

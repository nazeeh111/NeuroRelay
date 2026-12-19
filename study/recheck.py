"""Verify recorded session transitions in an independent, fresh checkout.

Use --change for the three late M2 runs and --all for every checkpoint
family including the seven cursor series. No refitting or test-time search.
"""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from neurorelay import open_session

from .analyze import SOURCES, audit_row, require
from .evidence import digest, read, verify
from .partition import prepare, split
from .recordings import check_runs
from .replay import play

CHECKS = (
    ("ridge", "relay", "relay"),
    ("ridge", "fixed", "fixed"),
    ("ridge", "running", "running"),
    ("mlp", "running", "mlp_running"),
    ("mlp", "relay", "mlp_relay"),
    ("kalman", None, "kalman"),
    ("spint", None, "spint"),
    ("startup", "running", "startup_running"),
    ("startup", "no_request", "startup_no_request"),
    ("startup", "relay", "startup_relay"),
    *(
        ("clipped", p, "clipped_" + p)
        for p in ("no_request", "fixed", "delayed", "relay")
    ),
)


def comparison(root):
    receipt = read(root / "receipt.json")
    data = gzip.decompress((root / "report.json.gz").read_bytes())
    require(digest(data) == receipt["files"]["report.json"], "mismatched follow-up")
    return json.loads(data)


def ledger(items):
    return [
        {
            name: row[name]
            for name in (
                "status",
                "start",
                "stop",
                "observed",
                "fit_labels",
                "audit_labels",
            )
        }
        for row in items
    ]


def verify_record(stats, baseline):
    audit_row(stats)
    np.testing.assert_allclose(
        stats["offline_r2"], baseline["offline_r2"], atol=2e-5, rtol=0
    )
    for key in (
        "run",
        "policy",
        "requests",
        "calibration_s",
        "occupied_s",
        "unfilled_s",
        "labels",
        "abstentions",
        "releases",
    ):
        require(
            stats[key] == baseline[key],
            f"{stats['cohort']}/{stats['policy']} {key} did not reproduce",
        )
    require(
        ledger(stats["ledger"]) == ledger(baseline["ledger"]),
        "calibration decision changed",
    )
    observed_charge = sum(a["charged_s"] for a in stats["ledger"])
    require(
        np.isclose(observed_charge, stats["occupied_s"] + stats["unfilled_s"]),
        "unpriced replay time",
    )


def replay_cohort(dataset, folder, secondary, clipped, *, external=False, quick=False):
    report = verify(folder, stage="reaching" if external else "study")["report"]
    if external:
        from .reaching import groups, load_reaching

        test = groups()[dataset][2:]
        n = 1
    else:
        _, test = split(dataset)
        n = 3 if dataset == "m2" else 2
    keys = list(enumerate(test, 1))[-n:]
    metadata = {r["run"]: r for r in report["test"]}
    expected = {
        (r["run"], r["policy"]): r
        for r in report["results"] + secondary[dataset]
        if r["fault"] == "natural"
    }
    for source in clipped[dataset]:
        if source["policy"].startswith("cap_"):
            continue
        tag = "clipped_" + source["policy"]
        require((source["run"], tag) not in expected, "ambiguous checkpoint reference")
        expected[source["run"], tag] = dict(source, policy=tag)
    observed = []
    records = []
    for i, asset in keys:
        if external:
            run, source = load_reaching(asset)
            require(source == report["source_audit"][run.key], "electrode map changed")
        else:
            run = prepare(dataset, asset)
        require(run.audit() == metadata[run.key], "changed recording")
        observed.append(run)
        check_runs(observed)
        require(report["model"]["dates"][-1][:8] < run.key[:8], "training overlap")
        for decoder, policy, tag in CHECKS:
            if quick and tag not in (
                "relay",
                "fixed",
                "startup_no_request",
                "clipped_relay",
                "clipped_no_request",
            ):
                continue
            engine = open_session(
                folder,
                decoder=decoder,
                policy=policy,
                ordinal=i,
                cohort=dataset,
                channel_key=run.channel_key,
            )
            require(engine.t == 0, "carried state into a new file")
            stats = play(run, engine, name=tag).stats
            verify_record(stats, expected[run.key, tag])
            records.append(
                {
                    k: stats[k]
                    for k in (
                        "run",
                        "policy",
                        "offline_r2",
                        "requests",
                        "calibration_s",
                        "occupied_s",
                        "unfilled_s",
                        "labels",
                        "downtime_s",
                        "deadline_misses",
                    )
                }
                | {"ledger": ledger(stats["ledger"])}
            )
    return dict(cohort=dataset, dates=[r.key for r in observed], results=records)


def run_checks(root, quick, extended):
    primary = comparison(root / "paired")
    clipped = comparison(root / "feedback")
    checks = [
        replay_cohort(name, root / name, primary, clipped, quick=quick)
        for name in (("m2",) if quick else SOURCES)
    ]
    rows = [
        r
        for c in checks
        if c["cohort"] == "m2"
        for r in c["results"]
        if r["policy"] == "relay"
    ]
    require(
        [r["run"] for r in rows] == ["20201119Run1", "20201124Run1", "20201124Run2"],
        "unexpected transition",
    )
    fields = ("calibration_s", "occupied_s", "unfilled_s", "labels", "requests")
    brief = {k: round(sum(r[k] for r in rows), 6) for k in fields}
    require(list(brief.values()) == [60.0, 51.28, 8.72, 1800, 3], "incorrect M2 bill")
    result = dict(checks=checks, tolerance=0.00002, m2_controller=brief)
    if extended:
        from .probe import groups

        tests = comparison(root / "transfer")
        cursor = {}
        for name in sorted(groups()):
            verified = replay_cohort(
                name, root / "reaching" / name, tests, clipped, external=True
            )
            cursor[name] = dict(
                date=verified["dates"][0],
                compared=len(verified["results"]),
                results=verified["results"],
                controller=next(
                    r for r in verified["results"] if r["policy"] == "relay"
                ),
            )
        result["cursor"] = cursor
    result["verified"] = sum(len(x["results"]) for x in checks) + sum(
        v["compared"] for v in result.get("cursor", {}).values()
    )
    all_rows = [
        r for d in [*checks, *result.get("cursor", {}).values()] for r in d["results"]
    ]
    require(result["verified"] == len(all_rows), "missing check")
    result["inventory"] = dict(
        comparisons=len(all_rows),
        **{
            name: round(sum(r[name] for r in all_rows), 6)
            for name in (*fields, "downtime_s", "deadline_misses")
        },
    )
    return result


def statement(results):
    """Return the complete three-file invoice, including the counterfactual arms."""
    m2 = next(x for x in results["checks"] if x["cohort"] == "m2")
    lines = [
        "M2 session change. Times are seconds, including unfilled reservations.",
        "Recording      Policy               Billed  Occupied  Unfilled  Downtime  Labels  Decision",
    ]
    for row in m2["results"]:
        if row["policy"] not in (
            "relay",
            "fixed",
            "startup_no_request",
            "clipped_relay",
            "clipped_no_request",
        ):
            continue
        require(
            math.isclose(row["calibration_s"], row["occupied_s"] + row["unfilled_s"]),
            "unreconciled invoice",
        )
        decisions = ", ".join(r["status"] for r in row["ledger"]) or "no request"
        lines.append(
            f"{row['run']:<14} {row['policy']:<20} {row['calibration_s']:6.2f}  {row['occupied_s']:8.2f}  "
            f"{row['unfilled_s']:8.2f}  {row['downtime_s']:8.2f}  {row['labels']:6d}  {decisions}"
        )
    total = results["m2_controller"]
    lines.append(
        f"Ridge controller total  {total['requests']} requests, {total['calibration_s']:.2f} billed = "
        f"{total['occupied_s']:.2f} occupied + {total['unfilled_s']:.2f} unfilled, {total['labels']:,} released labels."
    )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    flags = p.add_mutually_exclusive_group()
    flags.add_argument(
        "--change", action="store_true", help="fast M2 cross-date test, no SPINT needed"
    )
    flags.add_argument(
        "--all", action="store_true", help="include all cursor checkpoint families"
    )
    args = p.parse_args()
    root = Path("results")
    if args.change:
        result = run_checks(root, True, False)
    else:
        import torch

        torch.set_num_threads(1)
        with torch.inference_mode():
            result = run_checks(root, False, args.all)
    target = Path("runs") / ("change.json" if args.change else "recheck.json")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(statement(result))
    print("Full report", target)
    print(result["verified"], "checkpoint replays verified")


if __name__ == "__main__":
    main()

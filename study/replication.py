"""Reconcile deterministic prefix checks with the full recorded feedback replay."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .analyze import require
from .evidence import read
from .identity import FIELDS, PREFIX, summarize
from .ledger import records


def compact(row):
    if not row["ledger"]:
        return [None, 0, 0, 0, "none"]
    require(len(row["ledger"]) == 1, "multiple payments")
    s = row["ledger"][0]
    return [s["start"], s["observed"], s["fit_labels"], s["audit_labels"], s["status"]]


def audit(root):
    data = read(root / "identity.json")
    require(
        data["arms"] == ["relay", "delayed"] and data["request_fields"] == list(FIELDS),
        "identity schema",
    )
    rows = data["rows"]
    require(len(rows) == 117 and summarize(rows) == data["summary"], "prefix totals")
    _, source = records(root / "feedback")
    inventory = {
        (k, v["run"], v["policy"]): v
        for k, items in source.items()
        for v in items
        if v["policy"] in ("relay", "delayed", "cap_relay", "cap_delayed")
    }
    require(len(inventory) == 468, "expected four scheduled checks per file")
    verdict = Counter()
    differences = []
    for key, name, n, ordinary, capped in rows:
        for cap, pair in enumerate((ordinary, capped)):
            timed = []
            for policy, chosen in zip(data["arms"], pair):
                arm = ("cap_" if cap else "") + policy
                ref = inventory.pop((key, name, arm))
                require(n == min(PREFIX, ref["bins"]), "invalid audit length")
                timed.append(ref)
                release = compact(ref)
                require(release[:2] == chosen[:2], "unreproduced reservation")
                if release != chosen:
                    require(
                        ref["request_late_bins"] > 0, "unexplained eligibility change"
                    )
                    differences.append([key, name, arm, chosen, release])
                else:
                    verdict["matching_releases_and_status"] += 1
            if pair[0][0] != pair[1][0]:
                continue
            require(
                pair[0] == pair[1], "same deterministic schedule behaved differently"
            )
            verdict["equal_starts"] += 1
            x, y = timed
            if (
                x["releases"] == y["releases"]
                and x["request_late_bins"] == y["request_late_bins"]
            ):
                verdict["equal_timed_eligibility"] += 1
                require(
                    abs(x["offline_r2"] - y["offline_r2"]) < 1e-10,
                    "identical release, different software score",
                )
                if abs(x["r2"] - y["r2"]) > 1e-10:
                    require(
                        x["deadline_misses"] + y["deadline_misses"] > 0,
                        "unexplained timed difference",
                    )
                    verdict["different_on_time_score"] += 1
            else:
                verdict["unequal_timed_eligibility"] += 1
    require(not inventory, "unexamined prefix")
    total = {
        k: round(sum(data["summary"]["all_" + c][k] for c in ("ordinary", "capped")), 6)
        for k in (
            "predictions_compared",
            "requests",
            "calibration_s",
            "occupied_s",
            "unfilled_s",
            "labels",
            "truncated",
        )
    }
    require(
        abs(total["calibration_s"] - total["occupied_s"] - total["unfilled_s"]) < 1e-6,
        "unpriced prefix",
    )
    return dict(
        prefixes=len(rows),
        comparisons=4 * len(rows),
        reconciliation=dict(verdict),
        eligibility_changes=differences,
        repeat_only=total,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    result = audit(args.results)
    (args.results / "replication.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["reconciliation"], result["repeat_only"])

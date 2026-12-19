"""Recompute paired summaries from public aggregates. Requires only NumPy."""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .partition import split
from .recordings import session

DRAWS = 20_000
SEED = 4207
PRIMARY = ("fixed", "running")
NATURAL = {
    "retain",
    "single",
    "ols",
    "kalman",
    "mlp",
    "mlp_running",
    "mlp_relay",
    "mlp_fixed",
    "mlp_no_request",
    "spint",
    "running",
    "align",
    "fixed",
    "periodic",
    "threshold",
    "cusum",
    "half",
    "odd",
    "relay",
    "no_request",
    "no_align",
    "unguarded",
    "full_fit",
    "blind_fixed",
    "blind_relay",
}
STRESS = {"running", "fixed", "relay", "no_request"}
CONDITIONS = ("natural", "loss", "swap", "burst", "timing")
SOURCES = ("m1a", "m1b", "m2")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def audit(report):
    animal = report["cohort"]
    rehearsal = report["stage"] == "trial"
    external = report["stage"] == "reaching"
    require(report["stage"] in ("trial", "study", "reaching"), "unknown report stage")
    if external:
        from .probe import groups, parts

        all_files = groups()[animal]
        train, test = all_files[:2], all_files[2:]
        require(
            set(report["source_audit"]) == {parts(a)[1] for a in all_files},
            "incomplete source audit",
        )
        for asset in all_files:
            key = parts(asset)[1]
            entry = report["source_audit"][key]
            require(
                entry["sha256"] == asset["sha256"]
                and entry["source_subject"] == animal[0]
                and entry["task"] == animal[2:],
                "invalid archive record",
            )
        require(
            all(r["subject"] == animal[0] for r in report["test"] + report["train"]),
            "subject mismatch",
        )
    else:
        train, test = split(animal, rehearsal=rehearsal)
    for inputs, name in ((train, "train"), (test, "test")):
        require(
            [parts(a)[1] if external else session(a["path"]) for a in inputs]
            == [r["run"] for r in report[name]],
            name + " coverage",
        )
    require(
        report["model"]["dates"] == [r["run"] for r in report["train"]],
        "checkpoint leakage",
    )
    require(
        len(
            {
                (a["subject"], a["channel_order_sha256"], a["target_order_sha256"])
                for a in report["train"] + report["test"]
            }
        )
        == 1,
        "source or channel mismatch",
    )
    expected = {
        (r["run"], f, p)
        for r in report["test"]
        for f in (("natural",) if external else CONDITIONS)
        for p in (
            (NATURAL | {"mlp_startup"} if external else NATURAL)
            if f == "natural"
            else STRESS
        )
    }
    actual = [(a["run"], a["fault"], a["policy"]) for a in report["results"]]
    require(
        len(actual) == len(expected) and set(actual) == expected,
        "missing, duplicate or unknown arm",
    )
    lengths = {r["run"]: (r["bins"], r["permitted"]) for r in report["test"]}
    for r in report["results"]:
        require(
            (r["bins"], r["permitted"]) == lengths[r["run"]] and r["cohort"] == animal,
            "run mismatch",
        )
        audit_row(r)
    if not rehearsal:
        require(
            report["input_digest"]
            == {Path(a["path"]).name: a["sha256"] for a in train + test},
            "wrong assets",
        )
        require(report["pilot_source"] == report["train"][0]["run"], "wrong pilot")
        for r in report["results"]:
            require(
                r["request_late_bins"]
                == sum(a["ineligible_bins"] for a in r["ledger"]),
                "late request discrepancy",
            )
            require(
                r["committed"]
                == sum(
                    a["status"] in {"accepted", "accepted_all"} for a in r["ledger"]
                ),
                "untracked change",
            )
    return True


def audit_row(r):
    """Accounting identities that hold even without access to the original signals."""
    require(
        r["requests"] == len(r["ledger"]) and r["calibration_s"] == 20 * r["requests"],
        "free calibration",
    )
    require(
        np.isclose(r["occupied_s"], sum(a["observed"] for a in r["ledger"]) * 0.02),
        "unpriced input",
    )
    last = 0
    for a in r["ledger"]:
        require(
            a["start"] >= last
            and a["stop"] == a["start"] + 1000
            and a["charged_s"] == 20
            and 0 <= a["observed"] <= min(1000, r["bins"] - a["start"]),
            "bad reservation extent",
        )
        require(a["status"] != "pending", "unresolved reservation")
        last = a["stop"]
    for rel in r["releases"]:
        require(
            rel["released"] == rel["stop"] + 50 == rel["start"] + 500,
            "feedback timing",
        )
        require(
            any(
                a["start"] <= rel["start"]
                and a["start"] + a["observed"] >= rel["released"]
                for a in r["ledger"]
            ),
            "unpaid release",
        )
    require(
        sum(a["fit_labels"] + a["audit_labels"] for a in r["ledger"])
        == r["labels"]
        == sum(a["count"] for a in r["releases"]),
        "labels disagree",
    )
    require("blind_" not in r["policy"] or r["labels"] == 0, "blind labels")
    require(
        0 <= r["labels"] <= r["permitted"]
        and r["unknown"] + r["harmful"] <= r["updates"],
        "impossible counts",
    )
    require(
        np.isclose(r["downtime_s"], (r["bins"] - r["service_bins"]) * 0.02)
        and r["occupied_s"] <= r["downtime_s"] + 1e-6,
        "downtime mismatch",
    )
    require(
        np.isclose(r["availability"], 1 - r["missing"] / r["bins"])
        and r["missing"] <= r["abstentions"] + r["deadline_misses"],
        "abstention mismatch",
    )
    require(
        r["abstentions"]
        == (
            sum(1 for j in range(500, min(1500, r["bins"])) if (j - 500) % 100 < 6)
            if r["fault"] == "timing"
            else int(r["fault"] == "endpoint")
        ),
        "unexplained abstention",
    )
    if r["r2"] is not None:
        require(
            np.isclose(
                r["cost_s"],
                r["calibration_s"]
                + r["downtime_s"]
                + r["cpu_s"]
                + r["duration_s"] * (1 - r["r2"]),
            ),
            "cost mismatch",
        )
    require(
        np.isclose(r["unfilled_s"] + r["occupied_s"], r["calibration_s"]),
        "unpaid portion of a truncated request",
    )
    require(
        np.isclose(r["service"], r["service_bins"] / r["bins"])
        and r["bins"] - r["service_bins"] <= round(r["occupied_s"] * 50) + r["missing"],
        "service union mismatch",
    )
    require(
        len({release["start"] for release in r["releases"]}) == len(r["releases"])
        and all(0 <= rel["count"] <= 450 for rel in r["releases"]),
        "duplicate release or excess label count",
    )


def date_means(rows, key):
    by_day = defaultdict(list)
    for row in rows:
        value = row[key] if isinstance(key, str) else key(row)
        if value is None:
            return None
        by_day[row["run"][:8]].append(value)
    return {k: float(np.mean(by_day[k])) for k in sorted(by_day)}


@lru_cache(maxsize=32)
def _indices(n):
    rng = np.random.default_rng(SEED)
    ii = rng.integers(n, size=(DRAWS, n))
    starts = rng.integers(n, size=(DRAWS, (n + 1) // 2))
    jj = np.stack((starts, (starts + 1) % n), axis=-1).reshape(DRAWS, -1)[:, :n]
    return ii, jj


def summarize_days(values):
    if values is None:
        return dict(mean=None, dates=None, ci=None, adjacent=None, leave_one_out=None)
    x = np.asarray(list(values.values()))
    n = len(x)
    out = dict(
        mean=float(np.mean(x)), dates=values, ci=None, adjacent=None, leave_one_out=None
    )
    if n >= 3:
        ii, jj = _indices(n)
        for name, idx in (("ci", ii), ("adjacent", jj)):
            out[name] = np.percentile(x[idx].mean(axis=1), [2.5, 97.5]).tolist()
        loo = (x.sum() - x) / (n - 1)
        out["leave_one_out"] = [float(loo.min()), float(loo.max())]
    return out


def paired(rows, controls, key):
    a = date_means(rows, key)
    b = date_means(controls, key)
    if a is None or b is None:
        return summarize_days(None)
    require(a.keys() == b.keys(), "unpaired dates")
    return summarize_days({k: a[k] - b[k] for k in a})


def aggregate(rows, learning):
    family = rows[0]["family"]
    summed = "calibration_s occupied_s downtime_s labels requests updates unknown harmful committed commit_harm commit_unknown abstentions missing deadline_misses bins service_bins permitted windows scored_windows cpu_s setup_cpu_s".split()
    total = {k: sum(r[k] for r in rows) for k in summed}
    total["request_late_bins"] = sum(r.get("request_late_bins", 0) for r in rows)
    losses = [r["after_loss"] for r in rows if r.get("after_loss") is not None]
    delays = [v["seconds"] for v in losses if v["recovered"]]
    total["after_loss"] = dict(
        affected=len(losses),
        recovered=len(delays),
        censored=len(losses) - len(delays),
        median_recovered_s=float(np.median(delays)) if delays else None,
    )
    total["dates"] = len({r["run"][:8] for r in rows})
    total["runs"] = len(rows)
    total["unavailable_s"] = total["missing"] * 0.02
    total["unfilled_s"] = round(total["calibration_s"] - total["occupied_s"], 6)
    total["availability"] = 1 - total["missing"] / total["bins"]
    total["service"] = total["service_bins"] / total["bins"]
    total["max_p99_ms"] = max(r["latency_ms"]["p99"] for r in rows)
    total["max_p999_ms"] = max(r["latency_ms"]["p999"] for r in rows)
    total["max_ms"] = max(r["latency_ms"]["max"] for r in rows)
    total["cpu_ms"] = 1000 * total["cpu_s"] / total["bins"]
    total["compute_ok"] = all(r["compute_ok"] for r in rows)
    total["training_s"] = learning[family]["cpu_s"] + (
        learning["ridge"]["cpu_s"] if family == "mlp" else 0
    )
    total["model_bytes"] = learning[family]["bytes"]
    total["r2"] = summarize_days(date_means(rows, "r2"))
    for name in (
        "exposure_r2",
        "post_exposure_r2",
        "offline_r2",
        "service_r2",
        "common_r2",
    ):
        dates = date_means(rows, name)
        total[name] = None if dates is None else float(np.mean(list(dates.values())))
    total["harm_bounds"] = (
        None
        if not total["updates"]
        else [
            total["harmful"] / total["updates"],
            (total["harmful"] + total["unknown"]) / total["updates"],
        ]
    )
    total["statuses"] = dict(Counter(a["status"] for r in rows for a in r["ledger"]))
    recovered = [r["recovery"]["seconds"] for r in rows if r["recovery"]["recovered"]]
    total["recovered"] = len(recovered)
    total["censored"] = len(rows) - len(recovered)
    total["median_recovered_s"] = float(np.median(recovered)) if recovered else None
    total["followup_s"] = sum(r["recovery"]["seconds"] for r in rows)
    total["blind"] = {
        k: {
            field: sum(r["blind"][k][field] for r in rows)
            for field in ("normal", "scorable", "degraded", "negative", "crossings")
        }
        for k in ("raw", "corrected")
    }
    if any(r["cost_s"] is None for r in rows):
        total["cost_s"] = total["lifecycle_s"] = None
    else:
        total["cost_s"] = sum(r["cost_s"] for r in rows)
        total["lifecycle_s"] = (
            total["cost_s"] + total["training_s"] + total["setup_cpu_s"]
        )
        total["price_sensitivity"] = {
            str(price): total["cost_s"] + (price - 1) * total["calibration_s"]
            for price in (0, 0.25, 1, 4)
        }
    return total


def summarize(report, exclude=()):
    audit(report)
    groups = {k: defaultdict(list) for k in CONDITIONS}
    for row in report["results"]:
        if row["run"][:8] not in exclude:
            groups[row["fault"]][row["policy"]].append(row)
    totals = {
        k: {p: aggregate(v, report["learning"]) for p, v in sorted(rows.items())}
        for k, rows in groups.items()
    }
    natural = groups["natural"]
    primary = natural["relay"]
    contrasts = {}
    for name, rows in sorted(natural.items()):
        contrast = {
            k: paired(primary, rows, k)
            for k in (
                "r2",
                "offline_r2",
                "calibration_s",
                "occupied_s",
                "downtime_s",
                "cpu_ms",
                "service",
                "availability",
                "cost_s",
            )
        }
        contrast["shared"] = summarize_days(
            date_means(
                rows,
                lambda r: (
                    None
                    if r["paired_r2"] is None
                    else r["paired_relay"] - r["paired_r2"]
                ),
            )
        )
        contrasts[name] = contrast
    mlp = {}
    for name in ("mlp_running", "mlp_no_request", "mlp_fixed", "mlp"):
        comparisons = {
            k: paired(natural["mlp_relay"], natural[name], k)
            for k in (
                "r2",
                "service",
                "calibration_s",
                "availability",
                "cpu_ms",
                "cost_s",
            )
        }
        if "mlp_paired_r2" in natural[name][0]:
            comparisons["shared"] = summarize_days(
                date_means(
                    natural[name],
                    lambda r: (
                        None
                        if r["mlp_paired_r2"] is None
                        else r["mlp_paired_relay"] - r["mlp_paired_r2"]
                    ),
                )
            )
        mlp[name] = comparisons
    stress = {}
    for f in CONDITIONS[1:]:
        stress[f] = {
            name: {
                k: paired(v, natural[name], k)
                for k in (
                    "exposure_r2",
                    "r2",
                    "post_exposure_r2",
                    "availability",
                    "calibration_s",
                )
            }
            for name, v in groups[f].items()
        }
    a, b = totals["natural"]["relay"], totals["natural"]["fixed"]
    requirements = {
        "reservation": b["calibration_s"] - a["calibration_s"] >= 10 * a["runs"],
        "occupancy": b["occupied_s"] - a["occupied_s"] >= 10 * a["runs"],
        "service": a["service"] >= b["service"] - 0.001,
        "compute": all(totals["natural"][k]["compute_ok"] for k in (*PRIMARY, "relay")),
    }
    for control in PRIMARY:
        s = contrasts[control]["r2"]
        requirements["r2_" + control] = bool(
            s["ci"] and s["mean"] > -0.02 and s["ci"][0] > -0.02
        )
        requirements["availability_" + control] = (
            a["availability"] >= totals["natural"][control]["availability"] - 0.001
        )
    eligible = [
        (v["r2"]["mean"], p)
        for p, v in totals["natural"].items()
        if v["compute_ok"] and v["r2"]["mean"] is not None
    ]
    best = max(eligible) if eligible else None
    return dict(
        totals=totals,
        relay_minus=contrasts,
        mlp_relay_minus=mlp,
        injected_minus_natural=stress,
        checks=requirements,
        meets_all=all(requirements.values()),
        best_eligible=best,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/summary.json"))
    args = parser.parse_args()
    summaries = {}
    for dataset in SOURCES:
        d = json.loads((args.input / dataset / "report.json").read_text())
        require(d["cohort"] == dataset and d["stage"] == "study", "wrong setting")
        summaries[dataset] = summarize(d)
        if dataset == "m1a":
            summaries["m1a_fresh"] = summarize(d, ("20120927", "20120928"))
    args.output.write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    for cohort, d in summaries.items():
        print(cohort, d["checks"], d["best_eligible"])


if __name__ == "__main__":
    main()

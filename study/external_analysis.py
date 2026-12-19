"""Equal-animal analysis with dependence between tasks preserved."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze import aggregate, date_means, paired, require, summarize_days
from .evidence import collect, verify
from .probe import groups

# Identifiers locate evidence, not files in a human participant repository.
EXECUTIONS = {
    "C-CO": "50518761912",
    "M-CO": "50518766183",
    "C-RT": "50518770409",
    "J-CO": "50518735946",
    "T-RT": "50518988685",
    "M-RT": "50518993399",
    "T-CO": "50518997399",
}
METRICS = (
    "r2",
    "offline_r2",
    "availability",
    "service",
    "cost_s",
    "calibration_s",
    "occupied_s",
    "downtime_s",
    "cpu_ms",
    "initial_r2",
    "later_offline_r2",
)
MAIN = (
    "fixed",
    "running",
    "no_request",
    "half",
    "odd",
    "mlp_running",
    "mlp_startup",
    "spint",
    "cusum",
    "threshold",
    "blind_relay",
)


def animal_summary(values):
    """Enumerate the finite bootstrap distribution. No new independent tasks."""
    by = defaultdict(list)
    for k, x in values.items():
        if x is None:
            return dict(mean=None, subjects=None, interval=None, loo=None)
        by[k[0]].append(x)
    means = {k: float(np.mean(v)) for k, v in sorted(by.items())}
    x = np.array(list(means.values()))
    out = dict(mean=float(x.mean()), subjects=means, interval=None, loo=None)
    if len(x) >= 3:
        ids = np.array(list(itertools.product(range(len(x)), repeat=len(x))))
        out["interval"] = np.percentile(x[ids].mean(1), [2.5, 97.5]).tolist()
        loo = (x.sum() - x) / (len(x) - 1)
        out["loo"] = [float(loo.min()), float(loo.max())]
    return out


def compare(all_rows, a, b, metric):
    values = {}
    for key, group in all_rows.items():
        u = date_means(group[a], metric)
        v = date_means(group[b], metric)
        if u is None or v is None:
            values[key] = None
        else:
            require(u.keys() == v.keys(), "unpaired dates")
            values[key] = float(np.mean([u[k] - v[k] for k in u]))
    return animal_summary(values)


def summary(by_series, contrasts=None):
    names = sorted(next(iter(by_series.values())).keys())
    result = {"policies": {}, "contrasts": {}}
    for arm in names:
        rows = [r for group in by_series.values() for r in group[arm]]
        stats = {}
        for metric in METRICS:
            vals = {k: date_means(g[arm], metric) for k, g in by_series.items()}
            stats[metric] = animal_summary(
                {
                    k: float(np.mean(list(v.values()))) if v else None
                    for k, v in vals.items()
                }
            )
        stats["totals"] = {
            k: sum(r[k] for r in rows)
            for k in (
                "calibration_s",
                "occupied_s",
                "requests",
                "labels",
                "downtime_s",
                "updates",
                "unknown",
                "harmful",
                "committed",
                "commit_harm",
                "commit_unknown",
                "missing",
                "abstentions",
                "deadline_misses",
                "duration_s",
                "permitted",
                "cpu_s",
                "bins",
                "request_late_bins",
            )
        }
        stats["eligible"] = sum(r["compute_ok"] for r in rows)
        stats["files"] = len(rows)
        stats["worst_p99_ms"] = max(r["latency_ms"]["p99"] for r in rows)
        stats["blind"] = {
            m: {
                k: sum(r["blind"][m][k] for r in rows)
                for k in ("scorable", "normal", "degraded", "negative", "crossings")
            }
            for m in ("raw", "corrected")
        }
        losses = [r["after_loss"] for r in rows if r["after_loss"] is not None]
        delays = [v["seconds"] for v in losses if v["recovered"]]
        stats["after_loss"] = dict(
            affected=len(losses),
            recovered=len(delays),
            censored=len(losses) - len(delays),
            median_s=float(np.median(delays)) if delays else None,
        )
        result["policies"][arm] = stats
    for a, b in contrasts or [
        *(("relay", k) for k in MAIN),
        ("mlp_startup", "mlp_running"),
        ("mlp_startup", "mlp_fixed"),
        ("mlp_relay", "mlp_running"),
        ("mlp_relay", "mlp_fixed"),
    ]:
        result["contrasts"][a + " minus " + b] = {
            k: compare(by_series, a, b, k) for k in METRICS
        }
    return result


def run(root, *, replication=False):
    merged = {}
    reports = {}
    total_frames = 0
    for key in groups():
        pack = verify(root / key, stage="reaching")
        d = pack["report"]
        require(
            d["cohort"] == key
            and (replication or pack["receipt"]["run"] == EXECUTIONS[key]),
            "wrong series",
        )
        rows = defaultdict(list)
        for r in d["results"]:
            rows[r["policy"]].append(r)
        for a, b in zip(rows["mlp_startup"], rows["mlp_running"]):
            require(
                a["run"] == b["run"]
                and np.isclose(
                    a["later_offline_r2"], b["later_offline_r2"], atol=1e-7, rtol=0
                ),
                "startup change beyond first window",
            )
        merged[key] = dict(rows)
        stats = {n: aggregate(v, d["learning"]) for n, v in sorted(rows.items())}
        versus = {
            name: {
                metric: paired(rows["relay"], rows[name], metric)
                for metric in (
                    "r2",
                    "calibration_s",
                    "occupied_s",
                    "downtime_s",
                    "cpu_ms",
                )
            }
            for name in MAIN
        }
        for name in MAIN:
            versus[name]["shared"] = summarize_days(
                date_means(
                    rows[name],
                    lambda r: (
                        None
                        if r["paired_r2"] is None
                        else r["paired_relay"] - r["paired_r2"]
                    ),
                )
            )
        frames = sum(r["bins"] for r in d["test"])
        total_frames += frames
        reports[key] = dict(
            totals=stats,
            relay_minus=versus,
            frames=frames,
            files=len(d["test"]),
            source_audit=d["source_audit"],
            thresholds=d["thresholds"],
        )
        print(key, len(rows), frames, flush=True)
        del pack, d
    require(
        sum(len(g["relay"]) for g in merged.values()) == 97,
        "unexpected recording count",
    )
    out = dict(
        groups=reports,
        frames=total_frames,
        all=summary(merged),
        three_or_more_dates=summary(
            {k: v for k, v in merged.items() if len(v["relay"]) >= 3}
        ),
        center_out=summary({k: v for k, v in merged.items() if k.endswith("-CO")}),
        random_target=summary({k: v for k, v in merged.items() if k.endswith("-RT")}),
    )
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/reaching"))
    p.add_argument("--evidence", type=Path)
    p.add_argument("--import-only", action="store_true")
    p.add_argument(
        "--replication",
        action="store_true",
        help="permit new run IDs only for an independent replica",
    )
    args = p.parse_args()
    if args.evidence:
        for key, id_ in EXECUTIONS.items():
            source = args.evidence / id_
            if source.is_dir():
                bundle = collect(source, args.results, stage="reaching")
                require(bundle["report"]["cohort"] == key, "unexpected import")
                print(key, len(bundle["report"]["results"]), flush=True)
                del bundle
    if not args.import_only:
        if (
            args.replication
            and args.results.resolve() == Path("results/reaching").resolve()
        ):
            p.error("select a separate output root for a replication")
        run(args.results, replication=args.replication)


if __name__ == "__main__":
    main()

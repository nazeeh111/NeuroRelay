"""Replay real consecutive recording changes from the distributed checkpoints.

Use only tiny late M1 files and the last three M2 runs. Never refit. Report
the observed task ledger and check quality against the benchmark receipts.
"""

import json
from pathlib import Path

import numpy as np
import torch

from neurorelay import open_session

from .analyze import SOURCES
from .evidence import verify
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
)


def replay_cohort(dataset, folder):
    report = verify(folder)["report"]
    m = report["model"]
    _, test = split(dataset)
    n = 3 if dataset == "m2" else 2
    keys = [(i + 1, asset) for i, asset in enumerate(test)][-n:]
    metadata = {r["run"]: r for r in report["test"]}
    expected = {
        (r["run"], r["policy"]): r for r in report["results"] if r["fault"] == "natural"
    }
    observed = []
    records = []
    for i, asset in keys:
        run = prepare(dataset, asset)
        assert run.audit() == metadata[run.key]
        observed.append(run)
        check_runs(observed)
        assert m["dates"][-1][:8] < run.key[:8]
        for decoder, policy, tag in CHECKS:
            engine = open_session(
                folder,
                decoder=decoder,
                policy=policy,
                ordinal=i,
                cohort=dataset,
                channel_key=run.channel_key,
            )
            if engine.t != 0:
                raise ValueError("carried temporal state into new recording")
            stats = play(run, engine, name=tag).stats
            baseline = expected[(run.key, tag)]
            # Online latency is remeasured. Compare pre-deadline numerical outputs.
            np.testing.assert_allclose(
                stats["offline_r2"], baseline["offline_r2"], atol=2e-5, rtol=0
            )
            for key in (
                "requests",
                "calibration_s",
                "occupied_s",
                "unfilled_s",
                "labels",
                "abstentions",
            ):
                if stats[key] != baseline[key]:
                    raise AssertionError(f"{dataset}/{tag} {key} did not reproduce")

            def log(rows):
                return [
                    {
                        k: a[k]
                        for k in (
                            "status",
                            "start",
                            "stop",
                            "observed",
                            "fit_labels",
                            "audit_labels",
                        )
                    }
                    for a in rows
                ]

            assert log(stats["ledger"]) == log(baseline["ledger"])
            observed_charge = sum(a["charged_s"] for a in stats["ledger"])
            assert np.isclose(
                observed_charge, stats["occupied_s"] + stats["unfilled_s"]
            )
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
                | {"ledger": log(stats["ledger"])}
            )
    return dict(cohort=dataset, dates=[r.key for r in observed], results=records)


def main():
    torch.set_num_threads(1)
    with torch.inference_mode():
        checks = [replay_cohort(name, Path("results") / name) for name in SOURCES]
    result = {"checks": checks, "tolerance": 0.00002}
    Path("runs").mkdir(exist_ok=True)
    Path("runs/recheck.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for cohort in checks:
        print(cohort["cohort"], cohort["dates"])
        for row in cohort["results"]:
            if row["policy"] == "relay":
                print(row)


if __name__ == "__main__":
    main()

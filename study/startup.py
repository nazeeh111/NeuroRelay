"""Locked exploratory startup comparison on the existing FALCON weights."""

import json
from pathlib import Path

import numpy as np

from neurorelay import open_session

from .analyze import SOURCES
from .partition import prepare, split
from .replay import play


def main():
    results = []
    for cohort in SOURCES:
        folder = Path("results") / cohort
        reference = json.loads((folder / "report.json").read_text())
        _, assets = split(cohort)
        for item in assets:
            r = prepare(cohort, item)
            row = dict(cohort=cohort, run=r.key)
            for decoder in ("mlp", "startup"):
                engine = open_session(
                    folder, decoder=decoder, cohort=cohort, channel_key=r.channel_key
                )
                s = play(r, engine, labels=False).stats
                assert not s["requests"] and not s["labels"] and not s["occupied_s"]
                row[decoder] = {
                    k: s[k]
                    for k in (
                        "initial_r2",
                        "r2",
                        "later_offline_r2",
                        "offline_r2",
                        "missing",
                        "abstentions",
                        "cpu_s",
                        "cpu_ms",
                        "updates",
                        "harmful",
                        "unknown",
                        "downtime_s",
                        "cost_s",
                    )
                }
                row[decoder]["p99_ms"] = s["latency_ms"]["p99"]
            np.testing.assert_allclose(
                row["mlp"]["later_offline_r2"],
                row["startup"]["later_offline_r2"],
                atol=1e-7,
            )
            original = next(
                v
                for v in reference["results"]
                if v["run"] == r.key
                and v["fault"] == "natural"
                and v["policy"] == "mlp_running"
            )
            np.testing.assert_allclose(
                row["mlp"]["offline_r2"], original["offline_r2"], rtol=0, atol=1e-6
            )
            results.append(row)
    Path("runs").mkdir(exist_ok=True)
    Path("runs/startup.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

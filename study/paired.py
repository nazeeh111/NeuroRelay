"""Post-hoc controller comparison holding startup preprocessing and weights fixed."""

import hashlib
import json
import os
from pathlib import Path
from time import process_time

import numpy as np

from neurorelay import open_session

from .analyze import SOURCES
from .partition import prepare, split
from .replay import common, interval, play, r2

ARMS = (
    "running",
    "relay",
    "no_request",
    "fixed",
    "unguarded",
    "blind_relay",
    "half",
    "odd",
)


def main():
    path = Path(os.environ.get("RUN_ROOT", "runs")) / "paired" / "all"
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("select a fresh RUN_ROOT")
    path.mkdir(exist_ok=True, parents=True)
    baselines = json.loads(Path("results/startup.json").read_text())
    results = {}
    windows = {}
    for cohort in SOURCES:
        directory = Path("results") / cohort
        train_ok = json.loads((directory / "report.json").read_text())["learning"][
            "mlp"
        ]["within"]
        trials = []
        for i, asset in enumerate(split(cohort)[1], 1):
            run = prepare(cohort, asset)
            reference = next(
                a["startup"]
                for a in baselines
                if a["cohort"] == cohort and a["run"] == run.key
            )
            arms = {}
            for name in ARMS:
                start = process_time()
                engine = open_session(
                    directory,
                    decoder="startup",
                    cohort=cohort,
                    channel_key=run.channel_key,
                    policy=name.removeprefix("blind_"),
                    ordinal=i,
                )
                setup = process_time() - start
                out = play(
                    run, engine, labels=name != "blind_relay", name="startup_" + name
                )
                out.stats.update(
                    setup_cpu_s=setup,
                    family="mlp",
                    compute_ok=bool(
                        train_ok
                        and out.stats["latency_ms"]["p99"] <= 2
                        and out.stats["cpu_ms"] <= 1
                    ),
                )
                arms[name] = out
                windows[f"{cohort}/{run.key}/natural/startup_{name}"] = out.windows
            np.testing.assert_allclose(
                arms["running"].stats["offline_r2"], reference["offline_r2"], atol=1e-7
            )
            common(run, arms.values())
            for value in arms.values():
                value.stats["interval"] = interval(run, value.pred, arms["relay"].pred)
            for base in ("running", "relay", "no_request"):
                for a in arms.values():
                    mask = run.mask & arms[base].service & a.service
                    a.stats[base + "_shared"] = dict(
                        bins=int(mask.sum()),
                        base=r2(run.y, arms[base].pred, mask),
                        arm=r2(run.y, a.pred, mask),
                    )
            trials.extend(o.stats for o in arms.values())
        results[cohort] = trials
        print(cohort, len(trials), flush=True)
    for name, obj in (("report.json", results), ("windows.json", windows)):
        (path / name).write_text(
            json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
        )
    receipt = dict(
        code=os.getenv("GITHUB_SHA", "local"),
        run=os.getenv("GITHUB_RUN_ID", "local"),
        files={
            name: hashlib.sha256((path / name).read_bytes()).hexdigest()
            for name in ("report.json", "windows.json")
        },
    )
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()

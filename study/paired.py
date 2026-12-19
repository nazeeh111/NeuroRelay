"""Secondary startup comparisons with identical weights and no new fitting."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from time import process_time

import numpy as np

from neurorelay import open_session

from .analyze import SOURCES, require
from .partition import prepare, split
from .replay import FAULTS, common, interval, play, r2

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
CORE = ARMS[:4]
EXTERNAL = ARMS + ("full_fit", "align", "no_align")
STAGES = ("paired", "stress", "transfer")


def compare(run, directory, *, ordinal, train_ok, fault, arms):
    outputs = {}
    for name in arms:
        start = process_time()
        engine = open_session(
            directory,
            decoder="startup",
            cohort=run.dataset,
            channel_key=run.channel_key,
            policy=name.removeprefix("blind_"),
            ordinal=ordinal,
        )
        setup = process_time() - start
        out = play(
            run,
            engine,
            labels=name != "blind_relay",
            name="startup_" + name,
            fault=fault,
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
        outputs[name] = out
    common(run, outputs.values())
    for value in outputs.values():
        value.stats["interval"] = interval(run, value.pred, outputs["relay"].pred)
    for base in ("running", "relay", "no_request"):
        for a in outputs.values():
            mask = run.mask & outputs[base].service & a.service
            a.stats[base + "_shared"] = dict(
                bins=int(mask.sum()),
                base=r2(run.y, outputs[base].pred, mask),
                arm=r2(run.y, a.pred, mask),
            )
    return outputs


def main():
    stage = os.environ.get("STAGE", "paired")
    require(stage in STAGES, "unknown follow-up")
    require(
        os.environ.get("COHORT", "all") == "all", "follow-ups include all recordings"
    )
    path = Path(os.environ.get("RUN_ROOT", "runs")) / stage / "all"
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("select a fresh RUN_ROOT")
    path.mkdir(exist_ok=True, parents=True)
    root = Path("results")
    external = stage == "transfer"
    if external:
        from .reaching import groups, load_reaching

        cohorts = tuple(sorted(groups()))
        root /= "reaching"
    else:
        cohorts = SOURCES
    arms = EXTERNAL if external else (CORE if stage == "stress" else ARMS)
    conditions = FAULTS if stage == "stress" else ("natural",)
    results = {}
    windows = {}
    for cohort in cohorts:
        directory = root / cohort
        if external:
            report = json.loads(
                gzip.decompress((directory / "report.json.gz").read_bytes())
            )
            assets = groups()[cohort][2:]
            reference = {
                r["run"]: r for r in report["results"] if r["policy"] == "mlp_startup"
            }
        else:
            report = json.loads((directory / "report.json").read_text())
            assets = split(cohort)[1]
            reference = {
                a["run"]: a["startup"]
                for a in json.loads((root / "startup.json").read_text())
                if a["cohort"] == cohort
            }
        train_ok = report["learning"]["mlp"]["within"]
        require(len(assets) == len(report["test"]), "unexpected count")
        trials = []
        for i, asset in enumerate(assets, 1):
            if external:
                run, source = load_reaching(asset)
                require(
                    report["source_audit"][run.key] == source, "input mapping changed"
                )
            else:
                run = prepare(cohort, asset)
            require(run.audit() == report["test"][i - 1], "recording has changed")
            for fault in conditions:
                outputs = compare(
                    run, directory, ordinal=i, train_ok=train_ok, fault=fault, arms=arms
                )
                if fault == "natural":
                    np.testing.assert_allclose(
                        outputs["running"].stats["offline_r2"],
                        reference[run.key]["offline_r2"],
                        atol=2e-5,
                        rtol=0,
                    )
                for name, out in outputs.items():
                    if not external or name in CORE:
                        windows[f"{cohort}/{run.key}/{fault}/startup_{name}"] = (
                            out.windows
                        )
                    trials.append(out.stats)
                print(cohort, run.key, fault, len(trials), flush=True)
                del outputs
        results[cohort] = trials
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

"""Prospective 50/25-vector caps and a 30 s scheduled comparator."""

import gzip
import hashlib
import json
import os
from dataclasses import asdict
from math import isclose
from pathlib import Path
from time import process_time

from neurorelay import open_session

from .analyze import SOURCES, audit_row, require
from .partition import limits, prepare, split
from .probe import groups
from .reaching import load_reaching
from .replay import common, interval, play, r2

ARMS = ("relay", "delayed", "fixed", "no_request")
MODELS = ("ridge", "startup")
QUOTA = (50, 25)


def study_inputs(key):
    if key in SOURCES:
        folder = Path("results") / key
        report = json.loads((folder / "report.json").read_text())
        return folder, report, split(key)[1], None
    folder = Path("results/reaching") / key
    report = json.loads(gzip.decompress((folder / "report.json.gz").read_bytes()))
    assets = groups()[key]
    first, meta = load_reaching(assets[0])
    require(report["source_audit"][first.key] == meta, "pilot source mismatch")
    audit = {}
    thresholds = asdict(limits(first, audit=audit))
    audit["replicated"] = thresholds
    require(
        all(
            isclose(t, report["thresholds"][k], rel_tol=1e-8, abs_tol=1e-6)
            for k, t in thresholds.items()
        ),
        "pilot cutoffs not reproduced",
    )
    return folder, report, assets[2:], audit


def compare(run, folder, report, ordinal, decoder):
    family = "ridge" if decoder == "ridge" else "mlp"
    results = {}
    for name in ARMS:
        started = process_time()
        model = open_session(
            folder,
            decoder=decoder,
            policy=name,
            ordinal=ordinal,
            cohort=run.dataset,
            channel_key=run.channel_key,
        )
        setup = process_time() - started
        out = play(run, model, quota=QUOTA, name=name)
        v = out.stats
        v.update(
            family=family,
            setup_cpu_s=setup,
            compute_ok=bool(
                report["learning"][family]["within"]
                and v["cpu_ms"] <= 1
                and v["latency_ms"]["p99"] <= 2
            ),
        )
        audit_row(v)
        require(
            v["requests"] <= 1
            and all(
                a["fit_labels"] <= 50 and a["audit_labels"] <= 25 for a in v["ledger"]
            ),
            "quota exceeded",
        )
        results[name] = out
    common(run, results.values())
    for out in results.values():
        ref = results["relay"]
        both = run.mask & ref.service & out.service
        out.stats.update(
            interval=interval(run, out.pred, ref.pred),
            shared_bins=int(both.sum()),
            shared_relay=r2(run.y, ref.pred, both),
            shared_arm=r2(run.y, out.pred, both),
        )
    return results


def main():
    require(
        os.getenv("COHORT", "all") == "all", "quota experiment requires all cohorts"
    )
    folder = Path(os.getenv("RUN_ROOT", "runs")) / "dose" / "all"
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("use a fresh output directory")
    records = {}
    windows = {}
    for key in (*SOURCES, *sorted(groups())):
        root, d, assets, audit = study_inputs(key)
        trials = {m: [] for m in MODELS}
        for i, asset in enumerate(assets, 1):
            if key in SOURCES:
                run = prepare(key, asset)
            else:
                run, meta = load_reaching(asset)
                require(d["source_audit"][run.key] == meta, "changed input mapping")
            require(d["test"][i - 1] == run.audit(), "changed replay shape")
            for decoder in MODELS:
                outputs = compare(run, root, d, i, decoder)
                for name, out in outputs.items():
                    trials[decoder].append(out.stats)
                    if name in ("relay", "delayed"):
                        windows[f"{key}/{decoder}/{run.key}/natural/{name}"] = (
                            out.windows
                        )
                del outputs
            print(key, run.key, "completed", flush=True)
        records[key] = dict(pilot=audit, results=trials)
    hashes = {}
    for name, item in (("report.json", records), ("windows.json", windows)):
        payload = (
            json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
        (folder / name).write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    receipt = dict(
        code=os.environ.get("GITHUB_SHA", "local"),
        run=os.environ.get("GITHUB_RUN_ID", "local"),
        files=hashes,
    )
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Repeated same-host fitting and a fixed three-seed sensitivity on FALCON."""

import hashlib
import json
import os
import random
from pathlib import Path
from time import process_time

import numpy as np
import torch

from neurorelay import fit
from neurorelay.alternatives import StartupMLP
from neurorelay.controller import TUNED_LAGS, TUNED_PENALTY
from neurorelay.spint import Spint

from .analyze import SOURCES, audit_row, require
from .learned import SEED, train
from .partition import fingerprint, prepare, setup, training_rows
from .replay import common, interval, play
from .suite import info, model_bytes

SEEDS = (SEED, 18209, 7331)


def arrays(model, family):
    if family == "mlp":
        return vars(model)
    net, mu, sd = model
    return dict(mu=mu, sd=sd) | {
        k: p.detach().cpu().numpy() for k, p in net.named_parameters()
    }


def content_hash(values):
    h = hashlib.sha256()
    for k in sorted(values):
        a = np.ascontiguousarray(values[k])
        require(
            a.dtype.kind == "f" and np.isfinite(a).all(), "invalid learned parameter"
        )
        h.update(repr((k, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main():
    cohort = os.environ["COHORT"]
    require(cohort in SOURCES, "choose one FALCON cohort")
    folder = Path(os.environ.get("RUN_ROOT", "runs")) / "refit" / cohort
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("select a fresh RUN_ROOT")
    torch.set_num_threads(1)
    directory = Path("results") / cohort
    original = json.loads((directory / "report.json").read_text())
    train_runs, assets, limits = setup(cohort)
    require(
        [r.audit() for r in train_runs] == original["train"], "changed training data"
    )
    rows = training_rows(train_runs)
    begin = process_time()
    base = fit(rows, penalty=TUNED_PENALTY, lags=TUNED_LAGS)
    base_cpu = process_time() - begin
    heads = {}
    fits = {}
    for kind in ("mlp", "spint"):
        with np.load(directory / (kind + ".npz"), allow_pickle=False) as f:
            reference = content_hash(dict(f))
        entries = []
        for seed in (SEED, *SEEDS):
            t = process_time()
            model, steps = train(rows, base, kind, seed_value=seed)
            cpu = process_time() - t
            values = arrays(model, kind)
            sha = content_hash(values)
            size = sum(a.nbytes for a in values.values()) + (
                model_bytes(base) if kind == "mlp" else 0
            )
            within = (
                size <= 32 * 1024**2 and cpu + (base_cpu if kind == "mlp" else 0) <= 900
            )
            require(steps == original["learning"][kind]["steps"], "training volume")
            entries.append(
                dict(
                    seed=seed,
                    parameters=sha,
                    steps=steps,
                    cpu_s=cpu,
                    bytes=size,
                    within=within,
                )
            )
            # Keep the first fit of each seed, never select on observed scores.
            heads.setdefault((kind, seed), (model, within))
            print(kind, len(entries), cpu, sha, flush=True)
        fits[kind] = dict(
            fits=entries,
            release=reference,
            within_process_match=entries[0]["parameters"] == entries[1]["parameters"],
            release_match=entries[0]["parameters"] == reference,
        )
    system = info()
    require(
        all(lib["num_threads"] == 1 for lib in system["libraries"]),
        "extra training thread",
    )
    report = dict(
        cohort=cohort,
        environment=system,
        training=fits,
        base_cpu=base_cpu,
        base_fingerprint=fingerprint(base),
        results=[],
    )
    windows = {}
    generator = random.Random(4207)
    with torch.inference_mode():
        for i, asset in enumerate(assets):
            r = prepare(cohort, asset)
            require(r.audit() == original["test"][i], "changed test data")
            models = list(heads)
            generator.shuffle(models)
            outputs = {}
            for family, seed in models:
                head, within = heads[family, seed]
                name = (
                    ("spint" if family == "spint" else "startup_no_request")
                    + "_"
                    + str(seed)
                )
                t = process_time()
                engine = (
                    Spint(head, limits, base.channels)
                    if family == "spint"
                    else StartupMLP(base, head, policy="no_request", limits=limits)
                )
                setup_cpu = process_time() - t
                out = play(r, engine, name=name, labels=False)
                v = out.stats
                v.update(
                    setup_cpu_s=setup_cpu,
                    family=family,
                    seed=seed,
                    compute_ok=bool(
                        within and v["cpu_ms"] <= 1 and v["latency_ms"]["p99"] <= 2
                    ),
                )
                audit_row(v)
                require(v["requests"] == 0 and v["labels"] == 0, "unpaid intervention")
                outputs[name] = out
                windows[f"{r.key}/natural/{name}"] = out.windows
            common(r, outputs.values())
            for name, out in outputs.items():
                tag = name.rsplit("_", 1)[0] + "_" + str(SEED)
                out.stats.update(
                    interval=interval(r, out.pred, outputs[tag].pred),
                    interval_reference=tag,
                )
                report["results"].append(out.stats)
            print(r.key, len(outputs), flush=True)
    hashes = {}
    for name, item in (("report.json", report), ("windows.json", windows)):
        buf = (json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n").encode()
        (folder / name).write_bytes(buf)
        hashes[name] = hashlib.sha256(buf).hexdigest()
    receipt = dict(
        code=os.environ.get("GITHUB_SHA", "local"),
        run=os.environ.get("GITHUB_RUN_ID", "local"),
        files=hashes,
    )
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()

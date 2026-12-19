"""Execute the fixed protocol. Only aggregate reports and model parameters persist."""

import os
import platform
import random
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from threadpoolctl import threadpool_info

from neurorelay import Controller, fit
from neurorelay.alternatives import MLP, Kalman, StartupMLP, fit_kalman
from neurorelay.controller import POLICIES, TUNED_LAGS, TUNED_PENALTY
from neurorelay.spint import Spint

from .export import receipt, reload, save_heads, write_json
from .learned import EPOCHS, SEED, train
from .partition import checkpoint, prepare, setup, training_rows
from .recordings import check_runs, files, session
from .replay import FAULTS, common, interval, play, r2

EXTRA = (
    "single",
    "ols",
    "kalman",
    "mlp",
    "mlp_running",
    "mlp_relay",
    "mlp_fixed",
    "mlp_no_request",
    "spint",
    "blind_fixed",
    "blind_relay",
)
STRESS = ("running", "fixed", "relay", "no_request")
TRACED = {
    "relay",
    "fixed",
    "running",
    "no_request",
    "threshold",
    "cusum",
    "blind_relay",
    "full_fit",
    "unguarded",
    "mlp_running",
    "mlp_relay",
    "mlp_fixed",
    "spint",
}


def model_bytes(model):
    return sum(v.nbytes for v in vars(model).values())


def build(train_runs, thresholds, folder):
    rows = training_rows(train_runs)
    costs = {}

    def timed(name, fn):
        wall = perf_counter()
        t = process_time()
        value = fn()
        costs[name] = dict(cpu_s=process_time() - t, wall_s=perf_counter() - wall)
        return value

    base = timed("ridge", lambda: fit(rows, penalty=TUNED_PENALTY, lags=TUNED_LAGS))
    single = timed("single", lambda: fit(rows, penalty=0.08, lags=(0, 12)))
    ols = timed("ols", lambda: fit(rows, penalty=0, lags=TUNED_LAGS))
    heads = {"kalman": timed("kalman", lambda: fit_kalman(rows))}
    for k in ("mlp", "spint"):
        heads[k], steps = timed(k, lambda: train(rows, base, k))
        costs[k].update(steps=steps, seed=SEED, epochs=EPOCHS)
    meta = checkpoint(base, thresholds, train_runs, folder)
    save_heads(folder, heads)
    base, heads = reload(folder, heads, meta)
    for k, v in (("ridge", base), ("ols", ols), ("single", single)):
        costs[k]["bytes"] = model_bytes(v)
    costs["kalman"]["bytes"] = sum(x.nbytes for x in heads["kalman"])
    costs["mlp"]["bytes"] = model_bytes(base) + model_bytes(heads["mlp"])
    costs["spint"]["bytes"] = sum(
        p.numel() * p.element_size() for p in heads["spint"][0].parameters()
    ) + sum(x.nbytes for x in heads["spint"][1:])
    for k, v in costs.items():
        v["within"] = v["bytes"] <= 32 * 1024**2 and v["cpu_s"] <= 900
    return dict(base=base, single=single, ols=ols, **heads), meta, costs


def create(name, m, limits, idx):
    if name == "spint":
        return Spint(m["spint"], limits, m["base"].channels)
    if name == "kalman":
        return Kalman(m["kalman"], limits)
    if name == "mlp_startup":
        return StartupMLP(m["base"], m["mlp"], limits=limits)
    if name.startswith("mlp"):
        return MLP(
            m["base"],
            m["mlp"],
            "retain" if name == "mlp" else name[4:],
            limits=limits,
            ordinal=idx,
        )
    if name in ("ols", "single"):
        return Controller(m[name], "retain", limits=limits, ordinal=idx)
    return Controller(
        m["base"], name.removeprefix("blind_"), limits=limits, ordinal=idx
    )


def trim_trial(run):
    from dataclasses import replace

    n = min(12000, len(run.x))
    return replace(
        run,
        x=run.x[:n],
        y=run.y[:n],
        mask=run.mask[:n],
        clock=run.clock[:n],
        starts=run.starts[:n],
    )


def info():
    return dict(
        machine=platform.machine(),
        python=platform.python_version(),
        platform=platform.system(),
        packages={
            k: version(k)
            for k in (
                "numpy",
                "torch",
                "pynwb",
                "h5py",
                "scikit-learn",
                "falcon-challenge",
                "scipy",
                "hdmf",
            )
        },
        libraries=[
            {k: lib[k] for k in ("prefix", "num_threads", "version")}
            for lib in threadpool_info()
        ],
    )


def main():
    cohort = os.environ.get("COHORT", "m1a")
    trial = os.environ.get("STAGE", "study") == "trial"
    external = os.environ.get("STAGE") == "reaching"
    if not trial and not external and cohort not in ("m1a", "m1b", "m2"):
        raise ValueError("choose a FALCON cohort for this stage")
    if trial and cohort != "m1a":
        raise ValueError("the rehearsal uses development data only")
    torch.set_num_threads(1)
    if external:
        from .reaching import groups, load_reaching, source_setup

        train_runs, assets, thresholds, extra = source_setup(cohort)
        inputs = groups()[cohort]
    else:
        train_runs, assets, thresholds = setup(cohort, rehearsal=trial)
        inputs = files(cohort)
        extra = {}
    stage = "trial" if trial else "reaching" if external else "study"
    if trial:
        train_runs = [trim_trial(r) for r in train_runs]
    folder = Path(os.environ.get("RUN_ROOT", "runs")) / stage / cohort
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("select a fresh run directory with RUN_ROOT")
    folder.mkdir(parents=True, exist_ok=True)
    models, meta, costs = build(train_runs, thresholds, folder)
    costs["mlp"]["within"] &= costs["mlp"]["cpu_s"] + costs["ridge"]["cpu_s"] <= 900
    print("Fit complete", costs, flush=True)
    system = info()
    if any(lib["num_threads"] != 1 for lib in system["libraries"]):
        raise RuntimeError("study requires one thread per library")
    report = dict(
        cohort=cohort,
        stage=stage,
        environment=system,
        learning=costs,
        model=meta,
        thresholds=asdict(thresholds),
        train=[r.audit() for r in train_runs],
        pilot_source=train_runs[0].key,
        pilot_cut=int((len(train_runs[0].x) + train_runs[0].prefix) * 0.65),
        input_digest={
            a["path"].split("/")[-1]: a["sha256"]
            for a in inputs
            if not trial
            or session(a["path"]) in {train_runs[0].key, session(assets[0]["path"])}
        },
        source_audit=extra,
        test=[],
        results=[],
    )
    trace = {}
    rng = random.Random(4207)
    with torch.inference_mode():
        for idx, asset in enumerate(assets, 1):
            if external:
                run, source = load_reaching(asset)
                extra[run.key] = source
            else:
                run = prepare(cohort, asset)
            if trial:
                run = trim_trial(run)
            check_runs(train_runs + [run])
            report["test"].append(run.audit())
            print("Testing", run.key, len(run.x), flush=True)
            for fault in ("natural",) if external else ("natural", *FAULTS):
                names = list(POLICIES + EXTRA if fault == "natural" else STRESS)
                if external:
                    names.append("mlp_startup")
                rng.shuffle(names)
                results = {}
                for name in names:
                    start_setup = process_time()
                    engine = create(name, models, thresholds, idx)
                    setup_cpu = process_time() - start_setup
                    o = play(
                        run,
                        engine,
                        name=name,
                        labels=not name.startswith("blind_"),
                        fault=fault,
                    )
                    results[name] = o
                    stats = o.stats
                    stats["setup_cpu_s"] = setup_cpu
                    family = (
                        "mlp"
                        if name.startswith("mlp")
                        else name
                        if name in costs
                        else "ridge"
                    )
                    stats["family"] = family
                    stats["compute_ok"] = bool(
                        stats["latency_ms"]["p99"] <= 2
                        and stats["cpu_ms"] <= 1
                        and costs[family]["within"]
                    )
                    if name in (
                        {
                            "relay",
                            "fixed",
                            "running",
                            "no_request",
                            "mlp_running",
                            "mlp_startup",
                            "spint",
                        }
                        if external
                        else TRACED
                    ):
                        trace[f"{run.key}/{fault}/{name}"] = o.windows
                common(run, results.values())
                for name, o in results.items():
                    pair = run.mask & o.service & results["relay"].service
                    o.stats.update(
                        paired_bins=int(pair.sum()),
                        paired_r2=r2(run.y, o.pred, pair),
                        paired_relay=r2(run.y, results["relay"].pred, pair),
                    )
                    if name.startswith("mlp"):
                        shared = run.mask & o.service & results["mlp_relay"].service
                        o.stats.update(
                            mlp_paired_bins=int(shared.sum()),
                            mlp_paired_r2=r2(run.y, o.pred, shared),
                            mlp_paired_relay=r2(
                                run.y, results["mlp_relay"].pred, shared
                            ),
                        )
                    o.stats["interval"] = interval(run, o.pred, results["relay"].pred)
                    report["results"].append(o.stats)
                if external:
                    np.testing.assert_allclose(
                        results["mlp_startup"].stats["later_offline_r2"],
                        results["mlp_running"].stats["later_offline_r2"],
                        rtol=0,
                        atol=1e-7,
                    )
                print("Finished", run.key, fault, len(results), flush=True)
    write_json(folder / "report.json", report, compact=external)
    write_json(folder / "windows.json", trace, compact=True)
    receipt(folder)
    print("Recorded", len(report["results"]), "outcomes", flush=True)


if __name__ == "__main__":
    main()

"""Matched streaming experiments after the first-block counterfactual audit."""

import hashlib
import json
import os
from pathlib import Path
from time import process_time

import numpy as np

from neurorelay import open_session
from neurorelay.handoff import HANDOFFS

from .analyze import SOURCES, audit_row, require
from .evidence import read
from .ledger import records
from .partition import prepare, split
from .reaching import groups, load_reaching
from .replay import FAULTS, common, interval, play, r2


def conditions(key):
    if key in SOURCES:
        return ("natural", *FAULTS, *(("endpoint",) if key == "m2" else ()))
    return ("natural",)


def compare(run, directory, train_ok, fault):
    require(len(run.x) >= 1000 and not len(run.breaks()), "unexpected continuity")
    out = {}
    for name in HANDOFFS:
        start = process_time()
        engine = open_session(
            directory,
            decoder="startup",
            policy="no_request",
            handoff=name,
            cohort=run.dataset,
            channel_key=run.channel_key,
        )
        setup = process_time() - start
        value = play(
            run, engine, labels=False, fault=fault, name=name, keep_offline=True
        )
        v = value.stats
        v.update(
            setup_cpu_s=setup,
            family="mlp",
            compute_ok=bool(
                train_ok and v["latency_ms"]["p99"] <= 2 and v["cpu_ms"] <= 1
            ),
        )
        require(not (v["requests"] or v["labels"] or v["occupied_s"]), "paid exposure")
        require(value.windows[0].get("startup_boundary"), "missing initial handoff")
        audit_row(v)
        out[name] = value
    common(run, out.values())
    base = out["switch"]
    for name, value in out.items():
        np.testing.assert_array_equal(value.offline[:500], base.offline[:500])
        if name == "hold":
            np.testing.assert_array_equal(value.offline[1000:], base.offline[1000:])
            require(not value.windows[0]["changed"], "hold changed first transform")
        second = slice(500, 1000)
        value.stats.update(
            interval=interval(run, value.pred, base.pred),
            interval_reference="switch",
            second_offline_r2=r2(
                run.y[second], value.offline[second], run.mask[second], 50
            ),
            second_r2=value.windows[1]["quality"],
            third_r2=value.windows[2]["quality"] if len(value.windows) > 2 else None,
        )
    return out


def check_reference(row, out):
    switch = out["switch"]
    value = switch.stats
    require(row[0:2] == [value["cohort"], value["run"]], "transition identity")
    require(row[3] == switch.windows[1]["permitted"], "mask mismatch")
    a, b = value["second_offline_r2"], out["hold"].stats["second_offline_r2"]
    if row[4] is None:
        require(a is b is row[-1] is None, "expected unknown")
    else:
        np.testing.assert_allclose([a, a - b], [row[4], row[-1]], atol=1e-6, rtol=1e-6)


def main():
    require(os.environ.get("COHORT", "all") == "all", "all cohorts required")
    root = Path("results")
    folder = Path(os.environ.get("RUN_ROOT", "runs")) / "handoff" / "all"
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("select a fresh RUN_ROOT")
    transition = {(r[0], r[1]): r for r in read(root / "transition.json")["rows"]}
    histories = {}
    for source in ("paired", "transfer"):
        _, reports = records(root / source)
        for key, rows in reports.items():
            for v in rows:
                if v["policy"] == "startup_no_request" and v["fault"] == "natural":
                    histories[key, v["run"]] = v["offline_r2"]
    results = {}
    windows = {}
    for key in (*SOURCES, *sorted(groups())):
        cursor = key not in SOURCES
        directory = root / "reaching" / key if cursor else root / key
        _, report = records(directory)
        assets = groups()[key][2:] if cursor else split(key)[1]
        require(len(assets) == len(report["test"]), "changed inventory")
        rows = []
        for asset, old in zip(assets, report["test"]):
            if cursor:
                run, source = load_reaching(asset)
                require(source == report["source_audit"][run.key], "changed input map")
            else:
                run = prepare(key, asset)
            require(run.audit() == old, "changed input layout")
            for fault in conditions(key):
                out = compare(
                    run, directory, report["learning"]["mlp"]["within"], fault
                )
                if fault == "natural":
                    check_reference(transition.pop((key, run.key)), out)
                    require(
                        abs(
                            histories.pop((key, run.key))
                            - out["switch"].stats["offline_r2"]
                        )
                        < 2e-5,
                        "reference score changed",
                    )
                for name, value in out.items():
                    rows.append(value.stats)
                    windows[f"{key}/{run.key}/{fault}/{name}"] = value.windows
                del out
            print(key, run.key, len(rows), flush=True)
        results[key] = rows
    require(
        not transition and not histories and len(windows) == 618, "incomplete replay"
    )
    hashes = {}
    for name, obj in (("report.json", results), ("windows.json", windows)):
        data = (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()
        hashes[name] = hashlib.sha256(data).hexdigest()
        (folder / name).write_bytes(data)
    receipt = dict(
        code=os.environ.get("GITHUB_SHA", "local"),
        run=os.environ.get("GITHUB_RUN_ID", "local"),
        files=hashes,
    )
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Compare feedback schedules with a shared clipped neural transformation."""

import hashlib
import json
import os
from pathlib import Path
from time import process_time

import numpy as np

from neurorelay import open_session

from .analyze import SOURCES, audit_row, require
from .dose import QUOTA
from .ledger import records
from .partition import prepare, split
from .reaching import groups, load_reaching
from .replay import common, interval, play, r2

PAID = ("fixed", "delayed", "relay")
ARMS = ("no_request", *PAID, *("cap_" + name for name in PAID))


def verify_base(run, current, reference):
    """Boundary arrays stay in memory only. Compare parameters before aggregation."""
    require(
        len(current.base_history) == len(reference.base_history) == len(run.x) // 500,
        "wrong boundary count",
    )
    for j, (active, prior) in enumerate(
        zip(current.base_history, reference.base_history), 1
    ):
        for field in ("center", "scale"):
            require(
                np.array_equal(getattr(active, field), getattr(prior, field)),
                "neural transform changed",
            )
        # One shared input per boundary independently checks the restored
        # weights, plus the entire pre-correction interval below.
        z = np.zeros_like(prior.center)
        z[(j - 1) % len(z)] = 1.0
        np.testing.assert_array_equal(active(z), prior(z))
    end = len(run.x)
    for entry in current.stats["ledger"]:
        if entry["fit_labels"] >= 50:
            end = min(end, entry["start"] + 500)
    np.testing.assert_array_equal(current.offline[:end], reference.offline[:end])


def compare(run, folder, train_ok):
    require(not len(run.breaks()), "the matched comparison expects gap-free files")
    results = {}
    for name in ARMS:
        cap = name.startswith("cap_")
        policy = name.removeprefix("cap_")
        start = process_time()
        model = open_session(
            folder,
            decoder="clipped",
            cohort=run.dataset,
            channel_key=run.channel_key,
            policy=policy,
        )
        setup = process_time() - start
        out = play(
            run,
            model,
            quota=QUOTA if cap else None,
            labels=policy != "no_request",
            name=name,
            keep_offline=True,
            audit_base=True,
        )
        v = out.stats
        v.update(
            family="mlp",
            setup_cpu_s=setup,
            compute_ok=bool(
                train_ok and v["cpu_ms"] <= 1 and v["latency_ms"]["p99"] <= 2
            ),
            base_checks=len(out.base_history),
        )
        audit_row(v)
        require(v["requests"] <= 1, "repeated request")
        if cap:
            require(
                all(
                    a["fit_labels"] <= 50 and a["audit_labels"] <= 25
                    for a in v["ledger"]
                ),
                "quota exceeded",
            )
        if name == "no_request":
            require(v["requests"] == v["labels"] == 0, "unexpected release")
        else:
            verify_base(run, out, results["no_request"])
        results[name] = out
    common(run, results.values())
    for name, out in results.items():
        out.stats["interval"] = interval(run, out.pred, results["no_request"].pred)
        out.stats["interval_reference"] = "no_request"
        for comp in ("no_request", "relay", "cap_relay"):
            base = results[comp]
            mask = run.mask & out.service & base.service
            out.stats[comp + "_shared"] = dict(
                bins=int(mask.sum()),
                base=r2(run.y, base.pred, mask),
                arm=r2(run.y, out.pred, mask),
            )
    return results


def main():
    require(os.environ.get("COHORT", "all") == "all", "all cohorts required")
    folder = Path(os.environ.get("RUN_ROOT", "runs")) / "feedback" / "all"
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("choose a fresh RUN_ROOT")
    root = Path("results")
    _, reports = records(root / "handoff")
    reference = {
        (k, v["run"]): v["offline_r2"]
        for k, rows in reports.items()
        for v in rows
        if v["policy"] == "continue" and v["fault"] == "natural"
    }
    require(len(reference) == 117, "missing continue outcomes")
    output = {}
    windows = {}
    for key in (*SOURCES, *sorted(groups())):
        external = key not in SOURCES
        directory = root / "reaching" / key if external else root / key
        _, d = records(directory)
        assets = groups()[key][2:] if external else split(key)[1]
        require(len(assets) == len(d["test"]), "unequal inventory")
        rows = []
        for asset, old in zip(assets, d["test"]):
            if external:
                run, source = load_reaching(asset)
                require(source == d["source_audit"][run.key], "input mapping changed")
            else:
                run = prepare(key, asset)
            require(run.audit() == old, "file changed")
            values = compare(run, directory, d["learning"]["mlp"]["within"])
            require(
                abs(
                    values["no_request"].stats["offline_r2"]
                    - reference.pop((key, run.key))
                )
                < 2e-5,
                "continue score changed",
            )
            for name, out in values.items():
                rows.append(out.stats)
                windows[f"{key}/{run.key}/natural/{name}"] = out.windows
            del values
            print(key, run.key, len(rows), flush=True)
        output[key] = rows
    require(not reference and len(windows) == 819, "missing outcome")
    hashes = {}
    for name, obj in (("report.json", output), ("windows.json", windows)):
        data = (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()
        (folder / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    receipt = dict(
        run=os.environ.get("GITHUB_RUN_ID", "local"),
        code=os.environ.get("GITHUB_SHA", "local"),
        files=hashes,
    )
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()

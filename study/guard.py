"""Post-hoc packet stress test and separate stricter M2 timestamp check."""

import hashlib
import json
import os
from pathlib import Path
from time import process_time

from neurorelay import PacketGuard, open_session

from .analyze import SOURCES, audit_row, require
from .paired import CORE
from .partition import prepare, split
from .replay import FAULTS, common, interval, play

CONDITIONS = ("natural", *FAULTS, "sparse", "mild")
PROBES = (
    ("no_guard", "startup", "no_request"),
    ("input_guard", "startup", "no_request"),
)
ENDPOINT = tuple((name, "ridge", name) for name in CORE) + tuple(
    ("startup_" + name, "startup", name) for name in CORE
)


def main():
    require(
        os.environ.get("COHORT", "all") == "all", "all three FALCON cohorts required"
    )
    folder = Path(os.environ.get("RUN_ROOT", "runs")) / "guard" / "all"
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("select a fresh RUN_ROOT")
    results = {}
    windows = {}
    for key in SOURCES:
        root = Path("results") / key
        source = json.loads((root / "report.json").read_text())
        records = []
        for i, item in enumerate(split(key)[1], 1):
            run = prepare(key, item)
            require(run.audit() == source["test"][i - 1], "changed session layout")
            conditions = (*CONDITIONS, "endpoint") if key == "m2" else CONDITIONS
            for fault in conditions:
                outputs = {}
                for tag, decoder, policy in ENDPOINT if fault == "endpoint" else PROBES:
                    start = process_time()
                    engine = open_session(
                        root,
                        decoder=decoder,
                        policy=policy,
                        ordinal=i,
                        cohort=key,
                        channel_key=run.channel_key,
                    )
                    guard = PacketGuard(engine.model) if tag == "input_guard" else None
                    cost = process_time() - start
                    out = play(
                        run,
                        engine,
                        fault=fault,
                        labels=fault == "endpoint",
                        name=tag,
                        packet_guard=guard,
                    )
                    v = out.stats
                    family = "mlp" if decoder == "startup" else "ridge"
                    v.update(
                        setup_cpu_s=cost,
                        family=family,
                        compute_ok=bool(
                            source["learning"][family]["within"]
                            and v["latency_ms"]["p99"] <= 2
                            and v["cpu_ms"] <= 1
                        ),
                    )
                    audit_row(v)
                    outputs[tag] = out
                    windows[f"{key}/{run.key}/{fault}/{tag}"] = out.windows
                common(run, outputs.values())
                for tag, out in outputs.items():
                    if fault == "endpoint":
                        base = (
                            "startup_relay" if tag.startswith("startup_") else "relay"
                        )
                    else:
                        base = "no_guard"
                    out.stats.update(
                        interval=interval(run, out.pred, outputs[base].pred),
                        interval_reference=base,
                    )
                    records.append(out.stats)
                del outputs
            print(key, run.key, len(records), flush=True)
        results[key] = records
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

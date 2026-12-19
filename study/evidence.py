"""Authenticate local reproducibility receipts and package public numerical outputs."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from neurorelay import Model

from .analyze import SOURCES, audit, require
from .partition import fingerprint


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(path.read_text())


PARAMS = ("decoder.npz", "kalman.npz", "mlp.npz", "spint.npz")


def weights(folder, meta):
    """Enforce parameter-only shapes, with no batch, trial, session or time series arrays."""
    m = Model.load(folder / "decoder.npz")
    require(
        fingerprint(m) == meta["parameters_sha256"],
        "inconsistent checkpoint fingerprint",
    )
    c, d = m.channels, len(m.intercept)
    require(
        (c, d) in ((64, 16), (96, 2)) and list(m.lags) == meta["lags"],
        "wrong model dimensions",
    )
    h = 128
    specs = {
        "kalman.npz": dict(mean=(d,), center=(c,), transition=(d, d), gain=(d, c)),
        "mlp.npz": dict(a=(len(m.mean), h), b=(h,), c=(h, d), d=(d,)),
    }
    for name in PARAMS[1:]:
        with np.load(folder / name, allow_pickle=False) as data:
            shapes = {k: data[k].shape for k in data.files}
            if name in specs:
                require(shapes == specs[name], "unknown parameter member")
            else:
                require(
                    shapes["mu"] == shapes["sd"] == (d,)
                    and shapes["rep"] == (1, d, 50),
                    "wrong neural dimensions",
                )
                require(
                    all(
                        k in ("mu", "sd", "rep")
                        or (
                            k.startswith(
                                (
                                    "fc_in.",
                                    "fc_out.",
                                    "fc_id_in.",
                                    "fc_id_out.",
                                    "transformer.layers.0.",
                                )
                            )
                            and k.endswith(("weight", "bias"))
                        )
                        for k in shapes
                    ),
                    "unexpected SPINT member",
                )
                require(
                    all(
                        all(v in (d, 50, 64, 100, 192, 2048) for v in shape)
                        for k, shape in shapes.items()
                        if k != "rep"
                    ),
                    "unrecognized parameter shape",
                )
            require(
                all(
                    data[k].dtype.kind == "f" and np.isfinite(data[k]).all()
                    for k in shapes
                ),
                "non-finite parameter",
            )
    return m


def verify_windows(report, traces):
    entries = {(x["run"], x["fault"], x["policy"]): x for x in report["results"]}
    for key, blocks in traces.items():
        s = entries[tuple(key.split("/"))]
        require(bool(blocks) and len(blocks) == s["windows"], "incomplete trace")
        require(
            blocks[0]["start"] == 0 and blocks[-1]["end"] == s["bins"], "trace extent"
        )
        require(
            all(a["end"] == b["start"] for a, b in zip(blocks, blocks[1:])),
            "noncontiguous windows",
        )
        require(sum(b["permitted"] for b in blocks) == s["permitted"], "mask total")
        require(
            sum(b["service_bins"] for b in blocks) == s["service_bins"], "service total"
        )
        require(
            np.isclose(sum(b["occupied"] for b in blocks) * 0.02, s["occupied_s"]),
            "charge total",
        )
        require(
            sum(b["late"] for b in blocks) == s["deadline_misses"], "deadline count"
        )
        require(
            sum(b["abstained"] for b in blocks) == s["abstentions"], "abstention count"
        )
        require(sum(b["changed"] for b in blocks) == s["updates"], "proposal total")
        require(
            sum(b["harm_delta"] is not None and b["harm_delta"] < -0.02 for b in blocks)
            == s["harmful"],
            "harm count",
        )
        require(
            sum(b["changed"] and b["harm_delta"] is None for b in blocks)
            == s["unknown"],
            "unknown harm count",
        )
        for field in ("raw", "corrected"):
            normal = [b for b in blocks if b[field] and max(b[field]) <= 1]
            bad = [
                b
                for b in normal
                if b["quality"] is not None
                and b["quality"] < report["thresholds"]["floor"]
            ]
            require(len(bad) == s["blind"][field]["degraded"], "blind-window count")
    for key in entries:
        if key[2] in ("relay", "running", "fixed", "no_request"):
            require("/".join(key) in traces, "missing primary trace")


def verify(directory, *, stage="study"):
    folder = Path(directory)
    ledger = read(folder / "receipt.json")
    require(
        set(ledger["files"])
        == set(PARAMS + ("decoder.json", "report.json", "windows.json")),
        "unexpected receipt",
    )
    payload = {}
    for name, checksum in ledger["files"].items():
        buf = (
            (folder / name).read_bytes()
            if (folder / name).exists()
            else gzip.decompress((folder / (name + ".gz")).read_bytes())
        )
        require(digest(buf) == checksum, f"digest mismatch for {name}")
        if name.endswith(".json"):
            payload[name] = json.loads(buf)
    report, trace = payload["report.json"], payload["windows.json"]
    require(report["stage"] == stage, "wrong stage")
    require(report["model"] == payload["decoder.json"], "conflicting metadata")
    audit(report)
    weights(folder, report["model"])
    verify_windows(report, trace)
    return dict(receipt=ledger, report=report, windows=trace)


def collect(source, target, *, stage="study"):
    """Import a checked bundle once, leaving the study's reports byte-identical."""
    bundle = verify(source, stage=stage)
    target = target / bundle["report"]["cohort"]
    target.mkdir(exist_ok=True, parents=True)
    if any(target.iterdir()):
        require(
            read(target / "receipt.json") == bundle["receipt"],
            "existing receipt belongs to a different run",
        )
        return verify(target, stage=stage)
    for name in (*PARAMS, "decoder.json", "report.json", "receipt.json"):
        if stage == "reaching" and name == "report.json":
            (target / (name + ".gz")).write_bytes(
                gzip.compress((source / name).read_bytes(), compresslevel=6, mtime=0)
            )
        else:
            shutil.copyfile(source / name, target / name)
    (target / "windows.json.gz").write_bytes(
        gzip.compress((source / "windows.json").read_bytes(), compresslevel=6, mtime=0)
    )
    return verify(target, stage=stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="*")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    for src in args.source:
        collect(src, args.results)
    seen = set()
    for animal in SOURCES:
        d = verify(args.results / animal)
        require(d["report"]["cohort"] == animal, "cohort mismatch")
        seen.add(d["report"]["train"][0]["subject"])
        print(
            animal,
            d["receipt"]["code"],
            d["receipt"]["run"],
            len(d["report"]["results"]),
            "outcomes",
        )
    require(len(seen) == len(SOURCES), "participant collision")


if __name__ == "__main__":
    main()

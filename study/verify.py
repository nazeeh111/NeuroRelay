"""Recompute all analytical tables from a clean copy of the released evidence."""

import argparse
import csv
import gzip
import io
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from .analyze import require
from .coverage import inspect
from .evidence import read
from .ledger import COUNT


def same(a, b, path="root"):
    if type(a) is not type(b):
        raise ValueError(f"changed type at {path}")
    if isinstance(a, dict):
        require(a.keys() == b.keys(), f"changed fields at {path}")
        return sum(same(v, b[k], path + "/" + k) for k, v in a.items())
    if isinstance(a, list):
        require(len(a) == len(b), f"changed row count at {path}")
        return sum(same(x, y, path + f"/{i}") for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, float):
        require(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9),
            f"changed value at {path} ({a} versus {b})",
        )
    else:
        require(a == b, f"changed value at {path}")
    return 1


def command(name, *args):
    subprocess.run([sys.executable, "-m", "study." + name, *map(str, args)], check=True)


def check(root, out):
    if out.exists():
        raise FileExistsError("select a new verification directory")
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("output must be separate from the reference bundle")
    # Never copy a local private directory or use the network.
    out.mkdir(parents=True)
    names = (
        "decoder.npz",
        "mlp.npz",
        "spint.npz",
        "kalman.npz",
        "decoder.json",
        "report.json",
        "receipt.json",
        "report.json.gz",
        "windows.json.gz",
    )
    for receipt in sorted(root.rglob("receipt.json")):
        src = receipt.parent
        dst = out / src.relative_to(root)
        dst.mkdir(parents=True, exist_ok=True)
        for name in names:
            f = src / name
            if f.is_file():
                shutil.copyfile(f, dst / name)
    for name in ("startup.json", "transition.json", "identity.json"):
        shutil.copyfile(root / name, out / name)
    (out / "coverage.json").write_text(json.dumps(inspect(out), indent=2) + "\n")
    command("evidence", "--results", out)
    command("analyze", "--input", out, "--output", out / "summary.json")
    command("external_analysis", "--results", out / "reaching")
    command("sensitivity", "--results", out / "reaching")
    command("paired_analysis", "--results", out)
    for stage in ("stress", "transfer"):
        command("followup", stage, "--results", out)
    command("guard_analysis", "--results", out)
    command("dose_analysis", "--results", out)
    command("refit_analysis", "--results", out)
    command("handoff_analysis", "--results", out)
    command("feedback_analysis", "--results", out)
    command("replication", "--results", out)
    command("ledger", "--results", out)
    files = [
        "coverage.json",
        "summary.json",
        "reaching/sensitivity.json",
        "accounting.json",
        "replication.json",
    ] + [f"{k}/summary.json" for k in COUNT if k != "study"]
    stable = {name: same(read(root / name), read(out / name), name) for name in files}

    def rows(directory):
        data = gzip.decompress((directory / "session-metrics.csv.gz").read_bytes())
        return list(csv.DictReader(io.StringIO(data.decode())))

    a, b = rows(root), rows(out)
    require(len(a) == len(b) == sum(COUNT.values()), "recording table coverage")
    for i, (old, new) in enumerate(zip(a, b)):
        require(old.keys() == new.keys(), "session schema")
        for name, value in old.items():
            if value != new[name]:
                require(
                    math.isclose(
                        float(value), float(new[name]), rel_tol=1e-9, abs_tol=1e-9
                    ),
                    f"table mismatch {i}/{name}",
                )
    summary = dict(fields=stable, session_rows=len(a), tolerance=1e-9)
    print("Numeric and categorical readback", summary, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("runs/verified"))
    args = p.parse_args()
    summary = check(args.results, args.out)
    (args.out.parent / "verify.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

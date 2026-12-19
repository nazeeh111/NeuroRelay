"""Recount external recovery with an absolute quality floor, without changing actions."""

import argparse
import gzip
import json
import statistics
from pathlib import Path

from .analyze import require
from .evidence import digest, read
from .probe import groups
from .replay import after_loss


def measure(windows, n, floor):
    eligible = [w for w in windows if w["quality"] is not None]
    normal = [
        w for w in eligible if w["corrected"] is not None and max(w["corrected"]) <= 1
    ]
    return dict(
        floor=floor,
        scored=len(eligible),
        degraded=sum(v["quality"] < floor for v in eligible),
        corrected_normal=len(normal),
        missed=sum(v["quality"] < floor for v in normal),
        first_loss=after_loss(windows, floor, n),
    )


def total(items):
    lost = [v["first_loss"] for v in items if v["first_loss"] is not None]
    recovered = [v["seconds"] for v in lost if v["recovered"]]
    return {
        "files": len(items),
        "affected": len(lost),
        "recovered": len(recovered),
        "censored": len(lost) - len(recovered),
        "median_recovered_s": statistics.median(recovered) if recovered else None,
        "follow_up_s": sum(v["seconds"] for v in lost),
        **{
            key: sum(r[key] for r in items)
            for key in ("scored", "degraded", "corrected_normal", "missed")
        },
    }


def analyze(root):
    result = {"series": {}}
    files = []
    for k in sorted(groups()):
        d = root / k
        receipt = read(d / "receipt.json")

        def load(name):
            buf = gzip.decompress((d / (name + ".gz")).read_bytes())
            require(digest(buf) == receipt["files"][name], "changed evidence")
            return json.loads(buf)

        report = load("report.json")
        blocks = load("windows.json")
        floor = report["thresholds"]["floor"]
        by_file = {}
        for r in report["results"]:
            if r["policy"] != "relay":
                continue
            v = blocks[r["run"] + "/natural/relay"]
            original = measure(v, r["bins"], floor)
            require(
                original["first_loss"] == r["after_loss"]
                and original["missed"] == r["blind"]["corrected"]["degraded"],
                "did not reproduce prior floor accounting",
            )
            by_file[r["run"]] = {
                "original": original,
                "nonnegative": measure(v, r["bins"], max(0.0, floor)),
            }
        files.extend(by_file.values())
        result["series"][k] = {
            "files": by_file,
            **{
                cut: total([f[cut] for f in by_file.values()])
                for cut in ("original", "nonnegative")
            },
        }
        print(k, floor, result["series"][k]["nonnegative"], flush=True)
    require(len(files) == 97, "unexpected coverage")
    for cut in ("original", "nonnegative"):
        result[cut] = total([f[cut] for f in files])
        print(cut, result[cut], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/reaching"))
    root = p.parse_args().results
    (root / "sensitivity.json").write_text(
        json.dumps(analyze(root), indent=2, allow_nan=False) + "\n"
    )

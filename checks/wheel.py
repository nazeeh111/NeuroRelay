"""Verify that the pure Python installation contains only the documented API."""

import argparse
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile


def inspect(path, root):
    files = {
        p.relative_to(root).as_posix(): p for p in (root / "neurorelay").glob("*.py")
    }
    with ZipFile(path) as z:
        names = z.namelist()
        assert len(set(names)) == len(names)
        for name in names:
            if name in files:
                assert z.read(name) == files[name].read_bytes()
            else:
                assert re.fullmatch(
                    r"neurorelay-0\.1\.0\.dist-info/(METADATA|RECORD|WHEEL|top_level.txt|entry_points.txt|licenses/LICENSE)",
                    name,
                ), name
        assert set(files) <= set(names)
        assert (
            z.read("neurorelay-0.1.0.dist-info/licenses/LICENSE")
            == (root / "LICENSE").read_bytes()
        )
        meta = z.read("neurorelay-0.1.0.dist-info/METADATA")
        assert b"License-Expression: MIT" in meta
        assert b"/Users/" not in meta and b"/home/" not in meta
    print("wheel", hashlib.sha256(path.read_bytes()).hexdigest())


def installed(root):
    import numpy as np

    import neurorelay
    from neurorelay.__main__ import demo

    assert not Path(neurorelay.__file__).resolve().is_relative_to(root)
    check = demo()
    assert check["labels"] == 771 and check["calibration_seconds"] == 20
    visited = 0
    folders = [root / "results" / name for name in ("m1a", "m1b", "m2")]
    folders.extend((root / "results/reaching").glob("?-??"))
    assert len(folders) == 10
    for folder in folders:
        c = 64 if folder.name in ("m1a", "m1b") else 96
        for decoder in ("ridge", "mlp", "startup", "kalman", "clipped"):
            stream = neurorelay.open_session(
                folder,
                decoder=decoder,
                cohort=folder.name,
                policy="no_request" if decoder == "startup" else None,
            )
            step = stream.push(np.zeros(c, dtype=np.uint8))
            assert step.available and np.isfinite(step.prediction).all()
            assert len(step.prediction) == (16 if c == 64 else 2)
            stream.close()
            visited += 1
        for mode in ("switch", "hold", "continue"):
            stream = neurorelay.open_session(folder, decoder="startup", handoff=mode)
            for _ in range(500):
                step = stream.push(np.zeros(c, dtype=np.uint8))
            assert step.event["startup_boundary"] and not stream.requests
            assert step.event["changed"] == (mode != "hold")
            assert np.isfinite(stream.push(np.ones(c, dtype=np.uint8)).prediction).all()
            stream.close()
            visited += 1
    print(visited, "load checks from an installed package")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument("--installed", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    inspect(args.wheel, root)
    if args.installed:
        installed(root)

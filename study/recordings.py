"""Fetch pinned public DANDI objects. Never infer a session from split IDs."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import sleep
from urllib.request import urlopen

import numpy as np

MANIFEST = json.loads(Path(__file__).with_name("assets.json").read_text())
CACHE = Path(os.environ.get("NEURORELAY_DATA", "private")).absolute()


def session(path):
    return Path(path).name.split("_ses-")[1].split("_")[0].replace("-", "")


def date(path):
    return session(path)[:8]


def files(dataset, split="calib"):
    items = MANIFEST[dataset]["files"]
    return sorted(
        [a for a in items if f"-{split}/" in a["path"]],
        key=lambda a: session(a["path"]),
    )


def verified(path, asset):
    if not path.is_file() or path.stat().st_size != asset["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == asset["sha256"]


def fetch(dataset, asset):
    root = CACHE / MANIFEST[dataset]["dandiset"]
    dest = root / asset["path"]
    if dest.exists():
        if verified(dest, asset):
            return dest
        raise ValueError(f"Existing file failed verification: {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = asset["blob"]
    urls = [
        f"https://dandiarchive.s3.amazonaws.com/blobs/{blob[:3]}/{blob[3:6]}/{blob}",
        f"https://api.dandiarchive.org/api/assets/{asset['asset']}/download/",
    ]
    tmp = dest.with_suffix(".part")
    print("Verifying", dest.name, asset["bytes"], flush=True)
    for i in range(4):
        try:
            with urlopen(urls[i % 2], timeout=100) as response:
                if response.status != 200:
                    raise ValueError("unexpected response")
                first = response.read(8)
                if first != b"\x89HDF\r\n\x1a\n":
                    raise ValueError("not an HDF5 recording")
                with tmp.open("wb") as handle:
                    handle.write(first)
                    while chunk := response.read(4 * 1024 * 1024):
                        handle.write(chunk)
            if not verified(tmp, asset):
                raise ValueError("DANDI object size or SHA-256 differs")
            tmp.replace(dest)
            return dest
        except (ValueError, OSError) as exc:
            if i == 3:
                raise
            print(type(exc).__name__, "retrying public source", flush=True)
            sleep(2**i)


@dataclass(frozen=True)
class Run:
    dataset: str
    key: str
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    starts: np.ndarray
    clock: np.ndarray
    targets: tuple

    def rows(self, start=0, end=None):
        return self.x[start:end], self.y[start:end], self.mask[start:end]

    def audit(self):
        gaps = np.diff(self.clock)
        return dict(
            run=self.key,
            bins=len(self.x),
            permitted=int(self.mask.sum()),
            trials=int(self.starts.sum()),
            channels=self.x.shape[1],
            dimensions=len(self.targets),
            interval_irregular=int(np.sum(~np.isclose(gaps, 0.02))),
            gap_seconds=round(float(np.maximum(gaps - 0.02, 0).sum()), 5),
            target_order_sha256=hashlib.sha256(
                json.dumps(self.targets).encode()
            ).hexdigest(),
        )


def load(dataset, asset, *, ephemeral=False):
    from falcon_challenge.config import FalconTask
    from falcon_challenge.dataloaders import load_nwb
    from pynwb import NWBHDF5IO

    path = fetch(dataset, asset)
    task = FalconTask.m2 if dataset == "m2" else FalconTask.m1
    x, y, starts, mask = load_nwb(path, task)
    with NWBHDF5IO(str(path), "r") as io:
        doc = io.read()
        series = doc.acquisition[
            "finger_vel" if dataset == "m2" else "preprocessed_emg"
        ]
        targets = tuple(series.time_series)
        clock = series.get_timeseries(targets[0]).timestamps[:]
        for name in targets:
            if not np.array_equal(clock, series.get_timeseries(name).timestamps[:]):
                raise ValueError("target timestamps disagree")
    if not (
        len(x) == len(y) == len(clock) == len(starts) == len(mask)
        and np.isfinite(y[mask]).all()
        and np.all(np.diff(clock) > 0)
    ):
        raise ValueError("NWB time, mask or label inconsistency")
    if ephemeral:
        path.unlink()
    return Run(
        dataset, session(path), x, y.astype(np.float64), mask, starts, clock, targets
    )


def check_runs(runs):
    if len({r.dataset for r in runs}) != 1 or len({r.targets for r in runs}) != 1:
        raise ValueError("cannot mix animals or output coordinates")
    keys = [r.key for r in runs]
    if keys != sorted(set(keys)) or not all(
        re.fullmatch(r"\d{8}(Run\d+)?", key) for key in keys
    ):
        raise ValueError("duplicate or unordered recording")
    if len({r.x.shape[1] for r in runs}) != 1:
        raise ValueError("channel count changed")

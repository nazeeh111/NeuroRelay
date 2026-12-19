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


ANIMALS = {"m1a": "MonkeyL", "m1b": "MonkeyX", "m2": "MonkeyN"}


def validate_manifest():
    ids = set()
    for cohort, expected in (("m1a", (7, 4)), ("m1b", (8, 4)), ("m2", (13, 7))):
        meta = MANIFEST[cohort]
        calib, mini = files(cohort), files(cohort, "minival")
        if (len(calib), len(mini)) != expected or meta["license"] != "CC-BY-4.0":
            raise ValueError("unexpected split sizes or license")
        if len(meta["files"]) != sum(expected):
            raise ValueError("unassigned input")
        for asset in calib + mini:
            path = Path(asset["path"])
            ident = f"sub-{ANIMALS[cohort]}-"
            if (
                len(path.parts) != 2
                or not path.parts[0].startswith(ident)
                or not path.name.startswith(path.parts[0] + "_ses-")
                or asset["sha256"] in ids
                or not re.fullmatch(r"[a-f0-9]{64}", asset["sha256"])
            ):
                raise ValueError("source identity or duplicate object")
            ids.add(asset["sha256"])
        held_in = {session(a["path"]) for a in calib if "-held-in-" in a["path"]}
        if {session(a["path"]) for a in mini} != held_in or len(
            {session(a["path"]) for a in calib}
        ) != len(calib):
            raise ValueError("invalid held-in date mapping")
        if max(held_in) >= min(
            session(a["path"]) for a in calib if "-held-out-" in a["path"]
        ):
            raise ValueError("held-out session is not chronologically later")


def verified(path, asset):
    if not path.is_file() or path.stat().st_size != asset["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == asset["sha256"]


def fetch(dataset, asset):
    validate_manifest()
    if asset not in MANIFEST[dataset]["files"]:
        raise ValueError("asset absent from selected manifest")
    return download(MANIFEST[dataset]["dandiset"], asset)


def download(dandiset, asset):
    root = CACHE / dandiset
    if not (root / asset["path"]).resolve().is_relative_to(root.resolve()):
        raise ValueError("invalid archive path")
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
    channel_key: str = ""
    prefix: int = 0

    def trim(self, n):
        return Run(
            self.dataset,
            self.key,
            self.x[n:],
            self.y[n:],
            self.mask[n:],
            self.starts[n:],
            self.clock[n:],
            self.targets,
            self.channel_key,
            self.prefix + n,
        )

    def breaks(self):
        return np.flatnonzero(~np.isclose(np.diff(self.clock), 0.02)) + 1

    def segments(self):
        edges = [0, *self.breaks(), len(self.x)]
        return [(int(a), int(b)) for a, b in zip(edges, edges[1:])]

    def rows(self, start=0, end=None):
        return self.x[start:end], self.y[start:end], self.mask[start:end]

    def audit(self):
        gaps = np.diff(self.clock)
        return dict(
            run=self.key,
            subject=ANIMALS.get(
                self.dataset,
                self.dataset.split("-")[0] if "-" in self.dataset else "simulation",
            ),
            channel_order_sha256=self.channel_key,
            prefix_bins=self.prefix,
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
    import h5py
    from falcon_challenge.config import FalconTask
    from falcon_challenge.dataloaders import load_nwb
    from pynwb import NWBHDF5IO

    was_present = (CACHE / MANIFEST[dataset]["dandiset"] / asset["path"]).exists()
    path = fetch(dataset, asset)
    task = FalconTask.m2 if dataset == "m2" else FalconTask.m1
    x, y, starts, mask = load_nwb(path, task)
    with NWBHDF5IO(str(path), "r") as io:
        doc = io.read()
        subject = str(doc.subject.subject_id).replace("_", "-")
        if subject != path.parent.name.removeprefix(
            "sub-"
        ) or doc.session_start_time.strftime("%Y%m%d") != date(path):
            raise ValueError(
                f"source and archive disagree on identity or date in {path.name}"
            )
        if dataset == "m2" and re.sub(r"[-_]", "", str(doc.session_id)) != session(
            path
        ):
            raise ValueError("run number mismatch")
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
    with h5py.File(path, "r") as h:
        # Check the ordering of unit rows AND the row-to-electrode mapping.
        cols = [
            h[k][:].astype(int).tolist()
            for k in (
                "units/id",
                "units/electrodes",
                "units/electrodes_index",
                "general/extracellular_ephys/electrodes/id",
            )
        ]
        c = x.shape[1]
        if (
            len(set(cols[0])) != c
            or len(set(cols[1])) != c
            or cols[2] != list(range(1, c + 1))
            or len(cols[3]) < c
            or min(cols[1]) < 0
            or max(cols[1]) >= len(cols[3])
        ):
            raise ValueError("ambiguous channel assignment")
        channel_key = hashlib.sha256(json.dumps(cols).encode()).hexdigest()
    if ephemeral and not was_present:
        path.unlink()
    return Run(
        dataset,
        session(path),
        x,
        y.astype(np.float64),
        mask,
        starts,
        clock,
        targets,
        channel_key,
    )


def check_runs(runs):
    if len({r.dataset for r in runs}) != 1 or len({r.targets for r in runs}) != 1:
        raise ValueError("cannot mix animals or output coordinates")
    keys = [r.key for r in runs]
    if keys != sorted(set(keys)) or not all(
        re.fullmatch(r"\d{8}(Run\d+)?", key) for key in keys
    ):
        raise ValueError("duplicate or unordered recording")
    if len({(r.x.shape[1], r.channel_key) for r in runs}) != 1:
        raise ValueError("channel count changed")

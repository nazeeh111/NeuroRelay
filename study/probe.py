"""Schema preflight of the first recording per task and animal in DANDI 000688."""

import json
import re
from pathlib import Path

import numpy as np

from .recordings import download

ARCHIVE = json.loads(Path(__file__).with_name("reaching.json").read_text())


def parts(asset):
    match = re.fullmatch(
        r"sub-([CJMT])/sub-\1_ses-(CO|RT)-(\d{8})_behavior\+ecephys.nwb", asset["path"]
    )
    if not match:
        raise ValueError("invalid reaching filename")
    subject, task, date = match.groups()
    return f"{subject}-{task}", date


def groups():
    by = {}
    if (
        ARCHIVE["license"] != "CC-BY-4.0"
        or len({v["sha256"] for v in ARCHIVE["files"]}) != 111
    ):
        raise ValueError("release or license changed")
    for a in ARCHIVE["files"]:
        k, _ = parts(a)
        by.setdefault(k, []).append(a)
    for group in by.values():
        group.sort(key=parts)
        if len({parts(v) for v in group}) != len(group):
            raise ValueError("duplicate date")
    return by


def inspect(asset):
    import h5py

    p = download(ARCHIVE["dandiset"], asset)
    with h5py.File(p, "r") as h:
        out = {}

        def visit(k, obj):
            if isinstance(obj, h5py.Dataset) and (
                k.startswith(
                    (
                        "processing/",
                        "acquisition/",
                        "units/",
                        "intervals/",
                        "general/extracellular_ephys/electrodes/",
                    )
                )
            ):
                out[k] = [list(obj.shape), str(obj.dtype)]
                if k.endswith("timestamps"):
                    t = obj[:]
                    if len(t) > 1:
                        out[k].append(
                            [
                                round(float(v), 5)
                                for v in [
                                    t[0],
                                    t[-1],
                                    *np.percentile(np.diff(t), [0, 50, 100]),
                                ]
                            ]
                        )
                if k.endswith("group_name") or k.endswith("/location"):
                    out[k].append(str(np.unique(obj[:], return_counts=True))[:240])
                if k.endswith("starting_time"):
                    out[k].append(float(obj.attrs.get("rate", 0)))

        h.visititems(visit)
        return dict(
            fields=out,
            subject=str(h["general/subject/subject_id"][()]),
            date=str(h["session_start_time"][()]),
            trials=list(h["intervals/trials"].keys())
            if "intervals/trials" in h
            else [],
        )


def main():
    probes = {}
    for key, items in groups().items():
        example = inspect(items[0])
        if not probes:
            first = example["fields"]
        else:
            example["fields"] = {
                k: v
                for k, v in example["fields"].items()
                if k not in first
                or k
                in (
                    "units/id",
                    "units/electrodes",
                    "general/extracellular_ephys/electrodes/group_name",
                )
                or k.endswith("timestamps")
                or k.endswith("starting_time")
            }
        probes[key] = example
    Path("runs").mkdir(exist_ok=True)
    Path("runs/probe.json").write_text(json.dumps(probes, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Header, timing and electrode audits for the independent reaching validation."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .probe import ARCHIVE, groups, parts
from .recordings import CACHE, download


def short(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()[:12]


def axis(h):
    fields = h["general/extracellular_ephys/electrodes"]
    names = fields["group_name"].asstr()[:]
    pins = fields["pin"][:]
    banks = fields["bank"].asstr()[:]
    labels = fields["label"].asstr()[:]
    ids = fields["id"][:]
    return {
        str(region): [
            (int(ids[i]), str(banks[i]), int(pins[i]), str(labels[i]), int(i))
            for i in np.where(names == region)[0]
        ]
        for region in sorted(set(names))
    }


def inspect(a):
    cohort, date = parts(a)
    before = (CACHE / ARCHIVE["dandiset"] / a["path"]).exists()
    file = download(ARCHIVE["dandiset"], a)
    with h5py.File(file, "r") as h:
        if (
            h["general/subject/subject_id"].asstr()[()] != cohort[0]
            or h["session_start_time"].asstr()[()][:10].replace("-", "") != date
        ):
            raise ValueError("subject/date discrepancy " + cohort + date)
        v = h["processing/behavior/Velocity/cursor_vel"]
        time = v["timestamps"][:]
        trials = h["intervals/trials"]
        electrodes = h["units/electrodes"][:]
        mapping = h["units/electrodes_index"][:].astype(int)
        coords = axis(h)
        n_units = len(h["units/id"])
        result = [
            date,
            len(time),
            int(np.sum(~np.isclose(np.diff(time), 0.01))),
            list(v["data"].shape)[1:],
            str(v["data"].attrs.get("unit", "?")),
            int(np.sum(~np.isfinite(v["data"][:]).all(axis=1))),
            len(trials["id"]),
            n_units,
            bool(np.array_equal(mapping, np.arange(1, n_units + 1))),
        ]
        for k, cols in coords.items():
            indices = [i[-1] for i in cols]
            result.append(
                [
                    k.removeprefix("electrode_group_"),
                    len(cols),
                    int(np.isin(electrodes, indices).sum()),
                    len({i[1:3] for i in cols}),
                    len({i[3] for i in cols}),
                    short([i[:4] for i in cols]),
                ]
            )
    if not before:
        file.unlink()
    return result


def main():
    data = {k: [inspect(a) for a in assets] for k, assets in groups().items()}
    Path("runs").mkdir(exist_ok=True)
    Path("runs/inventory.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

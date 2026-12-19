"""Aggregate-only time and electrode checks before the independent assessment."""

import json
from pathlib import Path

import h5py
import numpy as np

from .inventory import axis
from .probe import ARCHIVE, groups, parts
from .recordings import download


def main():
    result = {}
    for group, items in groups().items():
        for i, a in enumerate(items):
            _, date = parts(a)
            if i != 0 and date not in ("20160923", "20161011"):
                continue
            file = download(ARCHIVE["dandiset"], a)
            with h5py.File(file, "r") as h:
                t = h["processing/behavior/Velocity/cursor_vel/timestamps"][:]
                diff = np.diff(t)
                starts = h["intervals/trials/start_time"][:]
                ends = h["intervals/trials/stop_time"][:]
                spikes = h["units/spike_times"][:]
                coords = axis(h)["electrode_group_M1"]
                result[group + date] = dict(
                    first=float(t[0]),
                    last=float(t[-1]),
                    nonpositive=int(sum(diff <= 0)),
                    gap15ms=int(sum(diff > 0.015)),
                    below5ms=int(sum(diff < 0.005)),
                    roundoff_counts=int(sum(np.abs(diff - 0.01) > 1e-5)),
                    quantiles=np.percentile(diff, [0, 1, 10, 50, 90, 99, 100]).tolist(),
                    percentiles_ms_at_pair=np.percentile(
                        t[2::2] - t[:-2:2], [0, 50, 100]
                    ).tolist(),
                    invalid_trials=int(
                        sum(~(np.isfinite(starts + ends) & (ends > starts)))
                    ),
                    trials_overlap=int(sum(ends[:-1] > starts[1:])),
                    trials_outside=int(
                        sum((starts < t[0] - 0.02) | (ends > t[-1] + 0.02))
                    ),
                    electrode_rows=[coords[0][-1], coords[-1][-1]],
                    labels=len({v[3] for v in coords}),
                    spike_limits=[float(spikes.min()), float(spikes.max())],
                    target_timestamps_finite=bool(np.isfinite(t).all()),
                )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/clocks.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

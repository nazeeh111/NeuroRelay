"""NWB adapter for DANDI 000688. Do not assume sorted units persist across dates."""

import hashlib
import json

import numpy as np

from .probe import ARCHIVE, groups, parts
from .recordings import CACHE, Run, check_runs, download


def match_clock(time):
    """Use unique 100 Hz endpoints only. Do not fill tied or absent labels."""
    time = np.asarray(time, dtype=float)
    if not len(time) or not np.isfinite(time).all() or (np.diff(time) < -1e-8).any():
        raise ValueError("out-of-order source clock")
    ticks = np.rint((time - time[0]) * 100).astype(int)
    if np.max(np.diff(ticks)) > 2 or not np.allclose(
        time - time[0], ticks * 0.01, rtol=0, atol=1e-6
    ):
        raise ValueError("unsupported timing gap")
    grid = np.arange(2, ticks[-1] + 1, 2)
    ids = np.searchsorted(ticks, grid)
    count = np.bincount(ticks, minlength=int(ticks[-1]) + 1)[grid]
    return time[0] + grid * 0.01, ids, count


def in_trials(grid, starts, stops):
    if (
        len(starts) != len(stops)
        or not np.isfinite(starts + stops).all()
        or (stops <= starts).any()
    ):
        raise ValueError("invalid trial boundaries")
    # Half-open union. Do not filter on trial result or direction.
    return np.searchsorted(np.sort(starts), grid, side="right") > np.searchsorted(
        np.sort(stops), grid, side="right"
    )


def load_reaching(asset):
    import h5py

    from .inventory import axis

    cohort, date = parts(asset)
    if asset not in groups()[cohort]:
        raise ValueError("unknown source")
    old = (CACHE / ARCHIVE["dandiset"] / asset["path"]).exists()
    p = download(ARCHIVE["dandiset"], asset)
    with h5py.File(p, "r") as h:
        if (
            h["general/subject/subject_id"].asstr()[()] != cohort[0]
            or h["session_start_time"].asstr()[()][:10].replace("-", "") != date
        ):
            raise ValueError("subject/date discrepancy " + cohort + date)
        v = h["processing/behavior/Velocity/cursor_vel"]
        if v["data"].shape[1:] != (2,) or str(v["data"].attrs["unit"]) != "cm/s":
            raise ValueError("unknown cursor coordinates")
        t = v["timestamps"][:]
        grid, ids, count = match_clock(t)
        y = np.full((len(grid), 2), np.nan)
        known = count == 1
        y[known] = v["data"][:][ids[known]]
        trials = h["intervals/trials"]
        starts, ends = trials["start_time"][:], trials["stop_time"][:]
        inside = in_trials(grid, starts, ends)
        mask = known & inside & np.isfinite(y).all(1)
        changes = np.zeros(len(grid), bool)
        ix = np.searchsorted(grid, starts)
        changes[ix[ix < len(grid)]] = True
        m1 = axis(h)["electrode_group_M1"]
        key = hashlib.sha256(json.dumps([i[:4] for i in m1]).encode()).hexdigest()
        if (
            len(m1) != 96
            or key[:12] != "5e878b360382"
            or len({v[1:3] for v in m1}) != 96
        ):
            raise ValueError("M1 layout mismatch")
        electrodes = {v[-1]: i for i, v in enumerate(m1)}
        unit = h["units"]
        mapping = unit["electrodes"][:]
        if not np.array_equal(
            unit["electrodes_index"][:], np.arange(1, len(mapping) + 1)
        ):
            raise ValueError("ambiguous electrode-to-unit relation")
        times = unit["spike_times"][:]
        stops = unit["spike_times_index"][:].astype(int)
        if (
            len(mapping) != len(stops)
            or stops[-1] != len(times)
            or np.any(np.diff(stops) < 0)
        ):
            raise ValueError("inconsistent spike index")
        counts = np.zeros((len(grid), 96), np.int32)
        included = 0
        for j, electrode in enumerate(mapping):
            if int(electrode) not in electrodes:
                continue
            included += 1
            spikes = times[0 if j == 0 else stops[j - 1] : stops[j]]
            if not np.isfinite(spikes).all():
                raise ValueError("nonfinite spike time")
            # Causal right-closed bins (t - 20 ms, t]. No spike duplication.
            bins = np.searchsorted(
                grid, spikes[(spikes > t[0]) & (spikes <= grid[-1])], side="left"
            )
            counts[:, electrodes[int(electrode)]] += np.bincount(
                bins, minlength=len(grid)
            )
        if not included or counts.max() > 255 or not mask.any():
            raise ValueError("unusable recording")
        r = Run(
            cohort,
            date,
            counts.astype(np.uint8),
            y,
            mask,
            changes,
            grid,
            ("vx", "vy"),
            key,
        )
        audit = dict(
            sha256=asset["sha256"],
            task=cohort[2:],
            source_subject=cohort[0],
            trials=len(starts),
            source_samples=len(t),
            missing_endpoints=int(np.sum(count == 0)),
            tied_endpoints=int(np.sum(count > 1)),
            ambiguous_in_trials=int(np.sum(inside & ~known)),
            active_electrodes=int((counts.sum(0) > 0).sum()),
            total_units=len(mapping),
            motor_units=included,
            excluded_tail_samples=int(t[-1] - grid[-1] > 0.005),
        )
    if not old:
        p.unlink()
    return r, audit


def source_setup(cohort):
    from .partition import limits

    items = groups()[cohort]
    train = []
    audit = {}
    for asset in items[:2]:
        r, extra = load_reaching(asset)
        audit[r.key] = extra
        train.append(r)
    check_runs(train)
    return train, items[2:], limits(train[0]), audit

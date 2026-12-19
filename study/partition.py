"""Exact split by subject, archive and acquisition date. No test-derived choices."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from neurorelay import Limits, fit
from neurorelay.controller import TUNED_LAGS, TUNED_PENALTY
from neurorelay.decoder import bank

from .recordings import check_runs, date, files, load, validate_manifest

CUTS = {"20120924": 906, "20120926": 752, "20120927": 1139, "20120928": 827}


def split(dataset, *, rehearsal=False):
    validate_manifest()
    assets = files(dataset)
    dates = sorted({date(a["path"]) for a in assets})
    prefix = 1 if rehearsal else 2
    train = [a for a in assets if date(a["path"]) in dates[:prefix]]
    test = [
        a
        for a in assets
        if date(a["path"]) in dates[prefix : (prefix + 1 if rehearsal else None)]
    ]
    assert max(date(a["path"]) for a in train) < min(date(a["path"]) for a in test)
    if not rehearsal and len(train) + len(test) != len(assets):
        raise ValueError("unaccounted file")
    return train, test


def prepare(dataset, a):
    run = load(dataset, a, ephemeral=dataset == "m2")
    if dataset == "m1a":
        run = run.trim(CUTS.get(run.key, 0))
    return run


def training_rows(runs):
    return [r.rows(a, b) for r in runs for a, b in r.segments()]


def limits(first, *, audit=None):
    if first.dataset == "m1a":
        return Limits()
    if len(first.breaks()):
        raise ValueError("discontinuous pilot")
    cut = int(len(first.x) * 0.65)
    model = fit([first.rows(end=cut)])
    x, y, mask = first.rows(cut)
    z = (bank(x) - model.mean) / model.scale
    p = z @ model.weight + model.intercept
    c = model.channels
    diagnostics = []
    scores = []
    variances = []
    w = 500
    for i in range(0, len(x) - w + 1, w):
        u = z[i : i + w, :c]
        v = mask[i : i + w]
        t = y[i : i + w][v]
        diagnostics.append(
            [
                np.linalg.norm(u.mean(0)) / np.sqrt(c),
                np.linalg.norm(u.std(0) - np.sqrt(model.cov.diagonal())) / np.sqrt(c),
                np.linalg.norm(np.cov(u.T) - model.cov) / np.linalg.norm(model.cov),
            ]
        )
        if v.sum() >= 50:
            sst = np.square(t - t.mean(0)).sum()
            if sst > 0:
                variances.append(float(sst / t.size))
                scores.append(1 - np.square(p[i : i + w][v] - t).sum() / sst)
    if len(scores) < 5:
        raise ValueError("insufficient first-date pilot exposure")
    if audit is not None:
        audit.update(
            windows=len(diagnostics),
            scored=len(scores),
            near_constant=sum(v < 1e-6 for v in variances),
            variance_percentiles=[
                float(q) for q in np.percentile(variances, [0, 10, 50, 90, 100])
            ],
            r2_percentiles=[
                float(q) for q in np.percentile(scores, [0, 10, 50, 90, 100])
            ],
            stable_windows=sum(v >= 1e-6 for v in variances),
            floor_excluding_near_constant=float(
                np.percentile([s for s, v in zip(scores, variances) if v >= 1e-6], 10)
            )
            if any(v >= 1e-6 for v in variances)
            else None,
        )
    return Limits(
        *[round(float(v), 6) for v in np.percentile(diagnostics, 95, axis=0)],
        round(float(np.percentile(scores, 10)), 6),
    )


def setup(dataset, *, rehearsal=False):
    a, b = split(dataset, rehearsal=rehearsal)
    train = [prepare(dataset, item) for item in a]
    check_runs(train)
    return train, b, limits(train[0])


def fingerprint(model):
    h = hashlib.sha256()
    for k in ("mean", "scale", "weight", "intercept", "cov", "lags"):
        a = np.ascontiguousarray(getattr(model, k))
        h.update(repr((k, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def checkpoint(model, limits, train, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "decoder.npz"
    model.save(path)
    meta = dict(
        limits=asdict(limits),
        cohort=train[0].dataset,
        dates=[r.key for r in train],
        parameters_sha256=fingerprint(model),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        order=train[0].channel_key,
        targets=train[0].audit()["target_order_sha256"],
        lags=list(TUNED_LAGS),
        penalty=TUNED_PENALTY,
    )
    (folder / "decoder.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta

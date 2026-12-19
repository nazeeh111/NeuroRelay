"""First-boundary counterfactual audit for the request-disabled startup MLP."""

import gzip
import json
from pathlib import Path

import numpy as np

from neurorelay import open_session
from neurorelay.decoder import bank

from .analyze import SOURCES, require
from .evidence import digest, read
from .partition import prepare, split
from .reaching import groups, load_reaching
from .replay import r2

COLUMNS = [
    "series",
    "file",
    "changed",
    "permitted",
    "new_r2",
    "static_delta",
    "last_scale_delta",
]


def transition(r, engine):
    """No feedback. Only retrospective scoring below uses targets or permission."""
    require(
        len(r.x) >= 1000 and not np.any(r.breaks() < 1000), "need two complete windows"
    )
    require(engine.t == 0 and engine.policy == "no_request", "unexpected state")
    for x in r.x[:499]:
        engine.push(x)
    # The mapping actually used on the last startup bin, before observing its input.
    center = engine.total / engine.n_prior
    scale = np.sqrt(np.maximum(engine.total2 / engine.n_prior - center**2, 0.12))
    last = engine.push(r.x[499])
    current = engine.active
    pred = np.stack([engine.push(x).prediction for x in r.x[500:1000]])
    engine.close()
    require(
        engine.labels == 0 and not engine.requests and not engine.abstentions,
        "unexpected intervention",
    )
    z = (bank(r.x[:1000], engine.model.lags) - engine.model.mean) / engine.model.scale

    def keep(a):
        return engine.head(np.clip((a - center) / scale, -4.0, 4.0))

    np.testing.assert_allclose(keep(z[499]), last.prediction, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(current(z[500:]), pred, rtol=1e-6, atol=1e-7)
    y = r.y[500:1000]
    mask = r.mask[500:1000]
    score = r2(y, pred, mask, 50)

    def delta(other):
        return score - r2(y, other, mask, 50) if score is not None else None

    return [
        r.dataset,
        r.key,
        last.event["changed"],
        int(mask.sum()),
        score,
        delta(engine.head(z[500:])),
        delta(keep(z[500:])),
    ]


def main():
    root = Path("results")
    outcomes = []
    for stage, keys in (("paired", SOURCES), ("transfer", sorted(groups()))):
        raw = gzip.decompress((root / stage / "windows.json.gz").read_bytes())
        require(
            digest(raw) == read(root / stage / "receipt.json")["files"]["windows.json"],
            "window digest",
        )
        traces = json.loads(raw)
        for k in keys:
            cursor = stage == "transfer"
            directory = root / "reaching" / k if cursor else root / k
            assets = groups()[k][2:] if cursor else split(k)[1]
            for a in assets:
                r = load_reaching(a)[0] if cursor else prepare(k, a)
                engine = open_session(
                    directory,
                    cohort=k,
                    channel_key=r.channel_key,
                    decoder="startup",
                    policy="no_request",
                )
                row = transition(r, engine)
                first, second = traces[f"{k}/{r.key}/natural/startup_no_request"][:2]
                require(
                    second["service_bins"] == 500
                    and second["permitted"] == row[3]
                    and first["changed"] == row[2],
                    "comparison mismatch",
                )
                for actual, ref in (
                    (row[4], second["quality"]),
                    (row[5] if row[2] else None, first["harm_delta"]),
                ):
                    if actual is None or ref is None:
                        require(actual is ref, "unevaluable status changed")
                    else:
                        np.testing.assert_allclose(actual, ref, rtol=1e-6, atol=1e-6)
                outcomes.append(row)
            print(k, len(outcomes), flush=True)
    require(len(outcomes) == 117, "incomplete transition audit")
    output = {"columns": COLUMNS, "rows": outcomes, "summary": {}}
    for series in ("falcon", "cursor", "all"):
        rows = [
            r
            for r in outcomes
            if series == "all" or (r[0] in SOURCES) == (series == "falcon")
        ]
        known = [r for r in rows if r[-1] is not None]
        output["summary"][series] = dict(
            files=len(rows),
            flagged=sum(r[2] for r in rows),
            evaluable=len(known),
            flagged_evaluable=sum(r[2] for r in known),
            static_harm=sum(r[2] and r[-2] < -0.02 for r in known),
            last_scale_harm=sum(r[-1] < -0.02 for r in known),
            last_scale_harm_flagged=sum(r[2] and r[-1] < -0.02 for r in known),
            newly_harmful=sum(r[-2] >= -0.02 and r[-1] < -0.02 for r in known),
            no_longer_harmful=sum(r[-2] < -0.02 and r[-1] >= -0.02 for r in known),
        )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/transition.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

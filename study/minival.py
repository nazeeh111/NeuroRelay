"""Post-study interface checks against the public FALCON regression evaluators.

The duplicate-prefix audit includes the additional M1-B archive. M2 has a
separate temporary model. No parameter from that fit enters the replay.
"""

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from falcon_challenge.config import FalconConfig, FalconTask
from falcon_challenge.evaluator import FalconEvaluator
from falcon_challenge.interface import BCIDecoder

from neurorelay import fit, open_session
from neurorelay.alternatives import StartupMLP
from neurorelay.controller import TUNED_LAGS, TUNED_PENALTY

from .learned import train
from .partition import CUTS, split, training_rows
from .recordings import CACHE, check_runs, files, load, session
from .replay import r2


class Adapter(BCIDecoder):
    def __init__(self, task, create):
        super().__init__(FalconConfig(task), batch_size=1)
        self.create = create
        self.resets = 0

    def reset(self, dataset_tags):
        if len(dataset_tags) != 1:
            raise ValueError("one stream at a time")
        self.engine = self.create()
        self.resets += 1

    def predict(self, neural_observations):
        step = self.engine.push(neural_observations[0])
        if not step.available or step.calibrating:
            raise ValueError("unexpected missing prediction or calibration")
        return step.prediction[None, :]

    def on_done(self, dones):
        pass


def check(key):
    mini = [load(key, a) for a in files(key, "minival")]
    check_runs(mini)
    full = {session(a["path"]): a for a in files(key)}
    fitting = {session(a["path"]) for a in split(key)[0]}
    audit = {}
    rows = []
    for r in mini:
        original = load(key, full[r.key], ephemeral=True)
        n = len(r.x)
        omit = n + 100
        if r.targets != original.targets or r.channel_key != original.channel_key:
            raise ValueError("source mismatch")
        same = np.all(r.x == original.x[:n], axis=1)
        union = r.mask & original.mask[:n]
        audit[r.key] = dict(
            bins=n,
            matching_counts=int(same.sum()),
            matching_mask=int(np.sum(r.mask == original.mask[:n])),
            common_targets=int(union.sum()),
            matching_targets=int(
                np.all(np.isclose(r.y[union], original.y[:n][union]), axis=1).sum()
            ),
            training_date=r.key in fitting,
            removed=omit if key != "m1b" and r.key in fitting else None,
        )
        print(key, r.key, audit[r.key], flush=True)
        if key == "m1b":
            continue
        if same.mean() < 0.95 or not np.array_equal(r.mask, original.mask[:n]):
            raise ValueError("unsupported overlap on " + r.key)
        if key == "m1a" and omit != CUTS[r.key]:
            raise ValueError("prefix size changed")
        if r.key in fitting:
            rows.append(original.trim(omit))
    if key == "m1b":
        return dict(prefix=audit)
    check_runs(rows)
    if {r.key for r in rows} != fitting or any(len(r.breaks()) for r in mini):
        raise ValueError("incomplete source or noncontiguous native stream")
    if key == "m2":
        eligible = training_rows(rows)
        base = fit(eligible, lags=TUNED_LAGS, penalty=TUNED_PENALTY)
        head, _ = train(eligible, base, "mlp")

        def create():
            return StartupMLP(base, head)

        task = FalconTask.m2
    else:
        root = Path("results/m1a")
        if json.loads((root / "decoder.json").read_text())["dates"] != sorted(fitting):
            raise ValueError("unexpected training dates")

        def create():
            return open_session(
                root, decoder="startup", cohort=key, channel_key=mini[0].channel_key
            )

        task = FalconTask.m1
    runs = defaultdict(list)
    for r in mini:
        engine = create()
        p = np.stack([engine.push(x).prediction for x in r.x])
        engine.close()
        if engine.requests or engine.abstentions:
            raise ValueError("unexpected intervention")
        runs[r.key[:8]].append((r.y, p, r.mask))
    scores = {
        day: r2(*(np.concatenate(v) for v in zip(*group)))
        for day, group in runs.items()
    }
    decoder = Adapter(task, create)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            EVAL_DATA_PATH=str(CACHE),
            GT_PATH=tmp + "/truth.pkl",
            PREDICTION_PATH_LOCAL=tmp + "/predictions.pkl",
        )
        result = FalconEvaluator(split=task.name, dataloader_workers=0).evaluate(
            decoder, phase="minival"
        )
    if decoder.resets != len(mini):
        raise ValueError("wrong number of source resets")
    m = result["submission_result"]["minival_split_" + task.name]
    v = list(scores.values())
    np.testing.assert_allclose(
        [m["Held In R2 Mean"], m["Held In R2 Std."]],
        [np.mean(v), np.std(v)],
        atol=1e-5,
        rtol=0,
    )
    return dict(
        prefix=audit,
        training=sorted(fitting),
        training_labels=sum(int(r.mask.sum()) for r in rows),
        resets=decoder.resets,
        independent_by_date=scores,
        native=m,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = {k: check(k) for k in ("m1a", "m1b", "m2")}
    Path("runs").mkdir(exist_ok=True)
    Path("runs/minival.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )

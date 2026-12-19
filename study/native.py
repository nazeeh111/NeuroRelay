"""Actual public FALCON minival using the upstream runner and its pickle scorer."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from falcon_challenge.config import FalconConfig, FalconTask
from falcon_challenge.evaluator import FalconEvaluator
from falcon_challenge.interface import BCIDecoder

from neurorelay import Stream, fit

from .recordings import CACHE, files, load


class Native(BCIDecoder):
    def __init__(self, model):
        super().__init__(FalconConfig(FalconTask.m1), batch_size=1)
        self.stream = Stream(model)

    def reset(self, dataset_tags):
        self.stream.reset()

    def predict(self, neural_observations):
        return self.stream.predict(neural_observations[0])[None, :]

    def on_done(self, dones):
        pass


def main():
    small = [load("m1a", a) for a in files("m1a", "minival")]
    train = load("m1a", files("m1a")[0])
    assert small[0].key == train.key and len(small) == 4
    # FALCON M1 smoketest is the beginning of calibration. Censor it plus
    # 2 s, before any fitting including the filters and standardization.
    n = len(small[0].x)
    cut = n + 100
    prefix = dict(
        spike_rows_matched=int(np.all(small[0].x == train.x[:n], axis=1).sum()),
        bins=n,
        mask_rows_matched=int(np.sum(small[0].mask == train.mask[:n])),
        omitted_training_bins=cut,
    )
    if prefix["spike_rows_matched"] < 0.95 * n:
        raise ValueError(f"expected prefix overlap missing: {prefix}")
    model = fit([train.rows(cut)])
    scores = []
    for r in small:
        d = Stream(model)
        p = np.stack([d.predict(u) for u in r.x])[r.mask]
        t = r.y[r.mask]
        scores.append(
            float(1 - np.square(t - p).sum() / np.square(t - t.mean(0)).sum())
        )
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            EVAL_DATA_PATH=str(CACHE),
            GT_PATH=tmp + "/truth.pkl",
            PREDICTION_PATH_LOCAL=tmp + "/predictions.pkl",
        )
        result = FalconEvaluator(split="m1", dataloader_workers=0).evaluate(
            Native(model), phase="minival"
        )
    metrics = result["submission_result"]["minival_split_m1"]
    np.testing.assert_allclose(metrics["Held In R2 Mean"], np.mean(scores), atol=1e-5)
    np.testing.assert_allclose(metrics["Held In R2 Std."], np.std(scores), atol=1e-5)
    report = dict(
        phase="public held-in minival only",
        training=train.key,
        excluded_prefix=prefix,
        metrics=metrics,
        independent_r2=scores,
        inputs=[r.audit() for r in small],
    )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/native.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Small explicit allowlist for the public evidence bundle.

This module never serializes a recording, inference cache or participant trace.
Network weights are independent of recording length and contain no examples.
"""

import hashlib
import json
import os

import numpy as np

from neurorelay import Model
from neurorelay.alternatives import Nonlinear

from .partition import fingerprint


def write_json(path, obj, *, compact=False):
    fmt = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(obj, allow_nan=False, **fmt) + "\n")


def save_heads(folder, heads):
    # Named model parameters only. Don't dump an engine's runtime state.
    mlp = heads["mlp"]
    np.savez_compressed(folder / "mlp.npz", a=mlp.a, b=mlp.b, c=mlp.c, d=mlp.d)
    mean, f, k, center = heads["kalman"]
    np.savez_compressed(
        folder / "kalman.npz", mean=mean, transition=f, gain=k, center=center
    )
    net, mu, sd = heads["spint"]
    weights = {name: value.detach().numpy() for name, value in net.named_parameters()}
    np.savez_compressed(folder / "spint.npz", mu=mu, sd=sd, **weights)
    for name in ("mlp", "kalman", "spint"):
        with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
            for key in data.files:
                if data[key].dtype.kind != "f" or not np.isfinite(data[key]).all():
                    raise ValueError("non-numeric parameter")


def reload(folder, heads, manifest):
    model = Model.load(folder / "decoder.npz")
    if fingerprint(model) != manifest["parameters_sha256"]:
        raise ValueError("model fingerprint failure")
    with np.load(folder / "mlp.npz", allow_pickle=False) as f:
        mlp = Nonlinear(**dict(f))
    with np.load(folder / "kalman.npz", allow_pickle=False) as f:
        kalman = tuple(f[key] for key in ("mean", "transition", "gain", "center"))
    # Check all SPINT parameter tensors against trained state. Never load a pickle.
    net, _, _ = heads["spint"]
    with np.load(folder / "spint.npz", allow_pickle=False) as f:
        for name, p in net.named_parameters():
            np.testing.assert_array_equal(f[name], p.detach().numpy())
        spint = (net, f["mu"], f["sd"])
    return model, dict(mlp=mlp, kalman=kalman, spint=spint)


def receipt(folder):
    allowed = {
        "report.json",
        "windows.json",
        "decoder.json",
        "decoder.npz",
        "mlp.npz",
        "spint.npz",
        "kalman.npz",
    }
    if {p.name for p in folder.iterdir()} != allowed:
        raise ValueError("unreviewed object in report directory")
    checks = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()
    }
    write_json(
        folder / "receipt.json",
        dict(
            code=os.environ.get("GITHUB_SHA", "local"),
            run=os.environ.get("GITHUB_RUN_ID", "local"),
            files=checks,
        ),
    )

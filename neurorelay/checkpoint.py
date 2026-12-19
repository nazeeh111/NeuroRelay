"""Network-free loading for the screened checkpoints accompanying the study."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .adaptation import Limits
from .alternatives import MLP, Kalman, Nonlinear, StartupMLP
from .controller import Controller
from .decoder import Model


def _member(folder, receipt, name):
    p = folder / name
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != receipt["files"][name]:
            raise ValueError("checkpoint checksum mismatch for " + name)
    return p


def open_session(
    directory,
    *,
    decoder="ridge",
    policy=None,
    handoff=None,
    ordinal=1,
    cohort=None,
    channel_key=None,
    spint_source="private/upstream/spint.py",
):
    """Open one recording with fresh runtime state and no training examples.

    Use a trusted copy of the repository or its evidence branch. Compare the
    cohort and ordered-channel digest with the source when they are known.
    """
    if handoff is not None and (
        decoder != "startup" or policy not in (None, "no_request")
    ):
        raise ValueError("handoff requires startup without requests")
    root = Path(directory)
    receipt = json.loads((root / "receipt.json").read_text())
    meta = json.loads(_member(root, receipt, "decoder.json").read_text())
    if cohort is not None and cohort != meta["cohort"]:
        raise ValueError("checkpoint belongs to a different cohort")
    if channel_key is not None and channel_key != meta["order"]:
        raise ValueError("unexpected unit or electrode order")
    model = Model.load(_member(root, receipt, "decoder.npz"))
    limits = Limits(**meta["limits"])
    if decoder == "ridge":
        return Controller(model, policy or "relay", limits=limits, ordinal=ordinal)
    if decoder in ("mlp", "startup", "clipped"):
        with np.load(_member(root, receipt, "mlp.npz"), allow_pickle=False) as arrays:
            head = Nonlinear(**dict(arrays))
        if decoder == "clipped":
            from .handoff import ClippedMLP

            return ClippedMLP(model, head, policy or "no_request", limits=limits)
        if handoff is not None:
            from .handoff import HandoffMLP

            return HandoffMLP(model, head, handoff, limits=limits)
        if decoder == "startup":
            return StartupMLP(
                model, head, policy or "running", limits=limits, ordinal=ordinal
            )
        return MLP(model, head, policy or "running", limits=limits, ordinal=ordinal)
    if policy is not None:
        raise ValueError("Kalman and SPINT do not implement a separate request policy")
    if decoder == "kalman":
        with np.load(
            _member(root, receipt, "kalman.npz"), allow_pickle=False
        ) as arrays:
            params = tuple(arrays[k] for k in ("mean", "transition", "gain", "center"))
        return Kalman(params, limits)
    if decoder == "spint":
        from .spint import restore

        return restore(
            _member(root, receipt, "spint.npz"), spint_source, limits, model.channels
        )
    raise ValueError("unsupported decoder")

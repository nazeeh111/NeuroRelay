"""Strictly pinned, optional CPU SPINT adapter for the public experiment."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

from .alternatives import Passive
from .controller import WINDOW, Step

HISTORY = 50
SPINT_SHA = "855b9d06e9c22ca1c1ded78df4ec15af875707bace78b5528499f05f7a212519"


def spint_type(source="private/upstream/spint.py"):
    path = Path(source)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPINT_SHA:
        raise ValueError("wrong upstream SPINT file")
    spec = importlib.util.spec_from_file_location("upstream_spint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SpintModel


def architecture(out, source="private/upstream/spint.py"):
    return spint_type(source)(
        model_dim=64,
        num_covariates=out,
        window_size=HISTORY,
        num_heads=4,
        num_layers=1,
        num_id_layers=2,
        dynamic_dropout=True,
        dynamic_dropout_low=0.0,
        dynamic_dropout_high=0.35,
        tf_drop_rate=0.1,
    )


class Spint(Passive):
    """Reduced, streaming upstream architecture. This is not the paper's training recipe."""

    policy = "spint"

    def __init__(self, trained, limits, n_channels):
        self.net, self.mu, self.sd = trained
        self.channels = n_channels
        super().__init__(self.mu, limits)

    def interrupt(self):
        self.ring = np.zeros((1, HISTORY, self.channels), np.float32)
        self.collection = np.zeros((1, WINDOW, self.channels), np.float32)
        self.context = torch.zeros(1, 5, 100, self.channels)
        self.pos = 0

    @property
    def active(self):
        return self.context

    def push(self, counts, *, feedback=None):
        sample = super().push(counts, feedback=feedback)
        if counts is not None and self.pos == 0:
            event = dict(
                start=self.t - WINDOW,
                end=self.t,
                action="context",
                changed=True,
                raw=None,
                corrected=None,
                phase=None,
                request=None,
                valid=WINDOW,
                streak=0,
            )
            return Step(sample.prediction, True, False, event)
        return sample

    def previous_predictions(self, x, gap, old):
        # The full preceding block is contiguous by construction.
        s = x[gap - HISTORY + 1 : gap + WINDOW].astype(np.float32)
        view = np.lib.stride_tricks.sliding_window_view(s, HISTORY, axis=0).transpose(
            0, 2, 1
        )
        out = []
        for i in range(0, len(view), 64):
            batch = torch.from_numpy(view[i : i + 64].copy())
            pred = self.net(batch, old.expand(len(batch), -1, -1, -1))[:, -1]
            out.append(pred.detach().numpy())
        return np.concatenate(out) * self.sd + self.mu

    def predict(self, counts):
        self.ring[0, :-1] = self.ring[0, 1:]
        self.ring[0, -1] = counts
        prediction = self.net(torch.from_numpy(self.ring), self.context)
        self.collection[0, self.pos] = counts
        self.pos += 1
        if self.pos == WINDOW:
            self.context = torch.from_numpy(
                self.collection.copy().reshape(1, 5, 100, self.channels)
            )
            self.pos = 0
        return prediction[0, -1].detach().numpy() * self.sd + self.mu


def restore(path, source, limits, channels):
    with np.load(path, allow_pickle=False) as arrays:
        mu, sd = arrays["mu"], arrays["sd"]
        net = architecture(len(mu), source)
        weights = {
            name: torch.from_numpy(arrays[name])
            for name in arrays.files
            if name not in ("mu", "sd")
        }
    net.load_state_dict(weights, strict=True)
    net.eval()
    net.requires_grad_(False)
    return Spint((net, mu, sd), limits, channels)

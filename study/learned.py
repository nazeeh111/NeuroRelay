"""Train from scratch, with equal label indices, seeds and pass counts for both networks."""

import hashlib
import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neurorelay.alternatives import Nonlinear, Passive
from neurorelay.controller import WINDOW, Step
from neurorelay.decoder import bank

SPINT_SHA = "855b9d06e9c22ca1c1ded78df4ec15af875707bace78b5528499f05f7a212519"
SEED = 2803
EPOCHS = 2
BATCH = 64
HISTORY = 50


def spint_type():
    path = Path("private/upstream/spint.py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPINT_SHA:
        raise ValueError("wrong upstream SPINT file")
    spec = importlib.util.spec_from_file_location("upstream_spint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SpintModel


def seed():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def contexts(x):
    """Each block sees the previous complete block, split into five 2-s snippets."""
    nc = x.shape[1]
    blocks = x[: len(x) // WINDOW * WINDOW].reshape(-1, 5, 100, nc)
    return np.concatenate((np.zeros((1, 5, 100, nc), np.float32), blocks))


def train(runs, base, kind):
    seed()
    assert kind in ("spint", "mlp")
    out = base.intercept.size
    y_train = np.concatenate([y[mask] for _, y, mask in runs])
    mu = y_train.mean(0)
    sd = y_train.std(0).clip(min=1e-7)
    if kind == "mlp":
        net = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(base.weight.shape[0], 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, out),
        )
    else:
        net = spint_type()(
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
        net.eval()
        with torch.no_grad():
            net(
                torch.zeros(1, HISTORY, base.channels),
                torch.zeros(1, 5, 100, base.channels),
            )
    net.train()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.002 if kind == "mlp" else 0.0006, weight_decay=0.001
    )
    rng = np.random.default_rng(SEED)
    prepared = []
    for x, y, mask in runs:
        ids = np.flatnonzero(mask)
        if kind == "mlp":
            f = bank(x, base.lags)
            features = ((f - base.mean) / base.scale).astype(np.float32)
            context = None
        else:
            padded = np.pad(x.astype(np.float32), ((HISTORY - 1, 0), (0, 0)))
            features = np.lib.stride_tricks.sliding_window_view(
                padded, HISTORY, axis=0
            ).transpose(0, 2, 1)
            context = contexts(x.astype(np.float32))
        prepared.append((features, context, ((y - mu) / sd).astype(np.float32), ids))
    steps = 0
    for epoch in range(EPOCHS):
        schedule = []
        for k, (_, _, _, ids) in enumerate(prepared):
            order = rng.permutation(ids)
            schedule.extend(
                (k, order[i : i + BATCH]) for i in range(0, len(order), BATCH)
            )
        rng.shuffle(schedule)
        for k, ii in schedule:
            features, context, y, ids = prepared[k]
            xx = torch.from_numpy(features[ii])
            target = torch.from_numpy(y[ii])
            optimizer.zero_grad(set_to_none=True)
            if kind == "mlp":
                pred = net(xx)
            else:
                pred = net(xx, torch.from_numpy(context[ii // WINDOW]))[:, -1, :]
            loss = torch.mean((pred - target) ** 2)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            steps += 1
    net.eval()
    if kind == "mlp":
        head = Nonlinear(
            net[1].weight.detach().numpy().T.astype(float),
            net[1].bias.detach().numpy().astype(float),
            net[4].weight.detach().numpy().T * sd,
            net[4].bias.detach().numpy() * sd + mu,
        )
        return head, steps
    return (net, mu, sd), steps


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

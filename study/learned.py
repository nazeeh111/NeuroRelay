"""Train from scratch, with equal label indices, seeds and pass counts for both networks."""

import random

import numpy as np
import torch
from torch import nn

from neurorelay.alternatives import Nonlinear
from neurorelay.controller import WINDOW
from neurorelay.decoder import bank
from neurorelay.spint import HISTORY, architecture

SEED = 2803
EPOCHS = 2
BATCH = 64


def seed(value=SEED):
    random.seed(value)
    torch.manual_seed(value)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def contexts(x):
    """Each block sees the previous complete block, split into five 2-s snippets."""
    nc = x.shape[1]
    blocks = x[: len(x) // WINDOW * WINDOW].reshape(-1, 5, 100, nc)
    return np.concatenate((np.zeros((1, 5, 100, nc), np.float32), blocks))


def train(runs, base, kind, *, seed_value=SEED):
    seed(seed_value)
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
        net = architecture(out)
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
    rng = np.random.default_rng(seed_value)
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

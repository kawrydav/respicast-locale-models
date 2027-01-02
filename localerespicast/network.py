"""The third model: a small neural network (PyTorch), started from random weights and trained only on the hub's numbers.

It learns from all countries' ILI and ARI together, then a little more from each country alone. The forecast is the average of several networks
that differ in their random start.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.stats import norm

from .data import KINDS
from .model import ENOUGH, LEVELS, STEPS, join

PASSES = ((14, .004), (6, .001))   # all countries together: passes over the data, learning rate
OWN = (6, .0005)                   # then each country alone


def network(E: dict, need: dict, starts: int = 8, kinds=KINDS) -> dict:
    import torch
    nn = torch.nn
    torch.set_num_threads(1)   # small steps: more threads do not help, and the result stays the same everywhere
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    X, y = join(E.values())
    middle, spread, size = np.nan_to_num(np.nanmean(X, 0)), np.nan_to_num(np.nanstd(X, 0)) + 1e-6, T(np.nanstd(y, 0))
    levels = T(LEVELS)

    def inputs(X, kind):   # the clues, and which illness it is (the third place is unused; it was there in the backtest)
        return T(np.c_[np.clip(np.nan_to_num((X - middle) / spread), -5, 5), np.eye(3)[[kinds.index(k) for k in kind]]])

    def new(seed):
        torch.manual_seed(seed)
        n = nn.Sequential(nn.Linear(len(middle) + 3, 64), nn.SiLU(), nn.Dropout(.15), nn.Linear(64, 64), nn.SiLU(), nn.Dropout(.15),
                          nn.Linear(64, STEPS * 23))
        nn.init.zeros_(n[-1].weight)
        with torch.no_grad():
            n[-1].bias.copy_((T(norm.ppf(LEVELS)) * .8).repeat(STEPS))
        return n

    def fit(n, X, y, passes, rate, batch=512):
        n.train()
        o = torch.optim.AdamW(n.parameters(), lr=rate, weight_decay=.01)
        plan = torch.optim.lr_scheduler.OneCycleLR(o, rate, total_steps=passes * -(-len(X) // batch))
        for _ in range(passes):
            for i in torch.randperm(len(X)).split(batch):
                there = torch.isfinite(y[i])
                said = n(X[i] + .2 * torch.randn_like(X[i])).view(-1, STEPS, 23) * size[None, :, None]
                d = torch.nan_to_num(y[i])[..., None] - said
                loss = (torch.maximum(levels * d, (levels - 1) * d).mean(-1) * there).sum() / there.sum()
                o.zero_grad()
                loss.backward()
                o.step()
                plan.step()
        return n.eval()

    every, growth = inputs(X, [k[0] for k, v in E.items() for _ in range(len(v[0]))]), T(y)
    base = []
    for seed in range(starts):
        n = new(seed)
        for passes, rate in PASSES:
            n = fit(n, every, growth, passes, rate)
        base.append(n)
    out = {}
    for k, newest in need.items():
        nets = base
        if k in E and len(E[k][0]) >= ENOUGH:
            torch.manual_seed(1)
            own = inputs(E[k][0], [k[0]] * len(E[k][0])), T(E[k][1])
            nets = [fit(copy.deepcopy(n), *own, *OWN, batch=64) for n in base]
        x = inputs(newest[None], [k[0]])
        with torch.no_grad():
            out[k] = np.sort(np.mean([n(x).view(STEPS, 23).numpy() for n in nets], 0) * size.numpy()[:, None], 1)
    return out

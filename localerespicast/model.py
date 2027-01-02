"""The common scale, the clues, and two of the three models: a regression and quantile trees.

Everything is learned from all countries' ILI and ARI together. Each model predicts the growth (on the log scale) from a country's newest number
to 1 to 7 weeks later, as 23 quantiles. "Lessons" are {(kind, country): (clues, growth)}; "need" is {(kind, country): newest clues}.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import KINDS, PAUSE

LEVELS = np.array([.01, .025, *np.arange(.05, .951, .05), .975, .99]).round(3)
STEPS = 7
TREE_LEVELS = [.025, .1, .25, .5, .75, .9, .975]
TREES = 200
ENOUGH = 60   # weeks a country needs before the models are adjusted to it
REGRESSION_CLUES = [0, 1, 3, 8, 9, 11, 15, 16, 17, 18, 19, 20]   # growth over 1, 2, 4 weeks (own and all countries), level against the past, season


def rescale(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Log numbers on a common scale where 100 is the country's own 95th percentile so far (lockdown months left out), and that percentile.
    Countries count visits very differently: Malta reports over 10,000 per 100,000 in weeks when England reports 30."""
    q = t[(t.index < PAUSE[0]) | (t.index > PAUSE[1])].quantile(.95)
    q = q.where(q > 0, t.max()).clip(lower=1e-3)
    return np.log1p(100 * t / q), q


def lags(a):
    return np.stack([np.r_[np.full(k, np.nan), a[:-k]] - a for k in range(1, 8)], 1)


def clues(L: pd.DataFrame) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]]:
    """{country: (weeks, clues, log numbers)}. The 21 clues: the past 7 weeks against now, now, the same 7 weeks for the average of all countries,
    now against the country's own average and its past year, and the time of year (4)."""
    y = np.asarray(L.index.day_of_year) * 2 * np.pi / 365.25
    season = np.stack([f(k * y) for k in (1, 2) for f in (np.sin, np.cos)], 1)
    growth = L.diff()
    mean = growth.mean(axis=1).fillna(0)
    if len(L) > 1 and growth.iloc[-1].notna().sum() < min(5, L.shape[1]):   # a newest week with only a few countries does not stand for all of Europe
        mean.iloc[-1] = mean.iloc[-2]
    everyone = lags(mean.cumsum().to_numpy())
    out = {}
    for c in L:
        a = L[c].to_numpy(float)
        s = pd.Series(a).interpolate(limit=2, limit_area="inside")   # gaps of one or two weeks, for the clues only
        b = s.to_numpy()
        out[c] = L.index, np.c_[lags(b), b, everyone, s - s.expanding(20).mean(), s - s.rolling(52, min_periods=20).mean(), season], a
    return out


def lessons(table) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Weeks with a number, the two weeks before it, and something to predict."""
    out = {}
    for c, (weeks, X, a) in table.items():
        a = np.where((weeks >= PAUSE[0]) & (weeks <= PAUSE[1]), np.nan, a)
        y = np.stack([np.r_[a[k:], np.full(k, np.nan)] - a for k in range(1, STEPS + 1)], 1)
        ok = np.isfinite(y).any(1) & np.isfinite(X[:, :2]).all(1)
        if ok.any():
            out[c] = X[ok], np.clip(y[ok], -3, 3)
    return out


def join(parts):
    return [np.concatenate(z) for z in zip(*parts)]


def regression(E: dict, need: dict) -> dict:
    """Ridge regression: weights learned from all countries together, then moved toward a country's own as far as its past supports."""
    pick = lambda x: np.nan_to_num(np.clip(x[..., REGRESSION_CLUES], -5, 5))
    size = pick(join(E.values())[0]).std(0) + 1e-6
    I, out = np.eye(len(REGRESSION_CLUES)), {k: np.empty((STEPS, 23)) for k in need}
    for h in range(STEPS):
        A, b, D = 0, 0, {}
        for c, (X, y) in E.items():
            g = np.isfinite(y[:, h])
            if g.sum() >= 10:
                x, t = pick(X[g]) / size, y[g, h]
                D[c] = x, t
                x, t = x - x.mean(0), t - t.mean()
                A, b = A + x.T @ x, b + x.T @ t
        shared = np.linalg.solve(A + 10 * I, b)
        misses = [t - x @ shared for x, t in D.values()]
        spread = np.quantile(np.concatenate([e - e.mean() for e in misses]), LEVELS)
        for k, newest in need.items():
            x = pick(newest) / size
            if k in D and len(D[k][1]) >= ENOUGH:
                X, y = D[k]
                mx, my = X.mean(0), y.mean()
                Q = X - mx
                w = shared + np.linalg.solve(Q.T @ Q + 300 * I, Q.T @ (y - my - Q @ shared))
                out[k][h] = my + (x - mx) @ w + np.quantile(y - my - Q @ w, LEVELS)
            else:
                out[k][h] = x @ shared + spread
    return out


def widen(q: np.ndarray) -> np.ndarray:
    """From the 7 levels of the trees to all 23, along straight lines on the scale of a bell curve."""
    z, zz = norm.ppf(TREE_LEVELS), norm.ppf(LEVELS)
    q = np.sort(q, -1)
    out = np.apply_along_axis(lambda r: np.interp(zz, z, r), -1, q)
    low, high = zz < z[0], zz > z[-1]
    out[..., low] = q[..., :1] + (zz[low] - z[0]) * (q[..., 1:2] - q[..., :1]) / (z[1] - z[0])
    out[..., high] = q[..., -1:] + (zz[high] - z[-1]) * (q[..., -1:] - q[..., -2:-1]) / (z[-1] - z[-2])
    return out


def trees(E: dict, need: dict, kinds=KINDS) -> dict:
    """LightGBM quantile trees on all countries together, with the kind of illness and the number of weeks ahead as further clues."""
    def long(X, y, kind):
        r, s = np.nonzero(np.isfinite(y))
        return np.c_[X[r], np.full(len(r), kinds.index(kind)), s + 1], y[r, s]
    X, y = join([long(*v, k[0]) for k, v in E.items()])
    P = np.concatenate([np.c_[np.tile(np.r_[x, kinds.index(k[0])], (STEPS, 1)), np.arange(1, STEPS + 1)] for k, x in need.items()])
    d = lgb.Dataset(X, y, params=dict(verbose=-1, max_bin=63))
    p = dict(objective="quantile", num_leaves=15, learning_rate=.05, min_data_in_leaf=100, feature_fraction=.7, bagging_fraction=.7, bagging_freq=1,
             lambda_l2=1, num_threads=1, verbose=-1, max_bin=63, seed=0, feature_pre_filter=False)
    q = np.stack([lgb.train(p | dict(alpha=a), d, TREES).predict(P) for a in TREE_LEVELS], -1)
    return dict(zip(need, widen(q).reshape(len(need), STEPS, 23)))

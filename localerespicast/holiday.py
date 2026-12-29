"""Doctors' offices close around Christmas and New Year, so fewer visits are reported although no fewer people are ill.

Closed days: December 24, 25, 26, 31 and January 1, when they fall on Monday to Friday. Each country's fall per closed day is learned from its
earlier years. The models see the numbers without the fall; it is put back into the forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import WEEK

DAYS = ((12, 24), (12, 25), (12, 26), (12, 31), (1, 1))
PULL = 26   # weight of the average of all countries: about two winters


def closed(weeks) -> np.ndarray:
    """Number of closed weekdays in each week (named by its Sunday)."""
    return np.array([sum((d.month, d.day) in DAYS for d in (pd.Timestamp(w) - pd.Timedelta(days=k) for k in range(2, 7))) for w in weeks], float)


def learn(t: pd.DataFrame) -> tuple[pd.Series, float]:
    """({country: change of the log number per closed day}, how much the change differs from year to year beyond ordinary weeks).
    Changes are measured from a straight line between the week before Christmas week and the second week after it."""
    L = np.log(t.clip(lower=1e-9) + .01 * t.quantile(.95))
    n = pd.Series(closed(t.index), t.index)
    found, usual = [], []
    for year in range(2014, t.index[-1].year + 1):
        christmas = pd.Timestamp(year, 12, 25)
        sunday = christmas + pd.Timedelta(days=(6 - christmas.weekday()) % 7)
        if year == 2020 or sunday - WEEK not in L.index or sunday + 2 * WEEK not in L.index:
            continue
        for shift, to in ((0, found), (-5, usual)):   # five weeks earlier: what such changes look like without holidays
            s = sunday + shift * WEEK
            if s - WEEK not in L.index:
                continue
            a, b = L.loc[s - WEEK], L.loc[s + 2 * WEEK]
            for k in (0, 1):
                d = (L.loc[s + k * WEEK] - a - (b - a) * (k + 1) / 3).clip(-1.2, 1.2).dropna()
                to += [(c, n[s + k * WEEK], v) for c, v in d.items()]
    if not found:
        return pd.Series(0., t.columns), 0.
    r = pd.DataFrame(found, columns=["c", "n", "d"])
    every = (r.n * r.d).sum() / max((r.n ** 2).sum(), 1)
    g = r.assign(nd=r.n * r.d, nn=r.n ** 2).groupby("c")[["nd", "nn"]].sum()
    per_day = ((g.nd + PULL * every) / (g.nn + PULL)).reindex(t.columns).fillna(every)
    miss = (r.d - r.n * r.c.map(per_day))[r.n > 0]
    ordinary = pd.DataFrame(usual, columns=["c", "n", "d"]).d.var() if usual else 0.
    return per_day, float(np.sqrt(max(miss.var() - ordinary, .01)))

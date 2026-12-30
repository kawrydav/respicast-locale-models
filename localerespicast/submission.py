"""Puts the models together into the hub's submission file."""
from __future__ import annotations

import tomllib
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import national
from .data import DATA, KINDS, known, target_weeks
from .holiday import closed, learn
from .model import LEVELS, STEPS, clues, lessons, regression, rescale, trees
from .network import network
from .revisions import correct, usual_changes

ROOT = Path(__file__).resolve().parents[1]
CENTRAL = ZoneInfo("Europe/Berlin")
OLDEST = 21   # a country is forecast if its newest number is at most this many days older than the first week to forecast


def load_config(path: Path = ROOT / "settings.toml") -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def due(origin) -> datetime:
    d = pd.Timestamp(origin).date()
    return datetime(d.year, d.month, d.day, 23, 59, tzinfo=CENTRAL)


def current_round(now: datetime) -> date:
    """The coming Wednesday, today included until the deadline."""
    now = now.astimezone(CENTRAL)
    day = now.date() + timedelta(days=(2 - now.weekday()) % 7)
    return day if now < due(day) else day + timedelta(days=7)


def model_id(config: dict) -> str:
    return f"{config['submission']['team']}-{config['submission']['model']}"


def file_name(config: dict, origin) -> str:
    return f"{pd.Timestamp(origin).date()}-{model_id(config)}.csv"


def build(config: dict, origin, folder: Path = DATA, found: dict | None = None) -> tuple[pd.DataFrame, list[str]]:
    """(the submission table, things worth a look). found: numbers straight from national institutes (national.py)"""
    weeks, E, need, start, out, notes = target_weeks(origin, folder), {}, {}, {}, {}, []
    for kind in KINDS:
        t, new, lines = national.add(known(origin, kind, folder), kind, found or {})
        print(*lines, sep="\n", end="\n" if lines else "")
        out |= {(kind, c): v for c, v in new.items()}
        t = correct(t, usual_changes(origin, kind, folder), leave=[c for c in new if c in national.REVISED])
        per_day, unsure = learn(t)
        L, q = rescale(t / np.exp(np.outer(closed(t.index), per_day.to_numpy())))
        table = clues(L)
        E |= {(kind, c): v for c, v in lessons(table).items()}
        for c, (wk, X, a) in table.items():
            i = np.flatnonzero(np.isfinite(a))
            if len(i) and (weeks[1] - wk[i[-1]]).days <= OLDEST:
                need[kind, c] = X[i[-1]]
                start[kind, c] = wk[i[-1]], a[i[-1]], q[c], per_day[c], unsure
    if not need:
        raise ValueError("No country has recent numbers")
    said = [regression(E, need), trees(E, need)]
    try:
        said.append(network(E, need, config["network"]["starts"]))
        print(f"Neural network used ({config['network']['starts']} random starts)")
    except Exception as e:   # the other two go on without it
        print(f"WARNING: the forecast is made without the neural network: {e}")
        notes.append(f"made without the neural network: {e}")
    rows, z = [], norm.ppf(LEVELS)
    for (kind, c) in sorted(need):
        newest, a, q, per_day, unsure = start[kind, c]
        for h, week in weeks.items():
            step, n = (week - newest).days // 7, closed([week])[0]
            if step == 0 and (kind, c) in out:   # already published: the number itself, with room for later corrections
                number, mean, spread = out[kind, c]
                parts = [np.log1p(number * np.exp(mean + z * spread))]
            elif 1 <= step <= STEPS:
                parts = []
            else:
                continue
            for m in said if step else []:
                x = np.sort(m[kind, c][step - 1])
                if n:   # the fall differs from year to year, which widens the range
                    x = x[11] + np.sign(x - x[11]) * np.sqrt((x - x[11]) ** 2 + (z * unsure) ** 2)
                parts.append(np.log1p(np.maximum(np.expm1(x + a), 0) * q / 100 * np.exp(per_day * n)))
            value = np.maximum(np.expm1(np.mean(parts, 0)), 0).round(4)
            rows.append(pd.DataFrame({"origin_date": str(pd.Timestamp(origin).date()), "target": f"{kind} incidence", "target_end_date": str(week.date()),
                                      "horizon": h, "location": c, "output_type": "quantile", "output_type_id": [f"{v:g}" for v in LEVELS], "value": value}))
    table = pd.concat(rows, ignore_index=True)
    check(table)
    return table, notes


def check(t: pd.DataFrame) -> None:
    v = t["value"].to_numpy(float).reshape(-1, len(LEVELS))
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("Forecast has missing or negative values")
    if (np.diff(v, axis=1) < 0).any():
        raise ValueError("Quantiles are not in increasing order")
    if t.duplicated(["target", "location", "horizon", "output_type_id"]).any():
        raise ValueError("A forecast is there twice")

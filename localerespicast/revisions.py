"""Many countries change their newest numbers later, often in the same way each time: Cyprus's first numbers are usually raised by about half,
Belgium's by a sixth to a quarter. The hub keeps dated copies of its data, so each country's usual change can be learned: by how many weeks old a number is
and whether it was already changed since it was first published. The models then see the numbers as they will probably end up."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA, WEEK, copies, read

AGES = 9    # numbers up to this many weeks old are corrected; older ones count as final
PULL = 6    # weeks of "no change" added to each country's record, so that a few cases do not count for much


def record(origin, kind: str, folder: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(every recent number in every dated copy from before the deadline day, the newest copy)"""
    files = {d: n for d, n in copies((p.name for p in (folder / "ERVISS").glob("*.csv")), kind).items() if d < pd.Timestamp(origin)}
    first, rows, t = {}, [], None
    for day, name in files.items():
        t = read(folder / "ERVISS" / name)
        for c in t:
            for week, x in t.loc[t.index > day - (AGES + 1) * WEEK, c].dropna().items():
                x0 = first.setdefault((c, week), x)
                rows.append((c, day, week, (day - week).days // 7, abs(np.log((x + 1) / (x0 + 1))) > .02, x))
    return (pd.DataFrame(rows, columns=["country", "day", "week", "age", "changed", "number"]), t) if rows else None


def usual_changes(origin, kind: str, folder: Path = DATA) -> dict[str, pd.Series]:
    """{country: change of the log number still to be expected, by week}"""
    got = record(origin, kind, folder)
    if got is None:
        return {}
    r, newest = got
    day, group = r["day"].max(), ["country", "age", "changed"]
    old = r[(r["day"] < day) & (r["day"] > r["day"].min()) & (r["week"] <= day - AGES * WEEK)]
    final = newest.stack().reindex(pd.MultiIndex.from_arrays([old["week"], old["country"]])).to_numpy()
    old = old.assign(z=np.clip(np.log((final + 1) / (old["number"] + 1)), -1.5, 1.5)).dropna(subset=["z"])
    g = old.groupby(group)["z"].agg(["sum", "count"])
    now = r[r["day"] == day].join(g, on=group)
    now["z"] = (now["sum"] / (now["count"] + PULL)).fillna(0)
    return {c: x.set_index("week")["z"] for c, x in now.groupby("country")}


def correct(t: pd.DataFrame, changes: dict[str, pd.Series], leave=()) -> pd.DataFrame:
    """leave: countries whose recent numbers come from their own institute and are corrected there"""
    t = t.copy()
    for c, z in changes.items():
        if c in t and c not in leave:
            t[c] *= np.exp(z.reindex(t.index).fillna(0))
    return t

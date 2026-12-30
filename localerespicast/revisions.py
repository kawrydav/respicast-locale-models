"""Many countries change their newest numbers later, often in the same way each time: Cyprus's first numbers are usually raised by about half,
Belgium's by a sixth to a quarter. The hub keeps dated copies of its data, so each country's usual change can be learned: by how many weeks old a number is
and whether it was already changed since it was first published. The models then see the numbers as they will probably end up."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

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
    out = {c: x.set_index("week")["z"] for c, x in now.groupby("country")}
    if kind == "ARI" and "CY" in out:
        z = cyprus(origin, folder)
        if z is None:
            print("Cyprus: no recent numbers by age, so its usual change is used")
        else:
            print(f"Cyprus: incomplete by its age groups: {', '.join(str(w.date()) for w in z.index[z > .1]) or 'no week'}")
            out["CY"] = z
    return out


def correct(t: pd.DataFrame, changes: dict[str, pd.Series], leave=()) -> pd.DataFrame:
    """leave: countries whose recent numbers come from their own institute and are corrected there"""
    t = t.copy()
    for c, z in changes.items():
        if c in t and c not in leave:
            t[c] *= np.exp(z.reindex(t.index).fillna(0))
    return t


# --- Cyprus: how complete is a number? ---
# Cyprus reports the share of doctor visits that are for ARI. Its first numbers seem to lack many of the visits by children, who have the most: the rates by age are
# already close to final, but the total is far below what they imply. That shows which totals are still incomplete.
SEEN = Path(__file__).with_name("cyprus_completeness.csv")   # what each of the ECDC's dated copies said, so that old copies need no download
YOUNG_TO_OLD = ["0-4", "5-14", "15-64", "65+"]
LOW = -.12   # a total this far (on the log scale) below what the age rates imply is incomplete


def completeness(day, ages: pd.DataFrame) -> pd.DataFrame:
    """For one dated copy (rows: weeks, columns: age groups and total): its recent totals, per 100,000 as in the hub, and whether each is incomplete.
    The mix of ages is learned from weeks at least AGES weeks old."""
    day, v = pd.Timestamp(day), ages.dropna(subset=[*YOUNG_TO_OLD, "total"])
    v = v[v["total"] > 0]
    old = v[v.index <= day - AGES * WEEK].iloc[-104:]
    if len(old) < 15:
        return pd.DataFrame(columns=["day", "week", "number", "incomplete"])
    mix = lambda x: nnls(x[YOUNG_TO_OLD].to_numpy() / x["total"].to_numpy()[:, None], np.ones(len(x)))[0]
    gap = np.log(old["total"] / (old[YOUNG_TO_OLD].to_numpy() @ mix(old)))
    gap = (gap - gap.median()).abs()
    w = mix(old[gap < 2 * max(1.48 * gap.median(), .02)])   # once more without the odd weeks
    new = v[v.index > day - (AGES + 1) * WEEK]
    return pd.DataFrame({"day": day, "week": new.index, "number": (new["total"] * 1000).round(1).to_numpy(),
                         "incomplete": np.log(new["total"].to_numpy() / (new[YOUNG_TO_OLD].to_numpy() @ w)) < LOW})


def cyprus(origin, folder: Path = DATA, seen: Path = SEEN) -> pd.Series | None:
    """Change still to be expected for Cyprus's ARI, by week, or None without recent age data. Incomplete totals change like earlier incomplete ones."""
    origin, files = pd.Timestamp(origin), copies((p.name for p in (folder / "ERVISS").glob("*.csv")), "ARI")
    parts = [pd.read_csv(seen, parse_dates=["day", "week"])] if seen.exists() else []
    parts += [completeness(p.stem, pd.read_csv(p, index_col="week", parse_dates=["week"])) for p in sorted((folder / "ages").glob("*.csv"))]
    parts = [p for p in parts if len(p)]
    hub = [n for d, n in files.items() if d < origin]
    if not parts or not hub:
        return None
    r = pd.concat(parts).drop_duplicates(["day", "week"], keep="last").sort_values(["day", "week"])
    r = r[r["day"] < origin].astype({"incomplete": bool})
    final = read(folder / "ERVISS" / hub[-1])
    if r.empty or r["day"].max() < origin - pd.Timedelta(days=13) or "CY" not in final:
        return None
    final, day = final["CY"].dropna(), r["day"].max()
    r["age"] = ((r["day"] - r["week"]).dt.days // 7).clip(2, 5)
    old = r[(r["day"] < day) & (r["week"] <= day - AGES * WEEK)]
    old = old.assign(z=np.clip(np.log((final.reindex(old["week"]).to_numpy() + 1) / (old["number"].to_numpy() + 1)), -1.5, 1.5)).dropna(subset=["z"])
    out = {}
    for x in r[r["day"] == day].itertuples():
        if x.week in final.index and abs(np.log((final[x.week] + 1) / (x.number + 1))) <= .02:   # the hub has the same number
            like = old[old["incomplete"] & (old["age"] == x.age)] if x.incomplete else old[~old["incomplete"]]
            like = like.drop_duplicates("week")["z"]
            out[x.week] = like.sum() / (len(like) + (2 if x.incomplete else PULL))
    return pd.Series(out, dtype=float) if out else None

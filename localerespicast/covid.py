"""COVID hospital admissions: weekly numbers for the countries that report them, for the hub's sister RespiCast-Covid19.

The same three models as for ILI and ARI, learned from all countries' admissions together. Three things differ: the clues hold no time of year (COVID
also comes in summer), the trees and the network also see the share of positive lab tests, and the range grows with how unsteady a country's later
changes were. Numbers that are far too low because most reports are still missing are replaced (see missing_reports). Commands: python -m localerespicast.covid forecast | weekly | submit, with the same options as python -m localerespicast.
"""
from __future__ import annotations

import argparse
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import hub_pr, record, revisions
from .data import AGES as ECDC
from .data import ROUNDS, WEEK, fetch, open_round, read, target_weeks
from .model import LEVELS, STEPS, clues, lags, lessons, regression, rescale, trees
from .network import network
from .submission import CENTRAL, OLDEST, ROOT, check, current_round, due, file_name, load_config
from .weekly import LAST_CALL

KIND = ("COVID",)
FOLDER = ROOT / "data-covid"
SAVED = ROOT / "forecasts" / "covid"
TARGET = "hospital admissions"
COPIES = "target-data/ERVISS/snapshots"
AGES, PULL = revisions.AGES, revisions.PULL
LIMIT = 3      # a later change counts as at most this much on the log scale: Poland's first numbers are often a third of the final ones
# Missing reports: a number counts as incomplete once it falls to a quarter of what is expected, and until it is back above half of it. It is then
# replaced, and the range widened by how far such replacements were off in the past. Poland published 1 or 2 for weeks with 40 to 90 in the winter of 2024/25.
FALL, BACK, LEAST, MEMORY, GAP_SPREAD = 4, 2, 10, 13 * WEEK, 1
SEASON = slice(-4, None)   # the clues for the time of year
COUNTRIES = {"Austria": "AT", "Belgium": "BE", "Croatia": "HR", "Cyprus": "CY", "Czechia": "CZ", "Denmark": "DK", "Estonia": "EE", "Finland": "FI",
             "France": "FR", "Germany": "DE", "Greece": "GR", "Hungary": "HU", "Iceland": "IS", "Ireland": "IE", "Italy": "IT", "Latvia": "LV",
             "Liechtenstein": "LI", "Lithuania": "LT", "Luxembourg": "LU", "Malta": "MT", "Netherlands": "NL", "Norway": "NO", "Poland": "PL",
             "Portugal": "PT", "Slovakia": "SK", "Slovenia": "SI", "Spain": "ES", "Sweden": "SE"}


# --- data ---
def update(origin, hub: str, folder: Path = FOLDER) -> Path:
    """Download the hub's list of rounds, all its dated copies from before the deadline day, and the ECDC's newest lab tests from before it."""
    origin, raw = pd.Timestamp(origin), f"https://raw.githubusercontent.com/{hub}/main/"
    (folder / "copies").mkdir(parents=True, exist_ok=True)
    (folder / "rounds.csv").write_bytes(fetch(raw + ROUNDS))
    names = [x["path"] for x in json.loads(fetch(f"https://api.github.com/repos/{hub}/git/trees/main:{COPIES}"))["tree"]]
    want = [n for n in names if re.fullmatch(r"\d{4}-\d\d-\d\d-hospital_admissions\.csv", n) and pd.Timestamp(n[:10]) < origin]
    want = [n for n in want if not (folder / "copies" / f"{n[:10]}.csv").exists()]
    with ThreadPoolExecutor(8) as pool:
        for n, content in zip(want, pool.map(lambda n: fetch(f"{raw}{COPIES}/{n}"), want)):
            (folder / "copies" / f"{n[:10]}.csv").write_bytes(content)
    try:
        tree = json.loads(fetch(f"https://api.github.com/repos/{ECDC}/git/trees/main:data/snapshots"))["tree"]
        name = max(x["path"] for x in tree if x["path"].endswith("_nonSentinelTestsDetections.csv") and pd.Timestamp(x["path"][:10]) < origin)
        positive(pd.read_csv(io.BytesIO(fetch(f"https://raw.githubusercontent.com/{ECDC}/main/data/snapshots/{name}")), low_memory=False)).to_csv(folder / "labs.csv")
        (folder / "labs.txt").write_text(name[:10])
    except Exception as e:
        print(f"Lab tests could not be read: {type(e).__name__}: {str(e)[:120]}")
    return folder


def positive(t: pd.DataFrame) -> pd.DataFrame:
    """Share of lab tests positive for COVID in percent: one row per week (named by its Sunday), one column per country. Weeks with under 10 tests are left out."""
    t = t[(t["pathogen"] == "SARS-CoV-2") & t["countryname"].isin(COUNTRIES)]
    if "age" in t:
        t = t[t["age"] == "total"]
    t = t.groupby(["yearweek", "countryname", "indicator"])["value"].max().unstack()
    share = (100 * t["detections"] / t["tests"]).where((t["tests"] >= 10) & (t["detections"] <= t["tests"])).unstack().rename(columns=COUNTRIES)
    share.index = pd.DatetimeIndex([pd.Timestamp.fromisocalendar(int(w[:4]), int(w[-2:]), 7) for w in share.index], name="week")
    return share.asfreq("7D")


def copies(origin, folder: Path = FOLDER) -> dict[pd.Timestamp, pd.DataFrame]:
    """{date: admissions by week and country} of the dated copies from before the deadline day, oldest first."""
    return {pd.Timestamp(p.stem): read(p).asfreq("7D") for p in sorted((folder / "copies").glob("*.csv")) if pd.Timestamp(p.stem) < pd.Timestamp(origin)}


# --- later changes ---
def every_number(seen: dict[pd.Timestamp, pd.DataFrame]) -> pd.DataFrame:
    """Each recent number in each copy, with the change until its week was AGES weeks old ("z") and the day this was known.

    As in revisions.py, with one difference: a number is compared with what it was when its week was AGES weeks old, not with today's. Ireland once had
    nearly a year of old numbers removed or cut; compared with today's numbers, that looked like a habit of publishing three times too many."""
    rows, first = [], {}
    for day, t in seen.items():
        for c in t:
            for week, x in t.loc[t.index > day - 17 * WEEK, c].dropna().items():
                age, x0 = (day - week).days // 7, first.setdefault((c, week), x)
                rows.append((c, day, week, age, abs(np.log((x + 1) / (x0 + 1))) > .02, x))
    r = pd.DataFrame(rows, columns=["country", "day", "week", "age", "changed", "number"])
    settled = r[r["age"] >= AGES].drop_duplicates(["country", "week"]).set_index(["country", "week"])[["number", "day"]]
    r = r[r["week"] > r["day"] - (AGES + 1) * WEEK].join(settled.rename(columns={"number": "settled", "day": "known"}), on=["country", "week"])
    return r.assign(z=np.clip(np.log((r["settled"] + 1) / (r["number"] + 1)), -LIMIT, LIMIT))


def usual_growth(numbers: pd.DataFrame, day: pd.Timestamp, incomplete: set) -> pd.DataFrame:
    """For the copy of this day: the change of the log number still to be expected ("z") and how much that varied ("s"), by country and week."""
    group = ["country", "age", "changed"]
    old = numbers[(numbers["day"] > numbers["day"].min()) & (numbers["day"] < day) & (numbers["known"] <= day)]
    if incomplete:   # numbers with most reports missing say nothing about the usual growth
        old = old[~pd.MultiIndex.from_frame(old[["country", "day", "week"]]).isin(incomplete)]
    usual = old.groupby(group)["z"].agg(z="mean", s=lambda z: z.std(ddof=0), n="size")
    trust = usual["n"] / (usual["n"] + PULL)
    usual["z"], usual["s"] = usual["z"] * trust, usual["s"] * np.sqrt(trust)
    now = numbers[numbers["day"] == day].drop(columns="z").join(usual[["z", "s"]], on=group)
    return now.set_index(["country", "week"])[["z", "s"]].fillna(0)


def missing_reports(x: pd.Series, tests: pd.Series | None) -> dict[pd.Timestamp, float]:
    """{week: number to use instead} for the weeks of one country whose number fell far too much, although the share of positive tests did not.

    The number used instead is halfway (on the log scale) between the last good number and the one the tests suggest: the share of positive tests times the
    usual admissions per percent in the last four good weeks. Without recent tests nothing is replaced, as the fall may be real."""
    good, instead, share = [], {}, None
    if tests is not None:
        share = tests.reindex(x.index.union(tests.index)).rolling(2, min_periods=1).mean().ffill(limit=3)
    for week, number in x.dropna().items():
        p = np.nan if share is None else share.get(week, np.nan)
        near = [g for g in good[-4:] if week - g[0] <= MEMORY]
        ratios = [g[1] / g[2] for g in near if g[2] > 0]
        if ratios and p > 0 and near[-1][1] >= LEAST:
            held, expected = near[-1][1], p * np.median(ratios)
            limit = BACK if week - WEEK in instead else FALL
            if number + 1 <= (min(held, expected) + 1) / limit:
                instead[week] = np.sqrt((held + 1) * (expected + 1)) - 1
                continue
        good.append((week, number, p))
    return instead


def later_changes(seen: dict[pd.Timestamp, pd.DataFrame], labs: pd.DataFrame | None = None) -> pd.DataFrame:
    """For the newest copy, by country and week: the expected change of the log number ("z"), its spread ("s"), and the number to use instead if most
    reports seem to be missing ("instead", otherwise empty). Goes through all copies in turn, so that incomplete numbers never count as usual growth."""
    numbers, incomplete = every_number(seen), set()
    for day, t in seen.items():
        changes = usual_growth(numbers, day, incomplete).assign(instead=np.nan)
        recent = correct(t, changes).loc[day - 60 * WEEK:]
        for c in recent if labs is not None else []:
            for week, x in missing_reports(recent[c], labs.get(c)).items():
                if (c, week) in changes.index:
                    changes.loc[(c, week), ["s", "instead"]] = GAP_SPREAD, x
                    incomplete.add((c, day, week))
    return changes


def correct(t: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    wide = lambda name: changes[name].unstack("country").reindex(index=t.index, columns=t.columns)
    return wide("instead").fillna(((t + 1) * np.exp(wide("z").fillna(0)) - 1).clip(lower=0))


def read_all(origin, folder: Path = FOLDER) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(newest copy, the same corrected, the changes made, share of positive tests)"""
    seen = copies(origin, folder)
    if not seen:
        raise SystemExit("No data yet. Run: python -m localerespicast.covid forecast")
    path = folder / "labs.csv"
    labs = pd.read_csv(path, index_col="week", parse_dates=["week"]) if path.exists() else pd.DataFrame()
    changes, newest = later_changes(seen, None if labs.empty else labs), list(seen.values())[-1]
    return newest, correct(newest, changes), changes, labs


# --- forecast ---
def build(config: dict, origin, folder: Path = FOLDER) -> tuple[pd.DataFrame, list[str]]:
    """(the submission table, things worth a look)"""
    (newest, t, changes, labs), weeks, notes = read_all(origin, folder), target_weeks(origin, folder), []
    for (c, week), x in changes["instead"].dropna().items():
        print(f"{c}: {newest.loc[week, c]:.0f} in the week to {week.date()} looks incomplete, {x:.0f} used instead")
    if labs.empty:
        notes.append("made without lab tests")
    L, q = rescale(t)
    plain, rich, need, need_rich, start = {}, {}, {}, {}, {}
    for c, (wk, X, a) in clues(L).items():
        X = X.copy()
        X[:, SEASON] = 0
        more = np.c_[X, lags(np.log1p(labs[c].reindex(wk)).to_numpy(float) if c in labs else np.full(len(wk), np.nan))]
        k = KIND[0], c
        for E, x in ((plain, X), (rich, more)):
            E |= {k: v for v in lessons({c: (wk, x, a)}).values()}
        i = np.flatnonzero(np.isfinite(a))
        if len(i) and (weeks[1] - wk[i[-1]]).days <= OLDEST:
            last = wk[i[-1]]
            z, s, _ = changes.loc[(c, last)] if (c, last) in changes.index else (0, 0, 0)
            need[k], need_rich[k], start[k] = X[i[-1]], more[i[-1]], (last, a[i[-1]], s)
            print(f"{c}: {newest.loc[last, c]:.0f} in the week to {last.date()}" + (f", expected to become {t.loc[last, c]:.0f}" if abs(t.loc[last, c] - newest.loc[last, c]) >= .5 else ""))
    if not need:
        raise ValueError("No country has recent numbers")
    said = [regression(plain, need), trees(rich, need_rich, KIND)]
    try:
        said.append(network(rich, need_rich, config["network"]["starts"], KIND))
        print(f"Neural network used ({config['network']['starts']} random starts)")
    except Exception as e:   # the other two go on without it
        print(f"WARNING: the forecast is made without the neural network: {e}")
        notes.append(f"made without the neural network: {e}")
    rows = []
    for k in sorted(need):
        last, a, s = start[k]
        for h, week in weeks.items():
            step = (week - last).days // 7
            if not 1 <= step <= STEPS:
                continue
            parts = []
            for m in said:
                x = np.sort(m[k][step - 1])
                x = x[11] + np.sign(x - x[11]) * np.sqrt((x - x[11]) ** 2 + (norm.ppf(LEVELS) * s) ** 2)
                parts.append(np.log1p(np.maximum(np.expm1(x + a), 0) * q[k[1]] / 100))
            value = np.maximum(np.expm1(np.mean(parts, 0)), 0).round(4)
            rows.append(pd.DataFrame({"origin_date": str(pd.Timestamp(origin).date()), "target": TARGET, "target_end_date": str(week.date()), "horizon": h,
                                      "location": k[1], "output_type": "quantile", "output_type_id": [f"{v:g}" for v in LEVELS], "value": value}))
    table = pd.concat(rows, ignore_index=True)
    check(table)
    return table, notes


# --- the weekly job ---
def not_ready(origin, folder: Path = FOLDER) -> str | None:
    origin, seen = pd.Timestamp(origin), copies(origin, folder)
    if open_round(folder)[0] != origin:
        return f"the hub has not opened the round of {origin.date()} yet"
    if not seen or (origin - max(seen)).days >= 7:
        return f"this week's numbers are not out yet (newest copy: {seen and max(seen).date()})"
    return None


def problems(origin, table: pd.DataFrame, folder: Path = FOLDER) -> list[str]:
    """Things worth a look, which do not stop the forecast."""
    t = read_all(origin, folder)[1]
    mine, out = table[table["output_type_id"] == "0.5"], []
    if mine["location"].nunique() < 4:
        out.append(f"only {mine['location'].nunique()} countries")
    for c, g in mine.groupby("location"):
        last, first = t[c].dropna().iloc[-1], g.sort_values("horizon")["value"].iloc[0]
        if last >= 20 and not last / 3 <= first <= last * 3:
            out.append(f"{c}: forecast of {first:.0f} is far from the latest number of {last:.0f}")
    return out


def run(config: dict, now: datetime, folder: Path = SAVED, practice: bool = False, data: Path = FOLDER) -> int:
    """Returns 0 if all is well (including 'nothing to do yet') and 1 if someone should look."""
    now = now.astimezone(CENTRAL)
    origin = open_round(data)[0].date() if practice else current_round(now)   # practice: the latest round, even if it is over
    path = folder / file_name(config, origin)
    if path.exists():
        print(f"COVID: {path.name} is already saved")
        return 0
    reason = not_ready(origin, data)
    if reason and not practice:
        if "opened" in reason or now.date() != origin or now.hour < LAST_CALL:
            print(f"COVID: waiting: {reason}")
            return 0
        print(f"CHECK: COVID goes ahead: {reason}")
    table, notes = build(config, origin, data)
    if not practice and datetime.now(CENTRAL) >= due(origin) and now < due(origin):
        print(f"MISSED: the deadline for {origin} passed while the COVID forecast was being made")
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"Saved {path.name}: COVID admissions, {table['location'].nunique()} countries, {len(table)} rows")
    notes += problems(origin, table, data)
    for p in notes:
        print("CHECK COVID", p)
    return int(bool(notes))


def settings() -> dict:
    config = load_config()
    return config | {"submission": config["submission"] | config["covid"]}


def main():
    p = argparse.ArgumentParser(prog="localerespicast.covid")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast", help="download the data for a round and write its submission file")
    f.add_argument("--date", help="the round's deadline day, a Wednesday (default: the coming one)")
    w = sub.add_parser("weekly", help="unattended job: update, check, and save this week's forecast if the data is out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the hub's latest round, saving to this folder")
    s = sub.add_parser("submit", help="send this week's saved forecast to the hub as a pull request (needs RESPICAST_PR_TOKEN)")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the fork")
    a = p.parse_args()
    config, now = settings(), datetime.now(CENTRAL)
    if a.cmd == "submit":
        gh = hub_pr.from_env()
        if gh is None:
            raise SystemExit("RESPICAST_PR_TOKEN is not set")
        raise SystemExit(hub_pr.check_access(config, gh) if a.check else hub_pr.submit(config, gh, now, SAVED))
    origin = pd.Timestamp(getattr(a, "date", None) or current_round(now))
    if origin.weekday() != 2:
        raise SystemExit(f"{origin.date()} is not a Wednesday")
    print("saved", update(origin, config["submission"]["hub"]))
    folder = Path(a.practice) / "covid" if getattr(a, "practice", None) else SAVED
    with record.keep(folder, folder / "records", FOLDER, config):
        if a.cmd == "weekly":
            code = run(config, now, folder, bool(a.practice))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            table, notes = build(config, origin)
            table.to_csv(folder / file_name(config, origin), index=False, lineterminator="\n")
            print("wrote", folder / file_name(config, origin), *notes)
            code = 0
    raise SystemExit(code)


if __name__ == "__main__":
    main()

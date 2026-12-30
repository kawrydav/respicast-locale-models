"""The hub's ILI and ARI numbers (visits per 100,000 people a week), as published before a deadline. Downloaded at each run, not stored in the repo."""
from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
REPO = "european-modelling-hubs/RespiCast-SyndromicIndicators"
RAW, API = f"https://raw.githubusercontent.com/{REPO}/main/", f"https://api.github.com/repos/{REPO}/git/trees/main:"
SOURCES = ("ERVISS", "FluID")   # the ECDC's numbers; the WHO's, for the UK and Switzerland
KINDS = ("ILI", "ARI")
AGES = "EU-ECDC/Respiratory_viruses_weekly_data"   # the ECDC's own files, with rates by age (credit in the README)
ROUNDS = "supporting-files/forecasting_weeks.csv"   # the hub's list of rounds and the weeks to forecast
WEEK = pd.Timedelta(weeks=1)
PAUSE = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"))   # lockdown months: never learned from


def fetch(url: str, tries: int = 5) -> bytes:
    headers = {"User-Agent": "respicast-locale-models"}
    if url.startswith("https://api.github.com/") and os.environ.get("GITHUB_TOKEN"):   # GitHub's machines share the limit for requests without a token
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == tries - 1:
                raise
        time.sleep(2 ** i)


def copies(names, kind: str) -> dict[pd.Timestamp, str]:
    """{date: file name} of the dated copies for one kind of illness, oldest first."""
    return {pd.Timestamp(n[:10]): n for n in sorted(names) if re.fullmatch(rf"\d{{4}}-\d\d-\d\d-{kind}_incidence\.csv", n)}


def update(origin, folder: Path = DATA) -> Path:
    """Download the files needed for the round due on `origin`: for each source and kind, the first dated copy (it reaches back to 2014) and the
    newest one from before the deadline day. Files of other rounds are removed."""
    origin, want = pd.Timestamp(origin), {}
    for source in SOURCES:
        path = f"target-data/{source}/snapshots"
        names = [x["path"] for x in json.loads(fetch(API + path))["tree"]]
        for kind in KINDS:
            before = [n for day, n in copies(names, kind).items() if day < origin]
            want |= {f"{source}/{n}": f"{path}/{n}" for n in before[:1] + before[-1:]}
    want["rounds.csv"] = ROUNDS
    content = {name: fetch(RAW + path) for name, path in want.items()}   # everything first, so that a failure leaves the old files alone
    for old in folder.rglob("*.csv"):
        old.unlink()
    for name, raw in content.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(raw)
    return folder


def history(origin, folder: Path = DATA) -> None:
    """Also download the ECDC's dated copies in between, which show how countries change their numbers later (revisions.py)."""
    path = "target-data/ERVISS/snapshots"
    names = [x["path"] for x in json.loads(fetch(API + path))["tree"]]
    want = [n for kind in KINDS for day, n in copies(names, kind).items() if day < pd.Timestamp(origin) and not (folder / "ERVISS" / n).exists()]
    with ThreadPoolExecutor(8) as pool:
        content = list(pool.map(lambda n: fetch(f"{RAW}{path}/{n}"), want))
    for n, raw in zip(want, content):
        (folder / "ERVISS" / n).write_bytes(raw)
    try:
        ages(origin, folder)
    except Exception as e:   # only Cyprus's correction uses them
        print(f"Rates by age could not be read: {type(e).__name__}: {str(e)[:120]}")


def ages(origin, folder: Path = DATA) -> None:
    """Cyprus's ARI rates by age in the ECDC's dated copies that revisions.py does not know yet: one small file per copy in folder/ages."""
    from .revisions import SEEN
    last = pd.read_csv(SEEN, parse_dates=["day"])["day"].max() if SEEN.exists() else pd.Timestamp("2024-01-01")
    tree = json.loads(fetch(f"https://api.github.com/repos/{AGES}/git/trees/main:data/snapshots"))["tree"]
    for n in sorted(x["path"] for x in tree if re.fullmatch(r"\d{4}-\d\d-\d\d_ILIARIRates\.csv", x["path"])):
        if last < pd.Timestamp(n[:10]) < pd.Timestamp(origin) and not (folder / "ages" / f"{n[:10]}.csv").exists():
            t = pd.read_csv(io.BytesIO(fetch(f"https://raw.githubusercontent.com/{AGES}/main/data/snapshots/{n}")))
            t = t[(t["countryname"] == "Cyprus") & (t["indicator"] == "ARIconsultationrate")].drop_duplicates(["yearweek", "age"])
            t = t.assign(week=[pd.Timestamp.fromisocalendar(int(w[:4]), int(w[-2:]), 7) for w in t["yearweek"]])
            (folder / "ages").mkdir(parents=True, exist_ok=True)
            t.pivot(index="week", columns="age", values="value").to_csv(folder / "ages" / f"{n[:10]}.csv")


def open_round(folder: Path = DATA) -> tuple[pd.Timestamp, dict[int, pd.Timestamp]]:
    """The round the hub's list marks as the latest, and the Sunday each of its horizons 1 to 4 ends on."""
    t = pd.read_csv(folder / "rounds.csv")
    t = t[(t["is_latest"].astype(str).str.lower() == "true") & t["horizon"].between(1, 4)]
    return pd.Timestamp(t["origin_date"].iloc[0]), {int(h): pd.Timestamp(d) for h, d in zip(t["horizon"], t["target_end_date"])}


def target_weeks(origin, folder: Path = DATA) -> dict[int, pd.Timestamp]:
    """The weeks to forecast. For rounds other than the hub's latest: the first ends three days before the deadline day."""
    origin = pd.Timestamp(origin)
    latest, weeks = open_round(folder)
    return weeks if latest == origin and len(weeks) == 4 else {h: origin - pd.Timedelta(days=3) + (h - 1) * WEEK for h in range(1, 5)}


def read(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path).dropna(subset=["value"])
    t["truth_date"] = pd.to_datetime(t["truth_date"])
    t = t[t["value"] >= 0].drop_duplicates(["location", "truth_date"], keep="last")
    return t.pivot(index="truth_date", columns="location", values="value").astype(float)


def despike(t: pd.DataFrame) -> pd.DataFrame:
    """Leaves out a single odd week that jumps four times or more and back."""
    up = np.log1p(t).diff()
    back = up.shift(-1)
    odd = (up.abs() > np.log(4)) & (back.abs() > np.log(4)) & (up * back < 0) & (np.maximum(t, t.shift()) >= 20)
    return t.mask(odd)


def newest_copy(origin, kind: str, folder: Path = DATA, source: str = "ERVISS") -> pd.Timestamp | None:
    before = [d for d in copies((p.name for p in (folder / source).glob("*.csv")), kind) if d < pd.Timestamp(origin)]
    return before[-1] if before else None


def known(origin, kind: str, folder: Path = DATA) -> pd.DataFrame:
    """One row per week (named by its Sunday), one column per country: the newest copy from before the deadline day, and the first copy for the
    weeks that the newest no longer holds."""
    parts = []
    for source in SOURCES:
        files = [n for d, n in copies((p.name for p in (folder / source).glob("*.csv")), kind).items() if d < pd.Timestamp(origin)]
        if files:
            newest, first = read(folder / source / files[-1]), read(folder / source / files[0])
            parts.append(pd.concat([first[first.index < newest.index.min()], newest]))
    if not parts:
        raise SystemExit("No data yet. Run: python -m localerespicast update")
    t = pd.concat(parts, axis=1).sort_index()
    return despike(t.loc[:, ~t.columns.duplicated()].asfreq("7D"))

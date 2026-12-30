"""The unattended weekly job: wait for the round's data, check it, and save one forecast before the deadline.

Meant to be run several times. Runs before the data is out do nothing. A saved forecast is replaced only on the evening of the deadline day, and only
if national institutes have published more numbers since (France usually does so around 19:00).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import national
from .data import DATA, KINDS, known, newest_copy, open_round
from .submission import CENTRAL, ROOT, build, current_round, due, file_name

ALARM_HOUR = 12   # from noon in Central Europe on the deadline day, still having no data counts as a failure (GitHub then sends an email)
REFRESH_HOUR = 16   # from then on, on the deadline day, a saved forecast can be replaced by one with newer national numbers


def not_ready(origin, folder: Path = DATA) -> str | None:
    origin = pd.Timestamp(origin)
    if open_round(folder)[0] != origin:
        return f"the hub has not opened the round of {origin.date()} yet"
    for kind in KINDS:
        newest = newest_copy(origin, kind, folder)
        if newest is None or (origin - newest).days >= 7:
            return f"this week's {kind} numbers are not out yet (newest copy: {newest and newest.date()})"
    return None


def problems(origin, table: pd.DataFrame, folder: Path = DATA) -> list[str]:
    """Things worth a look, which do not stop the forecast."""
    out = []
    for kind in KINDS:
        t, mine = known(origin, kind, folder), table[(table["target"] == f"{kind} incidence") & (table["output_type_id"] == "0.5")]
        if mine["location"].nunique() < 15:
            out.append(f"{kind}: only {mine['location'].nunique()} countries")
        for c, g in mine.groupby("location"):
            last, first = t[c].dropna().iloc[-1], g.sort_values("horizon")["value"].iloc[0]
            if last >= 20 and not last / 3 <= first <= last * 3:
                out.append(f"{kind} {c}: forecast of {first:.0f} is far from the latest number of {last:.0f}")
    return out


def run(config: dict, now: datetime | None = None, folder: Path = ROOT / "forecasts", practice: bool = False, data: Path = DATA) -> int:
    """Returns 0 if all is well (including 'nothing to do yet') and 1 if someone should look."""
    now = (now or datetime.now(CENTRAL)).astimezone(CENTRAL)
    origin = open_round(data)[0].date() if practice else current_round(now)   # practice: the latest round, even if it is over
    path = folder / file_name(config, origin)
    again = path.exists()
    if again and (practice or now.date() != origin or now.hour < REFRESH_HOUR):
        print(f"{path.name} is already saved")
        return 0
    reason = not_ready(origin, data)
    if reason:
        late = now.date() == origin and now.hour >= ALARM_HOUR
        print(f"{'STILL WAITING' if late else 'Waiting'}: {reason}")
        return int(late or practice)
    found, failed = national.collect(origin)
    if again:
        try:
            had = national.gained(json.loads((folder / "records" / f"{path.stem}.json").read_text(encoding="utf-8"))["printed"], origin)
        except (OSError, ValueError, KeyError):
            had = 0
        have = sum(national.gained(national.add(known(origin, kind, data), kind, found)[2], origin) for kind in KINDS)
        if have <= had:
            print(f"{path.name} is already saved, and there are no newer national numbers ({have} country-weeks, {had} used)")
            return 0
        print(f"Replacing {path.name}: {have} country-weeks from national institutes instead of {had}")
    print(*failed, sep="\n", end="\n" if failed else "")
    table, notes = build(config, origin, data, found)
    if not practice and datetime.now(CENTRAL) >= due(origin) and now < due(origin):
        print(f"MISSED: the deadline for {origin} passed while the forecast was being made")
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"Saved {path.name}: {table.groupby('target')['location'].nunique().to_dict()} countries, {len(table)} rows")
    notes += problems(origin, table, data)
    for p in notes:
        print("CHECK", p)
    return int(bool(notes))

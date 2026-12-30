"""python -m localerespicast update | forecast [--date YYYY-MM-DD] | weekly [--practice FOLDER] | submit [--check]"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import data, hub_pr, national, record, weekly
from .submission import CENTRAL, ROOT, build, current_round, due, file_name, load_config


def main():
    p = argparse.ArgumentParser(prog="localerespicast")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download this week's data from the hub")
    f = sub.add_parser("forecast", help="download the data for a round and write its submission file")
    f.add_argument("--date", help="the round's deadline day, a Wednesday (default: the coming one)")
    f.add_argument("--allow-old-data", action="store_true", help="forecast even if this week's numbers are not out yet")
    w = sub.add_parser("weekly", help="unattended job: update, check, and save this week's forecast if the data is out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the hub's latest round, saving to this folder")
    s = sub.add_parser("submit", help="send this week's saved forecast to the hub as a pull request (needs RESPICAST_PR_TOKEN)")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the fork")
    a = p.parse_args()
    config, now = load_config(), datetime.now(CENTRAL)
    if a.cmd == "submit":
        gh = hub_pr.from_env()
        if gh is None and a.check:
            print("RESPICAST_PR_TOKEN is not set yet: forecasts can be made but not sent")
            return
        if gh is None:
            raise SystemExit("RESPICAST_PR_TOKEN is not set")
        raise SystemExit(hub_pr.check_access(config, gh) if a.check else hub_pr.submit(config, gh, now))
    origin = pd.Timestamp(getattr(a, "date", None) or current_round(now))
    if origin.weekday() != 2:
        raise SystemExit(f"{origin.date()} is not a Wednesday")
    print("saved", data.update(origin))
    if a.cmd == "weekly":
        folder = Path(a.practice) if a.practice else ROOT / "forecasts"
        with record.keep(folder, folder / "records", data.DATA, config):
            code = weekly.run(config, now, folder, bool(a.practice))
        raise SystemExit(code)
    if a.cmd == "forecast":
        reason = None if a.date else weekly.not_ready(origin)
        if reason and not a.allow_old_data:
            raise SystemExit(f"{reason}. Try again later, or use --allow-old-data.")
        path = ROOT / "forecasts" / file_name(config, origin)
        path.parent.mkdir(exist_ok=True)
        with record.keep(path.parent, path.parent / "records", data.DATA, config):
            found, failed = national.collect(origin) if now < due(origin) else ({}, ["The round is over: national numbers are left out, as they were not all known then"])
            print(*failed, sep="\n", end="\n" if failed else "")
            data.history(origin)
            table, _ = build(config, origin, found=found)
            table.to_csv(path, index=False, lineterminator="\n")
        print("wrote", path)


if __name__ == "__main__":
    main()

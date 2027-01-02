import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from localerespicast import covid, hub_pr, model
from localerespicast.submission import CENTRAL

CONFIG = covid.settings() | {"network": {"starts": 1}}
ORIGIN = pd.Timestamp("2027-01-06")
WEEKS = pd.date_range("2024-06-02", "2026-12-27", freq="7D")
at = lambda *x: datetime(*x, tzinfo=CENTRAL)


def truth():
    rng, n = np.random.default_rng(0), np.arange(len(WEEKS))
    return pd.DataFrame({c: np.round(10. ** (1 + k % 2) * (2 + np.cos(2 * np.pi * (n - 5 * k) / 30)) * np.exp(rng.normal(0, .05, len(n)))) for k, c in enumerate(["GR", "IE", "LT", "PL"])}, WEEKS)


def fake(folder, last="2027-01-01", later=1.0):
    """Dated copies for 40 weeks. Poland's newest number is always half of the final one; `later` scales a copy of the deadline day."""
    (folder / "copies").mkdir(parents=True, exist_ok=True)
    t = truth()
    for day in [*pd.date_range(end=last, periods=40, freq="7D"), ORIGIN]:
        seen = t[t.index < day - pd.Timedelta(days=3)].copy()
        seen.iloc[-1, 3] = round(seen.iloc[-1, 3] / 2)
        seen = seen * (later if day == ORIGIN else 1)
        seen.stack().rename("value").rename_axis(["truth_date", "location"]).reset_index().to_csv(folder / "copies" / f"{day.date()}.csv", index=False)
    pd.DataFrame({"origin_date": "2027-01-06", "horizon": range(-1, 5), "is_latest": True,
                  "target_end_date": [str((ORIGIN + pd.Timedelta(days=7 * h - 10)).date()) for h in range(-1, 5)]}).to_csv(folder / "rounds.csv", index=False)
    (100 * t / t.max()).rename_axis("week").to_csv(folder / "labs.csv")
    return folder


@pytest.fixture(autouse=True, scope="module")
def small():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(model, "TREES", 15)
        yield


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fake(tmp_path_factory.mktemp("covid"))


@pytest.fixture(scope="module")
def table(folder):
    return covid.build(CONFIG, ORIGIN, folder)


def test_the_file_follows_the_hubs_format(table):
    t, notes = table
    assert list(t.columns) == ["origin_date", "target", "target_end_date", "horizon", "location", "output_type", "output_type_id", "value"]
    assert len(t) == 4 * 4 * 23 and set(t["target"]) == {"hospital admissions"} and not notes
    assert dict(zip(t["horizon"], t["target_end_date"])) == {1: "2027-01-03", 2: "2027-01-10", 3: "2027-01-17", 4: "2027-01-24"}


def test_numbers_from_the_deadline_day_on_are_not_used(table, tmp_path):
    pd.testing.assert_frame_equal(table[0], covid.build(CONFIG, ORIGIN, fake(tmp_path, later=5.0))[0])


def test_a_first_number_that_is_always_too_low_is_raised(folder):
    seen = covid.copies(ORIGIN, folder)
    z, newest = covid.later_changes(seen), list(seen.values())[-1]
    assert .5 < z.loc[("PL", newest.index[-1]), "z"] < np.log(2) + .05 and abs(z.loc["GR", "z"]).max() < 1e-9
    assert np.isclose(covid.correct(newest, z)["GR"].iloc[-1], newest["GR"].iloc[-1])


def test_a_recount_of_old_weeks_is_not_taken_for_a_habit(folder):
    seen = {d: t.copy() for d, t in covid.copies(ORIGIN, folder).items()}
    for day in list(seen)[-3:]:   # everything older than half a year is divided by three
        seen[day].loc[seen[day].index < day - pd.Timedelta(weeks=26), "GR"] /= 3
    assert abs(covid.later_changes(seen).loc["GR", "z"]).max() < .02


def test_without_lab_tests_the_forecast_goes_on(folder, tmp_path):
    other = fake(tmp_path)
    (other / "labs.csv").unlink()
    t, notes = covid.build(CONFIG, ORIGIN, other)
    assert len(t) == 368 and notes == ["made without lab tests"]


def test_numbers_with_most_reports_missing_are_replaced():
    weeks = pd.date_range("2026-10-04", periods=12, freq="7D")
    steady, tests = pd.Series([40., 44, 50, 48, 55, 57, 60, 63, 63, 2, 5, 21], weeks), pd.Series(20., weeks)
    rising = tests.where(tests.index < weeks[9], 30.)
    instead = covid.missing_reports(steady, rising)
    assert list(instead) == list(weeks[9:]) and all(63 < x < 100 for x in instead.values())      # 21 is above a quarter, but not yet back to half
    assert covid.missing_reports(steady, tests.where(tests.index < weeks[8], 1.)) == {}   # the tests fell too: a real fall
    assert covid.missing_reports(steady, None) == {} and covid.missing_reports(steady / 10, rising) == {}                         # no tests; tiny numbers
    assert covid.missing_reports(steady.where(steady.index < weeks[9], 40.), rising) == {}


def test_missing_reports_change_the_forecast_but_not_the_usual_growth(folder, tmp_path):
    seen = {d: t.copy() for d, t in covid.copies(ORIGIN, folder).items()}
    labs = pd.DataFrame({c: 10. for c in seen[max(seen)]}, WEEKS)
    for k, day in enumerate(list(seen)[-3:]):   # Greece's last weeks are published as 1
        seen[day].loc[seen[day].index[-1 - k:], "GR"] = 1
    got, newest = covid.later_changes(seen, labs), seen[max(seen)]
    assert got.loc["GR", "instead"].notna().sum() == 3 and got.loc["IE", "instead"].isna().all() and (got.loc["GR", "s"].iloc[-3:] == covid.GAP_SPREAD).all()
    before = newest["GR"].iloc[-4]
    assert np.allclose(covid.correct(newest, got)["GR"].iloc[-3:], before, rtol=.35) and abs(got.loc["GR", "z"]).max() < .02


def test_share_of_positive_tests():
    rows = [("2026-W51", "SARS-CoV-2", "Greece", "detections", 20), ("2026-W51", "SARS-CoV-2", "Greece", "tests", 100), ("2026-W51", "SARS-CoV-2", "Malta", "detections", 2),
            ("2026-W51", "SARS-CoV-2", "Malta", "tests", 5), ("2026-W52", "SARS-CoV-2", "Greece", "detections", 30), ("2026-W52", "SARS-CoV-2", "Greece", "tests", 100),
            ("2026-W52", "Influenza", "Greece", "detections", 99), ("2026-W52", "Influenza", "Greece", "tests", 100)]
    t = covid.positive(pd.DataFrame(rows, columns=["yearweek", "pathogen", "countryname", "indicator", "value"]))
    assert t["GR"].tolist() == [20, 30] and t.index[-1] == pd.Timestamp("2026-12-27") and t["MT"].isna().all()


def test_weekly_waits_then_goes_ahead_on_the_last_evening(tmp_path, monkeypatch):
    clock = lambda now: monkeypatch.setattr(covid, "datetime", type("Clock", (datetime,), {"now": classmethod(lambda cls, tz=None: now)}))
    old, out = fake(tmp_path / "data", last="2026-12-25"), tmp_path / "out"
    clock(at(2027, 1, 5, 15))
    assert covid.run(CONFIG, at(2027, 1, 5, 15), out, data=old) == 0 and not out.exists()   # no new copy yet
    clock(at(2027, 1, 7, 1))
    assert covid.run(CONFIG, at(2027, 1, 6, 18), out, data=old) == 1 and not out.exists()    # the deadline passes meanwhile
    clock(at(2027, 1, 6, 18))
    covid.run(CONFIG, at(2027, 1, 6, 18), out, data=old)
    assert (out / "2027-01-06-kawrydav-blend.csv").exists()
    assert covid.run(CONFIG, at(2027, 1, 13, 20), tmp_path / "next", data=old) == 0 and not (tmp_path / "next").exists()   # a round that is not open is never forecast


def test_covid_goes_to_its_own_hub_with_its_own_metadata(tmp_path):
    calls = []

    class GitHub:
        def call(self, method, path, body=None):
            calls.append((method, path, body))
            if "/contents/" in path and method == "GET" or "/git/ref/heads/kawrydav" in path:
                return 404, None
            return (200, []) if "/pulls?" in path else (201, {"object": {"sha": "m"}, "html_url": "url"})
    (tmp_path / "2027-01-06-kawrydav-blend.csv").write_bytes(b"x\n")
    hub_pr.submit(CONFIG, GitHub(), at(2027, 1, 6, 12), tmp_path)
    assert all("RespiCast-Covid19" in p for _, p, _ in calls)
    sent = {p.split("/contents/")[1]: b for m, p, b in calls if m == "PUT"}
    assert set(sent) == {"model-output/kawrydav-blend/2027-01-06-kawrydav-blend.csv", "model-metadata/kawrydav-blend.yml"}
    assert "admissions" in hub_pr.metadata(CONFIG)[1].decode()

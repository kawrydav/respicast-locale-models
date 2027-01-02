import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from localerespicast import data, holiday, hub_pr, model, national, revisions, submission, weekly
from localerespicast.submission import CENTRAL, build, current_round, load_config

CONFIG = load_config() | {"network": {"starts": 1}}
ORIGIN = pd.Timestamp("2026-12-30")
COLLECT = national.collect
FALL = .8   # what one closed day does to the made-up numbers


def write(folder, source, day, kind, t):
    t = t.stack().rename("value").rename_axis(["truth_date", "location"]).reset_index()
    (folder / source).mkdir(parents=True, exist_ok=True)
    t.to_csv(folder / source / f"{day}-{kind}_incidence.csv", index=False)


def fake(folder, later=1.0):
    """Eight years of made-up weeks for five countries; `later` scales a copy published on the deadline day, which must not be used."""
    weeks = pd.date_range("2018-10-07", "2026-12-20", freq="7D")
    rng, closed = np.random.default_rng(0), holiday.closed(weeks)
    for i, kind in enumerate(data.KINDS):
        t = pd.DataFrame({c: 10. ** (k % 3 + 1) * (1.3 + np.cos(2 * np.pi * (np.arange(len(weeks)) - 16 - k) / 52.18)) * np.exp(rng.normal(0, .05, len(weeks))) * FALL ** closed
                          for k, c in enumerate(["AT", "BE", "DE", "FR", "PL"])}, index=weeks)
        write(folder, "ERVISS", "2024-10-11", kind, t[t.index < "2024-10-07"])
        write(folder, "ERVISS", "2026-12-25", kind, t[t.index >= "2023-10-01"])
        write(folder, "ERVISS", "2026-12-30", kind, t[t.index >= "2023-10-01"] * later)
    sundays = [ORIGIN + pd.Timedelta(days=7 * h - 10) for h in range(-1, 5)]
    pd.DataFrame({"origin_date": "2026-12-30", "horizon": range(-1, 5), "is_latest": True, "target_end_date": [str(d.date()) for d in sundays]}).to_csv(folder / "rounds.csv", index=False)
    return folder


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fake(tmp_path_factory.mktemp("data"))


@pytest.fixture(autouse=True, scope="module")
def small():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(model, "TREES", 15)   # the tests are about the code, not the forecast
        m.setattr(national, "collect", lambda origin: ({}, []))   # no websites
        m.setattr(weekly, "history", lambda *a: None)
        yield


@pytest.fixture(scope="module")
def table(folder):
    return build(CONFIG, ORIGIN, folder)


def test_the_file_follows_the_hubs_format(table):
    t, _ = table
    assert list(t.columns) == ["origin_date", "target", "target_end_date", "horizon", "location", "output_type", "output_type_id", "value"]
    assert len(t) == 2 * 5 * 4 * 23 and set(t["target"]) == {"ILI incidence", "ARI incidence"}
    assert dict(zip(t["horizon"], t["target_end_date"])) == {1: "2026-12-27", 2: "2027-01-03", 3: "2027-01-10", 4: "2027-01-17"}
    assert list(t["output_type_id"][:3]) == ["0.01", "0.025", "0.05"] and (t["value"] >= 0).all()


def test_numbers_from_the_deadline_day_on_are_not_used(table, tmp_path):
    other, _ = build(CONFIG, ORIGIN, fake(tmp_path, later=5.0))
    pd.testing.assert_frame_equal(table[0], other)


def test_older_weeks_come_from_the_first_copy(folder):
    t = data.known(ORIGIN, "ILI", folder)
    assert t.index[0] == pd.Timestamp("2018-10-07") and t.notna().to_numpy().mean() > .99


def test_closed_days():
    days = holiday.closed(pd.to_datetime(["2024-12-22", "2024-12-29", "2025-01-05", "2016-12-25", "2017-01-01", "2026-12-27", "2027-01-03", "2027-01-10"]))
    assert list(days) == [0, 3, 2, 0, 1, 2, 2, 0]


def test_the_holiday_fall_is_learned_and_put_back(folder, table):
    per_day, _ = holiday.learn(data.known(ORIGIN, "ILI", folder))
    assert np.allclose(np.exp(per_day), FALL, atol=.05)
    m = table[0][(table[0]["output_type_id"] == "0.5") & (table[0]["location"] == "BE")].groupby("horizon")["value"].mean()
    assert m[2] < m[3]


def test_common_scale_ignores_the_size_of_the_numbers():
    t = pd.DataFrame({"a": np.arange(1., 60)}, index=pd.date_range("2024-01-07", periods=59, freq="7D"))
    t["b"] = 1000 * t["a"]
    L, q = model.rescale(t)
    assert np.allclose(L["a"], L["b"]) and np.isclose(q["b"], 1000 * q["a"])


def test_clues_do_not_look_ahead():
    t = pd.DataFrame(np.random.default_rng(1).normal(3, 1, (120, 2)), index=pd.date_range("2022-01-02", periods=120, freq="7D"), columns=["a", "b"])
    a, b = model.clues(t)["a"][1][:100], model.clues(t.iloc[:100])["a"][1]
    assert np.allclose(a, b, equal_nan=True)


def test_one_odd_week_is_left_out():
    t = pd.DataFrame({"a": [100., 110, 900, 120, 130]})
    assert list(data.despike(t)["a"].isna()) == [False, False, True, False, False]


def test_without_the_network_the_others_go_on(folder, monkeypatch):
    def broken(*a):
        raise RuntimeError("no torch")
    monkeypatch.setattr(submission, "network", broken)
    t, notes = build(CONFIG, ORIGIN, folder)
    assert len(t) == 920 and "no torch" in notes[0]


def test_rounds_end_wednesday_midnight_in_central_europe():
    at = lambda *x: current_round(datetime(*x, tzinfo=CENTRAL))
    assert at(2026, 12, 30, 23, 58) == date(2026, 12, 30) and at(2026, 12, 30, 23, 59) == date(2027, 1, 6) and at(2027, 1, 1, 9) == date(2027, 1, 6)


def set_clock(monkeypatch, now):
    """`run` also looks at the real clock after forecasting; without this, the tests fail once the round they use is over."""
    monkeypatch.setattr(weekly, "datetime", type("Clock", (datetime,), {"now": classmethod(lambda cls, tz=None: now)}))


def test_weekly_waits_saves_once_and_raises_the_alarm(folder, tmp_path, monkeypatch):
    at = lambda *x: datetime(*x, tzinfo=CENTRAL)
    set_clock(monkeypatch, at(2026, 12, 29, 15))
    assert weekly.run(CONFIG, at(2027, 1, 5, 15), tmp_path, data=folder) == 0 and not list(tmp_path.iterdir())   # the next round is not open
    assert weekly.run(CONFIG, at(2027, 1, 6, 13), tmp_path, data=folder) == 1
    weekly.run(CONFIG, at(2026, 12, 29, 15), tmp_path, data=folder)
    saved = tmp_path / "2026-12-30-kawrydav-blend.csv"
    before = saved.read_bytes()
    assert weekly.run(CONFIG, at(2026, 12, 30, 15), tmp_path, data=folder) == 0 and saved.read_bytes() == before and b"\r" not in before
    set_clock(monkeypatch, at(2026, 12, 31, 1))   # the deadline passes while the forecast is being made
    assert weekly.run(CONFIG, at(2026, 12, 29, 15), tmp_path / "late", data=folder) == 1 and not (tmp_path / "late").exists()


def test_old_numbers_do_not_make_a_forecast(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(weekly, "newest_copy", lambda *a: pd.Timestamp("2026-12-18"))
    assert "not out yet" in weekly.not_ready(ORIGIN, folder)


def test_on_the_last_evening_older_numbers_are_enough(folder, tmp_path, monkeypatch):
    at = lambda *x: datetime(*x, tzinfo=CENTRAL)
    set_clock(monkeypatch, at(2026, 12, 30, 18))
    monkeypatch.setattr(weekly, "newest_copy", lambda *a: pd.Timestamp("2026-12-18"))
    assert weekly.run(CONFIG, at(2026, 12, 30, 17), tmp_path, data=folder) == 1 and not list(tmp_path.glob("*.csv"))
    weekly.run(CONFIG, at(2026, 12, 30, 18), tmp_path, data=folder)
    assert (tmp_path / "2026-12-30-kawrydav-blend.csv").exists()


def test_update_takes_the_first_and_the_newest_copy_before_the_deadline(tmp_path, monkeypatch):
    names = [f"{d}-{k}_incidence.csv" for d in ("2024-10-11", "2025-01-03", "2026-12-25", "2026-12-30") for k in data.KINDS] + ["Readme.md"]
    monkeypatch.setattr(data, "fetch", lambda url: json.dumps({"tree": [{"path": n} for n in names]}).encode() if url.startswith(data.API) else b"x")
    data.update(ORIGIN, tmp_path)
    assert {p.name[:10] for p in (tmp_path / "ERVISS").iterdir()} == {"2024-10-11", "2026-12-25"} and (tmp_path / "rounds.csv").exists()


class FakeGitHub:
    def __init__(self, files=()):
        self.files, self.calls = dict(files), []

    def call(self, method, path, body=None):
        import base64
        self.calls.append((method, path, body))
        if "/contents/" in path and method == "GET":
            repo, name = path.split("/contents/")[0][7:], path.split("/contents/")[1].split("?")[0]
            got = self.files.get((repo, name))
            return (404, None) if got is None else (200, {"content": base64.b64encode(got).decode(), "sha": "s"})
        if "/git/ref/heads/main" in path:
            return 200, {"object": {"sha": "m"}}
        if "/git/ref/" in path:
            return 404, None
        if "/pulls?" in path:
            return 200, []
        return 201, {"html_url": "url"}


def test_submit_sends_the_file_with_new_metadata_and_only_once(tmp_path, capsys):
    now, name = datetime(2026, 12, 30, 12, tzinfo=CENTRAL), "2026-12-30-kawrydav-blend.csv"
    gh = FakeGitHub()
    assert hub_pr.submit(CONFIG, gh, now, tmp_path) == 0 and not gh.calls   # nothing saved, nothing sent
    (tmp_path / name).write_bytes(b"x\n")
    hub_pr.submit(CONFIG, gh, now, tmp_path)
    put = [p for m, p, _ in gh.calls if m == "PUT"]
    assert any(name in p for p in put) and any("model-metadata/kawrydav-blend.yml" in p for p in put)
    gh = FakeGitHub({(CONFIG["submission"]["hub"], f"model-output/kawrydav-blend/{name}"): b"x\n"})
    hub_pr.submit(CONFIG, gh, now, tmp_path)
    assert all(m == "GET" for m, *_ in gh.calls) and "already in the hub" in capsys.readouterr().out


def weekly_numbers(t, c, weeks, times=1.0):
    return pd.Series([t[c].dropna().iloc[-1] * times] * len(weeks), pd.DatetimeIndex(weeks))


def test_a_national_number_for_the_first_week_becomes_the_forecast(folder, table):
    t = data.known(ORIGIN, "ARI", folder)
    own = t["AT"].iloc[-4:] * 2                                # the institute counts twice as much as the hub
    own[pd.Timestamp("2026-12-27")] = own.iloc[-1] * .8
    with pytest.MonkeyPatch.context() as m:
        m.setitem(national.FIRST, ("ARI", "AT"), (0, .02))
        new, _ = build(CONFIG, ORIGIN, folder, {("ARI", "AT"): own})
    pick = lambda x, h: x[(x["target"] == "ARI incidence") & (x["location"] == "AT") & (x["horizon"] == h)].set_index("output_type_id")["value"]
    assert len(new) == len(table[0]) and np.isclose(pick(new, 1)["0.5"], t["AT"].iloc[-1] * .8, rtol=.01)
    assert pick(new, 1)["0.9"] / pick(new, 1)["0.1"] < 1.1 < pick(new, 2)["0.9"] / pick(new, 2)["0.1"]


def test_national_numbers_that_do_not_fit_the_hub_are_left_out(folder):
    t = data.known(ORIGIN, "ILI", folder)
    week, both = pd.Timestamp("2026-12-27"), t["FR"].iloc[-6:]
    odd = both * np.array([1, 2, .5, 2, .5, 1])
    for own in (pd.concat([odd, both.iloc[-1:].set_axis([week])]), pd.concat([both, 20 * both.iloc[-1:].set_axis([week])]), both.iloc[-1:].set_axis([week])):
        same, new, said = national.add(t, "ILI", {("ILI", "FR"): own})
        assert not new and "not used" in said[0]
        pd.testing.assert_frame_equal(same, t)


def test_frances_first_number_is_corrected_for_later_changes(folder):
    t = data.known(ORIGIN, "ILI", folder)
    own = pd.concat([t["FR"].iloc[-6:], pd.Series([100.], [pd.Timestamp("2026-12-27")])])
    got, new, said = national.add(t, "ILI", {("ILI", "FR"): own})
    assert new["FR"][0] == pytest.approx(100) and got["FR"].iloc[-1] == pytest.approx(100 * np.exp(-.093)) and national.used(said) == {("ILI", "FR"): "2026-12-27"}


def test_one_broken_website_does_not_stop_the_others(monkeypatch):
    def broken(origin):
        raise OSError("closed")
    monkeypatch.setattr(national, "SOURCES", {"A": broken, "B": lambda o: {("ILI", "FR"): pd.Series([1., 2.], pd.to_datetime(["2026-12-27", "2027-01-03"]))}})
    found, failed = COLLECT(ORIGIN)
    assert list(found["ILI", "FR"]) == [1.] and len(failed) == 1 and "A could not be read" in failed[0]   # a week after the deadline day is not used


def test_readers(monkeypatch):
    pdf = ("V 52. týdnu dosáhla nemocnost (ARI) úrovně 1 127 na 100 000 obyvatel\nILI\nRelativní nemocnost na 100000 obyvatel - Morbidity\nZměna - Change [%]\n"
           "283 -5,35 134 -22,99\n68 -37,04 56 -30 31 -3,13 86 -22,52\nWeekly")
    assert national.czechia_file(pdf) == (1127, 86) and national.czechia_file("nothing") == (None, None)
    monkeypatch.setattr(national, "page", lambda url: "<p>до 27-12-2026</p><tr><td>Общо за страната</td><td>3 349</td><td>95.82</td></tr>" if url.endswith("=1")
                        else "<p>до 20-12-2026</p><tr><td>Общо за страната</td><td>131.49</td></tr>")
    assert list(national.bulgaria(ORIGIN)["ARI", "BG"].round(1)) == [1314.9, 958.2]


def test_a_saved_forecast_is_replaced_only_in_the_evening_and_for_newer_national_numbers(folder, tmp_path, monkeypatch):
    at, name = lambda *x: datetime(*x, tzinfo=CENTRAL), "2026-12-30-kawrydav-blend"
    set_clock(monkeypatch, at(2026, 12, 30, 21))
    t = data.known(ORIGIN, "ILI", folder)
    found = {("ILI", "FR"): pd.concat([t["FR"].iloc[-6:], t["FR"].iloc[-1:].set_axis([pd.Timestamp("2026-12-27")])])}
    path, made = tmp_path / f"{name}.csv", []
    old = build(CONFIG, ORIGIN, folder)[0]
    old.loc[old["location"] == "AT", "value"] = 7.
    old.to_csv(path, index=False, lineterminator="\n")
    before = path.read_bytes()
    monkeypatch.setattr(national, "collect", lambda o: (found, []))
    monkeypatch.setattr(weekly, "build", lambda *a: made.append(a) or build(*a))
    weekly.run(CONFIG, at(2026, 12, 30, 11), tmp_path, data=folder)
    assert path.read_bytes() == before
    (tmp_path / "records").mkdir()
    record = tmp_path / "records" / f"{name}.json"
    record.write_text(json.dumps({"printed": ["ILI FR: national number used for the week ending 2026-12-27"]}))
    weekly.run(CONFIG, at(2026, 12, 30, 20), tmp_path, data=folder)
    assert path.read_bytes() == before and not made
    record.write_text(json.dumps({"printed": ["ILI FR: national number used for the week ending 2026-12-20", "ILI AT: national number used for the week ending 2026-12-27"]}))
    weekly.run(CONFIG, at(2026, 12, 30, 20), tmp_path, data=folder)
    new = pd.read_csv(path)
    assert len(made) == 1 and len(new) == len(old) and path.read_bytes() != before
    austria = new[new["location"] == "AT"].groupby("target")["value"]   # its website could not be read this time: the saved forecast stays
    assert (austria.min()["ILI incidence"], austria.max()["ILI incidence"]) == (7, 7) and austria.max()["ARI incidence"] != 7


def test_usual_later_changes_are_learned_only_from_before_the_deadline(tmp_path):
    weeks = pd.date_range("2026-01-04", "2026-12-20", freq="7D")
    for day in [w + pd.Timedelta(days=5) for w in weeks[10:]] + [ORIGIN]:
        t = pd.DataFrame({"CY": 1000., "DE": 500.}, weeks[weeks < day])
        t.iloc[-1, 0] = 600.                                    # Cyprus: the newest number is always too low
        write(tmp_path, "ERVISS", str(day.date()), "ARI", t if day < ORIGIN else t * 9)
    z = revisions.usual_changes(ORIGIN, "ARI", tmp_path)
    assert .8 * np.log(1000 / 600) < z["CY"].iloc[-1] < np.log(1000 / 600) and abs(z["CY"].iloc[:-1]).max() < 1e-9 and abs(z["DE"]).max() < 1e-9
    t = data.known(ORIGIN, "ARI", tmp_path)
    assert 900 < revisions.correct(t, z)["CY"].iloc[-1] < 1000 and revisions.correct(t, z, leave=["CY"])["CY"].iloc[-1] == 600


def test_history_downloads_only_what_is_missing(tmp_path, monkeypatch):
    names, asked = [f"{d}-ILI_incidence.csv" for d in ("2024-10-11", "2025-01-03", "2026-12-25", "2026-12-30")], []
    monkeypatch.setattr(data, "fetch", lambda url: json.dumps({"tree": [{"path": n} for n in names]}).encode() if url.startswith(data.API) else asked.append(url) or b"x")
    monkeypatch.setattr(data, "ages", lambda *a: None)
    (tmp_path / "ERVISS").mkdir()
    (tmp_path / "ERVISS" / names[0]).write_bytes(b"old")
    data.history(ORIGIN, tmp_path)
    assert sorted(u[-28:] for u in asked) == sorted(n[-28:] for n in names[1:3]) and (tmp_path / "ERVISS" / names[0]).read_bytes() == b"old"


def test_cyprus_ages_show_which_totals_are_incomplete(tmp_path):
    weeks = pd.date_range("2025-01-05", "2026-12-20", freq="7D")
    ages = pd.DataFrame(np.random.default_rng(3).uniform(5, 30, (len(weeks), 4)), weeks, revisions.YOUNG_TO_OLD)
    final, parts = ages.to_numpy() @ [.1, .2, .5, .2], []
    write(tmp_path, "ERVISS", "2026-12-25", "ARI", pd.DataFrame({"CY": np.r_[final[:-1], final[-1] / 1.5] * 1000}, weeks))
    for day in pd.date_range("2026-06-05", "2026-12-25", freq="7D"):
        t = ages[weeks < day].assign(total=final[:(weeks < day).sum()])
        t.iloc[-1, -1] /= 1.5                                    # the newest total lacks the children
        parts.append(revisions.completeness(day, t))
    assert parts[-1]["incomplete"].tolist() == [False] * (len(parts[-1]) - 1) + [True]
    pd.concat(parts).to_csv(tmp_path / "seen.csv", index=False)
    z = revisions.cyprus(ORIGIN, tmp_path, tmp_path / "seen.csv")
    assert .8 * np.log(1.5) < z.iloc[-1] <= np.log(1.5) + .01 and abs(z.iloc[:-1]).max() < .01
    assert revisions.cyprus(ORIGIN + 4 * data.WEEK, tmp_path, tmp_path / "seen.csv") is None   # too old

"""Numbers straight from national health institutes, which are often out before the hub has them.

The hub's data ends about ten days before a round closes. Several countries publish the week after that before the deadline, which is the first week
we forecast; England publishes weeks that reach the hub later. All of it is public. Each source is read at every run and nothing of it is stored here.
A source that cannot be read, or whose numbers no longer agree with the hub's in the weeks both have, is left out and reported.
"""
from __future__ import annotations

import html
import io
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .data import WEEK

AGENT = "respicast-locale-models (https://github.com/kawrydav/respicast-locale-models)"
# How the first number of a week changes until the hub's final one: (mean, spread) of the logarithm. From the hub's dated copies since October 2024.
# Bulgaria and Slovakia were never revised and agree with the hub to the decimal; Czechia's share of the national number in the hub varies a little.
FIRST = {("ILI", "FR"): (-.093, .05), ("ARI", "FR"): (-.101, .05), ("ARI", "BG"): (0, .02), ("ILI", "SK"): (0, .02), ("ARI", "SK"): (0, .02),
         ("ILI", "CZ"): (0, .06), ("ARI", "CZ"): (0, .06), ("ILI", "AT"): (0, .08), ("ILI", "GB-ENG"): (0, .03)}
SECOND = {("ILI", "FR"): -.028, ("ARI", "FR"): -.031}   # the same for the week before the newest
RECENT = 8     # weeks shared with the hub that show how the two levels compare
APART = .12    # typical disagreement (on the log scale) above which a source is not used


def fetch(url: str) -> bytes:
    for last in (False, True):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if last or e.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if last:
                raise
        time.sleep(3)


def page(url: str) -> str:
    return fetch(url).decode("utf-8", "replace")


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]*>", " ", text)))


def number(text: str) -> float:
    return float(re.sub(r"[\s\xa0]", "", text).replace(",", "."))


def sunday(year: int, week: int) -> pd.Timestamp:
    return pd.Timestamp.fromisocalendar(int(year), int(week), 7)


def series(found: dict) -> pd.Series:
    return pd.Series(list(found.values()), pd.DatetimeIndex(list(found)), dtype=float).sort_index()


def england(origin) -> dict:
    """UK Health Security Agency, weekly report on Thursdays: ILI consultation rate (RCGP), since 2018. Open Government Licence v3.0."""
    y = origin.year - (origin.month < 7)
    links = re.findall(r'https://assets[^"]*weekly-influenza-and-COVID-19-report-data-week-[^"]*\.ods',
                       page(f"https://www.gov.uk/government/statistics/national-flu-and-covid-19-surveillance-reports-{y}-to-{y + 1}-season"))
    return {("ILI", "GB-ENG"): england_file(fetch(links[0]))}


def england_file(raw: bytes) -> pd.Series:
    T, X, out = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}", "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}", {}
    for t in ET.fromstring(zipfile.ZipFile(io.BytesIO(raw)).read("content.xml")).iter(T + "table"):
        rows = [["".join("".join(p.itertext()) for p in x.iter(X + "p")) for x in w if x.tag == T + "table-cell"] for w in t.iter(T + "table-row")]
        if any(r and re.search(r"RCGP ILI consultation rates per 100,000, all ages, England", r[0]) for r in rows[:3]):
            for r in rows:
                if len(r) >= 4 and re.fullmatch(r"\d+ \w+ \d{4}", r[0]) and re.fullmatch(r"[\d.]+", r[3]):   # the Monday, season, week, rate
                    out[pd.to_datetime(r[0], format="%d %B %Y") + pd.Timedelta(days=6)] = float(r[3])
    return series(out)


def france(origin) -> dict:
    """Réseau Sentinelles, IPLESP (INSERM/Sorbonne Université), https://www.sentiweb.fr/ : Wednesdays, usually in the evening. Free for non-commercial use with this credit."""
    out = {}
    for kind, i in (("ILI", 3), ("ARI", 25)):
        t = pd.read_csv(io.BytesIO(fetch(f"https://www.sentiweb.fr/datasets/all/inc-{i}-PAY.csv")), comment="#")
        out[kind, "FR"] = series({sunday(str(w)[:4], str(w)[4:]): v for w, v in zip(t["week"], pd.to_numeric(t["inc100"], errors="coerce"))}).iloc[-30:]
    return out


def bulgaria(origin) -> dict:
    """National Centre of Infectious and Parasitic Diseases: ARI per 10,000, the two newest weeks, by Tuesday."""
    found = {}
    for k in (1, 2):
        t = page(f"https://grippe.gateway.bg/table.php?offset={k}")
        day = re.search(r"до (\d\d)-(\d\d)-(\d{4})", t)
        total = [plain(r).split() for r in re.findall(r"<tr.*?</tr>", t, re.S) if "Общо за страната" in r]
        found[pd.Timestamp(f"{day[3]}-{day[2]}-{day[1]}")] = 10 * float(total[0][-1])
    return {("ARI", "BG"): series(found)}


def slovakia(origin) -> dict:
    """Public Health Authority: weekly information on ARI and ILI, on Mondays."""
    ari, ili, trouble = {}, {}, "no numbers on the pages"
    for back in range(4):
        y, w, _ = (origin - pd.Timedelta(days=3) - back * WEEK).isocalendar()
        try:
            t = plain(page("https://www.uvzsr.sk/web/uvz/home/-/asset_publisher/lgbl/content/informacia-o-vyskyte-akutnych-respiracnych-ochoreni-a-chripky-a-"
                           f"chripke-podobnych-ochoreni-v-slovenskej-republike-za-{w}-kalendarny-tyzden-{y}"))
        except OSError as e:   # the newest page may not exist yet
            trouble = f"{type(e).__name__}: {e}"
            continue
        a = re.search(rf"\b{w}\. kalendárnom týždni {y} bolo hlásených.{{0,80}}\(ARO\).{{0,20}}chorobnosť ([\d \xa0]+,\d)", t)
        i = re.search(r"\(chorobnosť ([\d \xa0]+,\d)/100", t)
        if a and i:
            ari[sunday(y, w)], ili[sunday(y, w)] = number(a[1]), number(i[1])
    if not ari:
        raise ValueError(trouble)
    return {("ARI", "SK"): series(ari), ("ILI", "SK"): series(ili)}


def czechia(origin) -> dict:
    """National Institute of Public Health (SZÚ), weekly PDF on Mondays."""
    from pypdf import PdfReader
    index = page("https://szu.gov.cz/publikace-szu/data/akutni-respiracni-infekce-chripka/")
    ari, ili = {}, {}
    for back in range(5):
        y, w, _ = (origin - pd.Timedelta(days=3) - back * WEEK).isocalendar()
        link = re.search(rf'https://szu\.gov\.cz/wp-content/uploads/\d{{4}}/\d\d/{w}_tyden\.pdf', index)
        if not link:
            continue
        got = czechia_file("\n".join(p.extract_text() for p in PdfReader(io.BytesIO(fetch(link[0]))).pages[:6]))
        for to, v in zip((ari, ili), got):
            if v:
                to[sunday(y, w)] = v
    return {("ARI", "CZ"): series(ari), ("ILI", "CZ"): series(ili)}


def czechia_file(text: str) -> tuple[float | None, float | None]:
    """ARI from the sentence that gives it; ILI from its table: number and change in percent for five age groups and, last, the total."""
    s = re.sub(r"\s+", " ", text)
    a = re.search(r"\(ARI\) úrovně (\d[\d ]*) na 100 ?000", s)
    i = re.search(r"ILI Relativní nemocnost na 100000 .{0,260}?Change \[%\] ((?:-?\d+(?:,\d+)? ){11}-?\d+(?:,\d+)?)", s)
    return number(a[1]) if a else None, float(i[1].split()[-2]) if i and i[1].split()[-2].isdigit() else None


def austria(origin) -> dict:
    """AGES (Austrian Agency for Health and Food Safety): ILI per 100,000 by week of the season."""
    first = origin.year - (origin.month < 7)
    for t in re.findall(r"<table.*?</table>", page("https://www.ages.at/mensch/krankheit/krankheitserreger-von-a-bis-z/grippe"), re.S):
        rows = [[plain(c).strip() for c in re.findall(r"<t[hd].*?</t[hd]>", r, re.S)] for r in re.findall(r"<tr.*?</tr>", t, re.S)]
        if rows and rows[0][:2] == ["Woche", f"Saison {first}/{first + 1}"]:
            return {("ILI", "AT"): series({sunday(first + (int(r[0]) < 30), r[0]): float(r[1].replace(".", "").replace(",", ".")) for r in rows[1:] if r[1] not in ("NA", "0", "")})}
    raise ValueError("the table was not found")


SOURCES = {"England (UKHSA)": england, "France (Sentinelles)": france, "Bulgaria (NCIPD)": bulgaria, "Slovakia (ÚVZ SR)": slovakia, "Czechia (SZÚ)": czechia,
           "Austria (AGES)": austria}
WHOLE = {("ILI", "GB-ENG")}   # sources used for every week the hub lacks; the others only from the hub's newest week on
REVISED = {"FR"}              # countries whose own numbers for recent weeks are corrected before the hub's are: their last four weeks come from the source


def collect(origin) -> tuple[dict, list[str]]:
    """({(kind, country): weekly numbers}, sources that could not be read)"""
    origin, out, failed = pd.Timestamp(origin), {}, []

    def one(item):
        try:
            got = {k: s[(s.index <= origin - pd.Timedelta(days=3))].dropna() for k, s in item[1](origin).items()}
            if not any(len(s) for s in got.values()):
                raise ValueError("no numbers found")
            return got, None
        except Exception as e:   # one country's website must not stop the forecast
            return {}, f"{item[0]} could not be read: {type(e).__name__}: {str(e)[:120]}"
    with ThreadPoolExecutor(len(SOURCES)) as pool:
        for got, problem in pool.map(one, SOURCES.items()):
            out |= got
            failed += [problem] if problem else []
    return out, failed


def add(t: pd.DataFrame, kind: str, found: dict) -> tuple[pd.DataFrame, dict, list[str]]:
    """The hub's table with the national numbers, on the hub's level, in the weeks it lacks. Also {country: (value, mean, spread)} of the numbers that were
    added as a country's newest, and what was done."""
    t, new, said = t.copy(), {}, []
    for (k, c), s in found.items():
        if k != kind or c not in t or not len(s):
            continue
        hub = t[c].dropna()
        both = hub.index.intersection(s.index)[-RECENT:]
        if not len(both) or hub.empty:
            said.append(f"{kind} {c}: national numbers not used, no week in common with the hub")
            continue
        apart = np.log((hub[both] + .1) / (s[both] + .1))
        level = float(np.median(apart))
        if np.median(np.abs(apart - level)) > APART or abs(level) > .7:
            said.append(f"CHECK {kind} {c}: national numbers not used, they no longer agree with the hub's")
            continue
        s = s * np.exp(level)
        weeks = [w for w in s.index if (w > hub.index[-1] or (k, c) in WHOLE) and w not in hub.index]
        fresh = [w for w in weeks if w > hub.index[-1]]
        if fresh and abs(np.log((s[fresh[-1]] + 1) / (hub.iloc[-1] + 1))) > 1.8:
            said.append(f"CHECK {kind} {c}: national number {s[fresh[-1]]:.0f} not used, too far from the hub's last {hub.iloc[-1]:.0f}")
            continue
        if c in REVISED:
            weeks = sorted({*weeks, *both[-4:]})
        if weeks:
            t = t.reindex(t.index.union(weeks)).asfreq("7D")
            t.loc[weeks, c] = s[weeks]
        mean, spread = FIRST[k, c]
        if fresh:
            newest = fresh[-1]
            new[c] = float(s[newest]), mean, spread
            t.loc[newest, c] *= np.exp(mean)
            if newest - WEEK in t.index:
                t.loc[newest - WEEK, c] *= np.exp(SECOND.get((k, c), 0))
            said.append(f"{kind} {c}: national number used for the week ending {newest.date()}")
    return t, new, said


def used(lines) -> dict[tuple[str, str], str]:
    """{(kind, country): newest week taken from a national institute}, from the lines that `add` returned (or a record of them)."""
    found = [re.match(r"(ILI|ARI) (\S+): national number (?:used|kept) for the week ending (\d{4}-\d\d-\d\d)", x) for x in lines]
    return {(m[1], m[2]): m[3] for m in found if m}

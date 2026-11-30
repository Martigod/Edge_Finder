"""
odds_api.py - fresh pre-match odds from The Odds API (https://the-odds-api.com).

Free plan: 500 credits per month. One scan = 1 credit per league = 5 credits
(region "eu", market "h2h" = 1X2). So ~100 scans per month - plenty for 2-3 scans a week.

Your key: put it in a file called odds_api_key.txt in the project folder (one line, nothing else),
or set the environment variable ODDS_API_KEY. NEVER share the key or upload it anywhere.

The result has the same columns as football-data's fixtures.csv
(Div, Date, HomeTeam, AwayTeam, AvgH/D/A, MaxH/D/A, B365H/D/A, PSH/D/A, BetanoH/D/A),
so scanner.py can use either source the same way.

Test alone:  python odds_api.py      (prints the upcoming matches it found, uses 5 credits)
"""
import difflib
import os
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import LEAGUES, MATCHES_FILE

API_URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
KEY_FILE = Path("odds_api_key.txt")
DAYS_AHEAD = 10          # only matches in the next 10 days
LOCAL_TZ = "Europe/Sofia"

# football-data league code -> The Odds API sport key
SPORTS = {
    "E0": "soccer_epl",
    "SP1": "soccer_spain_la_liga",
    "D1": "soccer_germany_bundesliga",
    "I1": "soccer_italy_serie_a",
    "F1": "soccer_france_ligue_one",
}

# The Odds API bookmaker key -> our column prefix (only these get their own columns)
BOOKMAKERS = {"bet365": "B365", "pinnacle": "PS", "betano": "Betano"}

# Team names that the automatic matching cannot guess. Left = The Odds API, right = football-data.
# If the scanner says "unknown team", add the pair here.
TEAM_NAMES = {
    "Manchester United": "Man United", "Manchester City": "Man City",
    "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
    "Tottenham Hotspur": "Tottenham", "Brighton and Hove Albion": "Brighton",
    "Newcastle United": "Newcastle", "West Ham United": "West Ham", "Leeds United": "Leeds",
    "Ipswich Town": "Ipswich", "Coventry City": "Coventry", "Hull City": "Hull",
    "Paris Saint Germain": "Paris SG", "Paris FC": "Paris FC", "Olympique Lyonnais": "Lyon",
    "Olympique Marseille": "Marseille", "Stade Rennais": "Rennes", "Stade Brestois 29": "Brest", "AS Monaco": "Monaco",
    "Atlético Madrid": "Ath Madrid", "Atletico Madrid": "Ath Madrid", "Athletic Bilbao": "Ath Bilbao",
    "Real Sociedad": "Sociedad", "Rayo Vallecano": "Vallecano", "Espanyol": "Espanol",
    "Deportivo La Coruña": "La Coruna", "Deportivo La Coruna": "La Coruna",
    "Racing Santander": "Santander", "Deportivo Alavés": "Alaves", "Deportivo Alaves": "Alaves", "Celta Vigo": "Celta", "Real Betis": "Betis",
    "Borussia Monchengladbach": "M'gladbach", "Borussia Mönchengladbach": "M'gladbach",
    "Eintracht Frankfurt": "Ein Frankfurt", "1. FC Köln": "FC Koln", "FC Koln": "FC Koln",
    "Hamburger SV": "Hamburg", "Borussia Dortmund": "Dortmund", "Bayer Leverkusen": "Leverkusen",
    "TSG Hoffenheim": "Hoffenheim", "FSV Mainz 05": "Mainz", "SV Elversberg": "Elversberg",
    "Inter Milan": "Inter", "AC Milan": "Milan", "Hellas Verona": "Verona",
}


# Bookmakers licensed only for one country, shown by The Odds API as "Unibet (SE)", "Codere (IT)".
# Not available from Bulgaria, so they are left out of the "best odds". Add more codes if needed (e.g. "FR").
EXCLUDED_COUNTRIES = {"SE", "IT", "NL"}


# Bookmakers with a Bulgarian license from the NRA (НАП). Matched by name, ignoring case.
# NOT taken from the official list: compiled from Bulgarian betting sites (Nov 2026). Check the official
# NRA list (nra.bg) and edit this set when it changes. Most of these are NOT in The Odds API data.
BG_LICENSED = {"bet365", "betano", "bwin", "efbet", "winbet", "palms bet", "palmsbet", "8888",
               "sesame", "inbet", "slybet", "imperiabet", "betwild", "betvam", "webbet", "mybet", "7777"}


def is_bg_licensed(title):
    t = title.lower()
    return any(name in t for name in BG_LICENSED)


def is_country_only(title):
    return any(title.endswith(f"({code})") for code in EXCLUDED_COUNTRIES)


def is_exchange(bookmaker_key):
    """Betting exchanges (people bet against each other, the site takes a commission)."""
    return "_ex_" in bookmaker_key or bookmaker_key.endswith("_ex") or bookmaker_key in {"matchbook", "smarkets"}


def get_key():
    if KEY_FILE.exists():
        return KEY_FILE.read_text(encoding="utf-8").strip()
    return os.environ.get("ODDS_API_KEY", "").strip()


def simple(name):
    """'1. FC Köln' -> 'koln': lowercase, no accents, no club words like FC/AC/SV."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = [w for w in name.replace(".", " ").replace("'", "").split()
             if w not in {"fc", "afc", "cf", "ac", "as", "sv", "ssc", "us", "1", "club", "de", "calcio"}]
    return " ".join(words)


def make_name_matcher(known_teams):
    """Returns a function: Odds API name -> football-data name (or None if unsure)."""
    by_simple = {simple(t): t for t in known_teams}

    def match(api_name):
        if api_name in TEAM_NAMES:
            return TEAM_NAMES[api_name]
        if api_name in known_teams:
            return api_name
        s = simple(api_name)
        if s in by_simple:
            return by_simple[s]
        # all words of exactly one known name appear in the API name: "deportivo alaves" -> "alaves"
        words = set(s.split())
        inside = [t for k, t in by_simple.items() if k and set(k.split()) <= words]
        if len(inside) == 1:
            return inside[0]
        close = difflib.get_close_matches(s, list(by_simple), n=1, cutoff=0.75)
        return by_simple[close[0]] if close else None

    return match


def event_rows(events, league, match_name, unknown, seen_books):
    """Turns The Odds API events into fixture rows (one per match)."""
    rows = []
    now = pd.Timestamp.now(tz="UTC")
    for ev in events:
        start = pd.Timestamp(ev["commence_time"])
        if not (now <= start <= now + pd.Timedelta(days=DAYS_AHEAD)):
            continue
        home, away = match_name(ev["home_team"]), match_name(ev["away_team"])
        for api_name, ours in ((ev["home_team"], home), (ev["away_team"], away)):
            if ours is None:
                unknown.add(f"{league}: {api_name}")
        if home is None or away is None:
            continue

        # collect 1X2 odds per bookmaker: [home, draw, away]
        prices, titles = {}, {}
        for bm in ev.get("bookmakers", []):
            for market in bm.get("markets", []):
                if market["key"] != "h2h":
                    continue
                o = {x["name"]: x["price"] for x in market["outcomes"]}
                trio = [o.get(ev["home_team"]), o.get("Draw"), o.get(ev["away_team"])]
                if all(trio):
                    prices[bm["key"]] = trio
                    titles[bm["key"]] = bm.get("title", bm["key"])
                    seen_books.add(titles[bm["key"]])
        if not prices:
            continue
        all_odds = np.array(list(prices.values()), dtype=float)
        # Best odds: real bookmakers only. Exchanges (Betfair, Matchbook...) show prices BEFORE their
        # commission (2-5% of winnings), so their "best" price is not what you would really get.
        # Also left out: country-only bookmakers you cannot use from Bulgaria (see EXCLUDED_COUNTRIES).
        normal = {k: v for k, v in prices.items()
                  if not is_exchange(k) and not is_country_only(titles[k])} or prices
        row = {
            "Div": league, "Date": start.tz_convert(LOCAL_TZ).tz_localize(None).normalize(),
            "Time": start.tz_convert(LOCAL_TZ).strftime("%H:%M"),
            "HomeTeam": home, "AwayTeam": away, "n_bookmakers": len(prices),
        }
        for k, side in enumerate("HDA"):
            row[f"Avg{side}"] = all_odds[:, k].mean()   # same idea as football-data's Avg columns
            best = max(v[k] for v in normal.values())
            row[f"Max{side}"] = best
            # who offers it (if several do, show up to 3 names)
            row[f"MaxBook{side}"] = ", ".join(titles[b] for b, v in normal.items() if v[k] == best)
            if row[f"MaxBook{side}"].count(",") >= 3:
                row[f"MaxBook{side}"] = ", ".join(row[f"MaxBook{side}"].split(", ")[:3]) + " +more"
            # the same, but only bookmakers with a Bulgarian license (empty if none of them is in the data)
            bg = {b: v for b, v in prices.items() if is_bg_licensed(titles[b])}
            best_bg = max((v[k] for v in bg.values()), default=np.nan)
            row[f"MaxBG{side}"] = best_bg
            row[f"MaxBGBook{side}"] = ", ".join(titles[b] for b, v in bg.items() if v[k] == best_bg)
        for bm_key, prefix in BOOKMAKERS.items():
            for k, side in enumerate("HDA"):
                row[f"{prefix}{side}"] = prices[bm_key][k] if bm_key in prices else np.nan
        rows.append(row)
    return rows


def fetch_fixtures(key=None):
    """Upcoming matches with fresh odds for all our leagues, in fixtures.csv format."""
    key = key or get_key()
    if not key:
        raise RuntimeError(f"No Odds API key: create {KEY_FILE} or set ODDS_API_KEY")
    matches = pd.read_csv(MATCHES_FILE, usecols=["League", "HomeTeam", "AwayTeam"])
    rows, unknown, seen_books, remaining = [], set(), set(), "?"
    for league in LEAGUES:
        known = set(matches.loc[matches["League"] == league, "HomeTeam"]) | \
                set(matches.loc[matches["League"] == league, "AwayTeam"])
        response = requests.get(API_URL.format(sport=SPORTS[league]), timeout=30, params={
            "apiKey": key, "regions": "eu", "markets": "h2h", "oddsFormat": "decimal"})
        if response.status_code == 401:
            raise RuntimeError("The Odds API says the key is wrong or out of credits (401)")
        response.raise_for_status()
        remaining = response.headers.get("x-requests-remaining", "?")
        rows += event_rows(response.json(), league, make_name_matcher(known), unknown, seen_books)

    print(f"The Odds API: {len(rows)} upcoming matches, credits left this month: {remaining}")
    bg_seen = sorted(b for b in seen_books if is_bg_licensed(b))
    print("Bookmakers with a Bulgarian license in the data: " + (", ".join(bg_seen) or "NONE"))
    if unknown:
        print("Unknown team names (matches skipped) - add them to TEAM_NAMES in odds_api.py:")
        for name in sorted(unknown):
            print("   ", name)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fx = fetch_fixtures()
    if not fx.empty:
        print(fx[["Div", "Date", "Time", "HomeTeam", "AwayTeam", "n_bookmakers", "AvgH", "AvgD", "AvgA",
                  "PSH", "BetanoH"]].to_string(index=False))

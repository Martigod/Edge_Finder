"""
odds_api.py - fresh pre-match odds from The Odds API (https://the-odds-api.com).

Free plan: 500 credits per month. One scan = 2 credits per league = 10 credits
(region "eu", markets "h2h" = 1X2 and "totals" = over/under goals). ~50 scans per month.

Your key: put it in a file called odds_api_key.txt in the project folder (one line, nothing else),
or set the environment variable ODDS_API_KEY. NEVER share the key or upload it anywhere.

The result has the same columns as football-data's fixtures.csv
(Div, Date, HomeTeam, AwayTeam, AvgH/D/A, MaxH/D/A, B365H/D/A, PSH/D/A),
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

from config import DATA_DIR, LEAGUES, MATCHES_FILE

API_URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
KEY_FILE = Path("odds_api_key.txt")
CREDITS_FILE = DATA_DIR / "odds_api_credits.txt"   # credits left after the last scan (shown in app.py)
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
BOOKMAKERS = {"bet365": "B365", "pinnacle": "PS"}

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


def add_best(row, prices, titles, sides):
    """Adds Avg<side>, Max<side>, MaxBook<side> for each side (e.g. ">2.5") from {bookmaker: [odds...]}."""
    usable = {k: v for k, v in prices.items() if not is_exchange(k) and not is_country_only(titles[k])}
    for k, side in enumerate(sides):
        if not prices:
            row[f"Avg{side}"] = row[f"Max{side}"] = np.nan
            row[f"MaxBook{side}"] = ""
            continue
        row[f"Avg{side}"] = np.mean([v[k] for v in prices.values()])
        pool = usable or prices
        best = max(v[k] for v in pool.values())
        row[f"Max{side}"] = best
        names = [titles[b] for b, v in pool.items() if v[k] == best]
        row[f"MaxBook{side}"] = ", ".join(names[:3]) + (" +more" if len(names) > 3 else "")


def event_rows(events, league, match_name, unknown):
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

        # collect odds per bookmaker: 1X2 [home, draw, away] and over/under 2.5 goals [over, under]
        prices, totals, titles = {}, {}, {}
        for bm in ev.get("bookmakers", []):
            titles[bm["key"]] = bm.get("title", bm["key"])
            for market in bm.get("markets", []):
                if market["key"] == "h2h":
                    o = {x["name"]: x["price"] for x in market["outcomes"]}
                    trio = [o.get(ev["home_team"]), o.get("Draw"), o.get(ev["away_team"])]
                    if all(trio):
                        prices[bm["key"]] = trio
                elif market["key"] == "totals":
                    o = {x["name"]: x["price"] for x in market["outcomes"] if x.get("point") == 2.5}
                    pair = [o.get("Over"), o.get("Under")]
                    if all(pair):
                        totals[bm["key"]] = pair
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
            "event_id": ev["id"], "sport": SPORTS[league],     # for fetch_extras()
        }
        for k, side in enumerate("HDA"):
            row[f"Avg{side}"] = all_odds[:, k].mean()   # same idea as football-data's Avg columns
            best = max(v[k] for v in normal.values())
            row[f"Max{side}"] = best
            # who offers it (if several do, show up to 3 names)
            row[f"MaxBook{side}"] = ", ".join(titles[b] for b, v in normal.items() if v[k] == best)
            if row[f"MaxBook{side}"].count(",") >= 3:
                row[f"MaxBook{side}"] = ", ".join(row[f"MaxBook{side}"].split(", ")[:3]) + " +more"
        add_best(row, totals, titles, [">2.5", "<2.5"])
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
    rows, unknown, remaining = [], set(), "?"
    for league in LEAGUES:
        known = set(matches.loc[matches["League"] == league, "HomeTeam"]) | \
                set(matches.loc[matches["League"] == league, "AwayTeam"])
        response = requests.get(API_URL.format(sport=SPORTS[league]), timeout=30, params={
            "apiKey": key, "regions": "eu", "markets": "h2h,totals", "oddsFormat": "decimal"})
        if response.status_code == 401:
            raise RuntimeError("The Odds API says the key is wrong or out of credits (401)")
        response.raise_for_status()
        remaining = response.headers.get("x-requests-remaining", "?")
        rows += event_rows(response.json(), league, make_name_matcher(known), unknown)

    print(f"The Odds API: {len(rows)} upcoming matches, credits left this month: {remaining}")
    CREDITS_FILE.write_text(str(remaining), encoding="utf-8")
    if unknown:
        print("Unknown team names (matches skipped) - add them to TEAM_NAMES in odds_api.py:")
        for name in sorted(unknown):
            print("   ", name)
    return pd.DataFrame(rows)


EVENT_URL = "https://api.the-odds-api.com/v4/sports/{sport}/events/{event}/odds"
# extra markets, fetched per match: costs 1 credit per market that has odds = up to 3 credits per match
EXTRA_MARKETS = {"btts": "btts", "alternate_totals_corners": "corners", "alternate_totals_cards": "cards"}


def main_line(lines):
    """{point: {bookmaker: [over, under]}} -> the point where over and under are closest (the "main" line)."""
    def gap(point):
        pairs = lines[point].values()
        return np.mean([abs(o - u) for o, u in pairs]) - 0.001 * len(lines[point])   # tie: more bookmakers
    return min(lines, key=gap) if lines else None


def fetch_extras(fixtures, key=None):
    """BTTS, corners and cards odds for the given fixtures (rows with event_id, sport).
    One row per match: btts_avg_yes/no, btts_max_yes/no, btts_book_yes/no;
    corners_line, corners_avg_over/under, corners_max_over/under, corners_book_over/under; same for cards."""
    key = key or get_key()
    rows, remaining = [], "?"
    for _, f in fixtures.iterrows():
        response = requests.get(EVENT_URL.format(sport=f["sport"], event=f["event_id"]), timeout=30, params={
            "apiKey": key, "regions": "eu", "markets": ",".join(EXTRA_MARKETS), "oddsFormat": "decimal"})
        if response.status_code in (401, 422, 404):
            print(f"  extra markets for {f['HomeTeam']} - {f['AwayTeam']}: not available ({response.status_code})")
            continue
        response.raise_for_status()
        remaining = response.headers.get("x-requests-remaining", remaining)
        btts, totals, titles = {}, {"corners": {}, "cards": {}}, {}
        for bm in response.json().get("bookmakers", []):
            titles[bm["key"]] = bm.get("title", bm["key"])
            for market in bm.get("markets", []):
                name = EXTRA_MARKETS.get(market["key"])
                if name == "btts":
                    o = {x["name"]: x["price"] for x in market["outcomes"]}
                    if o.get("Yes") and o.get("No"):
                        btts[bm["key"]] = [o["Yes"], o["No"]]
                elif name:
                    by_point = {}
                    for x in market["outcomes"]:
                        by_point.setdefault(x.get("point"), {})[x["name"]] = x["price"]
                    for point, o in by_point.items():
                        if o.get("Over") and o.get("Under"):
                            totals[name].setdefault(point, {})[bm["key"]] = [o["Over"], o["Under"]]
        row = {"HomeTeam": f["HomeTeam"], "AwayTeam": f["AwayTeam"]}
        tmp = {}
        add_best(tmp, btts, titles, ["yes", "no"])
        for side in ("yes", "no"):
            row[f"btts_avg_{side}"], row[f"btts_max_{side}"] = tmp[f"Avg{side}"], tmp[f"Max{side}"]
            row[f"btts_book_{side}"] = tmp[f"MaxBook{side}"]
        for name, lines in totals.items():
            point = main_line(lines)
            row[f"{name}_line"] = point if point is not None else np.nan
            tmp = {}
            add_best(tmp, lines.get(point, {}), titles, ["over", "under"])
            for side in ("over", "under"):
                row[f"{name}_avg_{side}"], row[f"{name}_max_{side}"] = tmp[f"Avg{side}"], tmp[f"Max{side}"]
                row[f"{name}_book_{side}"] = tmp[f"MaxBook{side}"]
        rows.append(row)
    if rows:
        CREDITS_FILE.write_text(str(remaining), encoding="utf-8")
    print(f"The Odds API extra markets (BTTS, corners, cards): {len(rows)} matches, credits left: {remaining}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fx = fetch_fixtures()
    if not fx.empty:
        print(fx[["Div", "Date", "Time", "HomeTeam", "AwayTeam", "n_bookmakers", "AvgH", "AvgD", "AvgA",
                  "PSH"]].to_string(index=False))

"""
team_logos.py - downloads club logos for app.py (run once; again when a new club appears).

1. API-Football team ids: from the injury files already downloaded (data/raw/injuries_*.json);
   clubs that are not there (e.g. promoted this season) are searched by name with your API-Football key
   (1 request per club, 7 s apart: the free plan allows 10 per minute and 100 per day).
2. Logos: https://media.api-sports.io/football/teams/<id>.png  ->  data/logos/teams/<football-data name>.png

Run:  python team_logos.py
The logos are trademarks of the clubs: they stay in data/ (not uploaded to GitHub).
"""
import json
import time

import pandas as pd
import requests

from config import DATA_DIR, FEATURES_FILE, MATCHES_FILE
from injuries import KEY_FILE, api_team_ids

TEAM_LOGO_DIR = DATA_DIR / "logos" / "teams"
IDS_FILE = DATA_DIR / "team_ids.json"
SEARCH_URL = "https://v3.football.api-sports.io/teams"
LOGO_URL = "https://media.api-sports.io/football/teams/{id}.png"

# football-data name -> name to search for, when the short name finds nothing (or the wrong club)
SEARCH_NAMES = {"Paris FC": "Paris FC", "Le Mans": "Le Mans", "Elversberg": "Elversberg",
                "Oviedo": "Oviedo", "Santander": "Racing Santander", "La Coruna": "Deportivo La Coruna",
                "Hull": "Hull City", "Coventry": "Coventry", "Pisa": "Pisa", "Paderborn": "Paderborn"}


def logo_path(team):
    """File of a club's logo (the name can contain ' as in Nott'm Forest - fine on Windows)."""
    return TEAM_LOGO_DIR / f"{team}.png"


def search_id(key, team):
    """Search API-Football by name -> team id or None. Uses 1 request."""
    for _ in range(3):
        r = requests.get(SEARCH_URL, headers={"x-apisports-key": key}, timeout=30,
                         params={"search": SEARCH_NAMES.get(team, team)})
        if r.status_code != 429 and not r.json().get("errors"):
            break
        time.sleep(65)   # "too many requests this minute": wait for the next minute and try again
    r.raise_for_status()
    found = r.json().get("response", [])
    # prefer a club (not a national or women's team) from one of our countries
    countries = {"England", "Spain", "Germany", "Italy", "France"}
    clubs = [x["team"] for x in found if not x["team"].get("national") and x["team"].get("country") in countries
             and " W" not in x["team"]["name"]]
    return clubs[0]["id"] if clubs else None


def main():
    teams = sorted(set(pd.read_csv(MATCHES_FILE, usecols=["HomeTeam"])["HomeTeam"]))
    ids = json.loads(IDS_FILE.read_text(encoding="utf-8")) if IDS_FILE.exists() else {}
    feats = pd.read_csv(FEATURES_FILE, usecols=["League", "HomeTeam"], low_memory=False)
    for (team, _season), (team_id, _league) in api_team_ids(feats).items():
        ids.setdefault(team, team_id)

    missing = [t for t in teams if t not in ids]
    key = KEY_FILE.read_text(encoding="utf-8").strip() if KEY_FILE.exists() else ""
    if missing and key:
        print(f"Searching {len(missing)} clubs by name: {', '.join(missing)}")
        for team in missing:
            time.sleep(7)   # free plan: max 10 requests per minute
            team_id = search_id(key, team)
            if team_id:
                ids[team] = team_id
            else:
                print(f"  not found: {team} (add a better name to SEARCH_NAMES)")
    IDS_FILE.write_text(json.dumps(ids, indent=1, ensure_ascii=False), encoding="utf-8")

    TEAM_LOGO_DIR.mkdir(parents=True, exist_ok=True)
    new = 0
    for team in teams:
        if team in ids and not logo_path(team).exists():
            r = requests.get(LOGO_URL.format(id=ids[team]), timeout=30)
            if r.ok and r.headers.get("content-type", "").startswith("image"):
                logo_path(team).write_bytes(r.content)
                new += 1
    have = sum(logo_path(t).exists() for t in teams)
    print(f"Logos: {have} of {len(teams)} clubs ({new} new) in {TEAM_LOGO_DIR}")


if __name__ == "__main__":
    main()

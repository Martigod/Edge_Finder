"""
features.py - turns the match list into model inputs (one row per match).

KEY RULE: every feature of a match uses ONLY matches played BEFORE it.
The code walks through matches in date order, builds the features from what it
knows so far, and only THEN updates its memory with the result. This stops the
model from "peeking at the future", which would make backtests look great but
fail with real bets.

Run:  python features.py     (needs data/matches.csv from download_data.py)
"""
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from config import FEATURES_FILE, MATCHES_FILE
from xg import add_xg

# --- Tunable constants -------------------------------------------------------
ELO_NEWCOMER = 1450.0         # rating for a team we have never seen (e.g. just promoted)
ELO_MEAN = 1500.0
ELO_K = 20.0                  # how fast ratings move after each match
ELO_HOME_ADV = 60.0           # rating points of home advantage
ELO_SEASON_REGRESSION = 0.25  # new season: ratings move 25% back toward the mean
FORM_N = 5                    # "recent form" = last 5 games (can span seasons)
SHOT_N = 10                   # shot stats use the last 10 games (less noisy)

# Early in a season a team has few games, so its averages are unreliable.
# "Shrinking" blends them with a typical value, as if the team had already
# played SHRINK_K average games. The more games played, the less the prior matters.
SHRINK_K = 4
H2H_K = 2
PPG_PRIOR = 1.37          # typical points per game
HOME_PPG_PRIOR = 1.55
AWAY_PPG_PRIOR = 1.20
STRONG_PPG_PRIOR = 1.10   # typical points per game against a strong opponent
WEAK_PPG_PRIOR = 1.60     # typical points per game against a weak opponent
GOALS_PRIOR = 1.35        # typical goals per team per game


def shrunk(total, n, prior, k=SHRINK_K):
    """Average of `total` over `n` games, blended with `prior` (worth k games)."""
    return (total + prior * k) / (n + k)


def mean_or_nan(values):
    """Average that ignores missing values; NaN if nothing is available."""
    values = [v for v in values if not math.isnan(v)]
    return sum(values) / len(values) if values else float("nan")


def elo_expected(elo_home, elo_away):
    """Expected score for the home team (1 = win, 0.5 = draw, 0 = loss)."""
    return 1.0 / (1.0 + 10 ** (-(elo_home + ELO_HOME_ADV - elo_away) / 400.0))


def new_season_stats():
    return dict(n=0, pts=0.0, gf=0.0, ga=0.0,
                home_n=0, home_pts=0.0, away_n=0, away_pts=0.0,
                strong_n=0, strong_pts=0.0, weak_n=0, weak_pts=0.0)


class Team:
    """Everything we remember about one team."""

    def __init__(self):
        self.elo = ELO_NEWCOMER
        self.last_date = None
        self.recent = deque(maxlen=SHOT_N)   # last games, newest at the end
        self.season = new_season_stats()     # resets every new season


def record_match(team, venue, gf, ga, opp_elo, strong_opp, perf,
                 shots, shots_against, sot, sot_against, date, xg=float("nan"), xg_against=float("nan")):
    """Add one finished match to a team's memory."""
    pts = 3 if gf > ga else 1 if gf == ga else 0
    s = team.season
    s["n"] += 1
    s["pts"] += pts
    s["gf"] += gf
    s["ga"] += ga
    s[f"{venue}_n"] += 1
    s[f"{venue}_pts"] += pts
    kind = "strong" if strong_opp else "weak"
    s[f"{kind}_n"] += 1
    s[f"{kind}_pts"] += pts
    team.recent.append(dict(pts=pts, gf=gf, ga=ga, perf=perf, opp_elo=opp_elo,
                            sh=shots, sh_a=shots_against, sot=sot, sot_a=sot_against,
                            xg=xg, xg_a=xg_against))
    team.last_date = date


def team_features(p, team, venue, goals_prior, date):
    """Features for one team, using only what it knew BEFORE this match.
    p is the prefix: 'h' for the home team, 'a' for the away team."""
    s = team.season
    f = {
        f"{p}_elo": team.elo,
        f"{p}_games": s["n"],
        f"{p}_ppg": shrunk(s["pts"], s["n"], PPG_PRIOR),
        f"{p}_gf": shrunk(s["gf"], s["n"], goals_prior),
        f"{p}_ga": shrunk(s["ga"], s["n"], goals_prior),
        # How does this team do against big vs small opponents? (the "flat-track bully" check)
        f"{p}_ppg_vs_strong": shrunk(s["strong_pts"], s["strong_n"], STRONG_PPG_PRIOR),
        f"{p}_ppg_vs_weak": shrunk(s["weak_pts"], s["weak_n"], WEAK_PPG_PRIOR),
    }
    if venue == "home":
        f[f"{p}_venue_ppg"] = shrunk(s["home_pts"], s["home_n"], HOME_PPG_PRIOR)
    else:
        f[f"{p}_venue_ppg"] = shrunk(s["away_pts"], s["away_n"], AWAY_PPG_PRIOR)

    recent = list(team.recent)
    last5 = recent[-FORM_N:]
    f[f"{p}_form5_ppg"] = mean_or_nan([r["pts"] for r in last5])
    f[f"{p}_form5_gd"] = mean_or_nan([r["gf"] - r["ga"] for r in last5])
    # perf = result minus what the Elo rating expected. Positive = beating expectations,
    # so wins over weak teams count for little and results against big teams count for more.
    f[f"{p}_form5_perf"] = mean_or_nan([r["perf"] for r in last5])
    f[f"{p}_form5_opp_elo"] = mean_or_nan([r["opp_elo"] for r in last5])  # schedule difficulty

    f[f"{p}_shots_for"] = mean_or_nan([r["sh"] for r in recent])
    f[f"{p}_shots_against"] = mean_or_nan([r["sh_a"] for r in recent])
    f[f"{p}_sot_for"] = mean_or_nan([r["sot"] for r in recent])
    f[f"{p}_sot_against"] = mean_or_nan([r["sot_a"] for r in recent])

    # xG (expected goals) over the last games that have it; NaN where no xG data exists (older seasons
    # until Understat is downloaded). xg_luck > 0 = scored more than its chances deserved (often luck).
    f[f"{p}_xg_for"] = mean_or_nan([r["xg"] for r in recent])
    f[f"{p}_xg_against"] = mean_or_nan([r["xg_a"] for r in recent])
    f[f"{p}_xg_luck"] = mean_or_nan([r["gf"] - r["xg"] for r in recent])

    if team.last_date is None:
        f[f"{p}_rest_days"] = float("nan")
    else:
        f[f"{p}_rest_days"] = min((date - team.last_date).days, 14)
    return f


def add_targets(df):
    """What the model learns to predict. NaN for matches not played yet."""
    df = df.copy()  # tidies the memory layout (avoids pandas "fragmented DataFrame" warnings)
    hg, ag = df["FTHG"], df["FTAG"]
    played = hg.notna() & ag.notna()
    df["y_result"] = np.where(hg > ag, 0.0, np.where(hg == ag, 1.0, 2.0))  # 0=home 1=draw 2=away
    df["y_over25"] = (hg + ag > 2.5).astype(float)
    df["y_btts"] = ((hg > 0) & (ag > 0)).astype(float)
    for col in ["y_result", "y_over25", "y_btts"]:
        df.loc[~played, col] = np.nan
    return df


def build_features(matches):
    """Returns the matches with feature columns (h_*, a_*, d_*, h2h_*) and targets (y_*) added.
    Rows without a result (upcoming fixtures) get features too, but do not update any memory."""
    df = matches.sort_values("Date", kind="stable").reset_index(drop=True)
    n = len(df)

    def col(name):  # numeric column as an array; all-NaN if the file does not have it
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        return np.full(n, np.nan)

    fthg, ftag = col("FTHG"), col("FTAG")
    hs, as_, hst, ast = col("HS"), col("AS"), col("HST"), col("AST")
    hxg, axg = col("HxG"), col("AxG")
    dates = df["Date"].tolist()
    seasons = df["Season"].tolist()
    leagues = df["League"].tolist()
    home_names = df["HomeTeam"].tolist()
    away_names = df["AwayTeam"].tolist()

    teams = defaultdict(Team)
    league_teams = defaultdict(set)    # teams seen this season, per league
    league_goals = defaultdict(float)
    league_games = defaultdict(int)
    league_season = {}
    h2h = defaultdict(list)            # (home, away) pair -> list of past meetings
    rows = []

    for i in range(n):
        league, season, date = leagues[i], seasons[i], dates[i]
        home_name, away_name = home_names[i], away_names[i]

        # New season in this league: pull ratings toward the mean, reset season stats
        if league_season.get(league) != season:
            for name in league_teams[league]:
                t = teams[name]
                t.elo = (1 - ELO_SEASON_REGRESSION) * t.elo + ELO_SEASON_REGRESSION * ELO_MEAN
                t.season = new_season_stats()
            league_teams[league] = set()
            league_season[league] = season
        league_teams[league].update([home_name, away_name])

        h, a = teams[home_name], teams[away_name]
        # A "strong" opponent = rated above the league average right now
        mean_elo = float(np.mean([teams[t].elo for t in league_teams[league]]))
        if league_games[league] >= 30:
            goals_prior = league_goals[league] / (2 * league_games[league])
        else:
            goals_prior = GOALS_PRIOR

        # ---- 1) build features from what we know BEFORE the match ----
        feats = {}
        feats.update(team_features("h", h, "home", goals_prior, date))
        feats.update(team_features("a", a, "away", goals_prior, date))

        pts, gds = [], []   # previous meetings of these two teams, from the home team's view
        for meet_home, meet_hg, meet_ag in h2h[frozenset((home_name, away_name))]:
            gf, ga = (meet_hg, meet_ag) if meet_home == home_name else (meet_ag, meet_hg)
            gds.append(gf - ga)
            pts.append(3 if gf > ga else 1 if gf == ga else 0)
        feats["h2h_n"] = len(pts)
        feats["h2h_pts"] = shrunk(sum(pts), len(pts), PPG_PRIOR, H2H_K)  # weak signal: small sample
        feats["h2h_gd"] = shrunk(sum(gds), len(gds), 0.0, H2H_K)

        feats["league_goals_pg"] = 2 * goals_prior
        feats["elo_expected_home"] = elo_expected(h.elo, a.elo)
        feats["d_elo"] = h.elo - a.elo
        feats["d_ppg"] = feats["h_ppg"] - feats["a_ppg"]
        feats["d_venue_ppg"] = feats["h_venue_ppg"] - feats["a_venue_ppg"]
        feats["d_form5_ppg"] = feats["h_form5_ppg"] - feats["a_form5_ppg"]
        feats["d_form5_perf"] = feats["h_form5_perf"] - feats["a_form5_perf"]
        feats["d_xg_balance"] = ((feats["h_xg_for"] - feats["h_xg_against"])
                                 - (feats["a_xg_for"] - feats["a_xg_against"]))
        feats["d_shot_balance"] = ((feats["h_shots_for"] - feats["h_shots_against"])
                                   - (feats["a_shots_for"] - feats["a_shots_against"]))
        rows.append(feats)

        # ---- 2) only now learn from the result (skipped for upcoming fixtures) ----
        if math.isnan(fthg[i]) or math.isnan(ftag[i]):
            continue
        hg, ag = int(fthg[i]), int(ftag[i])
        exp_home = elo_expected(h.elo, a.elo)
        act_home = 1.0 if hg > ag else 0.5 if hg == ag else 0.0

        record_match(h, "home", hg, ag, a.elo, a.elo > mean_elo, act_home - exp_home,
                     hs[i], as_[i], hst[i], ast[i], date, hxg[i], axg[i])
        record_match(a, "away", ag, hg, h.elo, h.elo > mean_elo, (1 - act_home) - (1 - exp_home),
                     as_[i], hs[i], ast[i], hst[i], date, axg[i], hxg[i])

        margin_boost = 1 + 0.5 * math.log1p(abs(hg - ag))   # bigger wins move ratings more
        delta = ELO_K * margin_boost * (act_home - exp_home)
        h.elo += delta
        a.elo -= delta

        league_goals[league] += hg + ag
        league_games[league] += 1
        h2h[frozenset((home_name, away_name))].append((home_name, hg, ag))

    out = pd.concat([df, pd.DataFrame(rows, index=df.index)], axis=1)
    return add_targets(out)


def fair_from_odds(odds):
    """Odds array (rows x outcomes) -> probabilities with the bookmaker margin removed."""
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = 1.0 / odds
        return raw / raw.sum(axis=1, keepdims=True)


def add_market_features(df):
    """The betting market's opinion before the match, as model inputs.
    Uses the AVERAGE pre-match odds over many bookmakers (columns Avg*), falling back to bet365.
    These odds are known before kick-off, so using them is not peeking at the future.
    The model then learns by itself how much to trust the market vs. its own features."""
    df = df.copy()

    def odds(cols, backup):
        out = np.full((len(df), len(cols)), np.nan)
        for c_list in (cols, backup):
            if all(c in df.columns for c in c_list):
                vals = df[c_list].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                missing = np.isnan(out).any(axis=1)
                out[missing] = vals[missing]
        return out

    p = fair_from_odds(odds(["AvgH", "AvgD", "AvgA"], ["B365H", "B365D", "B365A"]))
    df["mkt_home"], df["mkt_draw"], df["mkt_away"] = p[:, 0], p[:, 1], p[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        df["mkt_logit_ha"] = np.log(p[:, 0] / p[:, 2])   # >0 = home favourite, the bigger the stronger
    ou = fair_from_odds(odds(["Avg>2.5", "Avg<2.5"], ["B365>2.5", "B365<2.5"]))
    df["mkt_over25"] = ou[:, 0]
    return df


def feature_columns(df):
    """Names of the columns the model is allowed to use as inputs."""
    return [c for c in df.columns
            if c.startswith(("h_", "a_", "d_", "h2h_", "mkt_")) or c in ("league_goals_pg", "elo_expected_home")]


def main():
    matches = pd.read_csv(MATCHES_FILE, parse_dates=["Date"], dtype={"Season": str})
    matches = add_xg(matches)   # fills HxG / AxG (football-data, plus Understat files if downloaded)
    out = add_market_features(build_features(matches))
    out.to_csv(FEATURES_FILE, index=False)
    print(f"Saved {len(out)} rows with {len(feature_columns(out))} features to {FEATURES_FILE}")


if __name__ == "__main__":
    main()

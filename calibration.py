"""
calibration.py - a TESTED win chance for every 1X2 outcome (home / draw / away) and over / under 2.5 goals.

Idea: bookmakers are not equally accurate everywhere (e.g. favourites win a bit more often than their odds say,
outsiders a bit less). For each outcome we learn, on PAST seasons only, how often an outcome with a given
market chance really happened: a small logistic curve  real chance = f(market chance).
Test (walk-forward by season): for each season from 2324 on, the curve is learned on the seasons BEFORE it,
and we "bet" every time  our chance x best odds - 1 >= MIN_EDGE. A market PASSES only if those bets made
money with ROI at least 2 standard errors above 0 (same strictness as situations.py).

Run:  python calibration.py    (needs data/matches.csv)
Output: report in the terminal, data/calibration.json (used by app.py: curve fitted on ALL seasons + test result)
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import DATA_DIR, MATCHES_FILE, MIN_EDGE, SEASONS

CALIBRATION_FILE = DATA_DIR / "calibration.json"

# market name -> (average odds columns of the whole market, which one is this outcome, best odds column, won?)
MARKETS = {
    "home": (["AvgH", "AvgD", "AvgA"], 0, "MaxH", lambda m: m["FTHG"] > m["FTAG"]),
    "draw": (["AvgH", "AvgD", "AvgA"], 1, "MaxD", lambda m: m["FTHG"] == m["FTAG"]),
    "away": (["AvgH", "AvgD", "AvgA"], 2, "MaxA", lambda m: m["FTHG"] < m["FTAG"]),
    "over25": (["Avg>2.5", "Avg<2.5"], 0, "Max>2.5", lambda m: m["FTHG"] + m["FTAG"] > 2.5),
    "under25": (["Avg>2.5", "Avg<2.5"], 1, "Max<2.5", lambda m: m["FTHG"] + m["FTAG"] < 2.5),
}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def market_chance(df, cols, k):
    """Chance of outcome k by the average odds, without the bookmakers' margin."""
    inv = 1 / df[cols].apply(pd.to_numeric, errors="coerce")
    return inv.iloc[:, k] / inv.sum(axis=1)


def fit(p, won):
    """Logistic curve: real chance from the market chance. Returns (a, b): chance = 1/(1+exp(-(a + b*logit(p))))."""
    lr = LogisticRegression(C=1e6).fit(logit(p).to_numpy().reshape(-1, 1), won.astype(int))
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def apply(a, b, p):
    return 1 / (1 + np.exp(-(a + b * logit(p))))


def bets(p_est, odds, won):
    """Simulated bets (1 unit) where our edge >= MIN_EDGE: count, won share, ROI and its standard error."""
    pick = p_est * odds - 1 >= MIN_EDGE
    if pick.sum() == 0:
        return dict(n=0, won=np.nan, roi=np.nan, se=np.nan)
    profit = np.where(won[pick], odds[pick] - 1, -1.0)
    return dict(n=int(pick.sum()), won=float(won[pick].mean()), roi=float(profit.mean()),
                se=float(profit.std(ddof=1) / np.sqrt(len(profit))) if len(profit) > 1 else np.nan)


def main():
    m = pd.read_csv(MATCHES_FILE, dtype={"Season": str}, low_memory=False)
    m = m[m["FTHG"].notna()]
    out = {}
    print(f"Every market: each season tested with a curve learned on the seasons before it; bets where edge >= {MIN_EDGE:.0%}")
    print(f"  {'market':8s} {'bets':>5s} {'won':>6s} {'ROI':>7s}  {'+/-':>6s}  verdict")
    for name, (cols, k, max_col, won_f) in MARKETS.items():
        d = pd.DataFrame({"Season": m["Season"], "p": market_chance(m, cols, k),
                          "odds": pd.to_numeric(m[max_col], errors="coerce"), "won": won_f(m)}).dropna()
        est = []
        for i, season in enumerate(SEASONS[1:], start=1):
            past, now = d[d["Season"].isin(SEASONS[:i])], d[d["Season"] == season]
            a, b = fit(past["p"], past["won"])
            est.append(now.assign(est=apply(a, b, now["p"])))
        e = pd.concat(est)
        t = bets(e["est"].to_numpy(), e["odds"].to_numpy(), e["won"].to_numpy())
        passed = bool(t["n"] >= 80 and t["roi"] - 2 * t["se"] > 0)
        a_all, b_all = fit(d["p"], d["won"])     # for live use: learned on ALL played seasons
        out[name] = dict(a=a_all, b=b_all, test=t, passed=passed)
        print(f"  {name:8s} {t['n']:5d} {t['won']:6.1%} {t['roi']:+7.1%}  {t['se']:6.1%}  "
              + ("PASS" if passed else "no edge"))
    CALIBRATION_FILE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {CALIBRATION_FILE}")


if __name__ == "__main__":
    main()

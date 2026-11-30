"""
tune.py - chooses the model settings (model.py) on REAL data, honestly.

  CHOOSE on season TUNE_SEASON (2025/26): walk-forward in 14-day blocks, each block predicted by
          models trained only on matches before it. Every combination of settings is scored.
  CHECK  on CURRENT_SEASON (2026/27): only the chosen settings vs. the current ones.
          This season played no part in the choice, so its result is the one to believe.

Score = log loss (lower = better). It punishes confident wrong predictions hard.

Run:  python tune.py      (a few minutes)
Then copy the chosen values into model.py by hand (the script prints them).
"""
import itertools

import numpy as np
import pandas as pd

from backtest import STEP_DAYS, log_loss_rows
from config import CURRENT_SEASON, FEATURES_FILE
from model import GBM_SETTINGS, GBM_WEIGHT, LOGIT_C, MarketModel, training_rows

TUNE_SEASON = "2526"

LOGIT_CS = [0.01, 0.03, 0.1, 0.3, 1.0]           # smaller = simpler logistic model
GBM_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]        # 0 = only logistic, 1 = only gradient boosting
GBM_CHOICES = {
    "current": GBM_SETTINGS,
    "simpler": dict(max_depth=2, learning_rate=0.03, max_iter=60, min_samples_leaf=80,
                    l2_regularization=30.0, random_state=0),
    "richer": dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40,
                   l2_regularization=10.0, random_state=0),
}
MARKETS = {"result": "y_result", "over25": "y_over25", "btts": "y_btts"}


def season_parts(df, season):
    """Walk-forward over one season. Returns, per market: the true answers, and the probabilities of
    every logistic model (one per C) and every boosting model (one per GBM choice)."""
    played = df[df["y_result"].notna()]
    target = played[played["Season"] == season]
    out = {m: {"y": [], "logit": {c: [] for c in LOGIT_CS}, "gbm": {g: [] for g in GBM_CHOICES}}
           for m in MARKETS}
    start, last = target["Date"].min(), target["Date"].max()
    while start <= last:
        end = start + pd.Timedelta(days=STEP_DAYS)
        test = target[(target["Date"] >= start) & (target["Date"] < end)].copy()
        train = training_rows(played[played["Date"] < start])
        if len(test) and len(train) > 200:
            for market, ycol in MARKETS.items():
                out[market]["y"].append(test[ycol].to_numpy(dtype=int))
                for c in LOGIT_CS:   # weight 0 -> only the logistic part matters
                    m = MarketModel(market, logit_c=c, gbm_weight=0.0).fit(train)
                    out[market]["logit"][c].append(m.logit.predict_proba(test[m.key_cols]))
                for g, settings in GBM_CHOICES.items():
                    m = MarketModel(market, gbm_settings=settings).fit(train)
                    out[market]["gbm"][g].append(m.gbm.predict_proba(test[m.all_cols]))
        start = end
    for market in MARKETS:   # join the blocks
        d = out[market]
        d["y"] = np.concatenate(d["y"])
        d["logit"] = {k: np.vstack(v) for k, v in d["logit"].items()}
        d["gbm"] = {k: np.vstack(v) for k, v in d["gbm"].items()}
    return out


def score(d, c, g, w):
    """Log loss per match for one combination of settings."""
    p = (1 - w) * d["logit"][c] + w * d["gbm"][g]
    return log_loss_rows(p / p.sum(axis=1, keepdims=True), d["y"])


def main():
    df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"], dtype={"Season": str}, low_memory=False)
    current = (LOGIT_C, "current", GBM_WEIGHT)

    print(f"STEP 1 - choosing settings on season {TUNE_SEASON} (walk-forward)...")
    tune = season_parts(df, TUNE_SEASON)
    chosen = {}
    for market, d in tune.items():
        results = []
        for c, g, w in itertools.product(LOGIT_CS, GBM_CHOICES, GBM_WEIGHTS):
            if w == 0 and g != "current":    # weight 0 ignores the boosting model: skip duplicates
                continue
            if w == 1 and c != LOGIT_CS[0]:  # weight 1 ignores the logistic model: skip duplicates
                continue
            results.append((score(d, c, g, w).mean(), c, g, w))
        results.sort()
        best_ll, c, g, w = results[0]
        cur = score(d, *current)
        diff = cur - score(d, c, g, w)
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        chosen[market] = (c, g, w)
        print(f"\n  {market}: {len(d['y'])} matches")
        print(f"    current  C={current[0]:<5} gbm={current[1]:8s} weight={current[2]:<4}  log loss {cur.mean():.4f}")
        for ll, c2, g2, w2 in results[:5]:
            print(f"    top      C={c2:<5} gbm={g2:8s} weight={w2:<4}  log loss {ll:.4f}")
        print(f"    best vs current: {diff.mean():+.4f} (+/- {se:.4f})  > 0 means the new choice is better")

    print(f"\nSTEP 2 - checking on season {CURRENT_SEASON} (not used for choosing)...")
    check = season_parts(df, CURRENT_SEASON)
    for market, d in check.items():
        cur, new = score(d, *current), score(d, *chosen[market])
        diff = cur - new
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        print(f"  {market:7s} current {cur.mean():.4f}   chosen {new.mean():.4f}   "
              f"improvement {diff.mean():+.4f} (+/- {se:.4f})")

    print("\nChosen settings per market (copy into model.py if STEP 2 confirms them):")
    for market, (c, g, w) in chosen.items():
        print(f"  {market:7s} logit_c={c}, gbm={g}, gbm_weight={w}")


if __name__ == "__main__":
    main()

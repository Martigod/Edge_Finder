"""
backtest.py - honest test of the model on this season's matches, with Pinnacle as the judge.

How it works ("walk-forward"): we step through the current season in 14-day blocks.
For each block the models are trained ONLY on matches played before that block, then
predict the block. So every prediction is made without knowing the future - the same
situation as betting for real.

Run:  python backtest.py        (needs data/features.csv from features.py)
Output: a report in the terminal, data/backtest_predictions.csv, data/backtest_bets.csv
"""
import sys

import numpy as np
import pandas as pd

from config import BETS_FILE, CURRENT_SEASON, FEATURES_FILE, MIN_EDGE, PREDICTIONS_FILE
from model import MarketModel, training_rows

STEP_DAYS = 14

# Odds columns in the football-data files. A set is used only if ALL its columns exist.
# Order inside each set: 1X2 = home, draw, away.  Over/Under = over 2.5, under 2.5.
# football-data.co.uk stopped publishing Pinnacle odds on 2026-01-14 (PS* columns are empty for 2627).
# Betfair Exchange (BFE*) is used instead as the sharp benchmark: margin ~0.5%, filled for every match.
# The "pin_" names are kept so the rest of the script does not change.
ODDS = {
    "pin_close_1x2": ["BFECH", "BFECD", "BFECA"],  # Betfair Exchange closing odds (sharp benchmark)
    "pin_open_1x2": ["BFEH", "BFED", "BFEA"],      # Betfair Exchange earlier odds
    "soft_1x2": ["B365H", "B365D", "B365A"],       # bet365: stands in for a "soft" bookmaker
    "pin_close_ou": ["BFEC>2.5", "BFEC<2.5"],
    "pin_open_ou": ["BFE>2.5", "BFE<2.5"],
    "soft_ou": ["B365>2.5", "B365<2.5"],
}


# ---------------------------------------------------------------- helpers
def find_columns(df):
    return {name: cols for name, cols in ODDS.items() if all(c in df.columns for c in cols)}


def fair_probs(df, cols):
    """Odds -> probabilities with the bookmaker's margin removed (proportional method)."""
    raw = 1.0 / df[cols].to_numpy(dtype=float)
    return raw / raw.sum(axis=1, keepdims=True)


def log_loss_rows(p, y):
    """Penalty per match: big when the real result had a low probability. Lower = better."""
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1.0))


def brier_rows(p, y):
    onehot = (y[:, None] == np.arange(p.shape[1])).astype(float)
    return ((p - onehot) ** 2).sum(axis=1)


# ---------------------------------------------------------------- walk-forward predictions
def walk_forward(df):
    """Predict every played match of the current season using only earlier matches."""
    played = df[df["y_result"].notna()]
    current = played[played["Season"] == CURRENT_SEASON]
    pieces = []
    block_start = current["Date"].min()
    last_day = current["Date"].max()
    while block_start <= last_day:
        block_end = block_start + pd.Timedelta(days=STEP_DAYS)
        # .copy() tidies the memory layout of this wide table (avoids pandas fragmentation warnings)
        test = current[(current["Date"] >= block_start) & (current["Date"] < block_end)].copy()
        train = training_rows(played[played["Date"] < block_start])
        if len(test) > 0 and len(train) > 200:
            p_res = MarketModel("result").fit(train).predict_proba(test)
            p_over = MarketModel("over25").fit(train).predict_proba(test)[:, 1]
            p_btts = MarketModel("btts").fit(train).predict_proba(test)[:, 1]
            pieces.append(test.assign(p_home=p_res[:, 0], p_draw=p_res[:, 1], p_away=p_res[:, 2],
                                      p_over25=p_over, p_btts=p_btts))
        block_start = block_end
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


# ---------------------------------------------------------------- report parts
def compare_quality(title, y, sources):
    """Table of log loss and Brier score for several probability sources on the same matches."""
    ok = np.ones(len(y), dtype=bool)
    for p in sources.values():
        ok &= np.isfinite(p).all(axis=1)
    print(f"\n{title}  ({ok.sum()} matches where every source has data)")
    if ok.sum() < 30:
        print("  too few matches - skipped")
        return
    yy = y[ok]
    losses = {}
    print(f"  {'':22s}{'log loss':>10s}{'Brier':>10s}   (lower = better)")
    for name, p in sources.items():
        ll = log_loss_rows(p[ok], yy)
        losses[name] = ll
        print(f"  {name:22s}{ll.mean():10.4f}{brier_rows(p[ok], yy).mean():10.4f}")
    if "Model" in losses and "Pinnacle closing" in losses:
        diff = losses["Model"] - losses["Pinnacle closing"]
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        print(f"  Model minus Pinnacle closing: {diff.mean():+.4f} (+/- {se:.4f})"
              "   > 0 means Pinnacle is better")


def report_calibration(P, y):
    """When the model says 30%, does it happen about 30% of the time?"""
    probs = P.ravel()
    hits = (y[:, None] == np.arange(P.shape[1])).ravel()
    edges = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    bins = np.digitize(probs, edges)
    labels = ["<10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", ">70%"]
    print("\nCalibration of 1X2 probabilities (all outcomes pooled)")
    print(f"  {'model says':>11s}{'n':>6s}{'avg said':>10s}{'happened':>10s}")
    for b, label in enumerate(labels):
        m = bins == b
        if m.sum() >= 10:
            print(f"  {label:>11s}{m.sum():6d}{probs[m].mean():10.1%}{hits[m].mean():10.1%}")


def report_disagreement(pred, P, pin):
    ok = np.isfinite(pin).all(axis=1)
    if ok.sum() < 30:
        return
    labels = ["Home", "Draw", "Away"]
    diff = np.abs(P - pin)
    print(f"\nModel vs Pinnacle closing: average gap in probability ({ok.sum()} matches)")
    for k, label in enumerate(labels):
        print(f"  {label:5s} {diff[ok, k].mean():.3f}")
    print(f"  correlation of home-win probabilities: {np.corrcoef(P[ok, 0], pin[ok, 0])[0, 1]:.2f}")
    diff[~ok] = 0
    print("  Biggest disagreements (usually the model is the one that is wrong):")
    for i, k in zip(*np.unravel_index(np.argsort(-diff, axis=None)[:8], diff.shape)):
        r = pred.iloc[i]
        print(f"    {r['Date']:%Y-%m-%d} {r['HomeTeam']} - {r['AwayTeam']}: {labels[k]} "
              f"model {P[i, k]:.0%} vs Pinnacle {pin[i, k]:.0%}")


# ---------------------------------------------------------------- simulated betting
def collect_bets(pred, market, labels, P, won, soft_odds, pin_fair, sharp_open):
    """One row per (match, outcome) where model probability beats the odds' implied
    probability (1 / odds) by at least MIN_EDGE."""
    frames = []
    for k, label in enumerate(labels):
        odds = soft_odds[:, k]
        edge = P[:, k] - 1.0 / odds
        take = np.isfinite(edge) & (edge >= MIN_EDGE)
        if not take.any():
            continue
        frames.append(pd.DataFrame({
            "Date": pred["Date"].to_numpy()[take],
            "League": pred["League"].to_numpy()[take],
            "Home": pred["HomeTeam"].to_numpy()[take],
            "Away": pred["AwayTeam"].to_numpy()[take],
            "Market": market,
            "Bet": label,
            "Odds": odds[take],
            "ModelP": P[take, k],
            "PinP": pin_fair[take, k] if pin_fair is not None else np.nan,
            # sharp EARLY odds: known when the bet is placed, so they can be used as a filter
            "SharpOpenP": sharp_open[take, k] if sharp_open is not None else np.nan,
            "Edge": edge[take],
            "Won": won[take, k],
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize(bets, label):
    if bets.empty:
        print(f"  {label:38s} no bets")
        return
    ret = np.where(bets["Won"], bets["Odds"] - 1.0, -1.0)   # profit per 1 unit staked
    n = len(ret)
    se = ret.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    ev_pin = (bets["PinP"] * bets["Odds"] - 1.0).mean()      # what Pinnacle's closing view says
    print(f"  {label:38s} bets={n:4d}  hit={bets['Won'].mean():5.1%}  avg odds={bets['Odds'].mean():5.2f}"
          f"  ROI={ret.mean():+7.1%} (+/-{se:.1%})  EV by Pinnacle={ev_pin:+7.1%}")


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"], dtype={"Season": str})
    pred = walk_forward(df)
    if pred.empty:
        sys.exit(f"No played matches found for season {CURRENT_SEASON}. Run download_data.py first.")

    found = find_columns(pred)
    print(f"Backtest: {len(pred)} matches of season {CURRENT_SEASON}, "
          f"{pred['Date'].min():%Y-%m-%d} to {pred['Date'].max():%Y-%m-%d}, retrained every {STEP_DAYS} days")
    print("Odds column sets found:", ", ".join(found) if found else "NONE (no odds columns in the data)")
    fair = {name: fair_probs(pred, cols) for name, cols in found.items()}

    history = df[(df["Season"] != CURRENT_SEASON) & df["y_result"].notna()]
    n = len(pred)

    # --- 1X2
    y = pred["y_result"].to_numpy(dtype=int)
    P = pred[["p_home", "p_draw", "p_away"]].to_numpy()
    sources = {"Model": P}
    if "pin_close_1x2" in fair:
        sources["Pinnacle closing"] = fair["pin_close_1x2"]
    if "pin_open_1x2" in fair:
        sources["Pinnacle opening"] = fair["pin_open_1x2"]
    base = history["y_result"].value_counts(normalize=True).sort_index().to_numpy()
    sources["Base rate"] = np.tile(base, (n, 1))
    compare_quality("1X2 (match result)", y, sources)

    # --- Over/Under 2.5 (columns: 0 = under, 1 = over)
    y_ou = pred["y_over25"].to_numpy(dtype=int)
    p_over = pred["p_over25"].to_numpy()
    sources = {"Model": np.column_stack([1 - p_over, p_over])}
    if "pin_close_ou" in fair:
        sources["Pinnacle closing"] = fair["pin_close_ou"][:, [1, 0]]
    if "pin_open_ou" in fair:
        sources["Pinnacle opening"] = fair["pin_open_ou"][:, [1, 0]]
    base_over = history["y_over25"].mean()
    sources["Base rate"] = np.tile([1 - base_over, base_over], (n, 1))
    compare_quality("Over/Under 2.5 goals", y_ou, sources)

    # --- BTTS: the free data has no odds for it, so we can only check it against base rates
    y_b = pred["y_btts"].to_numpy(dtype=int)
    p_b = pred["p_btts"].to_numpy()
    base_b = history["y_btts"].mean()
    compare_quality("Both teams to score (no historical odds exist, base rate only)", y_b,
                    {"Model": np.column_stack([1 - p_b, p_b]),
                     "Base rate": np.tile([1 - base_b, base_b], (n, 1))})

    report_calibration(P, y)
    if "pin_close_1x2" in fair:
        report_disagreement(pred, P, fair["pin_close_1x2"])

    # --- simulated value bets
    all_bets = []
    if "soft_1x2" in found:
        all_bets.append(collect_bets(pred, "1X2", ["Home", "Draw", "Away"], P,
                                     y[:, None] == np.arange(3),
                                     pred[found["soft_1x2"]].to_numpy(dtype=float),
                                     fair.get("pin_close_1x2"), fair.get("pin_open_1x2")))
    if "soft_ou" in found:
        all_bets.append(collect_bets(pred, "Over/Under 2.5", ["Over 2.5", "Under 2.5"],
                                     np.column_stack([p_over, 1 - p_over]),
                                     np.column_stack([y_ou == 1, y_ou == 0]),
                                     pred[found["soft_ou"]].to_numpy(dtype=float),
                                     fair.get("pin_close_ou"), fair.get("pin_open_ou")))
    all_bets = [b for b in all_bets if not b.empty]

    print(f"\nSimulated value bets: model probability at least {MIN_EDGE:.0%} above the odds' implied "
          "probability, 1 unit each")
    print("(bet365 pre-match odds stand in for a soft bookmaker - Betano history is not available)")
    if not all_bets:
        print("  no bets flagged (or no bet365 odds columns found)")
        bets = pd.DataFrame()
    else:
        bets = pd.concat(all_bets, ignore_index=True)
        for market in bets["Market"].unique():
            m = bets[bets["Market"] == market]
            print(f"\n  {market}")
            summarize(m, "all flagged bets")
            summarize(m[m["PinP"] >= 1.0 / m["Odds"]], "...where Pinnacle also sees value")
            # The rule we would really use: the sharp line also sees value at the time of betting
            summarize(m[m["SharpOpenP"] >= 1.0 / m["Odds"]], "RULE: sharp early odds agree")
        print("\nWith a few hundred bets the ROI is mostly luck: judge it by the +/- value, and by "
              "'EV by Pinnacle', which does not depend on luck.")

    keep = (["Date", "League", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
             "p_home", "p_draw", "p_away", "p_over25", "p_btts"]
            + [c for cols in found.values() for c in cols])
    pred[keep].to_csv(PREDICTIONS_FILE, index=False)
    if not bets.empty:
        bets.to_csv(BETS_FILE, index=False)
    print(f"\nSaved {PREDICTIONS_FILE}" + (f" and {BETS_FILE}" if not bets.empty else ""))


if __name__ == "__main__":
    main()

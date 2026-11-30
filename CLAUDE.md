# Edge_Finder - project notes

Goal: a Python script that finds value bets at Betano (Bulgaria) for football, pre-match only.
Method: ML model estimates the true probability; compare with the bookmaker's implied probability (1 / odds);
flag a bet when model probability is at least MIN_EDGE (3%) higher. Pinnacle odds are the sharp benchmark:
if the model disagrees a lot with Pinnacle, the model is usually wrong.

User: low-to-mid Python experience, reviews the code himself, writes in Bulgarian (reply in Bulgarian), Windows, Python 3.15,
works in VS Code. Wants readable, commented, simple code. No bookmaker account, alerts/CSV only, never auto-bet.

## Scope
- Leagues: Premier League (E0), La Liga (SP1), Bundesliga (D1), Serie A (I1), Ligue 1 (F1)
- Seasons: 2223-2526 (training only), 2627 (current: backtest + betting)
- Phase 1 markets: 1X2, over/under 2.5, BTTS, Asian handicap. Phase 2: cards, corners. Last: player props (needs paid data)

## Files (all in the project root)
- config.py         settings: folders, leagues, seasons, MIN_EDGE
- download_data.py  football-data.co.uk CSVs -> data/matches.csv
- features.py       leak-free features per match (Elo, form, season record, strong/weak split, shots, rest, h2h) -> data/features.csv
- model.py          per-market model: logistic regression + restricted gradient boosting, averaged
- situations.py    pre-written "situation" rules (team to win), chosen on 2223-2526, checked on 2627
- scanner.py       upcoming matches (football-data fixtures.csv, free) -> picks that fit passing rules, min odds needed;
- odds_api.py      The Odds API v4 (regions=eu, markets=h2h, 5 credits/scan of 500/month) -> fixtures-format table
                    (Avg/Max over bookmakers, B365*, PS* = Pinnacle). Key in odds_api_key.txt or
                    env ODDS_API_KEY. Team names: TEAM_NAMES dict + automatic matching; unknown names are printed.
                    scanner.py uses it when a key exists, else football-data fixtures.csv.
- xg.py            xG per match: football-data HxG/AxG (2627 on) + Understat cache data/raw/understat_*.json
                    (python xg.py downloads missing seasons; features.py uses add_xg, cache only)
- injuries.py      API-Football injuries (free: seasons 2022-2024 only, key in api_football_key.txt) vs market
- tracker.py       pick history: scanner logs picks to data/picks_log.csv (first-seen odds kept, BG odds/last odds
                    refreshed); python tracker.py settles from matches.csv: won vs expected, ROI at best/BG odds,
                    CLV = avg odds at scan / closing avg odds (AvgCH/AvgCA) - 1
- tune.py          chooses model settings on 2526 (walk-forward), checks on 2627
- backtest.py       walk-forward (14-day blocks) vs Pinnacle; log loss, Brier, calibration, disagreements, simulated bets

## Status
- Done and run on the user's machine: download_data.py (2345 matches), features.py (45 features).
- backtest.py run on real data (2026-11-30). football-data.co.uk has NO Pinnacle odds after 2026-01-14 (PS* empty in 2627),
  so ODDS now uses Betfair Exchange (BFE*, margin ~0.5%) as the sharp benchmark; report labels still say "Pinnacle".
  New 2627 columns PP*/SKB* have 6-8% margin - not sharp.
- v1 (2 seasons, no market inputs): far worse than benchmark (1X2 log loss +0.036), underrated big favourites (cold Elo).
- v2 (2026-11-30): SEASONS now 2223-2627 (Elo warm-up + more training, 7675 matches); features.py adds mkt_* features
  from pre-match Avg odds (fallback B365); model uses them. Result: 1X2 +0.004 (+/-0.004) vs benchmark, O/U +0.008,
  BTTS now slightly better than base rate. Only 42+31 flagged bets, EV by benchmark still negative.
- backtest.py has "RULE: sharp early odds agree" (Betfair opening, known at bet time) = the real bet filter; gave 0 bets in v2.
- No leak-test file exists in the repo; leak check was run ad hoc (build features with/without later matches, compare).

- situations.py (2026-11-30): strong favourites (market >=65%) win ~4pp more than the margin-free market says,
  in 4 of 5 seasons; "fav65 + win streak 4+" ~+7pp, positive in ALL 5 seasons. On 2627 test: fav65 n=106 82% vs 73%,
  ROI b365 +6% (+/-5%). Betfair closing ALSO underrates favourites, so "EV by Betfair" is misleading for these rules.
  Edge = favourite-longshot bias + a bit of streak.
- scanner.py (2026-11-30): works; simulated as of 27.11 it flagged 6 favourites (PSG, Real, Bayern, Inter, Roma, Barca)
  but NO odds reached "need" (careful extra 2.5-5.4pp minus MIN_EDGE 3pp does not beat the margin at ~1.2 odds).
  fixtures.csv may lag (only 3 matches on 30.11).
- odds_api.py first real run 2026-11-30: 60 matches (1-7 Dec), 18-25 bookmakers each, ALL team names matched,
  Pinnacle (PS*) present, Betano NOT in region "eu".
  bet365 is NOT in region "eu" either (b365 empty). 5 credits per run.
- First real scanner run 2026-11-30: 15 picks for 1-7 Dec, 3 with best odds >= need (Barcelona-Ath Madrid 1.47/1.43,
  Bournemouth-Hull 1.44/1.42, Liverpool-Sunderland 1.38/1.38). "best" = max over all API bookmakers, and the scanner
  did not say which bookmaker.
- Since 2026-11-30: Max odds exclude exchanges (is_exchange in odds_api.py: before-commission prices), scanner shows
  "best odds at" (bookmaker titles). Best is usually 1xBet. Country-only books "(SE)", "(IT)" excluded from best odds
  plus "(NL)" via EXCLUDED_COUNTRIES in odds_api.py (user's choice).
  Re-run: only Barcelona-Ath Madrid (1xBet 1.47 vs need 1.43) and Bournemouth-Hull (1xBet 1.44/1.42) still qualify.

- tune.py (2026-11-30): grid over LOGIT_C, GBM settings, GBM_WEIGHT. Best on 2526 beat current by only ~0.001
  (within noise); on 2627 the chosen 1X2 settings were WORSE (-0.004 +/- 0.002). Kept current settings.
  Conclusion: settings are not the bottleneck; the model ~= market. Edge must come from new information.

- xG (2026-12-01): Understat DOWN ("We will come back soon"), FBref blocks bots (Cloudflare 403, do not bypass).
  So xG only for 2627. Features h/a_xg_for, xg_against, xg_luck, d_xg_balance added (NaN without data);
  model.py MIN_FEATURE_ROWS=300 skips near-empty features (GBM crashed on all-NaN xG). Backtest unchanged.
  Understat parsing tested only with a fake cache file. Two xG rules pre-registered in situations.py (0 matches yet).
  TODO: re-run python xg.py periodically; when old seasons download -> features.py, situations.py, backtest.py.

- Injuries (2026-12-01): API-Football Free plan = seasons 2022-2024 only (2026 refused). 15 requests cached in
  data/raw/injuries_*.json. Overall the market prices injuries (diff ~ +-2pp). BUT for strong favourites:
  0-1 out +9.1pp, 2-3 out +5.5pp, 4+ out +0.1pp vs market; fav+streak4: 0-2 out +11.6pp, 3+ out +2.6pp.
  Healthy favs beat injured favs in all 3 seasons (gap +6.8, +9.5, +4.2pp). Found by exploring (not pre-registered),
  no unseen season to confirm. Live use needs a paid plan (current season).
- Starters check (2026-12-01, PARTIAL 353/976 fav games, player download ~40% done; free plan: page<=3, 100 req/day,
  resumable - re-run python injuries.py on later days): starter = 40%+ of league starts. Favourites by STARTERS out:
  0 out +1.3pp, 1 out +3.4pp, 2+ out +3.8pp -> NO effect (if anything reversed). Same games by all players out:
  +7.2 / +2.6 / +2.5pp. So the "all players out" effect is probably NOT about key players -> likely noise or
  something else. Recommendation given: do not pay for API-Football now; finish download to confirm.

- tracker.py (2026-12-01): tested by simulating scans as of 27.11 (football-data fixtures, no credits): 6 picks,
  4 won (Bayern lost at Hamburg, Real Madrid did not win), CLV -2.0%. Too few to mean anything. Log starts with
  the first real scan after this date.

## Known limits
- Free CSVs have no xG, no possession, no BTTS odds, no odds for fouls/offsides/cards/player props.
- bet365 pre-match odds stand in for Betano in the backtest (no Betano history).
- Only ~600 matches per season: ROI is mostly noise, judge by +/- error, calibration and "EV by Pinnacle".
- Model hyperparameters: checked on real data with tune.py (2026-11-30); current values kept.

## Next steps (in order)
1. Run backtest.py on real data, review the report, fix the model where it disagrees with Pinnacle.
2. Check calibration and decide on blend weights / settings.
3. Live odds: The Odds API (free key, ~500 requests/month) for Pinnacle and market odds; Betano odds via user CSV (columns TBD).
4. Injuries/lineups: API-Football free tier (~100 requests/day); start with injuries/suspensions as a simple feature.
5. Value-bet scanner for upcoming fixtures -> CSV + terminal table. Later: UI similar to the Statz app, xG from Understat, cards/corners.

## Conventions
- Every feature must use only matches played BEFORE the match being predicted (leak test exists; keep it passing).
- Do not suppress pandas warnings; fix their cause.
- 2026-12-01: user decided to DROP Bulgarian bookmakers (Betano/Efbet/Winbet manual CSV, BG_LICENSED column).
  No API has BG bookmakers; scanner shows "need" + best odds, user checks own bookmaker by hand.
- Injuries (2026-12-01): API-Football Free plan = seasons 2022-2024 only (2026 refused). 15 requests cached in
  data/raw/injuries_*.json. Overall the market prices injuries (diff ~ +-2pp). BUT for strong favourites:
  0-1 out +9.1pp, 2-3 out +5.5pp, 4+ out +0.1pp vs market; fav+streak4: 0-2 out +11.6pp, 3+ out +2.6pp.
  Healthy favs beat injured favs in all 3 seasons (gap +6.8, +9.5, +4.2pp). Found by exploring (not pre-registered),
  no unseen season to confirm. Live use needs a paid plan (current season).
- Starters check (2026-12-01, PARTIAL 353/976 fav games, player download ~40% done; free plan: page<=3, 100 req/day,
  resumable - re-run python injuries.py on later days): starter = 40%+ of league starts. Favourites by STARTERS out:
  0 out +1.3pp, 1 out +3.4pp, 2+ out +3.8pp -> NO effect (if anything reversed). Same games by all players out:
  +7.2 / +2.6 / +2.5pp. So the "all players out" effect is probably NOT about key players -> likely noise or
  something else. Recommendation given: do not pay for API-Football now; finish download to confirm.

- tracker.py (2026-12-01): tested by simulating scans as of 27.11 (football-data fixtures, no credits): 6 picks,
  4 won (Bayern lost at Hamburg, Real Madrid did not win), CLV -2.0%. Too few to mean anything. Log starts with
  the first real scan after this date.

## Known limits
- Free CSVs have no xG, no possession, no BTTS odds, no odds for fouls/offsides/cards/player props.
- bet365 pre-match odds stand in for Betano in the backtest (no Betano history).
- Only ~600 matches per season: ROI is mostly noise, judge by +/- error, calibration and "EV by Pinnacle".
- Model hyperparameters: checked on real data with tune.py (2026-11-30); current values kept.

## Next steps (in order)
1. Run backtest.py on real data, review the report, fix the model where it disagrees with Pinnacle.
2. Check calibration and decide on blend weights / settings.
3. Live odds: The Odds API (free key, ~500 requests/month) for Pinnacle and market odds; Betano odds via user CSV (columns TBD).
4. Injuries/lineups: API-Football free tier (~100 requests/day); start with injuries/suspensions as a simple feature.
5. Value-bet scanner for upcoming fixtures -> CSV + terminal table. Later: UI similar to the Statz app, xG from Understat, cards/corners.

## Conventions
- Every feature must use only matches played BEFORE the match being predicted (leak test exists; keep it passing).
- Do not suppress pandas warnings; fix their cause.
- BG license (2026-11-30): BG_LICENSED in odds_api.py (bet365, Betano, bwin, Efbet, Winbet, Palms Bet, 8888, Sesame,
  Inbet, Slybet, Imperiabet, Betwild, Betvam, Webbet, Mybet, 7777) - from Bulgarian betting sites, NOT the official NRA
  list. Scanner column "BG lic" = best odds among them. Real API run: NONE of them is in The Odds API "eu" data,
  so the column is empty (hidden in the table when empty).
- BG odds by hand (2026-11-30): betano_odds.csv REPLACED by data/bg_odds.csv. Every scan writes
  data/bg_odds_template.csv (Date,HomeTeam,AwayTeam,Team,need,Betano,Efbet,Winbet); user fills win odds for Team,
  saves as bg_odds.csv. Reader accepts "," or ";" and decimal comma (Bulgarian Excel). BG_BOOKS list in scanner.py.

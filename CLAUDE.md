# Edge_Finder - project notes

Goal: a Python tool that finds value bets in football (pre-match, win markets), for a user in Bulgaria.
Method: estimate the true win chance; compare with the bookmaker's implied probability (1 / odds);
flag a bet when our probability is at least MIN_EDGE (3%) higher. The sharp market is the benchmark:
if our estimate disagrees a lot with it, we are usually wrong.

User: low-to-mid Python experience, reviews the code himself, writes in Bulgarian (reply in Bulgarian), Windows,
Python 3.15, VS Code. Wants readable, commented, simple code. Alerts/CSV only, never auto-bet.
GitHub: https://github.com/Martigod/Edge_Finder (public, by the user's choice). Commit + push every finished change.

## Scope
- Leagues: Premier League (E0), La Liga (SP1), Bundesliga (D1), Serie A (I1), Ligue 1 (F1)
- Seasons: 2223-2526 (training only), 2627 (current: backtest + betting)
- Markets: 1X2 / team to win (main), over/under 2.5, BTTS. Later maybe cards, corners.
- No Bulgarian bookmakers (decided 2026-12-01): no API has Betano/Efbet/Winbet; the scanner shows the odds
  needed ("need") and the best odds; the user checks their own bookmaker by hand.

## Files (all in the project root; data/ and *_key.txt are git-ignored)
- config.py         settings: folders, leagues, seasons, MIN_EDGE
- download_data.py  football-data.co.uk CSVs -> data/matches.csv
- xg.py             xG per match: football-data HxG/AxG (2627 on) + Understat cache data/raw/understat_*.json
                    (python xg.py downloads missing seasons; features.py uses add_xg, cache only)
- features.py       leak-free features (Elo, form, season record, strong/weak split, shots, xG, rest, h2h, market) -> data/features.csv
- model.py          per-market model: logistic regression + restricted gradient boosting, averaged;
                    MIN_FEATURE_ROWS=300 skips near-empty features
- backtest.py       walk-forward (14-day blocks) vs sharp market; log loss, Brier, calibration, simulated bets
- tune.py           chooses model settings on 2526 (walk-forward), checks on 2627
- situations.py     pre-written "situation" rules (team to win), chosen on 2223-2526, checked on 2627
- odds_api.py       The Odds API v4 (regions=eu, markets=h2h,totals -> 1X2 + over/under 2.5, 10 credits/scan of 500/month), key in odds_api_key.txt.
                    Avg/Max over bookmakers; Max excludes exchanges and country-only books (EXCLUDED_COUNTRIES SE/IT/NL);
                    TEAM_NAMES + automatic matching; unknown names are printed. fetch_extras(): per-event BTTS,
                    alternate_totals_corners/cards (3 credits per picked match; main line = over/under closest) -> data/scanner_extras.csv
- scanner.py        upcoming matches (The Odds API, else football-data fixtures.csv) -> picks fitting passing rules,
                    need = 1/(ours - MIN_EDGE), best odds + bookmaker; logs picks via tracker.py;
                    saves data/scanner_fixtures.csv (all odds per upcoming match) for the app
- tracker.py        data/picks_log.csv (first-seen odds kept); python tracker.py settles from matches.csv:
                    won vs expected, ROI at best odds, CLV = avg odds at scan / closing avg (AvgCH/AvgCA) - 1
- app.py            Streamlit UI in Bulgarian (python -m streamlit run app.py -> localhost:8501): one "Обнови" button
                    (download+features+scan+tracker); tabs Мачове (match cards: verdict, chances, need/best odds,
                    form dots, plain-words "why") / История / Как работи. Own design, NOT a copy of the Statz app
- calibration.py    tested chance for home/draw/away/over/under 2.5: logistic curve market chance -> real chance,
                    walk-forward by season (2324-2627), bets where edge >= 3% at Max odds -> data/calibration.json (app)
- totals.py         over/under 2.5 rules (written 2026-12-01 before results), same train/test as situations.py
- team_logos.py     club logos (API-Football ids from injury files + name search, 10 req/min) -> data/logos/teams/
                    (run again when a new club appears); league logos -> data/logos/ (app.py downloads them)
- team_names_bg.py  Bulgarian club names, display only (app.py); data/APIs keep football-data names
- best bets log: app.py saves each match's 'Най-добър залог' (edge > 0, any market, first seen kept) to
                    data/best_bets_log.csv via tracker.log_best; tracker.py settles it (1X2, goals, BTTS, corners,
                    cards = yellow + red; whole line hit = stake back). History tab: 'Най-добри залози' / 'Победи по правилата'
- injuries.py       API-Football (free: seasons 2022-2024 only, key in api_football_key.txt): injuries vs market;
                    player stats download for starters (resumable, page<=3, 100 req/day)

## Findings so far
- football-data has NO Pinnacle odds after 2026-01-14 -> backtest uses Betfair Exchange (BFE*) as the sharp
  benchmark (report labels still say "Pinnacle"). PP*/SKB* columns have 6-8% margin, not sharp.
- Model v2 (5 seasons, market features): 1X2 log loss +0.004 (+/-0.004) vs benchmark, O/U +0.008, BTTS slightly
  better than base rate. tune.py: no setting beats the current ones on 2627 -> model ~= market; edge must come
  from new information.
- situations.py: strong favourites (market >= 65%) win ~4pp more than the margin-free market (4 of 5 seasons);
  "fav65 + win streak 4+" ~+7pp, positive in ALL 5 seasons. Favourite-longshot bias + a bit of streak.
  Betfair closing ALSO underrates favourites, so "EV by Betfair" is misleading for these rules.
- Live scans: picks usually miss "need" by 0.01-0.05; best odds are usually at 1xBet. bet365/Betano not in The Odds API eu.
- xG: Understat DOWN ("We will come back soon"), FBref blocks bots (Cloudflare 403 - do not bypass) -> xG only
  for 2627; xG features/rules exist but cannot be judged yet. TODO: re-run python xg.py now and then; when old
  seasons download -> features.py, situations.py, backtest.py.
- Injuries: market prices them overall (+-2pp). All-players-out split for favourites looked strong (0-1 out +9pp,
  4+ out ~0pp) but was found by exploring; counting only STARTERS out (partial, 353/976 games) shows NO effect.
  Advice given: do not pay for API-Football now; finish the player download (python injuries.py on later days).
- totals.py (2026-12-01): NONE of 8 over/under 2.5 rules passed (all within +-1.5pp of market, ROI -3..-10%).
  Market is efficient on goals totals. BTTS/corners/cards/fouls: no odds (BTTS only via expensive per-event
  Odds API calls) -> shown in app as fold-out STATISTICS per match, explicitly not as bets: both teams last 10
  + "В този мач (очаквано)" (attack vs other defence averaged; over 2.5 / BTTS chance by Poisson).
- tracker.py tested with a simulated scan as of 27.11 (6 picks, 4 won, CLV -2%): too few to mean anything.

- calibration.py (2026-12-04): NO market passes. home 1205 bets ROI -10.1% (+/-4.1), draw -0.6% (+/-6.4),
  away +2.7% (+/-4.3), over -1.9% (87 bets), under +12% (42 bets, noise). 'Edge' at Max odds outside the rules is
  mostly bookmaker outliers. App shows these as '✗ няма предимство' with edge struck through.
- 2026-12-04: user wants CURRENT odds for BTTS/corners/cards anyway -> shown with untested Poisson estimate,
  edge in GREY (never green, never best bet). Poisson vs Pinnacle often differs 20-40pp = our estimate is wrong.
- BTTS/corners/cards/shots/fouls can NOT be tested: no historical odds in free data. Odds API per-event markets
  (btts, alternate_totals_corners/cards) cost ~1 credit per market per match and have no history; shots/fouls: no odds anywhere free.

## Known limits
- Free CSVs have no possession, no BTTS odds, no odds for cards/corners/player props.
- bet365 pre-match odds stand in for a soft bookmaker in backtests.
- ~600 matches per season: ROI is mostly noise; judge by +/- error, won vs market, and CLV.
- No leak-test file in the repo; leak check is run ad hoc (build features with/without later matches, compare).

## Next steps
1. UI: professional dark redesign (2026-12-04, theme in .streamlit/config.toml): each card shows the BEST BET by edge
   + fold-out 'Всички пазари' (odds, market chance, our estimate, edge, status). Edge ONLY for tested markets
   (user chose the honest variant): O/U = 'непроверено', BTTS/corners/cards/shots/fouls = expected numbers, no odds.
   2026-12-04 user decision: 'Най-добър залог' = MOST LIKELY market (highest 'ours') with edge > 0, any market;
   separate strip '🔥 Най-голям edge' for a market with edge >= BIG_EDGE (10%). Earlier: highest edge (abandoned),
   label shown next to it. Result: ~18/21 cards 'value' with +10..+40% untested edges (Poisson vs Pinnacle). Warned user.
   Tested headless only.
2. Collect real picks with tracker.py; judge by CLV after ~50 picks.
3. xG from Understat when it is back; finish the injuries starters check.

## Conventions
- Every feature must use only matches played BEFORE the match being predicted; keep the leak check passing.
- Do not suppress pandas warnings; fix their cause.
- Never commit odds_api_key.txt, api_football_key.txt or data/.
- Git (since 2026-12-04): never commit straight to main. One branch per change: feature/<name>, fix/<name> or
  chore/<name> from main -> commit -> `git merge --no-ff` into main ("Merge <branch>: <title>") -> push main + branch.
  History was rewritten into 16 such branches on 2026-12-04 (backup branch deleted the same day at the user's request).

"""
model.py - the machine-learning models (one per betting market).

Each market model blends two predictors:
  1. a logistic regression on a handful of key features (steady, hard to overfit)
  2. a heavily restricted gradient-boosted tree model on ALL features (finds interactions)
With only ~2,000 matches of history, a big flexible model would just memorise noise,
so both are kept deliberately conservative. The blend is a plain average.

The settings below were chosen on synthetic data only. Treat them as a starting
point; tune them on real data later WITHOUT peeking at the period you test on.
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import feature_columns

# A feature is used only if it has a value in at least this many training matches
# (xG exists only for recent seasons: with a handful of rows the model would learn noise, or crash)
MIN_FEATURE_ROWS = 300
GBM_WEIGHT = 0.5   # 0 = only logistic regression, 1 = only gradient boosting
LOGIT_C = 0.1      # smaller = simpler, more cautious logistic model
GBM_SETTINGS = dict(max_depth=2, learning_rate=0.05, max_iter=80,
                    min_samples_leaf=40, l2_regularization=20.0, random_state=0)

# Key features for "who wins": team strength, form, and how they do against strong sides
STRENGTH_FEATURES = [
    "d_elo", "elo_expected_home", "d_ppg", "d_venue_ppg", "d_form5_ppg",
    "d_form5_perf", "d_shot_balance", "h_ppg_vs_strong", "a_ppg_vs_strong",
    "mkt_home", "mkt_away", "mkt_logit_ha",   # the market's view (pre-match average odds)
]
# Key features for "how many goals": attack, defence and shot volume of both teams
GOAL_FEATURES = [
    "h_gf", "h_ga", "a_gf", "a_ga", "league_goals_pg", "d_elo",
    "h_shots_for", "a_shots_for", "h_sot_for", "a_sot_for",
    "h_shots_against", "a_shots_against",
    "mkt_over25", "mkt_logit_ha",             # the market's view (pre-match average odds)
]

# market name -> (target column, key features)
MARKETS = {
    "result": ("y_result", STRENGTH_FEATURES),  # 1X2: class 0 = home, 1 = draw, 2 = away
    "over25": ("y_over25", GOAL_FEATURES),      # over 2.5 goals
    "btts": ("y_btts", GOAL_FEATURES),          # both teams to score
}


class MarketModel:
    """Predicts probabilities for one market. Usage:
        model = MarketModel("result").fit(training_rows)
        probs = model.predict_proba(new_rows)   # one column per class
    """

    def __init__(self, market, logit_c=None, gbm_weight=None, gbm_settings=None):
        """The optional arguments override the settings above (used by tune.py to try other values)."""
        self.target, self.key_cols = MARKETS[market]
        self.gbm_weight = GBM_WEIGHT if gbm_weight is None else gbm_weight
        self.logit = make_pipeline(
            SimpleImputer(strategy="median"),   # fills missing values (e.g. no shot stats yet)
            StandardScaler(),
            LogisticRegression(C=LOGIT_C if logit_c is None else logit_c, max_iter=2000),
        )
        # handles missing values itself
        self.gbm = HistGradientBoostingClassifier(**(gbm_settings or GBM_SETTINGS))
        self.all_cols = None

    def fit(self, df):
        y = df[self.target].astype(int)
        self.all_cols = [c for c in feature_columns(df) if df[c].notna().sum() >= MIN_FEATURE_ROWS]
        self.logit.fit(df[self.key_cols], y)
        self.gbm.fit(df[self.all_cols], y)
        return self

    def predict_parts(self, df):
        """The two predictors separately: (logistic regression, gradient boosting)."""
        return self.logit.predict_proba(df[self.key_cols]), self.gbm.predict_proba(df[self.all_cols])

    def predict_proba(self, df):
        p_logit, p_gbm = self.predict_parts(df)
        p = (1 - self.gbm_weight) * p_logit + self.gbm_weight * p_gbm
        return p / p.sum(axis=1, keepdims=True)


def training_rows(df):
    """Played matches that are usable for training.
    The first weeks of the very first season are skipped: Elo ratings start from
    scratch there, so those features do not mean much yet."""
    played = df["y_result"].notna()
    first_season = df["Season"].min()
    burn_in = (df["Season"] == first_season) & ((df["h_games"] < 8) | (df["a_games"] < 8))
    return df[played & ~burn_in]

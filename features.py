"""Feature engineering for match-outcome models — leakage-free by construction.

The golden rule of sports forecasting: **when predicting match M, you may only
use information available *before* M kicks off.** Every feature here is built
from strictly prior matches (rolling windows shifted by one), so a model
trained on this frame can be honestly backtested.

Features produced per match (home minus away, plus raw values):

* Elo ratings before kick-off (from :class:`football_predictor.elo.EloModel`).
* Recent form: points-per-game over the last ``n_form`` matches.
* Attacking/defensive form: goals scored & conceded per game (last ``n_form``).
* Rest days since each team's previous match (fatigue / congestion proxy).
* Neutral-venue flag (crucial for tournaments).

The target ``result`` is encoded 0 = home win, 1 = draw, 2 = away win.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from .elo import EloModel

FEATURE_COLUMNS = [
    "elo_diff",
    "home_elo_pre",
    "away_elo_pre",
    "form_diff",
    "home_form",
    "away_form",
    "gf_diff",
    "ga_diff",
    "rest_diff",
    "is_neutral",
]


def _result_code(hg: int, ag: int) -> int:
    if hg > ag:
        return 0
    if hg == ag:
        return 1
    return 2


def build_feature_frame(
    matches: pd.DataFrame,
    n_form: int = 5,
    elo_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Turn a raw match history into a model-ready feature frame.

    Parameters
    ----------
    matches:
        Columns required: ``date, home_team, away_team, home_goals,
        away_goals``; optional ``neutral``.
    n_form:
        Rolling window length for form features.
    elo_kwargs:
        Passed through to :class:`EloModel`.

    Returns
    -------
    DataFrame with :data:`FEATURE_COLUMNS`, a ``result`` target column, plus
    ``date`` and team names for reference / time-based splitting.
    """
    df = matches.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if "neutral" not in df.columns:
        df["neutral"] = False

    # Pre-match Elo via a single replay of history.
    elo = EloModel(**(elo_kwargs or {}))
    df = elo.run_history(df)

    # Rolling per-team state (points, goals for/against, last match date).
    pts_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=n_form))
    gf_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=n_form))
    ga_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=n_form))
    last_date: dict[str, pd.Timestamp] = {}

    rows = []
    for r in df.itertuples(index=False):
        h, a = r.home_team, r.away_team

        def form(team):
            p = pts_hist[team]
            return float(np.mean(p)) if len(p) else 1.0  # 1.0 pt/g prior

        def avg(hist, team):
            d = hist[team]
            return float(np.mean(d)) if len(d) else 1.1  # ~avg intl goals

        home_form, away_form = form(h), form(a)
        home_gf, away_gf = avg(gf_hist, h), avg(gf_hist, a)
        home_ga, away_ga = avg(ga_hist, h), avg(ga_hist, a)

        home_rest = (r.date - last_date[h]).days if h in last_date else 30
        away_rest = (r.date - last_date[a]).days if a in last_date else 30
        # Cap absurd gaps (long international breaks) so the feature is stable.
        home_rest = min(home_rest, 60)
        away_rest = min(away_rest, 60)

        rows.append(
            {
                "date": r.date,
                "home_team": h,
                "away_team": a,
                "home_goals": r.home_goals,
                "away_goals": r.away_goals,
                "is_neutral": int(bool(r.neutral)),
                "home_elo_pre": r.home_elo_pre,
                "away_elo_pre": r.away_elo_pre,
                "elo_diff": r.elo_diff,
                "home_form": home_form,
                "away_form": away_form,
                "form_diff": home_form - away_form,
                "gf_diff": home_gf - away_gf,
                "ga_diff": home_ga - away_ga,
                "rest_diff": home_rest - away_rest,
                "result": _result_code(r.home_goals, r.away_goals),
            }
        )

        # ---- update rolling state AFTER recording features (no leakage) ----
        hp = 3 if r.home_goals > r.away_goals else (1 if r.home_goals == r.away_goals else 0)
        ap = 3 if r.away_goals > r.home_goals else (1 if r.home_goals == r.away_goals else 0)
        pts_hist[h].append(hp)
        pts_hist[a].append(ap)
        gf_hist[h].append(r.home_goals)
        gf_hist[a].append(r.away_goals)
        ga_hist[h].append(r.away_goals)
        ga_hist[a].append(r.home_goals)
        last_date[h] = r.date
        last_date[a] = r.date

    return pd.DataFrame(rows)


def time_split(frame: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15):
    """Chronological train/validation/test split (NO shuffling).

    Shuffling would leak the future into the past. We always split by time.
    """
    frame = frame.sort_values("date").reset_index(drop=True)
    n = len(frame)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test
    train = frame.iloc[:n_train]
    val = frame.iloc[n_train : n_train + n_val]
    test = frame.iloc[n_train + n_val :]
    return train, val, test

"""Elo ratings for national football teams.

Elo is one of the strongest *simple* baselines in football forecasting. It is
cheap, updates online after every match, and captures team strength drift over
time. We use it in two ways:

1. As a **feature** for the machine-learning models (each match gets the two
   teams' Elo ratings *as they were before kick-off* — no leakage).
2. As a standalone **baseline predictor** (see
   :class:`football_predictor.models.baselines.EloLogisticBaseline`).

The implementation follows the "World Football Elo" conventions: a home-field
advantage bonus (skipped at neutral venues, which matters a lot at World Cups)
and a margin-of-victory multiplier so that big wins move ratings more.
"""
from __future__ import annotations

import pandas as pd

DEFAULT_RATING = 1500.0


def expected_score(rating_a: float, rating_b: float) -> float:
    """Elo win expectancy for team A vs team B (draws count as half a win)."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def _mov_multiplier(goal_diff: int) -> float:
    """Margin-of-victory multiplier (World Football Elo style)."""
    gd = abs(int(goal_diff))
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


class EloModel:
    """Online Elo rating tracker.

    Parameters
    ----------
    k:
        Update step size. Higher = ratings react faster (more volatile).
    home_adv:
        Elo points added to the home side (set to 0 automatically for
        matches flagged ``neutral``).
    mov:
        Whether to scale updates by the margin of victory.
    """

    def __init__(self, k: float = 30.0, home_adv: float = 65.0, mov: bool = True):
        self.k = k
        self.home_adv = home_adv
        self.mov = mov
        self.ratings: dict[str, float] = {}

    def get(self, team: str) -> float:
        return self.ratings.get(team, DEFAULT_RATING)

    def win_probabilities(self, home: str, away: str, neutral: bool = False):
        """Return (p_home_or_better, expected_home_score) from current ratings."""
        ha = 0.0 if neutral else self.home_adv
        return expected_score(self.get(home) + ha, self.get(away))

    def update_one(
        self,
        home: str,
        away: str,
        home_goals: int,
        away_goals: int,
        neutral: bool = False,
    ) -> float:
        """Update both teams after one match. Returns the rating delta."""
        ra, rb = self.get(home), self.get(away)
        ha = 0.0 if neutral else self.home_adv
        exp_a = expected_score(ra + ha, rb)
        if home_goals > away_goals:
            score_a = 1.0
        elif home_goals == away_goals:
            score_a = 0.5
        else:
            score_a = 0.0
        mult = _mov_multiplier(home_goals - away_goals) if self.mov else 1.0
        delta = self.k * mult * (score_a - exp_a)
        self.ratings[home] = ra + delta
        self.ratings[away] = rb - delta
        return delta

    def run_history(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replay a match history and annotate each row with pre-match ratings.

        ``df`` must be sorted by date and contain columns:
        ``home_team, away_team, home_goals, away_goals`` and optionally
        ``neutral``. Returns a copy with ``home_elo_pre`` / ``away_elo_pre``
        columns — the ratings *before* that match (safe to use as features).
        """
        home_pre, away_pre = [], []
        has_neutral = "neutral" in df.columns
        for row in df.itertuples(index=False):
            home_pre.append(self.get(row.home_team))
            away_pre.append(self.get(row.away_team))
            neutral = bool(getattr(row, "neutral", False)) if has_neutral else False
            self.update_one(
                row.home_team, row.away_team, row.home_goals, row.away_goals, neutral
            )
        out = df.copy()
        out["home_elo_pre"] = home_pre
        out["away_elo_pre"] = away_pre
        out["elo_diff"] = out["home_elo_pre"] - out["away_elo_pre"]
        return out

"""Dixon-Coles / Poisson goal model.

This is the classic, battle-tested football baseline. The idea:

* Every team has an **attack** strength and a **defence** strength.
* Home advantage is a single shared parameter (applied only at non-neutral
  venues).
* The number of goals each side scores is Poisson-distributed around a mean
  built from those strengths.
* Dixon & Coles (1997) add a small correction (``rho``) for low-scoring games
  (0-0, 1-0, 0-1, 1-1), which pure Poisson gets slightly wrong, plus optional
  exponential **time-decay** so recent matches matter more.

From the fitted parameters we can compute a full scoreline probability matrix
for any fixture, and from that: calibrated Win/Draw/Loss probabilities, exact
score odds, and over/under markets.

Why it's a strong baseline: it is interpretable, needs little data, rarely
overfits, and is hard for fancier models to beat by much.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def _dc_correction(hg: int, ag: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles tau adjustment for the four low-scoring scorelines."""
    if hg == 0 and ag == 0:
        return 1.0 - lam * mu * rho
    if hg == 0 and ag == 1:
        return 1.0 + lam * rho
    if hg == 1 and ag == 0:
        return 1.0 + mu * rho
    if hg == 1 and ag == 1:
        return 1.0 - rho
    return 1.0


@dataclass
class DixonColesModel:
    """Maximum-likelihood Dixon-Coles model.

    Parameters
    ----------
    xi:
        Time-decay rate (per day). 0 disables decay. ~0.003 gives a half-life
        of roughly 8 months, a sensible default for international football.
    max_goals:
        Truncation for the scoreline matrix used in prediction.
    ridge:
        Small L2 penalty on attack/defence params for numerical stability and
        to pin the otherwise unidentifiable overall level.
    """

    xi: float = 0.003
    max_goals: int = 10
    ridge: float = 1e-3
    teams_: list[str] = field(default_factory=list)
    params_: dict = field(default_factory=dict)
    fitted_: bool = False

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "DixonColesModel":
        """Fit on a match history.

        ``df`` needs ``home_team, away_team, home_goals, away_goals`` and
        optionally ``date`` (for time-decay) and ``neutral``.
        """
        df = df.reset_index(drop=True)
        teams = sorted(set(df["home_team"]) | set(df["away_team"]))
        self.teams_ = teams
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        hi = df["home_team"].map(idx).to_numpy()
        ai = df["away_team"].map(idx).to_numpy()
        hg = df["home_goals"].to_numpy(dtype=float)
        ag = df["away_goals"].to_numpy(dtype=float)
        neutral = (
            df["neutral"].to_numpy(dtype=bool)
            if "neutral" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        # Time-decay weights (recent matches weigh more).
        if "date" in df.columns and self.xi > 0:
            dates = pd.to_datetime(df["date"])
            age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
            weights = np.exp(-self.xi * age_days)
        else:
            weights = np.ones(len(df))

        # Parameter layout: [attack(n), defence(n), home_adv, rho, intercept]
        p0 = np.concatenate(
            [np.zeros(n), np.zeros(n), [0.25], [-0.05], [np.log(max(hg.mean(), 0.1))]]
        )

        def unpack(p):
            atk = p[:n]
            dfc = p[n : 2 * n]
            # Recenter for identifiability (sum-to-zero on attack & defence).
            atk = atk - atk.mean()
            dfc = dfc - dfc.mean()
            return atk, dfc, p[2 * n], p[2 * n + 1], p[2 * n + 2]

        def neg_log_lik(p):
            atk, dfc, home_adv, rho, base = unpack(p)
            ha = np.where(neutral, 0.0, home_adv)
            log_lam = base + atk[hi] - dfc[ai] + ha
            log_mu = base + atk[ai] - dfc[hi]
            lam = np.exp(log_lam)
            mu = np.exp(log_mu)
            # Poisson log-pmf for each side.
            ll = hg * log_lam - lam + ag * log_mu - mu
            # Dixon-Coles low-score correction.
            tau = np.array(
                [
                    _dc_correction(int(h), int(a), l, m, rho)
                    for h, a, l, m in zip(hg, ag, lam, mu)
                ]
            )
            tau = np.clip(tau, 1e-9, None)
            ll = ll + np.log(tau)
            penalty = self.ridge * (np.sum(atk ** 2) + np.sum(dfc ** 2))
            return -np.sum(weights * ll) + penalty

        res = minimize(neg_log_lik, p0, method="L-BFGS-B")
        atk, dfc, home_adv, rho, base = unpack(res.x)
        self.params_ = {
            "attack": dict(zip(teams, atk)),
            "defence": dict(zip(teams, dfc)),
            "home_adv": float(home_adv),
            "rho": float(np.clip(rho, -0.2, 0.2)),
            "base": float(base),
        }
        self.fitted_ = True
        return self

    # -------------------------------------------------------------- predict
    def _lambdas(self, home: str, away: str, neutral: bool = False):
        atk = self.params_["attack"]
        dfc = self.params_["defence"]
        base = self.params_["base"]
        ha = 0.0 if neutral else self.params_["home_adv"]
        # Unknown teams fall back to league-average strength (0).
        lam = np.exp(base + atk.get(home, 0.0) - dfc.get(away, 0.0) + ha)
        mu = np.exp(base + atk.get(away, 0.0) - dfc.get(home, 0.0))
        return lam, mu

    def score_matrix(self, home: str, away: str, neutral: bool = False) -> np.ndarray:
        """Full P(home_goals=i, away_goals=j) matrix (max_goals+1 square)."""
        if not self.fitted_:
            raise RuntimeError("Model is not fitted. Call .fit() first.")
        lam, mu = self._lambdas(home, away, neutral)
        gr = np.arange(self.max_goals + 1)
        ph = poisson.pmf(gr, lam)
        pa = poisson.pmf(gr, mu)
        mat = np.outer(ph, pa)
        rho = self.params_["rho"]
        for i in (0, 1):
            for j in (0, 1):
                mat[i, j] *= _dc_correction(i, j, lam, mu, rho)
        return mat / mat.sum()

    def predict_match(self, home: str, away: str, neutral: bool = False) -> dict:
        """Return W/D/L probabilities plus a couple of useful markets."""
        mat = self.score_matrix(home, away, neutral)
        p_home = np.tril(mat, -1).sum()   # home_goals > away_goals
        p_draw = np.trace(mat)
        p_away = np.triu(mat, 1).sum()
        i, j = np.unravel_index(mat.argmax(), mat.shape)
        # P(total goals > 2.5)
        gr = np.arange(self.max_goals + 1)
        totals = gr[:, None] + gr[None, :]
        over25 = mat[totals >= 3].sum()
        return {
            "home_win": float(p_home),
            "draw": float(p_draw),
            "away_win": float(p_away),
            "most_likely_score": (int(i), int(j)),
            "over_2_5": float(over25),
        }

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorised W/D/L probabilities for a frame of fixtures.

        Returns an (n, 3) array with columns [home_win, draw, away_win].
        """
        neutral_col = df["neutral"] if "neutral" in df.columns else [False] * len(df)
        out = np.zeros((len(df), 3))
        for k, (h, a, nt) in enumerate(
            zip(df["home_team"], df["away_team"], neutral_col)
        ):
            r = self.predict_match(h, a, bool(nt))
            out[k] = [r["home_win"], r["draw"], r["away_win"]]
        return out

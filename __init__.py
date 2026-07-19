"""AI FIFA World Cup 2026 match & tournament prediction toolkit.

Submodules
----------
- :mod:`football_predictor.elo`        Elo ratings (feature + baseline).
- :mod:`football_predictor.poisson`    Dixon-Coles / Poisson goal model.
- :mod:`football_predictor.features`   Rolling feature engineering (no leakage).
- :mod:`football_predictor.models`     GBM + naive baselines + calibration.
- :mod:`football_predictor.evaluate`   Log loss, Brier, calibration curves.
- :mod:`football_predictor.simulate`   WC2026 Monte Carlo tournament simulation.
- :mod:`football_predictor.data`       Synthetic + real (free) data loaders.
"""

__version__ = "0.1.0"

RESULT_LABELS = {0: "home_win", 1: "draw", 2: "away_win"}

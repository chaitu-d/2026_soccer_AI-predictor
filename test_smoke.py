"""Fast end-to-end smoke test. Run: pytest -q  (or just: python tests/test_smoke.py)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))

import pandas as pd

from football_predictor.data import generate_synthetic_history
from football_predictor.features import build_feature_frame, time_split
from football_predictor.models import GBMResultModel
from football_predictor.poisson import DixonColesModel
from football_predictor.simulate import TournamentSimulator
from football_predictor.config.wc2026 import ELO_SEEDS, GROUPS
from football_predictor.evaluate import evaluate_probabilities


def test_pipeline_runs():
    df = generate_synthetic_history(n_teams=30, start="2018-01-01", end="2020-12-31", seed=1)
    assert len(df) > 500

    frame = build_feature_frame(df, n_form=5)
    train, val, test = time_split(frame)
    assert len(train) and len(val) and len(test)

    dc = DixonColesModel(xi=0.003).fit(pd.concat([train, val]))
    p = dc.predict_proba(test)
    m = evaluate_probabilities(test["result"].to_numpy(), p)
    assert 0 < m["log_loss"] < 3

    gbm = GBMResultModel().fit(train, val)
    pg = gbm.predict_proba(test)
    assert pg.shape == (len(test), 3)

    sim = TournamentSimulator(ratings=ELO_SEEDS, groups=GROUPS, seed=0)
    res = sim.run(n_sims=200, progress=False)
    assert abs(res["p_champion"].sum() - 1.0) < 1e-6
    assert len(res) == 48


if __name__ == "__main__":
    test_pipeline_runs()
    print("smoke test OK")

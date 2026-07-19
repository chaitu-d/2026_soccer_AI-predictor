"""Step 2 - Train models and evaluate them honestly.

Pipeline: load matches -> engineer leakage-free features -> time-based split
-> train Dixon-Coles, Elo-logistic, base-rate and calibrated GBM models ->
report log loss / Brier / accuracy on a held-out (future) test set -> save a
calibration plot and the trained artifacts.

    python scripts/02_train.py
"""
import os
import pickle

import _bootstrap  # noqa: F401
import pandas as pd
from _bootstrap import ARTIFACT_DIR, DATA_DIR

from football_predictor.evaluate import (
    compare_models,
    evaluate_probabilities,
    plot_calibration,
)
from football_predictor.features import build_feature_frame, time_split
from football_predictor.models import (
    EloLogisticBaseline,
    GBMResultModel,
    HomeAdvantageBaseline,
)
from football_predictor.poisson import DixonColesModel


def main():
    path = os.path.join(DATA_DIR, "matches.csv")
    if not os.path.exists(path):
        raise SystemExit("No data found. Run scripts/01_generate_sample_data.py first.")

    matches = pd.read_csv(path)
    print(f"Loaded {len(matches):,} matches.")

    print("Engineering features (Elo, form, rest, neutral)...")
    frame = build_feature_frame(matches, n_form=5)
    train, val, test = time_split(frame, val_frac=0.15, test_frac=0.15)
    print(f"Split -> train {len(train):,} | calib {len(val):,} | test {len(test):,}")

    results, proba_by_model = {}, {}

    # --- Baseline 1: base rates -------------------------------------------
    base = HomeAdvantageBaseline().fit(train["result"].to_numpy())
    p = base.predict_proba(len(test))
    results["base_rate"] = evaluate_probabilities(test["result"].to_numpy(), p)
    proba_by_model["base_rate"] = p

    # --- Baseline 2: Elo logistic -----------------------------------------
    elo_b = EloLogisticBaseline().fit(
        train["elo_diff"].to_numpy(), train["result"].to_numpy()
    )
    p = elo_b.predict_proba(test["elo_diff"].to_numpy())
    results["elo_logistic"] = evaluate_probabilities(test["result"].to_numpy(), p)
    proba_by_model["elo_logistic"] = p

    # --- Dixon-Coles (fit on train+calib for more data) -------------------
    print("Fitting Dixon-Coles goal model...")
    dc = DixonColesModel(xi=0.003)
    dc.fit(pd.concat([train, val]).rename(
        columns={"home_goals": "home_goals", "away_goals": "away_goals"}
    ))
    p = dc.predict_proba(test)
    results["dixon_coles"] = evaluate_probabilities(test["result"].to_numpy(), p)
    proba_by_model["dixon_coles"] = p

    # --- Calibrated GBM ----------------------------------------------------
    print("Training calibrated gradient boosting model...")
    gbm = GBMResultModel(calibration="sigmoid").fit(train, val)
    p = gbm.predict_proba(test)
    results["gbm_calibrated"] = evaluate_probabilities(test["result"].to_numpy(), p)
    proba_by_model["gbm_calibrated"] = p

    # --- Report ------------------------------------------------------------
    table = compare_models(results)
    print("\n=== Model comparison on held-out TEST set (lower log_loss better) ===")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))

    plot_path = os.path.join(ARTIFACT_DIR, "calibration.png")
    plot_calibration(test["result"].to_numpy(), proba_by_model, class_idx=0, out_path=plot_path)
    print(f"\nCalibration plot saved -> {plot_path}")

    with open(os.path.join(ARTIFACT_DIR, "models.pkl"), "wb") as f:
        pickle.dump({"dixon_coles": dc, "gbm": gbm, "elo_logistic": elo_b}, f)
    table.to_csv(os.path.join(ARTIFACT_DIR, "model_comparison.csv"))
    print(f"Models + comparison saved -> {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()

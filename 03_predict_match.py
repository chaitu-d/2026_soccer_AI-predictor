"""Step 3 - Predict a single match with the trained Dixon-Coles model.

    python scripts/03_predict_match.py --home Brazil --away France
    python scripts/03_predict_match.py --home Spain --away Japan --neutral
"""
import argparse
import os
import pickle

import _bootstrap  # noqa: F401
from _bootstrap import ARTIFACT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--neutral", action="store_true")
    args = ap.parse_args()

    model_path = os.path.join(ARTIFACT_DIR, "models.pkl")
    if not os.path.exists(model_path):
        raise SystemExit("No trained models. Run scripts/02_train.py first.")

    with open(model_path, "rb") as f:
        dc = pickle.load(f)["dixon_coles"]

    r = dc.predict_match(args.home, args.away, neutral=args.neutral)
    venue = "neutral venue" if args.neutral else f"{args.home} at home"
    print(f"\n{args.home} vs {args.away}  ({venue})")
    print("-" * 40)
    print(f"  {args.home:<18} win : {r['home_win']*100:5.1f}%")
    print(f"  {'Draw':<18}     : {r['draw']*100:5.1f}%")
    print(f"  {args.away:<18} win : {r['away_win']*100:5.1f}%")
    print(f"  Most likely score  : {r['most_likely_score'][0]}-{r['most_likely_score'][1]}")
    print(f"  Over 2.5 goals     : {r['over_2_5']*100:5.1f}%")


if __name__ == "__main__":
    main()

"""Step 1 - Get a training dataset.

By default this writes a SYNTHETIC international match history so you can run
the whole pipeline immediately, with no downloads or API keys.

Use `--real` to instead download the free, public martj42/international_results
dataset from GitHub (recommended once you're ready for real predictions).

Examples
--------
    python scripts/01_generate_sample_data.py                 # synthetic
    python scripts/01_generate_sample_data.py --real          # real data
    python scripts/01_generate_sample_data.py --real --since 2010-01-01
"""
import argparse
import os

import _bootstrap  # noqa: F401  (sets sys.path + dirs)
from _bootstrap import DATA_DIR

from football_predictor.data import (
    download_international_results,
    generate_synthetic_history,
)

OUT = os.path.join(DATA_DIR, "matches.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="download real data")
    ap.add_argument("--since", default="2006-01-01", help="keep matches on/after")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.real:
        print("Downloading public international results from GitHub...")
        df = download_international_results(save_path=OUT, since=args.since)
        print(f"Saved {len(df):,} real matches -> {OUT}")
    else:
        print("Generating synthetic match history (no download needed)...")
        df = generate_synthetic_history(seed=args.seed)
        df.to_csv(OUT, index=False)
        print(f"Saved {len(df):,} synthetic matches -> {OUT}")

    print(df.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()

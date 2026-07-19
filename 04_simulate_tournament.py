"""Step 4 - Simulate the World Cup 2026 and print championship odds.

Ratings come from the trained Elo model (for teams present in your data);
teams not in the data fall back to the seed ratings in
`football_predictor.config.wc2026`. Edit that config to match the real draw.

    python scripts/04_simulate_tournament.py --sims 20000
"""
import argparse
import os

import _bootstrap  # noqa: F401
import pandas as pd
from _bootstrap import ARTIFACT_DIR, DATA_DIR

from football_predictor.config.wc2026 import ELO_SEEDS, GROUPS
from football_predictor.elo import EloModel
from football_predictor.simulate import TournamentSimulator


def build_ratings():
    """Prefer data-driven Elo; fall back to config seeds for missing teams."""
    ratings = dict(ELO_SEEDS)  # start from seeds
    path = os.path.join(DATA_DIR, "matches.csv")
    if os.path.exists(path):
        matches = pd.read_csv(path)
        elo = EloModel()
        elo.run_history(matches.sort_values("date"))
        for team in {t for g in GROUPS.values() for t in g}:
            if team in elo.ratings:
                # Blend data Elo with seed to keep unfamiliar teams sane.
                ratings[team] = 0.6 * elo.ratings[team] + 0.4 * ELO_SEEDS.get(
                    team, 1650
                )
    return ratings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ratings = build_ratings()
    sim = TournamentSimulator(ratings=ratings, groups=GROUPS, seed=args.seed)
    df = sim.run(n_sims=args.sims)

    print("\n=== WORLD CUP 2026 - simulated championship odds (top 20) ===")
    show = df.head(20)[["team", "elo", "p_champion", "p_final", "p_sf", "p_qf"]].copy()
    for c in ["p_champion", "p_final", "p_sf", "p_qf"]:
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    show["elo"] = show["elo"].round(0).astype(int)
    print(show.to_string(index=False))

    out = os.path.join(ARTIFACT_DIR, "wc2026_probabilities.csv")
    df.to_csv(out, index=False)
    print(f"\nFull table saved -> {out}")
    print(
        "\nReminder: these are Monte Carlo estimates from approximate ratings and a "
        "placeholder group draw. Update the config with the real draw for meaningful "
        "numbers, and treat all probabilities as uncertain."
    )


if __name__ == "__main__":
    main()

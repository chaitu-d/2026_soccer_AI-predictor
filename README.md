# ⚽ Football Predictor — FIFA World Cup 2026

An end-to-end, **runnable** machine-learning pipeline that predicts football
match outcomes (Win / Draw / Loss with **calibrated probabilities**) and
simulates the **FIFA World Cup 2026** to produce each team's championship odds
via Monte Carlo.

Runs on a laptop CPU, uses only **free** data, and works **out of the box with
synthetic sample data** — no API keys required to start.

> ⚠️ **Honesty first.** Football is genuinely high-variance. Even excellent
> models only *modestly* beat bookmaker odds, if at all. Treat every number
> here as an uncertain estimate, not a prediction of the future. If you use
> this for betting, see the caution at the bottom — markets are efficient and
> you can lose money.

---

## Quick start

```bash
cd ~/football-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Create a dataset (synthetic by default — instant, no downloads)
python scripts/01_generate_sample_data.py

# 2) Train + evaluate all models (baselines, Dixon-Coles, calibrated GBM)
python scripts/02_train.py

# 3) Predict a single match
python scripts/03_predict_match.py --home Brazil --away France
python scripts/03_predict_match.py --home Spain --away Japan --neutral

# 4) Simulate the World Cup 2026 (10k+ Monte Carlo runs)
python scripts/04_simulate_tournament.py --sims 20000
```

Swap in **real data** anytime:

```bash
python scripts/01_generate_sample_data.py --real --since 2010-01-01
python scripts/02_train.py
```

---

## What's inside

```
src/football_predictor/
  elo.py            Online Elo ratings (feature + baseline)
  poisson.py        Dixon-Coles / Poisson goal model (MLE, time-decay)
  features.py       Leakage-free feature engineering + time-based split
  evaluate.py       Log loss, Brier, calibration curves, model comparison
  models/
    baselines.py    Base-rate + Elo-logistic baselines (always benchmark!)
    gbm.py          Calibrated HistGradientBoosting classifier
  simulate/
    tournament.py   WC2026 Monte Carlo (groups -> R32 -> ... -> Final)
  config/
    wc2026.py       48-team groups + Elo seeds (EDIT for the real draw)
  data/
    synthetic.py    Realistic fake match history (zero downloads)
    loaders.py      Free real data (martj42 GitHub) + CSV normaliser
scripts/            01 data -> 02 train -> 03 predict -> 04 simulate
tests/test_smoke.py End-to-end smoke test
```

---

## The modelling approach (and why)

**1. Elo ratings** — cheap, online, strong baseline. Captures team strength +
drift; skips home advantage at neutral venues (key for World Cups). Used both
as a model feature and as a standalone baseline.

**2. Dixon-Coles / Poisson goal model** — the classic football baseline. Each
team has attack & defence strengths; goals are Poisson; a low-score correction
(`rho`) and exponential time-decay improve realism. Gives full scoreline
matrices → W/D/L, exact scores, over/under. Interpretable and hard to beat.

**3. Calibrated gradient boosting** — `HistGradientBoostingClassifier` on
engineered features (Elo diff, recent form, goals for/against, rest days,
neutral flag), then **isotonic/Platt calibration** on a later validation slice.
XGBoost/LightGBM are drop-in options but rarely beat this at this data size.

**Everything outputs calibrated probabilities**, e.g. `Brazil 45% / Draw 27% /
France 28%` — not just a pick.

### Features that matter most
Team Elo/rating, recent form (points per game), attack/defence form (goals
for/against), rest days / congestion, neutral venue, head-to-head. With real
data you can add: expected goals (xG, via FBref), squad market value, and
player availability/injuries.

### International tournaments vs leagues
Fewer matches, neutral venues, squad rotation, and small samples make
international models noisier. We handle it with time-decay (recent form counts
more), a neutral-venue flag, ridge/L2 regularisation, and by leaning on strong
priors (Elo) rather than over-fitting tiny samples.

---

## Tournament simulation

Per-team ratings → per-match goal distributions (`elo_to_lambdas`) → sample
scorelines → play the bracket. Repeat 10,000+ times and aggregate. Handles the
48-team / 12-group format, 8 best third-placed teams, and knockout rounds
(draws → rating-weighted shootout). Outputs each team's probability of reaching
every stage and winning the trophy.

**Simplifications (documented, on purpose):** the R32 bracket is seeded by
strength rather than the exact official slot pairings, and simulation uses the
Elo→Poisson approximation rather than the fitted Dixon-Coles model (2026 squads
may not all be in your history). Good for championship-odds estimates; not a
reproduction of the official bracket.

---

## Evaluation & honesty checks

We report **log loss** (headline), **Brier score**, **accuracy** (context
only), and **calibration curves** — and always benchmark against naive
baselines (base rate, Elo logistic). Beating those baselines by a *small*
margin on log loss is already a **good** result in football.

Classic mistakes this project guards against:
- **Data leakage** — every feature uses only pre-match info; splits are
  strictly chronological (never shuffled).
- **Overfitting small samples** — regularisation, time-decay, strong priors.
- **Ignoring draws** — draws are a first-class outcome everywhere.
- **Survivorship bias** — don't cherry-pick teams/periods that flatter results.

---

## Free data sources (comparison)

| Source | Cost | Best for | Notes |
|---|---|---|---|
| **martj42/international_results** (GitHub) | Free | International results 1872→now | Used by `--real`; no key |
| **football-data.org** | Free tier (key) | Live fixtures/results | Rate-limited free tier |
| **FBref** (via `soccerdata`) | Free | xG & advanced stats | Scrape-based, respect ToS |
| **openfootball** (GitHub) | Free | League datasets | Community-maintained |
| **Kaggle** datasets | Free | Ready-made CSVs | Quality varies |
| API-Football / Sportmonks / Opta | Paid | Coverage, xG, injuries | Best data, costs money |

Any CSV works — `loaders.load_matches_csv` auto-maps common column names to the
pipeline schema (`date, home_team, away_team, home_goals, away_goals, neutral,
tournament`).

---

## Iteration roadmap

- **v1 (this week):** synthetic data → Elo + Dixon-Coles baselines → evaluate
  vs base rates. Get the pipeline green end-to-end. ✅ (that's this repo)
- **v2:** wire real data (`--real`), add features (xG, squad value, injuries),
  tune calibration, re-benchmark against bookmaker implied odds.
- **v3:** update the real 2026 group draw in `config/wc2026.py`, add a
  Streamlit dashboard over `wc2026_probabilities.csv`, and refresh ratings as
  2026 matches are played (Elo updates online — just append new results and
  re-run).

---

## ⚠️ Betting caution

Betting markets are highly efficient; bookmakers embed a margin (the "vig") and
sharp models struggle to beat them consistently. Never stake money you can't
afford to lose, size stakes conservatively (e.g. fractional Kelly at most), and
treat this as a learning/analytics tool — **not** financial advice. If gambling
stops being fun, seek help.

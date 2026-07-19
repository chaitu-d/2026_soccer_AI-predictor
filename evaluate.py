"""Honest evaluation: log loss, Brier score, calibration — not just accuracy.

For probabilistic forecasts, accuracy is a poor guide (a model can be "right"
a lot while being badly calibrated). We care about:

* **Log loss** (a.k.a. cross-entropy) — punishes confident wrong predictions
  hard. Lower is better. This is the headline metric.
* **Brier score** — mean squared error of the probability vector. Lower better.
* **Calibration curve** — when the model says 30%, does it happen ~30% of the
  time? We plot reliability diagrams.
* **Accuracy** — reported for intuition only, never as the sole judge.

Always compare against the naive baselines. In football, beating the base-rate
and Elo baselines by a small margin on log loss is already a *good* result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-15


def _onehot(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), np.asarray(y, dtype=int)] = 1.0
    return oh


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Mean squared error between predicted probs and one-hot outcomes."""
    oh = _onehot(y_true, proba.shape[1])
    return float(np.mean(np.sum((proba - oh) ** 2, axis=1)))


def evaluate_probabilities(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Return the core metric bundle for a set of probabilistic predictions."""
    proba = np.clip(proba, EPS, 1 - EPS)
    proba = proba / proba.sum(axis=1, keepdims=True)
    preds = proba.argmax(axis=1)
    return {
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1, 2])),
        "brier": multiclass_brier(y_true, proba),
        "accuracy": float(np.mean(preds == np.asarray(y_true))),
        "n": int(len(y_true)),
    }


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """Tidy comparison table sorted by log loss (best first)."""
    df = pd.DataFrame(results).T
    df = df[["log_loss", "brier", "accuracy", "n"]]
    return df.sort_values("log_loss")


def calibration_table(
    y_true: np.ndarray, proba: np.ndarray, class_idx: int = 0, n_bins: int = 10
) -> pd.DataFrame:
    """Reliability data for one outcome class (default: home win)."""
    p = np.asarray(proba)[:, class_idx]
    y = (np.asarray(y_true) == class_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_mid": (bins[b] + bins[b + 1]) / 2,
                "predicted": float(p[mask].mean()),
                "observed": float(y[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_calibration(
    y_true: np.ndarray,
    proba_by_model: dict[str, np.ndarray],
    class_idx: int = 0,
    out_path: str | None = None,
):
    """Save a reliability diagram comparing models for one outcome class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    for name, proba in proba_by_model.items():
        tab = calibration_table(y_true, proba, class_idx)
        ax.plot(tab["predicted"], tab["observed"], "o-", label=name)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Calibration (class {class_idx}: 0=home,1=draw,2=away)")
    ax.legend()
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path

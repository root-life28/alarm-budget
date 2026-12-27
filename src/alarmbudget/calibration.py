"""Probability calibration: does "90% malware" mean 90%?"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def reliability_table(y, proba, bins: int = 10) -> dict:
    """Per-bin mean prediction vs observed malware share, with ECE and Brier score."""
    y, proba = np.asarray(y, dtype=float), np.asarray(proba, dtype=float)
    idx = np.minimum((proba * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            gap = abs(y[m].mean() - proba[m].mean())
            ece += m.mean() * gap
            rows.append({"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int(m.sum()),
                         "mean_predicted": float(proba[m].mean()), "observed": float(y[m].mean())})
    return {"ece": float(ece), "brier": float(np.mean((proba - y) ** 2)), "bins": rows}


def fit_calibrator(scores, y, method: str = "isotonic"):
    """Return a function mapping raw scores to calibrated probabilities.

    ``isotonic`` is flexible and needs a few hundred samples of each class;
    ``sigmoid`` (Platt scaling) is safer with little data.
    """
    scores, y = np.asarray(scores, dtype=float), np.asarray(y, dtype=int)
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y)
        return lambda s: iso.predict(np.asarray(s, dtype=float))
    if method == "sigmoid":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(scores.reshape(-1, 1), y)
        return lambda s: lr.predict_proba(np.asarray(s, dtype=float).reshape(-1, 1))[:, 1]
    raise ValueError("method must be 'isotonic' or 'sigmoid'")

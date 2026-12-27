"""Alarm thresholds that respect a false-alarm budget.

A small IT team can investigate only so many alerts. Instead of alarming at a
fixed probability of 0.5, choose the threshold from the question the team can
actually answer: "how many false alarms per 1,000 clean machines can we
afford?"

The threshold is a conformal quantile of detector scores on benign calibration
samples that were not used for training. If future benign samples are
exchangeable with the calibration samples, the chance that a new benign sample
is flagged is at most the budget. Nothing is assumed about the detector or
about the malware.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta


@dataclass
class BudgetThreshold:
    """Alarm when ``score > threshold_``.

    Parameters
    ----------
    per_1000 : float
        Allowed false alarms per 1,000 benign samples.
    """

    per_1000: float

    def fit(self, benign_scores) -> "BudgetThreshold":
        s = np.sort(np.asarray(benign_scores, dtype=float))
        n = len(s)
        alpha = self.per_1000 / 1000.0
        if not 0 < alpha < 1:
            raise ValueError("per_1000 must be between 0 and 1000 (exclusive)")
        # Conformal rank: the k-th smallest score with k = ceil((n + 1)(1 - alpha)).
        k = math.ceil((n + 1) * (1 - alpha))
        if k > n:
            raise ValueError(
                f"{n} benign calibration samples cannot support a budget of {self.per_1000} per 1,000; "
                f"at least {self.min_calibration_size(self.per_1000)} are needed"
            )
        self.threshold_ = float(s[k - 1])
        self.n_calibration_ = n
        return self

    def alarm(self, scores) -> np.ndarray:
        return np.asarray(scores, dtype=float) > self.threshold_

    @staticmethod
    def min_calibration_size(per_1000: float) -> int:
        """Smallest number of benign calibration samples for which the budget is attainable."""
        alpha = per_1000 / 1000.0
        return math.ceil((1 - alpha) / alpha)


def false_alarm_upper_bound(false_alarms: int, n_benign: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on false alarms per 1,000 benign samples.

    Use it to report an observed false-alarm count honestly: 0 false alarms in
    5,000 benign test samples does not mean the rate is zero, it means the rate
    is below 0.6 per 1,000 with 95% confidence.
    """
    if false_alarms >= n_benign:
        return 1000.0
    return float(1000.0 * beta.ppf(confidence, false_alarms + 1, n_benign - false_alarms))

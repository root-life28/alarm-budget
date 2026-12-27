import numpy as np
import pytest

from alarmbudget import BudgetThreshold, false_alarm_upper_bound, fit_calibrator, reliability_table


def test_budget_holds_on_fresh_benign_scores():
    rng = np.random.default_rng(0)
    realised = []
    for _ in range(200):
        bt = BudgetThreshold(per_1000=10).fit(rng.beta(1, 20, size=2000))
        realised.append(bt.alarm(rng.beta(1, 20, size=5000)).mean())
    # Conformal guarantee is on the average over calibration draws.
    assert np.mean(realised) <= 0.010 + 0.0005
    assert np.mean(realised) > 0.007  # and it is not needlessly conservative


def test_threshold_is_the_conformal_order_statistic():
    scores = np.arange(1, 1000) / 1000.0  # n = 999
    bt = BudgetThreshold(per_1000=10).fit(scores)
    assert bt.threshold_ == pytest.approx(0.990)  # k = ceil(1000 * 0.99) = 990
    assert bt.alarm(scores).sum() == 9


def test_too_few_calibration_samples_is_an_error():
    assert BudgetThreshold.min_calibration_size(1) == 999
    with pytest.raises(ValueError, match="at least 999"):
        BudgetThreshold(per_1000=1).fit(np.linspace(0, 1, 500))
    BudgetThreshold(per_1000=1).fit(np.linspace(0, 1, 999))


def test_upper_bound_rule_of_three():
    # 0 events in n trials: 95% upper bound is about 3/n.
    assert false_alarm_upper_bound(0, 5000) == pytest.approx(1000 * 3 / 5000, rel=0.01)
    assert false_alarm_upper_bound(5, 5000) > 1.0
    assert false_alarm_upper_bound(10, 10) == 1000.0


def test_reliability_table():
    y = np.array([0, 0, 1, 1])
    perfect = reliability_table(y, y.astype(float))
    assert perfect["ece"] == 0 and perfect["brier"] == 0
    off = reliability_table(y, np.full(4, 0.75))
    assert off["ece"] == pytest.approx(0.25) and off["bins"][0]["n"] == 4


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
def test_calibration_repairs_overconfident_scores(method):
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0, 1, 6000)
    y = (rng.uniform(0, 1, 6000) < p_true).astype(int)
    raw = p_true ** 3  # badly miscalibrated but correctly ordered
    cal = fit_calibrator(raw[:3000], y[:3000], method)
    before = reliability_table(y[3000:], raw[3000:])["ece"]
    after = reliability_table(y[3000:], cal(raw[3000:]))["ece"]
    assert after < before / 2
    assert cal(raw[3000:]).min() >= 0 and cal(raw[3000:]).max() <= 1

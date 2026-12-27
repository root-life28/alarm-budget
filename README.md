# alarm-budget

Set a malware detector's alarm threshold from the number of false alarms a team
can afford, instead of from a fixed probability of 0.5, and check whether the
detector's probabilities mean what they say.

## Why

A detector that cries wolf gets ignored. A small IT team can look into only so
many alerts a week, and that number, not 0.5, is what should set the threshold.
This library turns the question a team can answer ("how many false alarms per
1,000 clean machines can we live with?") into a threshold, with a guarantee that
does not depend on which model produced the scores.

## What it does

**`BudgetThreshold(per_1000)`** fits on detector scores for benign samples that
were not used in training and returns the conformal quantile threshold. If
future benign samples are exchangeable with the calibration samples, the
probability that a new benign sample raises an alarm is at most the budget. No
assumption is made about the model or about the malware.

```python
from alarmbudget import BudgetThreshold, false_alarm_upper_bound

bt = BudgetThreshold(per_1000=5).fit(model.predict_proba(X_benign_calibration)[:, 1])
alarms = bt.alarm(model.predict_proba(X_new)[:, 1])

BudgetThreshold.min_calibration_size(1)   # 999 benign samples needed for a 1-in-1,000 budget
```

**`false_alarm_upper_bound(false_alarms, n_benign)`** reports an observed count
honestly: zero false alarms in 5,000 benign test samples does not mean the rate
is zero, it means the rate is below 0.6 per 1,000 with 95% confidence
(Clopper-Pearson).

**`reliability_table`** and **`fit_calibrator`** measure and repair probability
calibration (expected calibration error, Brier score; isotonic or sigmoid
recalibration).

## Result on real data

```
python scripts/download_data.py
python scripts/run_malmem.py --data data/MalMem2022.csv
```

CIC-MalMem-2022, 15 runs per model. In each run one malware family is removed
from training; the threshold is set from 5,846 benign calibration samples; false
alarms are counted on 5,847 separate benign test samples and detection on the
family the model never saw.

| Model | Alarm rule | False alarms / 1,000 benign (mean, worst run) | Held-out detection (mean) | Worst family |
|---|---|---|---|---|
| Logistic regression | fixed 0.5 | 0.82, 0.86 | 0.9976 | Transponder (0.9788) |
| Logistic regression | budget 1/1000 | 0.36, 0.51 | 0.9968 | Transponder (0.9754) |
| Logistic regression | budget 5/1000 | 3.75, 4.62 | 0.9991 | Reconyc (0.9936) |
| Logistic regression | budget 10/1000 | 7.96, 9.24 | 0.9994 | Reconyc (0.9943) |
| Random forest | fixed 0.5 | 0.00, 0.00 | 0.9982 | Transponder (0.9750) |
| Random forest | budget 1/1000 | 0.00, 0.00 | 0.9983 | Transponder (0.9750) |
| Random forest | budget 5/1000 | 4.65, 5.47 | 0.9997 | Transponder (0.9950) |
| Random forest | budget 10/1000 | 8.19, 9.41 | 0.9998 | Transponder (0.9967) |

| Model | ECE, raw probabilities | ECE, after isotonic calibration |
|---|---|---|
| Logistic regression | 0.0015 | 0.0011 |
| Random forest | 0.0009 | 0.0007 |

Raw output for all 30 runs: [`results/results.json`](results/results.json).

### Reading the result

- **The budget is respected on average.** Mean realised false alarms are below
  the budget in every row. The guarantee is an average over calibration draws,
  not a ceiling on each run: the random forest at a budget of 5 reached 5.47 per
  1,000 in its worst run (5 of 15 runs were slightly above 5).
- **The budget is a dial.** On this dataset the fixed 0.5 threshold already
  gives few false alarms, so the useful direction is the other one: allowing 5
  false alarms per 1,000 raises random-forest detection of the hardest unseen
  family (Transponder) from 0.975 to 0.995. A team can decide whether that trade
  is worth it; a fixed 0.5 gives them no choice.
- **A budget of 1 per 1,000 changed little for the random forest**, because the
  forest already produced no false alarms on the test partition at 0.5.
- **Calibration is already good here** (ECE about 0.001), and isotonic
  recalibration improves it only slightly. This dataset is unusually separable;
  calibration error is expected to matter more on harder data.

### Limits

The guarantee covers benign machines that resemble the calibration machines.
Benign samples in CIC-MalMem-2022 come from one laboratory environment; a
threshold calibrated on them carries no guarantee for a different organisation's
machines. Calibrate on benign snapshots from the environment where the detector
will run.

## Install and test

```
pip install -e .[dev]
pytest
```

Seven tests, including a simulation that checks the false-alarm guarantee over
200 calibration draws.

## License

MIT. See [LICENSE](LICENSE).

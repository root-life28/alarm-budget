| Model | Alarm rule | False alarms / 1,000 benign (mean, worst) | Held-out detection (mean) | Worst family |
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

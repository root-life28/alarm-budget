"""False-alarm budgets under family hold-out on CIC-MalMem-2022.

For each of the 15 malware families: train without that family, set the alarm
threshold from benign calibration scores only, then measure (a) false alarms on
benign test samples and (b) detection of the family the model never saw.

Usage:  python scripts/run_malmem.py --data data/MalMem2022.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alarmbudget import BudgetThreshold, false_alarm_upper_bound, fit_calibrator, reliability_table
from alarmbudget.data import feature_columns, load_malmem

BUDGETS = (1, 5, 10)


def models(seed):
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/MalMem2022.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_malmem(args.data)
    X = df[feature_columns(df)].to_numpy(dtype=float)
    y, fam = df["label"].to_numpy(), df["family"].to_numpy()

    benign = np.flatnonzero(y == 0)
    b_train, b_rest = train_test_split(benign, test_size=0.4, random_state=args.seed)
    b_cal, b_test = train_test_split(b_rest, test_size=0.5, random_state=args.seed)

    runs = []
    for held in sorted(set(fam[y == 1])):
        seen = np.flatnonzero((y == 1) & (fam != held))
        m_train, m_cal = train_test_split(seen, test_size=0.2, random_state=args.seed, stratify=fam[seen])
        m_test = np.flatnonzero(fam == held)
        tr = np.r_[b_train, m_train]
        for name, model in models(args.seed).items():
            model.fit(X[tr], y[tr])
            score = lambda idx: model.predict_proba(X[idx])[:, 1]
            s_bcal, s_btest, s_mcal, s_mtest = score(b_cal), score(b_test), score(m_cal), score(m_test)

            rules = {"fixed 0.5": (s_btest >= 0.5, s_mtest >= 0.5, 0.5)}
            for b in BUDGETS:
                bt = BudgetThreshold(b).fit(s_bcal)
                rules[f"budget {b}/1000"] = (bt.alarm(s_btest), bt.alarm(s_mtest), bt.threshold_)

            y_test = np.r_[np.zeros(len(b_test)), np.ones(len(m_test))]
            raw = np.r_[s_btest, s_mtest]
            cal = fit_calibrator(np.r_[s_bcal, s_mcal], np.r_[np.zeros(len(b_cal)), np.ones(len(m_cal))], "isotonic")
            run = {"held_out_family": held, "model": name, "n_held_out": int(len(m_test)),
                   "ece_raw": reliability_table(y_test, raw)["ece"],
                   "ece_isotonic": reliability_table(y_test, cal(raw))["ece"], "rules": {}}
            for rule, (fa, det, thr) in rules.items():
                run["rules"][rule] = {"threshold": float(thr), "false_alarms": int(fa.sum()),
                                      "fp_per_1000": float(1000 * fa.mean()),
                                      "fp_per_1000_upper95": false_alarm_upper_bound(int(fa.sum()), len(fa)),
                                      "detection_rate": float(det.mean())}
            runs.append(run)
            print(held, name, {k: (round(v["fp_per_1000"], 2), round(v["detection_rate"], 4)) for k, v in run["rules"].items()}, flush=True)

    summary = {}
    for name in models(args.seed):
        mine = [r for r in runs if r["model"] == name]
        summary[name] = {"mean_ece_raw": float(np.mean([r["ece_raw"] for r in mine])),
                         "mean_ece_isotonic": float(np.mean([r["ece_isotonic"] for r in mine])), "rules": {}}
        for rule in mine[0]["rules"]:
            fp = [r["rules"][rule]["fp_per_1000"] for r in mine]
            det = [r["rules"][rule]["detection_rate"] for r in mine]
            summary[name]["rules"][rule] = {"mean_fp_per_1000": float(np.mean(fp)), "max_fp_per_1000": float(np.max(fp)),
                                            "mean_detection": float(np.mean(det)), "min_detection": float(np.min(det)),
                                            "worst_family": mine[int(np.argmin(det))]["held_out_family"]}
    result = {"dataset": {"benign_train": len(b_train), "benign_calibration": len(b_cal), "benign_test": len(b_test)},
              "summary": summary, "runs": runs}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2))

    lines = ["| Model | Alarm rule | False alarms / 1,000 benign (mean, worst) | Held-out detection (mean) | Worst family |",
             "|---|---|---|---|---|"]
    for name, s in summary.items():
        for rule, v in s["rules"].items():
            lines.append(f"| {name} | {rule} | {v['mean_fp_per_1000']:.2f}, {v['max_fp_per_1000']:.2f} | "
                         f"{v['mean_detection']:.4f} | {v['worst_family']} ({v['min_detection']:.4f}) |")
    lines += ["", "| Model | ECE, raw probabilities | ECE, after isotonic calibration |", "|---|---|---|"]
    lines += [f"| {n} | {s['mean_ece_raw']:.4f} | {s['mean_ece_isotonic']:.4f} |" for n, s in summary.items()]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

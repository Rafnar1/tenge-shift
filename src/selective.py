"""Selective prediction: abstain when calibrated confidence < threshold tau.

  python -m src.selective --runs finetune_resnet18_s0 ...

Confidence = max softmax(z / T), T from runs/<id>/temperature.json (fitted on val).
tau is chosen on VALIDATION: the lowest tau whose accepted-set accuracy >= target,
i.e. the largest coverage that still meets the target. The same tau is then applied
to the phone set unchanged; that is where we see whether it transfers under shift.

Outputs: runs/<id>/selective.json, results/selective.csv,
         results/figures/coverage_<id>.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import base_parser, load_config, load_json, macro_f1, save_json, softmax


def coverage_curve(conf: np.ndarray, correct: np.ndarray):
    """Sort by confidence desc; point i = accept the i+1 most confident samples."""
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order].astype(float)
    n = len(c)
    coverage = np.arange(1, n + 1) / n
    accuracy = np.cumsum(ok) / np.arange(1, n + 1)
    return coverage, accuracy, c  # c[i] = threshold that accepts exactly the first i+1


def at_threshold(conf, correct, tau):
    acc_mask = conf >= tau
    cov = float(acc_mask.mean())
    acc = float(correct[acc_mask].mean()) if acc_mask.any() else float("nan")
    return cov, acc


def choose_tau(conf, correct, target):
    cov, acc, thr = coverage_curve(conf, correct)
    ok = np.where(acc >= target)[0]
    if len(ok) == 0:
        return 1.0 + 1e-9  # no threshold meets the target: abstain on everything
    i = ok.max()           # largest coverage meeting the target
    return float(thr[i])


def main():
    p = base_parser(__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    k = len(cfg["classes"])
    target = cfg["selective"]["target_accuracy"]
    res_dir = Path(cfg["paths"]["results"])
    (res_dir / "figures").mkdir(parents=True, exist_ok=True)

    rows = []
    for rid in a.runs:
        run_dir = Path(cfg["paths"]["runs"]) / rid
        T = load_json(run_dir / "temperature.json")["temperature"]
        sets = {"val": np.load(run_dir / "val_logits.npz", allow_pickle=True)}
        if (run_dir / "test_logits.npz").exists():
            sets["phone"] = np.load(run_dir / "test_logits.npz", allow_pickle=True)

        v = sets["val"]
        pv = softmax(v["logits"], T)
        tau = choose_tau(pv.max(1), pv.argmax(1) == v["labels"], target)
        save_json({"tau": tau, "target_accuracy": target, "chosen_on": "val", "temperature": T},
                  run_dir / "selective.json")

        fig, ax = plt.subplots(figsize=(5.5, 4))
        for name, d in sets.items():
            prob = softmax(d["logits"], T)
            conf, pred = prob.max(1), prob.argmax(1)
            correct = pred == d["labels"]
            cov, acc, _ = coverage_curve(conf, correct)
            line, = ax.plot(cov, acc, label=name)
            c_tau, a_tau = at_threshold(conf, correct, tau)
            ax.scatter([c_tau], [a_tau], color=line.get_color(), zorder=3)
            m = conf >= tau
            rows.append({"run_id": rid, "set": name, "tau": tau, "coverage": c_tau,
                         "selective_acc": a_tau, "full_acc": float(correct.mean()),
                         "selective_macro_f1": macro_f1(d["labels"][m], pred[m], k) if m.any() else np.nan,
                         "aurc": float(np.mean(1 - acc))})  # area under risk-coverage curve
        ax.axhline(target, ls="--", color="grey", lw=1, label=f"target {target:.2f}")
        ax.set(xlabel="coverage (share of photos answered)", ylabel="accuracy on answered",
               title=f"{rid}\nτ = {tau:.3f} chosen on val", ylim=(0, 1.02), xlim=(0, 1))
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(res_dir / "figures" / f"coverage_{rid}.png", dpi=130)
        plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "selective.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

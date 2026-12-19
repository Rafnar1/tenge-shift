"""Temperature scaling + ECE + reliability diagrams.

  python -m src.calibrate --runs finetune_resnet18_s0 scratch_resnet18_s0 ...

T is fitted on VALIDATION logits only (minimise NLL of softmax(z / T)).
Run it before predict_test to freeze T; run it again after predict_test to also
report ECE on the phone set (T is re-fitted on val -> identical value).

ECE = sum_b |B_b|/n * |acc(B_b) - conf(B_b)| over equal-width confidence bins.
Outputs: runs/<id>/temperature.json, results/calibration.csv,
         results/figures/reliability_<id>.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.common import base_parser, load_config, save_json, softmax


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # T = exp(log_t) > 0
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def nll(prob, labels):
    return float(-np.log(np.clip(prob[np.arange(len(labels)), labels], 1e-12, 1)).mean())


def ece_bins(prob: np.ndarray, labels: np.ndarray, n_bins: int):
    conf = prob.max(1)
    correct = (prob.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            rows.append((edges[b], edges[b + 1], 0, np.nan, np.nan))
            continue
        acc, cf = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - cf)
        rows.append((edges[b], edges[b + 1], int(m.sum()), acc, cf))
    return float(ece), rows


def plot_reliability(ax, rows, title, ece):
    lo = np.array([r[0] for r in rows])
    width = rows[0][1] - rows[0][0]
    acc = np.array([r[3] for r in rows], dtype=float)
    conf = np.array([r[4] for r in rows], dtype=float)
    ok = ~np.isnan(acc)
    ax.bar(lo[ok], acc[ok], width=width, align="edge", color="#4C78A8", edgecolor="white",
           label="accuracy")
    ax.scatter(lo[ok] + width / 2, conf[ok], color="#E45756", s=14, zorder=3,
               label="mean confidence in bin")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="accuracy",
           title=f"{title}\nECE = {ece:.3f}")
    ax.legend(loc="upper left", fontsize=7, frameon=False)


def main():
    p = base_parser(__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    nb = cfg["calibration"]["n_bins"]
    res_dir = Path(cfg["paths"]["results"])
    (res_dir / "figures").mkdir(parents=True, exist_ok=True)

    out = []
    for rid in a.runs:
        run_dir = Path(cfg["paths"]["runs"]) / rid
        v = np.load(run_dir / "val_logits.npz", allow_pickle=True)
        T = fit_temperature(v["logits"], v["labels"])
        save_json({"temperature": T, "fitted_on": "val", "n_val": int(len(v["labels"]))},
                  run_dir / "temperature.json")

        sets = {"val": v}
        tpath = run_dir / "test_logits.npz"
        if tpath.exists():
            sets["phone"] = np.load(tpath, allow_pickle=True)

        fig, axes = plt.subplots(len(sets), 2, figsize=(8, 4 * len(sets)), squeeze=False)
        for r, (name, d) in enumerate(sets.items()):
            for c, (label, temp) in enumerate([("before TS", 1.0), (f"after TS (T={T:.2f})", T)]):
                prob = softmax(d["logits"], temp)
                ece, rows = ece_bins(prob, d["labels"], nb)
                plot_reliability(axes[r, c], rows, f"{rid} | {name} | {label}", ece)
                out.append({"run_id": rid, "set": name, "scaled": temp != 1.0, "T": T,
                            "ece": ece, "nll": nll(prob, d["labels"]),
                            "acc": float((prob.argmax(1) == d["labels"]).mean()),
                            "mean_conf": float(prob.max(1).mean())})
        fig.tight_layout()
        fig.savefig(res_dir / "figures" / f"reliability_{rid}.png", dpi=130)
        plt.close(fig)
        print(f"{rid}: T = {T:.3f}")

    df = pd.DataFrame(out)
    df.to_csv(res_dir / "calibration.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

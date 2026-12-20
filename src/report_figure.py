"""Figure for the report: three panels made only from saved results (no model is run).

  python -m src.report_figure     -> results/figures/report_figure.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import load_config, load_json, softmax
from src.selective import coverage_curve

INK, GREY = "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def panel_drop(ax):
    """Validation -> phone macro-F1, one thin line per seed, thick line = mean."""
    df = pd.read_csv("results/main_results_per_seed.csv")
    for model, color in [("finetune", BLUE), ("scratch", ORANGE)]:
        t = df[df.model == model].pivot(index="seed", columns="set", values="macro_f1")
        for _, r in t.iterrows():
            ax.plot([0, 1], [r["val"], r["phone"]], color=color, lw=0.8, alpha=0.45)
        m = t.mean()
        ax.plot([0, 1], [m["val"], m["phone"]], color=color, lw=2, marker="o", ms=6, label=model)
        ax.text(1.06, m["phone"], f"{m['phone']:.2f}", va="center", color=INK)
        ax.text(-0.06, m["val"], f"{m['val']:.2f}", va="center", ha="right", color=INK)
    ax.set_xticks([0, 1], ["validation", "my phone"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("macro-F1")
    ax.set_title("(a) Both models drop")
    ax.legend(frameon=False, loc="lower left")


def panel_coverage(ax, cfg):
    """Accuracy on answered phone photos; dot = threshold chosen on validation."""
    for seed, color in zip(cfg["seeds"], [BLUE, ORANGE, AQUA]):
        run = Path(cfg["paths"]["runs"]) / f"finetune_resnet18_s{seed}"
        d = np.load(run / "test_logits.npz", allow_pickle=True)
        prob = softmax(d["logits"], load_json(run / "temperature.json")["temperature"])
        conf, ok = prob.max(1), prob.argmax(1) == d["labels"]
        cov, acc, _ = coverage_curve(conf, ok)
        answered = conf >= load_json(run / "selective.json")["tau"]
        ax.plot(cov, acc, color=color, lw=1.6, label=f"seed {seed}")
        ax.plot(answered.mean(), ok[answered].mean(), "o", color=color, ms=8, mec="white", mew=1.5)
    ax.axhline(0.95, color=GREY, lw=1, ls="--")
    ax.text(0.99, 0.965, "target 0.95", ha="right", color=GREY)
    ax.set_xlabel("share of phone photos answered")
    ax.set_ylabel("accuracy on answered")
    ax.set_title("(b) Abstaining misses the target")
    ax.legend(frameon=False, loc="lower left")


def panel_confusion(ax, cfg):
    """Finetune on phone photos, share of each true class, 3 seeds together."""
    cls = cfg["classes"]
    p = pd.concat([pd.read_csv(f"{cfg['paths']['runs']}/finetune_resnet18_s{s}/test_predictions.csv",
                               dtype=str) for s in cfg["seeds"]])
    cm = pd.crosstab(p["class"], p["pred"], normalize="index").reindex(
        index=cls, columns=cls, fill_value=0).to_numpy() * 100
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(cls)):
        for j in range(len(cls)):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                    color="white" if cm[i, j] > 55 else INK)
    ax.set_xticks(range(len(cls)), cls, rotation=45)
    ax.set_yticks(range(len(cls)), cls)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("(c) Finetune on phone, % of true class")


def main():
    cfg = load_config("configs/default.yaml", [])
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": GREY,
                         "font.family": "Arial"})
    fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.3), width_ratios=[0.85, 1.15, 1])
    panel_drop(ax[0])
    panel_coverage(ax[1], cfg)
    for a in ax[:2]:
        a.set_ylim(0, 1.05)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    panel_confusion(ax[2], cfg)
    fig.tight_layout()
    fig.savefig("results/figures/report_figure.png", dpi=220)


if __name__ == "__main__":
    main()

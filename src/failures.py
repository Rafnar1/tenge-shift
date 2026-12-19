"""Failure gallery on the phone set, grouped by cause.

Step 1 (export):  python -m src.failures export --run finetune_resnet18_s0
    -> results/errors_<run>.csv: every misclassified photo with true/pred, calibrated
       confidence, whether selective prediction would have abstained, and the photo's
       conditions from test_meta.csv. Column `cause` is EMPTY: you fill it by looking
       at each photo. Allowed causes: light, angle, background, look_alike, label_error, other.
       `cause_hint` is only a suggestion from the metadata; do not copy it blindly.

Step 2 (render):  python -m src.failures render --run finetune_resnet18_s0
    -> results/figures/failure_gallery_<run>.png, one row per cause.

A label_error is reported, never fixed: the test set is frozen.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import base_parser, load_config, load_json, open_rgb, softmax

CAUSES = ["light", "angle", "background", "look_alike", "label_error", "other"]


def hint(row) -> str:
    h = []
    if str(row.get("light", "")) in {"dim", "flash", "backlit", "warm_lamp"}:
        h.append("light")
    if str(row.get("angle", "")) in {"steep", "tilted"}:
        h.append("angle")
    if str(row.get("background", "")) in {"cluttered", "textured", "patterned"}:
        h.append("background")
    return "|".join(h)


def export(cfg, rid):
    run_dir = Path(cfg["paths"]["runs"]) / rid
    d = np.load(run_dir / "test_logits.npz", allow_pickle=True)
    T = load_json(run_dir / "temperature.json")["temperature"]
    tau = load_json(run_dir / "selective.json")["tau"]
    prob = softmax(d["logits"], T)
    pred, conf = prob.argmax(1), prob.max(1)
    cls = cfg["classes"]
    df = pd.DataFrame({"path": d["paths"], "file": [Path(x).name for x in d["paths"]],
                       "true": [cls[i] for i in d["labels"]], "pred": [cls[i] for i in pred],
                       "confidence": conf, "abstained": conf < tau})
    df = df[df["true"] != df["pred"]].copy()
    meta_path = Path(cfg["paths"]["test_meta"])
    if meta_path.exists():
        df = df.merge(pd.read_csv(meta_path, dtype=str).drop(columns=["class"], errors="ignore"),
                      on="file", how="left")
    df["cause_hint"] = df.apply(hint, axis=1)
    df["cause"] = ""
    out = Path(cfg["paths"]["results"]) / f"errors_{rid}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():  # keep causes you already filled in
        old = pd.read_csv(out, dtype=str)[["file", "cause"]].dropna()
        df = df.drop(columns="cause").merge(old, on="file", how="left")
    df.sort_values("confidence", ascending=False).to_csv(out, index=False)
    print(f"{len(df)} errors -> {out}. Fill the `cause` column, then run `render`.")
    if len(df) < 12:
        print("Fewer than 12 errors: add errors of the scratch model or other seeds "
              "(export them too and render with --run for each).")


def render(cfg, rid, per_row):
    path = Path(cfg["paths"]["results"]) / f"errors_{rid}.csv"
    df = pd.read_csv(path, dtype={"true": str, "pred": str, "cause": str})
    df["cause"] = df["cause"].fillna("").str.strip()
    bad = sorted(set(df["cause"]) - set(CAUSES) - {""})
    if bad:
        raise SystemExit(f"unknown causes {bad}; allowed: {CAUSES}")
    if (df["cause"] == "").any():
        print(f"warning: {(df['cause'] == '').sum()} errors without a cause are left out")
    df = df[df["cause"] != ""]
    groups = [(c, df[df["cause"] == c].head(per_row)) for c in CAUSES if (df["cause"] == c).any()]
    if not groups:
        raise SystemExit("no causes filled in yet")
    fig, axes = plt.subplots(len(groups), per_row, figsize=(2.4 * per_row, 2.6 * len(groups)), squeeze=False)
    for r, (cause, g) in enumerate(groups):
        n_total = int((df["cause"] == cause).sum())
        for c in range(per_row):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(g):
                row = g.iloc[c]
                img = open_rgb(row["path"])
                img.thumbnail((400, 400))
                ax.imshow(img)
                flag = " (abstain)" if str(row["abstained"]) == "True" else ""
                ax.set_title(f"true {row['true']} → {row['pred']}\np={float(row['confidence']):.2f}{flag}",
                             fontsize=8)
        axes[r, 0].text(-0.08, 0.5, f"{cause}\n(n={n_total})", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=10, fontweight="bold")
    fig.suptitle(f"Failure gallery — {rid} — phone test set", y=1.0)
    fig.tight_layout()
    out = Path(cfg["paths"]["results"]) / "figures" / f"failure_gallery_{rid}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")
    print(df["cause"].value_counts().to_string())


def main():
    p = base_parser(__doc__)
    p.add_argument("action", choices=["export", "render"])
    p.add_argument("--run", required=True)
    p.add_argument("--per-row", type=int, default=6)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    export(cfg, a.run) if a.action == "export" else render(cfg, a.run, a.per_row)


if __name__ == "__main__":
    main()

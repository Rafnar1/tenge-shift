"""Main comparison + confidence intervals + per-class / per-condition breakdowns.

  python -m src.analyze

Uses runs <model>_<arch>_s<seed> for every seed in the config (no tags).

1. Per run: val and phone macro-F1 / accuracy.  Per model: mean ± std over seeds.
2. Main comparison (finetune - scratch) on the phone set, paired bootstrap:
   each iteration draws n phone photos with replacement (same indices for both models),
   computes macro-F1 of every seed's predictions, averages over seeds, takes the
   difference. 95% CI = 2.5 / 97.5 percentiles. Also per-seed paired CIs.
3. Domain drop per model = val macro-F1 - phone macro-F1, one 95% CI:
   each iteration resamples the val set and the phone set INDEPENDENTLY.
   Photos of one scene are near-copies, so 2 and 3 are repeated with a SCENE bootstrap:
   whole scenes (test_meta.csv, column `scene`) are drawn instead of single photos.
4. Per-class F1, confusion matrix, and accuracy by light / angle / background / side / series.

Outputs: results/main_results.csv, results/bootstrap.csv, results/per_condition.csv,
         results/summary.md, results/figures/confusion_<model>.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import base_parser, confusion, load_config, macro_f1, run_id


def load_preds(run_dir: Path, split: str):
    d = np.load(run_dir / f"{split}_logits.npz", allow_pickle=True)
    return d["logits"].argmax(1), d["labels"], d["paths"]


def mean_f1(y, preds, idx, k):
    return float(np.mean([macro_f1(y[idx], p[idx], k) for p in preds]))


def load_scenes(meta_path, phone_paths):
    """List of photo-index arrays, one per scene; None if the column is missing or incomplete."""
    if not Path(meta_path).exists():
        return None
    meta = pd.read_csv(meta_path, dtype=str)
    if "scene" not in meta:
        return None
    scene = pd.Series([Path(x).name for x in phone_paths]).map(meta.set_index("file")["scene"])
    if scene.isna().any():
        print("warning: photos without a scene, scene bootstrap skipped")
        return None
    return [np.array(ix) for ix in scene.groupby(scene).groups.values()]


def pct_ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
    p = base_parser(__doc__)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    k, seeds = len(cfg["classes"]), cfg["seeds"]
    B, rng = cfg["bootstrap"]["n_iter"], np.random.default_rng(cfg["bootstrap"]["seed"])
    runs_dir, res = Path(cfg["paths"]["runs"]), Path(cfg["paths"]["results"])
    (res / "figures").mkdir(parents=True, exist_ok=True)

    preds = {"val": {}, "phone": {}}
    y = {}
    paths = {}
    rows = []
    for m in ["scratch", "finetune"]:
        for split, key in [("val", "val"), ("test", "phone")]:
            ps = []
            for s in seeds:
                pr, yy, pp = load_preds(runs_dir / run_id(m, cfg, s), split)
                if key in y:
                    assert np.array_equal(y[key], yy), "label order differs between runs"
                y[key], paths[key] = yy, pp
                ps.append(pr)
                rows.append({"model": m, "seed": s, "set": key, "macro_f1": macro_f1(yy, pr, k),
                             "acc": float((pr == yy).mean()), "n": len(yy)})
            preds[key][m] = ps
    per_run = pd.DataFrame(rows)
    summary = (per_run.groupby(["model", "set"])
               .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    acc_mean=("acc", "mean"), acc_std=("acc", "std"), n=("n", "first"))
               .reset_index())
    per_run.to_csv(res / "main_results_per_seed.csv", index=False)
    summary.to_csv(res / "main_results.csv", index=False)

    # ---- 2. paired bootstrap on phone set
    n_ph, n_va = len(y["phone"]), len(y["val"])
    boot = {"diff_phone": [], "drop_scratch": [], "drop_finetune": []}
    per_seed_diff = {s: [] for s in seeds}
    yp, yv = y["phone"], y["val"]
    for _ in range(B):
        ip = rng.integers(0, n_ph, n_ph)
        iv = rng.integers(0, n_va, n_va)
        f_ph = {m: [macro_f1(yp[ip], pr[ip], k) for pr in preds["phone"][m]] for m in preds["phone"]}
        f_va = {m: [macro_f1(yv[iv], pr[iv], k) for pr in preds["val"][m]] for m in preds["val"]}
        boot["diff_phone"].append(np.mean(f_ph["finetune"]) - np.mean(f_ph["scratch"]))
        for m in ["scratch", "finetune"]:
            boot[f"drop_{m}"].append(np.mean(f_va[m]) - np.mean(f_ph[m]))
        for j, s in enumerate(seeds):
            per_seed_diff[s].append(f_ph["finetune"][j] - f_ph["scratch"][j])

    # same quantities, but resampling whole scenes of the phone set
    scenes = load_scenes(cfg["paths"]["test_meta"], paths["phone"])
    boot_sc = {key: [] for key in boot}
    for _ in range(B if scenes else 0):
        ip = np.concatenate([scenes[i] for i in rng.integers(0, len(scenes), len(scenes))])
        iv = rng.integers(0, n_va, n_va)
        ph = {m: mean_f1(yp, preds["phone"][m], ip, k) for m in preds["phone"]}
        boot_sc["diff_phone"].append(ph["finetune"] - ph["scratch"])
        for m in ph:
            boot_sc[f"drop_{m}"].append(mean_f1(yv, preds["val"][m], iv, k) - ph[m])

    all_ph, all_va = np.arange(n_ph), np.arange(n_va)
    point = {
        "diff_phone": mean_f1(yp, preds["phone"]["finetune"], all_ph, k)
        - mean_f1(yp, preds["phone"]["scratch"], all_ph, k),
        **{f"drop_{m}": mean_f1(yv, preds["val"][m], all_va, k) - mean_f1(yp, preds["phone"][m], all_ph, k)
           for m in ["scratch", "finetune"]},
    }
    # H2: does scratch lose more than finetune? (same bootstrap draws as above, no new sampling)
    point["drop_gap"] = point["drop_scratch"] - point["drop_finetune"]
    for b in (boot, boot_sc):
        b["drop_gap"] = [s - f for s, f in zip(b["drop_scratch"], b["drop_finetune"])]
    bt_rows = []
    labels = {"diff_phone": "phone macro-F1: finetune - scratch (paired, mean over seeds)",
              "drop_scratch": "domain drop scratch: val - phone macro-F1",
              "drop_finetune": "domain drop finetune: val - phone macro-F1",
              "drop_gap": "domain drop: scratch - finetune (H2)"}
    for key, vals in boot.items():
        lo, hi = pct_ci(vals)
        bt_rows.append({"quantity": labels[key], "estimate": point[key], "ci_low": lo, "ci_high": hi,
                        "p_le_0": float(np.mean(np.array(vals) <= 0)), "n_iter": B})
    for key, vals in boot_sc.items():
        if vals:
            lo, hi = pct_ci(vals)
            bt_rows.append({"quantity": f"{labels[key]} [scene bootstrap, {len(scenes)} scenes]",
                            "estimate": point[key], "ci_low": lo, "ci_high": hi,
                            "p_le_0": float(np.mean(np.array(vals) <= 0)), "n_iter": B})
    for s in seeds:
        j = seeds.index(s)
        est = macro_f1(yp, preds["phone"]["finetune"][j], k) - macro_f1(yp, preds["phone"]["scratch"][j], k)
        lo, hi = pct_ci(per_seed_diff[s])
        bt_rows.append({"quantity": f"phone macro-F1 diff, seed {s} only", "estimate": est,
                        "ci_low": lo, "ci_high": hi, "p_le_0": float(np.mean(np.array(per_seed_diff[s]) <= 0)),
                        "n_iter": B})
    bt = pd.DataFrame(bt_rows)
    bt.to_csv(res / "bootstrap.csv", index=False)

    # ---- 4. per-class, confusion, per-condition (phone set)
    cls = cfg["classes"]
    pc_rows = []
    for m in ["scratch", "finetune"]:
        cms = [confusion(yp, pr, k) for pr in preds["phone"][m]]
        cm = np.sum(cms, 0)
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set(xticks=range(k), yticks=range(k), xticklabels=cls, yticklabels=cls,
               xlabel="predicted", ylabel="true", title=f"{m}: phone set, summed over {len(seeds)} seeds")
        fig.tight_layout()
        fig.savefig(res / "figures" / f"confusion_{m}.png", dpi=130)
        plt.close(fig)
        for i, c in enumerate(cls):
            f1s = []
            for cmi in cms:
                tp, fp, fn = cmi[i, i], cmi[:, i].sum() - cmi[i, i], cmi[i, :].sum() - cmi[i, i]
                f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
            pc_rows.append({"model": m, "factor": "class", "value": c, "n": int((yp == i).sum()),
                            "metric": "f1", "mean": float(np.mean(f1s)), "std": float(np.std(f1s))})

    meta_path = Path(cfg["paths"]["test_meta"])
    if meta_path.exists():
        meta = pd.read_csv(meta_path, dtype=str)
        files = pd.Series([Path(x).name for x in paths["phone"]])
        meta = files.to_frame("file").merge(meta, on="file", how="left")
        for factor in ["light", "angle", "background", "side", "series", "occlusion"]:
            if factor not in meta or meta[factor].isna().all():
                continue
            for val, idx in meta.groupby(factor).groups.items():
                idx = np.array(list(idx))
                for m in ["scratch", "finetune"]:
                    accs = [float((pr[idx] == yp[idx]).mean()) for pr in preds["phone"][m]]
                    pc_rows.append({"model": m, "factor": factor, "value": val, "n": len(idx),
                                    "metric": "acc", "mean": float(np.mean(accs)), "std": float(np.std(accs))})
    pc = pd.DataFrame(pc_rows)
    pc.to_csv(res / "per_condition.csv", index=False)

    # ---- summary.md
    f = lambda x: f"{x:.3f}"
    md = ["# Results summary", "",
          f"Seeds: {seeds}. Bootstrap: {B} iterations, percentile 95% CI.", "",
          "## Macro-F1 / accuracy (mean ± std over seeds)", "",
          "| model | set | macro-F1 | accuracy | n |", "|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        md.append(f"| {r.model} | {r.set} | {f(r.macro_f1_mean)} ± {f(r.macro_f1_std)} | "
                  f"{f(r.acc_mean)} ± {f(r.acc_std)} | {r.n} |")
    md += ["", "## Confidence intervals", "", "| quantity | estimate | 95% CI | P(≤0) |", "|---|---|---|---|"]
    for _, r in bt.iterrows():
        md.append(f"| {r.quantity} | {f(r.estimate)} | [{f(r.ci_low)}, {f(r.ci_high)}] | {f(r.p_le_0)} |")
    md += ["", "## Phone accuracy by condition (finetune)", "", "| factor | value | n | acc |", "|---|---|---|---|"]
    for _, r in pc[(pc.model == "finetune") & (pc.metric == "acc")].iterrows():
        md.append(f"| {r.factor} | {r.value} | {r.n} | {f(r['mean'])} ± {f(r['std'])} |")
    (res / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

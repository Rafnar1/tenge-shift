"""Second experiment vs main experiment on the phone photos (exploratory, test already seen).

  python -m src.compare_aug

Paired bootstrap over photos and over scenes: macro-F1 (mean over seeds) with
augmentation v2 minus v1. Reads saved predictions only. Output: results_aug2/aug_comparison.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analyze import load_preds, load_scenes, mean_f1, pct_ci
from src.common import base_parser, load_config, run_id


def main():
    a = base_parser(__doc__).parse_args()
    v1, v2 = load_config(a.config), load_config("configs/aug2.yaml")
    k, rng, rows = len(v1["classes"]), np.random.default_rng(v1["bootstrap"]["seed"]), []
    for m in ["scratch", "finetune"]:
        preds = {}
        for name, cfg in [("v1", v1), ("v2", v2)]:
            loaded = [load_preds(Path(cfg["paths"]["runs"]) / run_id(m, cfg, s), "test") for s in cfg["seeds"]]
            preds[name], y, paths = [x[0] for x in loaded], loaded[0][1], loaded[0][2]
        photos = [np.array([i]) for i in range(len(y))]
        f1 = {n: mean_f1(y, p, np.arange(len(y)), k) for n, p in preds.items()}
        for unit, groups in [("photo", photos), ("scene", load_scenes(v1["paths"]["test_meta"], paths))]:
            diff = []
            for _ in range(v1["bootstrap"]["n_iter"]):
                idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                diff.append(mean_f1(y, preds["v2"], idx, k) - mean_f1(y, preds["v1"], idx, k))
            lo, hi = pct_ci(diff)
            rows.append({"model": m, "resampling": unit, "f1_v1": f1["v1"], "f1_v2": f1["v2"],
                         "diff": f1["v2"] - f1["v1"], "ci_low": lo, "ci_high": hi})
    df = pd.DataFrame(rows)
    df.to_csv(Path(v2["paths"]["results"]) / "aug_comparison.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Run the frozen phone test set through trained models. Do this ONCE, at the end.

  python -m src.predict_test --runs finetune_resnet18_s0 finetune_resnet18_s1 ... --final

Without --final the script refuses: it is a reminder that every model, threshold and
hyperparameter must already be chosen on validation data. Each call is recorded in
experiments/test_access.csv (time, commit, runs) so the protocol is auditable.

Writes runs/<id>/test_logits.npz and runs/<id>/test_predictions.csv (one row per photo).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.common import (ImageTable, append_csv, base_parser, build_transforms, get_device,
                        git_commit, load_config, load_run_model, load_split, now_iso,
                        predict_logits, softmax)


def main():
    p = base_parser(__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    if not a.final:
        raise SystemExit("Refusing: add --final once all choices are frozen on validation data.")
    cfg = load_config(a.config, a.set)
    device = get_device()
    te = load_split(cfg, "test")
    loader = DataLoader(ImageTable(te, build_transforms(cfg["image_size"], train=False)),
                        batch_size=cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"])
    append_csv(cfg["paths"]["test_access_log"], {"timestamp": now_iso(), "git_commit": git_commit(),
                                                 "runs": " ".join(a.runs), "n_test": len(te)})
    for rid in a.runs:
        run_dir = Path(cfg["paths"]["runs"]) / rid
        model, meta = load_run_model(run_dir, device)
        logits, ys = predict_logits(model, loader, device)
        np.savez(run_dir / "test_logits.npz", logits=logits, labels=ys, paths=np.array(te["path"]))
        prob = softmax(logits)
        out = te[["path", "file", "class"]].copy()
        out["pred"] = [meta["classes"][i] for i in prob.argmax(1)]
        out["conf_uncalibrated"] = prob.max(1)
        for i, c in enumerate(meta["classes"]):
            out[f"logit_{c}"] = logits[:, i]
        out.to_csv(run_dir / "test_predictions.csv", index=False)
        acc = (out["pred"] == out["class"]).mean()
        print(f"{rid}: test acc {acc:.4f} on {len(out)} photos")


if __name__ == "__main__":
    main()

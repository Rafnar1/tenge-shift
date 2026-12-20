"""Train one model with one seed. Model selection = best val macro-F1 (early stopping).

  python -m src.train --model scratch  --seed 0
  python -m src.train --model finetune --seed 0
  python -m src.train --model finetune --seed 0 --tag lr1e-4 --set models.finetune.lr=1e-4

Every run, including crashed ones, is appended to experiments/log.csv.
Outputs in runs/<run_id>/: best.pt, run.json, env.json, history.csv, val_logits.npz
The test set is NOT touched here (see src.predict_test).
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.common import (ImageTable, append_csv, base_parser, build_model, build_transforms,
                        env_info, get_device, git_commit, load_config, load_split, macro_f1,
                        now_iso, predict_logits, run_id, save_json, seed_worker, set_seed)


def make_loaders(cfg, seed):
    tr_df, va_df = load_split(cfg, "train"), load_split(cfg, "val")
    T = cfg["train"]
    g = torch.Generator().manual_seed(seed)
    keep = T["num_workers"] > 0  # do not restart the loader processes every epoch (slow on Windows)
    tr_ds = ImageTable(tr_df, build_transforms(cfg["image_size"], train=True, augment=T.get("augment", "v1")))
    va_ds = ImageTable(va_df, build_transforms(cfg["image_size"], train=False))
    if T["balanced_sampler"]:
        # every class is drawn equally often, and inside a class every design (old / new) too
        n_images = tr_df.groupby(["label", "design"])["path"].transform("count")
        n_designs = tr_df.groupby("label")["design"].transform("nunique")
        w = (1.0 / (n_images * n_designs)).to_numpy()
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(tr_df),
                                        replacement=True, generator=g)
        tr = DataLoader(tr_ds, T["batch_size"], sampler=sampler, num_workers=T["num_workers"],
                        worker_init_fn=seed_worker, generator=g, drop_last=True, persistent_workers=keep)
    else:
        tr = DataLoader(tr_ds, T["batch_size"], shuffle=True, num_workers=T["num_workers"],
                        worker_init_fn=seed_worker, generator=g, drop_last=True, persistent_workers=keep)
    va = DataLoader(va_ds, T["batch_size"], shuffle=False, num_workers=T["num_workers"],
                    persistent_workers=keep)
    return tr, va, tr_df, va_df


def train(cfg, model_key, seed, run_dir: Path):
    set_seed(seed)
    device = get_device()
    M, T = cfg["models"][model_key], cfg["train"]
    k = len(cfg["classes"])
    tr, va, tr_df, va_df = make_loaders(cfg, seed)

    model = build_model(M["arch"], k, M["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=M["lr"], weight_decay=M["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T["epochs"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=T["label_smoothing"])
    use_amp = T["amp"] and device.type == "cuda"

    best, best_epoch, bad, hist = -1.0, -1, 0, []
    for epoch in range(T["epochs"]):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(y)
            n += len(y)
        sched.step()
        logits, ys = predict_logits(model, va, device)
        pred = logits.argmax(1)
        f1 = macro_f1(ys, pred, k)
        acc = float((pred == ys).mean())
        hist.append({"epoch": epoch, "train_loss": run_loss / max(n, 1), "val_macro_f1": f1,
                     "val_acc": acc, "lr": sched.get_last_lr()[0], "sec": time.time() - t0})
        print(f"[{run_dir.name}] ep {epoch:02d} loss {hist[-1]['train_loss']:.3f} "
              f"val F1 {f1:.4f} acc {acc:.4f}")
        if f1 > best:
            best, best_epoch, bad = f1, epoch, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
            if bad >= T["patience"]:
                print(f"early stop at epoch {epoch}")
                break
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)

    # final val logits from the selected checkpoint (val is allowed for all later choices)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    logits, ys = predict_logits(model, va, device)
    np.savez(run_dir / "val_logits.npz", logits=logits, labels=ys, paths=np.array(va_df["path"]))
    pred = logits.argmax(1)
    return {"best_epoch": best_epoch, "val_macro_f1": macro_f1(ys, pred, k),
            "val_acc": float((pred == ys).mean()), "n_train": len(tr_df), "n_val": len(va_df),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tag", default="", help="suffix for tuning/ablation runs")
    p.add_argument("--notes", default="")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)

    rid = run_id(a.model, cfg, a.seed, a.tag)
    run_dir = Path(cfg["paths"]["runs"]) / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    M = cfg["models"][a.model]
    save_json({"run_id": rid, "model": a.model, "seed": a.seed, "tag": a.tag, "arch": M["arch"],
               "classes": cfg["classes"], "image_size": cfg["image_size"], "config": cfg,
               "overrides": a.set, "command": f"python -m src.train --model {a.model} --seed {a.seed}"
               + (f" --tag {a.tag}" if a.tag else "") + (f" --set {' '.join(a.set)}" if a.set else "")},
              run_dir / "run.json")
    save_json(env_info(), run_dir / "env.json")

    row = {"run_id": rid, "timestamp": now_iso(), "git_commit": git_commit(), "model": a.model,
           "arch": M["arch"], "pretrained": M["pretrained"], "seed": a.seed, "tag": a.tag,
           "lr": M["lr"], "weight_decay": M["weight_decay"], "epochs_max": cfg["train"]["epochs"],
           "overrides": " ".join(a.set), "notes": a.notes}
    t0 = time.time()
    try:
        res = train(cfg, a.model, a.seed, run_dir)
        row.update(res, status="ok", error="")
    except Exception as e:
        traceback.print_exc()
        row.update(status="failed", error=f"{type(e).__name__}: {e}"[:300])
        raise
    finally:
        row["train_time_s"] = round(time.time() - t0, 1)
        append_csv(cfg["paths"]["log"], row)


if __name__ == "__main__":
    main()

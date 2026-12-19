"""One-command inference on a new photo, with calibrated confidence and abstention.

  python demo.py path/to/photo.jpg [more.jpg ...] [--run runs/finetune_resnet18_s0]

Needs runs/<id>/best.pt, temperature.json and selective.json
(download the weights from the link in README.md into runs/<id>/).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.common import build_transforms, get_device, load_json, load_run_model, open_rgb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--run", default="runs/finetune_resnet18_s0")
    p.add_argument("--top", type=int, default=3)
    a = p.parse_args()

    device = get_device()
    run = Path(a.run)
    model, meta = load_run_model(run, device)
    T = load_json(run / "temperature.json")["temperature"]
    tau = load_json(run / "selective.json")["tau"]
    tf = build_transforms(meta["image_size"], train=False)

    for path in a.images:
        x = tf(open_rgb(path)).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(x).float() / T, dim=1)[0].cpu()
        conf, idx = prob.topk(min(a.top, len(prob)))
        best = meta["classes"][idx[0]]
        verdict = f"{best} tenge" if conf[0] >= tau else f"ABSTAIN (unsure; best guess {best})"
        print(f"\n{path}\n  decision: {verdict}   [confidence {conf[0]:.3f}, threshold {tau:.3f}]")
        for c, i in zip(conf, idx):
            print(f"  {meta['classes'][i]:>6}: {c:.3f}")


if __name__ == "__main__":
    main()

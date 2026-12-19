"""FAKE data for checking that the pipeline runs end to end. Never use for results.

  python -m tools.make_smoke_data && CONFIG=configs/smoke.yaml bash run_all.sh

"web" images: flat coloured rectangles with the denomination written on them.
"phone" images: the same, rotated, darker/brighter, on a noisy background.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance

from src.common import base_parser, load_config

COLORS = [(170, 120, 90), (120, 90, 160), (90, 140, 200), (90, 170, 120), (200, 120, 60),
          (160, 60, 120), (100, 100, 100)]


def note(cls, i, rng):
    c = np.array(COLORS[i]) + rng.integers(-25, 25, 3)
    img = Image.new("RGB", (320, 160), tuple(int(v) for v in np.clip(c, 0, 255)))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 311, 151], outline=(240, 240, 240), width=3)
    for _ in range(6):  # random texture so pHash sees distinct images
        x, y, r = rng.integers(20, 300), rng.integers(20, 140), rng.integers(5, 30)
        d.ellipse([x - r, y - r, x + r, y + r], outline=tuple(int(v) for v in rng.integers(0, 255, 3)), width=3)
    d.text((20 + rng.integers(0, 30), 60 + rng.integers(-10, 10)), cls, fill=(255, 255, 255))
    return img


def main():
    p = base_parser(__doc__)
    p.set_defaults(config="configs/smoke.yaml")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    rng = np.random.default_rng(0)
    random.seed(0)
    P = cfg["paths"]
    src_rows, meta_rows = [], []
    for i, cls in enumerate(cfg["classes"]):
        for j in range(30):
            out = Path(P["web_dir"]) / cls / f"fake_{cls}_{j:03d}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            note(cls, i, rng).save(out)
            src_rows.append({"file_id": out.stem, "image_url": "", "page_url": f"fake://{cls}/{j // 3}",
                             "title": "", "license": "fake", "author": "", "source": "fake",
                             "query": "", "retrieved_at": "", "synthetic": True})
        for j in range(10):
            bg = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
            n = note(cls, i, rng).rotate(rng.uniform(-35, 35), expand=True, fillcolor=(0, 0, 0))
            light = random.choice(["day", "dim", "flash"])
            factor = {"day": 1.0, "dim": 0.45, "flash": 1.6}[light]
            bg.paste(n, (int(rng.integers(0, 60)), int(rng.integers(0, 80))))
            img = ImageEnhance.Brightness(bg).enhance(factor)
            out = Path(P["test_dir"]) / cls / f"{cls}_{j:04d}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out)
            meta_rows.append({"file": out.name, "class": cls, "note_id": f"{cls}_n{j % 3}", "scene": f"{cls}_s{j // 2}",
                              "side": random.choice(["front", "back"]), "series": "fake",
                              "light": light, "angle": random.choice(["flat", "tilted", "steep"]),
                              "background": "cluttered", "occlusion": "none",
                              "original_name": "", "notes": "synthetic smoke data"})
    pd.DataFrame(src_rows).to_csv(P["web_sources"], index=False)
    pd.DataFrame(meta_rows).to_csv(P["test_meta"], index=False)
    print(f"fake data written under {Path(P['web_dir']).parent}")


if __name__ == "__main__":
    main()

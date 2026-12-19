"""Copy your own phone photos into the frozen test set, removing private metadata.

Input:  a folder you sorted by class, e.g. ~/phone_raw/5000/IMG_1234.HEIC.jpg
Output: data/test_phone/<class>/<class>_<nnnn>.jpg  (EXIF incl. GPS stripped,
        orientation applied, longest side <= 1600 px, JPEG q=92)
Also creates/extends data/test_meta.csv with one row per photo; you then fill in
note_id, side, series, light, angle, background, occlusion by hand.

  python -m tools.ingest_phone_photos --src ~/phone_raw

Run it ONCE for the final test set, check it, commit and push BEFORE any training.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.common import base_parser, list_images, load_config, open_rgb

META_COLUMNS = ["file", "class", "note_id", "scene", "side", "series", "light", "angle",
                "background", "occlusion", "original_name", "notes"]
MAX_SIDE = 1600


def main():
    p = base_parser(__doc__)
    p.add_argument("--src", required=True)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    test_dir = Path(cfg["paths"]["test_dir"])
    meta_path = Path(cfg["paths"]["test_meta"])
    meta = pd.read_csv(meta_path, dtype=str) if meta_path.exists() else pd.DataFrame(columns=META_COLUMNS)
    done = set(meta["original_name"].dropna())

    new_rows = []
    for src in list_images(a.src):
        cls = src.parent.name
        if cls not in cfg["classes"]:
            print(f"skip {src}: folder '{cls}' is not a class")
            continue
        key = f"{cls}/{src.name}"
        if key in done:
            continue
        out_dir = test_dir / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = len(list(out_dir.glob("*.jpg")))
        dst = out_dir / f"{cls}_{idx:04d}.jpg"
        img = open_rgb(src)                    # applies EXIF orientation
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        img.save(dst, "JPEG", quality=92)      # new file has no EXIF -> no GPS / device info
        new_rows.append({"file": dst.name, "class": cls, "original_name": key})
        print(f"{src} -> {dst}")

    if new_rows:
        meta = pd.concat([meta, pd.DataFrame(new_rows)], ignore_index=True)[META_COLUMNS]
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta.to_csv(meta_path, index=False)
    print(f"{len(new_rows)} photos added. Fill the empty columns in {meta_path}.")


if __name__ == "__main__":
    main()

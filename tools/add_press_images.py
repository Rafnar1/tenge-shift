"""Add official pictures of the NEW 2000 and 10000 tenge notes to the training images.

Why: the Mendeley dataset only has the old design of these two notes, while the notes in
circulation (and in the phone test set) are mostly the new "Saka Style" design.
The pictures were published by the National Bank of Kazakhstan and reprinted by news sites.
They have no open licence, so the files stay out of git; data/web_sources.csv has the page
of every picture. tools.prepare_data always puts them in train (source = press), so
validation is still held-out images of the Mendeley dataset only.

Run after tools.select_mendeley (it rewrites web_sources.csv):
  python -m tools.add_press_images

Input: data/raw/press/*.jpg and data/raw/press/sources.csv (file, page_url, image_url)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.common import append_csv, base_parser, load_config, now_iso

# (file name prefix, class, part, crop box in pixels or None for the whole picture)
PICTURES = [
    ("press_64b58838a7", "2000", "front", None),
    ("press_704b4e30ea", "2000", "back", None),
    ("press_b93a36b5de", "2000", "back_specimen", None),
    ("press_2aea44fb24", "2000", "front2", (0, 0, 265, 495)),
    ("press_523b7228b5", "2000", "front_video", (239, 44, 452, 314)),
    ("press_e24ebde539", "10000", "front", None),
    ("press_7e9911318d", "10000", "back", None),
    ("press_b745d2b300", "10000", "front2", (22, 15, 335, 655)),
    ("press_b745d2b300", "10000", "back_specimen", (370, 178, 1012, 492)),
    ("press_d8635e4ba9", "10000", "front_specimen", (5, 5, 242, 487)),
    ("press_d8635e4ba9", "10000", "back_specimen2", (246, 246, 742, 490)),
]


def main():
    p = base_parser(__doc__)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    raw = Path(cfg["paths"]["raw_dir"]) / "press"
    pages = pd.read_csv(raw / "sources.csv").drop_duplicates("file").set_index("file")
    src_csv = Path(cfg["paths"]["web_sources"])
    done = set(pd.read_csv(src_csv, dtype=str)["file_id"]) if src_csv.exists() else set()

    for prefix, cls, part, box in PICTURES:
        src = next(raw.glob(prefix + "*.jpg"))
        file_id = f"{prefix}_{part}"
        if file_id in done:
            continue
        img = Image.open(src).convert("RGB")
        if box:
            img = img.crop(box)
        dst = Path(cfg["paths"]["web_dir"]) / cls / f"{file_id}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, "JPEG", quality=95)
        append_csv(src_csv, {"file_id": file_id, "image_url": pages.loc[src.name, "image_url"],
                             "page_url": pages.loc[src.name, "page_url"], "title": f"new {cls} tenge, {part}",
                             "license": "not open; cited, file not redistributed",
                             "author": "National Bank of Kazakhstan", "source": "press", "query": f"{cls}_new",
                             "retrieved_at": now_iso(), "synthetic": False})
        print(f"{dst} {img.size}")


if __name__ == "__main__":
    main()

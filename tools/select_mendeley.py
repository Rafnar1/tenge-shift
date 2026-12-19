"""Copy reviewed Mendeley images from data/raw/mendeley/ to data/web/<class>/ and cite them.

  python -m tools.select_mendeley

- 5000_new, 5000_new_single and 5000_old all become class 5000.
- Files listed in data/web_excluded.csv (columns: file, reason) are skipped.
- The authors shot in series: neighbouring numbers show the same background. Every block of
  BLOCK consecutive numbers gets one `page_url`, and tools.prepare_data keeps images with the
  same page_url in the same split. So a series does not end up in both train and val
  (except where a series crosses a block border).
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
from PIL import Image

from src.common import base_parser, load_config, now_iso

PAGE = "https://data.mendeley.com/datasets/gyw87k93yb/1"
BLOCK = 10
MAX_SIDE = 640  # the network sees 224 px; smaller files load faster


def main():
    p = base_parser(__doc__)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    raw = Path(cfg["paths"]["raw_dir"]) / "mendeley"
    web = Path(cfg["paths"]["web_dir"])

    excluded = set()
    ex_path = web.parent / "web_excluded.csv"
    if ex_path.exists():
        with open(ex_path, encoding="utf-8") as f:
            excluded = {row["file"] for row in csv.DictReader(f)}

    rows = []
    for folder in sorted(x for x in raw.iterdir() if x.is_dir()):
        cls = folder.name.split("_")[0]  # 5000_old -> 5000
        if cls not in cfg["classes"]:
            continue
        (web / cls).mkdir(parents=True, exist_ok=True)
        for f in sorted(folder.glob("*.jpg")):
            if f.name in excluded:
                continue
            number = int(f.stem.split("_")[-1])
            img = Image.open(f)
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            img.save(web / cls / f.name, "JPEG", quality=92)
            rows.append({"file_id": f.stem, "image_url": "",
                         "page_url": f"{PAGE}#{folder.name}/block{(number - 1) // BLOCK:02d}",
                         "title": "Kazakh Banknote Image Dataset", "license": "CC BY 4.0",
                         "author": "Yerzhan M., Sadyk U.", "source": "mendeley", "query": folder.name,
                         "retrieved_at": now_iso(), "synthetic": False})
    df = pd.DataFrame(rows)
    df.to_csv(cfg["paths"]["web_sources"], index=False)
    print(df.groupby("query").size().to_string())
    print(f"{len(df)} images in {web}, {len(excluded)} excluded")


if __name__ == "__main__":
    main()

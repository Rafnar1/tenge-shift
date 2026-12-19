"""Register an image you saved by hand from a web page (with a license that allows it).

  python -m tools.add_manual_source --file ~/Downloads/x.jpg --page-url https://... \
      --license "CC BY 4.0" --author "Name" --class 5000

Copies the file to data/web/<class>/manual_<n>.jpg and appends a row to web_sources.csv.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from src.common import append_csv, base_parser, load_config, now_iso


def main():
    p = base_parser(__doc__)
    p.add_argument("--file", required=True)
    p.add_argument("--page-url", required=True)
    p.add_argument("--license", required=True)
    p.add_argument("--author", default="")
    p.add_argument("--class", dest="cls", required=True)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    if a.cls not in cfg["classes"]:
        raise SystemExit(f"class must be one of {cfg['classes']}")

    src_csv = Path(cfg["paths"]["web_sources"])
    n = 0
    if src_csv.exists():
        ids = pd.read_csv(src_csv)["file_id"].astype(str)
        n = int(ids.str.startswith("manual_").sum())
    file_id = f"manual_{n:04d}"
    dst = Path(cfg["paths"]["web_dir"]) / a.cls / f"{file_id}{Path(a.file).suffix.lower()}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.file, dst)
    append_csv(src_csv, {"file_id": file_id, "image_url": "", "page_url": a.page_url, "title": "",
                         "license": a.license, "author": a.author, "source": "manual", "query": "",
                         "retrieved_at": now_iso(), "synthetic": False})
    print(f"added {dst}")


if __name__ == "__main__":
    main()

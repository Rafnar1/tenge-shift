"""Download candidate training images from the public "Kazakh Banknote Image Dataset".

Source:  https://data.mendeley.com/datasets/gyw87k93yb/1  (CC BY 4.0, Yerzhan & Sadyk, 2025)
Only folders of our classes are used. Each file is checked against the published SHA-256,
shrunk to <= 1024 px (EXIF dropped) and saved to data/raw/mendeley/<folder>/ (not committed).
Folder names are the authors' labels; look at the images before copying them to data/web/.

  python -m tools.fetch_mendeley --list              # only count files per folder
  python -m tools.fetch_mendeley --per-folder 130
  python -m tools.fetch_mendeley --folders 5000_old --per-folder 40

Re-running skips files that are already there.
"""
from __future__ import annotations

import hashlib
import io
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageOps

from src.common import base_parser, load_config

API = "https://data.mendeley.com/public-api/datasets/gyw87k93yb"
FOLDERS = ["500", "1000", "2000", "5000_new", "5000_new_single", "5000_old", "10000", "20000"]
MAX_SIDE = 1024
HEADERS = {"User-Agent": "python-requests educational-use"}


def get_json(url):
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


def download(job):
    file, dst = job
    if dst.exists():
        return "skip"
    details = file["content_details"]
    error = ""
    for attempt in range(5):
        # the server throttles bursts: short pause before every file, longer after a failure
        time.sleep(0.5 if attempt == 0 else 5 * attempt)
        try:
            r = requests.get(details["download_url"], headers=HEADERS, timeout=(10, 30))
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != details["sha256_hash"]:
                error = f"bad checksum, got {len(r.content)} bytes of {r.headers.get('Content-Type')}"
                continue
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            img.save(dst, "JPEG", quality=92)
            return "ok"
        except Exception as e:
            error = type(e).__name__
    return f"{dst.name}: {error}"

def main():
    p = base_parser(__doc__)
    p.add_argument("--list", action="store_true")
    p.add_argument("--per-folder", type=int, default=130)
    p.add_argument("--folders", nargs="+", default=FOLDERS, choices=FOLDERS)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)

    names = {f["id"]: f["name"] for f in get_json(f"{API}/folders/1")}
    files = defaultdict(list)
    for f in get_json(API)["files"]:
        files[names.get(f.get("folder_id"), "?")].append(f)
    for name in sorted(files):
        mb = sum(f["size"] for f in files[name]) / 1e6
        print(f"{name}: {len(files[name])} files, {mb:.0f} MB")
    if a.list:
        return

    jobs = []
    for name in a.folders:
        out = Path(cfg["paths"]["raw_dir"]) / "mendeley" / name
        out.mkdir(parents=True, exist_ok=True)
        group = sorted(files[name], key=lambda f: f["filename"])
        step = max(1, len(group) / a.per_folder)  # spread evenly over the folder
        chosen = [group[int(i * step)] for i in range(min(a.per_folder, len(group)))]
        jobs += [(f, out / f"mendeley_{name}_{Path(f['filename']).stem}.jpg") for f in chosen]
    print(f"downloading {len(jobs)} files ...", flush=True)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(download, jobs))
    print(f"ok {results.count('ok')}, already there {results.count('skip')}")
    problems = [r for r in results if r not in ("ok", "skip")]
    print(f"failed {len(problems)}", *problems[:10], sep="\n  ")


if __name__ == "__main__":
    main()

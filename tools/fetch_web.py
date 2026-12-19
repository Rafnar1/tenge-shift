"""Download CANDIDATE training images with their license + source.

Only openly licensed APIs are used (Wikimedia Commons, Openverse). robots.txt is
checked before every host is used, requests are rate-limited, and every file gets a
row in data/web_sources.csv (license, author, page URL) so it can be cited.

Downloaded files land in data/raw/<source>/ and are NOT labels yet. You look at them
and move each usable one by hand into data/web/<class>/ (wrong / unclear ones stay
in raw). Labeling rules are in README.md.

Examples:
  python -m tools.fetch_web --source wikimedia --category "Banknotes of Kazakhstan"
  python -m tools.fetch_web --source wikimedia --query "5000 tenge banknote" --limit 50
  python -m tools.fetch_web --source openverse --query "tenge banknote" --limit 100
"""
from __future__ import annotations

import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

from src.common import append_csv, base_parser, load_config, now_iso

UA = "image-fetcher/1.0 (python-requests; non-commercial educational use)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = UA
_ROBOTS: dict[str, urllib.robotparser.RobotFileParser] = {}


def allowed(url: str) -> bool:
    host = "{0.scheme}://{0.netloc}".format(urlparse(url))
    if host not in _ROBOTS:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = SESSION.get(host + "/robots.txt", timeout=20)
            # RobotFileParser semantics: 401/403 -> disallow all, other 4xx -> allow all
            if r.status_code in (401, 403):
                rp.disallow_all = True
            elif r.status_code >= 400:
                rp.allow_all = True
            else:
                rp.parse(r.text.splitlines())
        except requests.RequestException as e:
            # cannot read robots.txt -> cannot verify permission -> stop, and say why
            raise ConnectionError(f"cannot reach {host} to read robots.txt: {e}") from e
        _ROBOTS[host] = rp
    return _ROBOTS[host].can_fetch(UA, url)


def get_json(url: str, params: dict) -> dict:
    if not allowed(url):
        raise PermissionError(f"robots.txt disallows {url}")
    r = SESSION.get(url, params=params, timeout=30)
    r.raise_for_status()
    time.sleep(1.0)
    return r.json()


# ----------------------------------------------------------------------------- Wikimedia Commons
COMMONS_API = "https://commons.wikimedia.org/w/api.php"


def wikimedia_items(query: str | None, category: str | None, limit: int):
    params = {
        "action": "query", "format": "json", "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime", "iiurlwidth": 1024,
    }
    if category:
        params.update(generator="categorymembers", gcmtitle=f"Category:{category}",
                      gcmtype="file", gcmlimit=50)
    else:
        params.update(generator="search", gsrsearch=query, gsrnamespace=6, gsrlimit=50)
    n = 0
    while n < limit:
        data = get_json(COMMONS_API, params)
        for page in data.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            if not info.get("mime", "").startswith("image/"):
                continue
            meta = info.get("extmetadata", {})
            yield {
                "file_id": f"wikimedia_{page['pageid']}",
                "image_url": info.get("thumburl") or info.get("url"),
                "page_url": info.get("descriptionurl", ""),
                "title": page.get("title", ""),
                "license": meta.get("LicenseShortName", {}).get("value", ""),
                "author": meta.get("Artist", {}).get("value", ""),
            }
            n += 1
            if n >= limit:
                return
        if "continue" not in data:
            return
        params.update(data["continue"])


# ----------------------------------------------------------------------------- Openverse
OPENVERSE_API = "https://api.openverse.org/v1/images/"


def openverse_items(query: str, limit: int):
    page = 1
    n = 0
    while n < limit:
        data = get_json(OPENVERSE_API, {"q": query, "page_size": 20, "page": page})
        results = data.get("results", [])
        if not results:
            return
        for it in results:
            yield {
                "file_id": f"openverse_{it['id']}",
                "image_url": it.get("url"),
                "page_url": it.get("foreign_landing_url", ""),
                "title": it.get("title", ""),
                "license": f"{it.get('license', '')} {it.get('license_version', '')}".strip(),
                "author": it.get("creator", ""),
            }
            n += 1
            if n >= limit:
                return
        page += 1


def main():
    p = base_parser(__doc__)
    p.add_argument("--source", choices=["wikimedia", "openverse"], required=True)
    p.add_argument("--query")
    p.add_argument("--category", help="Wikimedia Commons category name (without 'Category:')")
    p.add_argument("--limit", type=int, default=100)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)

    out_dir = Path(cfg["paths"]["raw_dir"]) / a.source
    out_dir.mkdir(parents=True, exist_ok=True)
    src_csv = Path(cfg["paths"]["web_sources"])
    seen = set(pd.read_csv(src_csv)["file_id"]) if src_csv.exists() else set()

    if a.source == "wikimedia":
        items = wikimedia_items(a.query, a.category, a.limit)
    else:
        if not a.query:
            raise SystemExit("--query is required for openverse")
        items = openverse_items(a.query, a.limit)

    saved = 0
    for it in items:
        if it["file_id"] in seen or not it["image_url"]:
            continue
        if not allowed(it["image_url"]):
            print(f"skip (robots): {it['image_url']}")
            continue
        try:
            r = SESSION.get(it["image_url"], timeout=60)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"skip ({e.__class__.__name__}): {it['image_url']}")
            continue
        ext = {"image/png": ".png", "image/webp": ".webp"}.get(r.headers.get("Content-Type", ""), ".jpg")
        (out_dir / f"{it['file_id']}{ext}").write_bytes(r.content)
        append_csv(src_csv, {**it, "source": a.source, "query": a.query or a.category,
                             "retrieved_at": now_iso(), "synthetic": False})
        seen.add(it["file_id"])
        saved += 1
        time.sleep(1.0)
    print(f"saved {saved} new candidates to {out_dir}; sources in {src_csv}")


if __name__ == "__main__":
    main()

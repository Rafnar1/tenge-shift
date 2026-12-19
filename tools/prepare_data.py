"""Deduplicate web images, group near-duplicates, make a group-aware train/val split,
and check that no test photo leaked into the training sources.

  python -m tools.prepare_data            # writes data/splits.csv + results/data_report.md

Steps
1. Perceptual hash (pHash, 64 bit) of every image in data/web and data/test_phone.
2. Web images with Hamming distance <= dedup.exact_hamming are duplicates: only the
   first (sorted by path) is kept; the rest are listed in data/duplicates.csv.
3. Web images with distance <= dedup.near_hamming, or from the same source page,
   are joined into one group (union-find). A group never crosses train/val.
4. StratifiedGroupKFold picks ~val_fraction of the groups as validation.
5. Any test photo within exact_hamming of a web image is a leak -> hard error.
"""
from __future__ import annotations

from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.common import base_parser, list_images, load_config, open_rgb


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def phash_matrix(paths):
    hashes = [imagehash.phash(open_rgb(p)) for p in paths]
    bits = np.array([h.hash.flatten() for h in hashes], dtype=np.uint8)  # (n, 64)
    return bits


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # (n,64) x (m,64) -> (n,m) number of differing bits
    a = a.astype(np.int16)
    b = b.astype(np.int16)
    return (a[:, None, :] != b[None, :, :]).sum(-1)


def main():
    p = base_parser(__doc__)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    P = cfg["paths"]
    exact, near = cfg["dedup"]["exact_hamming"], cfg["dedup"]["near_hamming"]

    web = [x for x in list_images(P["web_dir"]) if x.parent.name in cfg["classes"]]
    if not web:
        raise SystemExit(f"No labeled web images in {P['web_dir']}/<class>/")
    df = pd.DataFrame({"path": [str(x) for x in web],
                       "file_id": [x.stem for x in web],
                       "class": [x.parent.name for x in web]})

    src_csv = Path(P["web_sources"])
    if src_csv.exists():
        src = pd.read_csv(src_csv, dtype=str)[["file_id", "page_url", "license", "synthetic", "source", "query"]]
        df = df.merge(src, on="file_id", how="left")
    else:
        for col in ["page_url", "license", "synthetic", "source", "query"]:
            df[col] = np.nan
    missing_src = df[df["license"].isna()]

    print(f"hashing {len(df)} web images ...")
    bits = phash_matrix(df["path"])
    D = hamming(bits, bits)

    # 2) exact duplicates
    keep = np.ones(len(df), bool)
    dups = []
    for i in range(len(df)):
        if not keep[i]:
            continue
        for j in np.where(D[i] <= exact)[0]:
            if j > i and keep[j]:
                keep[j] = False
                dups.append({"kept": df.path[i], "dropped": df.path[j], "hamming": int(D[i, j]),
                             "same_class": df["class"][i] == df["class"][j]})
    pd.DataFrame(dups, columns=["kept", "dropped", "hamming", "same_class"]).to_csv(
        Path(P["splits"]).parent / "duplicates.csv", index=False)
    conflicting = [d for d in dups if not d["same_class"]]

    df = df[keep].reset_index(drop=True)
    D = D[np.ix_(keep, keep)]
    bits = bits[keep]

    # 3) groups: near-duplicates + same page
    uf = UnionFind(len(df))
    # Only within a class: cross-class near-duplicates are a labeling question (reported
    # below), and merging them would chain whole classes into one giant group.
    cls_arr = df["class"].to_numpy(dtype=object)
    same_class = cls_arr[:, None] == cls_arr[None, :]
    ii, jj = np.where(np.triu((D <= near) & same_class, k=1))
    for i, j in zip(ii, jj):
        uf.union(i, j)
    cross = np.where(np.triu((D <= near) & ~same_class, k=1))
    cross_pairs = [(df.path[i], df.path[j], int(D[i, j])) for i, j in zip(*cross)]
    for _, idx in df.groupby("page_url").groups.items():
        idx = list(idx)
        for k in idx[1:]:
            uf.union(idx[0], k)
    df["group"] = [uf.find(i) for i in range(len(df))]

    # 4) group-aware stratified split
    n_splits = max(2, round(1 / cfg["split"]["val_fraction"]))
    g_per_class = df.groupby("class")["group"].nunique()
    if (g_per_class < n_splits).any():
        raise SystemExit("Too few independent groups for a validation split in classes "
                         f"{g_per_class[g_per_class < n_splits].to_dict()} (need >= {n_splits}). "
                         "Collect more distinct images or lower dedup.near_hamming.")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg["split"]["seed"])
    _, val_idx = next(sgkf.split(df, df["class"], df["group"]))
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    # official pictures of the new notes (tools.add_press_images) are for training only
    df.loc[df["source"] == "press", "split"] = "train"
    # design (old / new) comes from the source folder; the training sampler balances it
    df["design"] = np.where(df["query"].fillna("").str.contains("_new"), "new", "old")

    # 5) leakage check against the frozen test set
    test = list_images(P["test_dir"])
    leaks = []
    if test:
        tbits = phash_matrix(test)
        Dt = hamming(tbits, bits)
        for ti, wi in zip(*np.where(Dt <= exact)):
            leaks.append((str(test[ti]), df.path[wi], int(Dt[ti, wi])))

    Path(P["splits"]).parent.mkdir(parents=True, exist_ok=True)
    df[["path", "file_id", "class", "group", "split", "design", "license", "page_url"]].to_csv(P["splits"], index=False)

    # report
    counts = df.pivot_table(index="class", columns="split", values="path", aggfunc="count", fill_value=0)
    counts = counts.reindex(cfg["classes"], fill_value=0)
    tcounts = pd.Series([x.parent.name for x in test]).value_counts().reindex(cfg["classes"], fill_value=0)
    counts["test_phone"] = tcounts.values
    meta_issues = []
    meta_path = Path(P["test_meta"])
    if test and meta_path.exists():
        meta = pd.read_csv(meta_path, dtype=str)
        on_disk = {x.name for x in test}
        meta_issues += [f"in meta but not on disk: {f}" for f in sorted(set(meta["file"]) - on_disk)]
        meta_issues += [f"on disk but not in meta: {f}" for f in sorted(on_disk - set(meta["file"]))]
        for col in ["note_id", "side", "series", "light", "angle", "background"]:
            n_empty = int(meta[col].isna().sum())
            if n_empty:
                meta_issues.append(f"{n_empty} empty values in test_meta.{col}")
    elif test:
        meta_issues.append("data/test_meta.csv missing")

    lines = ["# Data report", "", "```", counts.to_string(), "```", "",
             f"- web images after dedup: {len(df)} (dropped {len(dups)} duplicates)",
             f"- groups: {df['group'].nunique()}",
             f"- test photos: {len(test)}",
             f"- duplicates with DIFFERENT labels (fix labels!): {len(conflicting)}",
             f"- near-duplicates across classes (check labels): {len(cross_pairs)}",
             f"- web images without a row in web_sources.csv (cannot be cited!): {len(missing_src)}",
             f"- test↔web leaks (pHash <= {exact}): {len(leaks)}"]
    for t, w, d in leaks:
        lines.append(f"  - LEAK {t} ~ {w} (d={d})")
    lines.append(f"- test_meta issues: {len(meta_issues)}")
    lines += [f"  - {m}" for m in meta_issues]
    rep = Path(P["results"]) / "data_report.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if leaks:
        raise SystemExit("Test photos found in training sources. Remove them from data/web.")


if __name__ == "__main__":
    main()

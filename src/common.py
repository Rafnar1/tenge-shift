"""Shared helpers: config, seeding, transforms, dataset, models, metrics, I/O."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ----------------------------------------------------------------------------- config
def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config keys, e.g. --set train.epochs=20 models.finetune.lr=1e-4")
    return p


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node[k]
        value = yaml.safe_load(value)  # "false" -> bool, "[0, 1]" -> list
        if isinstance(value, str):
            try:
                value = float(value)  # YAML reads "1e-4" (no dot) as text, not as a number
            except ValueError:
                pass
        node[leaf] = value
    cfg["classes"] = [str(c) for c in cfg["classes"]]
    return cfg


# ----------------------------------------------------------------------------- reproducibility
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


def env_info() -> dict:
    import torchvision
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "git_commit": git_commit(),
    }
    return info


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_csv(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:  # keep a stable header; add new columns at the end if needed
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        extra = [k for k in row if k not in header]
        if extra:
            df = pd.read_csv(path)
            for k in extra:
                df[k] = ""
            df.to_csv(path, index=False)
            header += extra
    else:
        header = list(row)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in header})


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- images
class Letterbox:
    """Pad to a square with the mean colour, then resize.

    Banknotes are ~2:1. A centre crop would cut off the ends where the
    denomination digits are, so we never crop at eval time; we pad.
    """

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = max(w, h)
        fill = tuple(int(255 * m) for m in IMAGENET_MEAN)
        canvas = Image.new("RGB", (side, side), fill)
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        return canvas.resize((self.size, self.size), Image.BILINEAR)


class RandomZoomOut:
    """With probability p shrink the picture and put it at a random place on a mean-colour square.

    Crops can only make a note bigger; phone photos often show it small.
    """

    def __init__(self, min_scale: float = 0.35, p: float = 0.5):
        self.min_scale, self.p = min_scale, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        size = img.size[0]  # the picture is square at this point
        small = int(size * random.uniform(self.min_scale, 1.0))
        canvas = Image.new("RGB", (size, size), tuple(int(255 * m) for m in IMAGENET_MEAN))
        canvas.paste(img.resize((small, small), Image.BILINEAR),
                     (random.randint(0, size - small), random.randint(0, size - small)))
        return canvas


def build_transforms(image_size: int, train: bool, augment: str = "v1"):
    """augment: v1 = main experiment; v2 = second experiment (zoom-out, any rotation, blur)."""
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return transforms.Compose([Letterbox(image_size), transforms.ToTensor(), norm])
    fill = tuple(int(255 * m) for m in IMAGENET_MEAN)
    if augment == "v2":
        return transforms.Compose([
            Letterbox(int(image_size * 1.15)),
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.5, fill=fill),
            RandomZoomOut(min_scale=0.35, p=0.5),
            transforms.RandomRotation(180, fill=fill),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(9, sigma=(0.1, 2.5))], p=0.3),
            transforms.ToTensor(),
            norm,
        ])
    # No horizontal flip: a mirrored banknote never occurs and mirrors the digits.
    return transforms.Compose([
        Letterbox(int(image_size * 1.15)),
        transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.RandomRotation(15, fill=tuple(int(255 * m) for m in IMAGENET_MEAN)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
        transforms.ToTensor(),
        norm,
    ])


def open_rgb(path: str | Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # respect phone orientation
    return img.convert("RGB")


class ImageTable(Dataset):
    """Dataset over a dataframe with columns `path` and `label` (class index)."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(open_rgb(self.paths[i])), self.labels[i]


def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def load_split(cfg: dict, split: str) -> pd.DataFrame:
    """split in {train, val} -> rows from splits.csv; split == test -> own phone photos."""
    cls_to_idx = {c: i for i, c in enumerate(cfg["classes"])}
    if split == "test":
        rows = []
        for p in list_images(cfg["paths"]["test_dir"]):
            cls = p.parent.name
            if cls not in cls_to_idx:
                raise ValueError(f"Unknown class folder '{cls}' for {p}")
            rows.append({"path": str(p), "file": p.name, "class": cls, "label": cls_to_idx[cls]})
        df = pd.DataFrame(rows)
        if df.empty:
            raise FileNotFoundError(f"No test images in {cfg['paths']['test_dir']}")
        return df.sort_values("path").reset_index(drop=True)
    df = pd.read_csv(cfg["paths"]["splits"], dtype={"class": str})
    df = df[df["split"] == split].copy()
    df["label"] = df["class"].map(cls_to_idx)
    return df.sort_values("path").reset_index(drop=True)


# ----------------------------------------------------------------------------- models
def build_model(arch: str, num_classes: int, pretrained: bool) -> nn.Module:
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported arch {arch}")
    return m


def run_id(model_key: str, cfg: dict, seed: int, tag: str = "") -> str:
    arch = cfg["models"][model_key]["arch"]
    rid = f"{model_key}_{arch}_s{seed}"
    return f"{rid}_{tag}" if tag else rid


def load_run_model(run_dir: str | Path, device) -> tuple[nn.Module, dict]:
    run_dir = Path(run_dir)
    meta = load_json(run_dir / "run.json")
    model = build_model(meta["arch"], len(meta["classes"]), pretrained=False)
    state = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), meta


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


# ----------------------------------------------------------------------------- metrics
def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """Macro-F1 over all k classes; 0/0 counts as 0 (same as sklearn zero_division=0)."""
    cm = confusion(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

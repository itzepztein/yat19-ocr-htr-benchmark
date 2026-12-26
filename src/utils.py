import os
import random
import re
import unicodedata
from pathlib import Path
import yaml
import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_text(text) -> str:
    """Единая нормализация для эталона и гипотезы."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("ё", "е").replace("Ё", "Е")
    text = text.lower()
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def find_image(images_dir: str, page_id: str):
    for ext in (".jpg", ".jpeg", ".png", ".tiff", ".tif"):
        p = Path(images_dir) / f"{page_id}{ext}"
        if p.exists():
            return p
    return None

#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing import apply_pipeline
from src.utils import ensure_dir, find_image, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--split-csv", default=None)
    ap.add_argument("--in", dest="in_dir", default="data/extracted/images")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    steps = cfg.get("preprocessing", ["clahe", "deskew"])
    out_dir = args.out or f"data/processed/{cfg.get('preprocessing_name', 'clahe_deskew')}"
    ensure_dir(out_dir)

    split_csv = args.split_csv or f"data/splits/{args.split}.csv"
    page_ids = None
    if Path(split_csv).exists():
        page_ids = pd.read_csv(split_csv)["page_id"].tolist()

    processed = 0
    if page_ids is None:
        image_paths = list(Path(args.in_dir).glob("*"))
    else:
        image_paths = [find_image(args.in_dir, pid) for pid in page_ids]
        image_paths = [p for p in image_paths if p is not None]

    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        out_img = apply_pipeline(img, steps)
        cv2.imwrite(str(Path(out_dir) / p.name), out_img)
        processed += 1

    print(f"Preprocessed {processed} images → {out_dir}")


if __name__ == "__main__":
    main()

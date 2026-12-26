#!/usr/bin/env python3
"""Единая сегментация строк (Kraken blla.segment) для всех line-моделей."""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inference import segment_lines_kraken
from src.utils import ensure_dir, find_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default="data/processed/clahe_deskew")
    ap.add_argument("--split-csv", default="data/splits/test.csv")
    ap.add_argument("--out-dir", default="results/segmentation")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    df = pd.read_csv(args.split_csv)

    for page_id in df["page_id"]:
        p = find_image(args.images_dir, page_id)
        if p is None:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        crops = segment_lines_kraken(img)
        page_dir = Path(args.out_dir) / page_id
        ensure_dir(str(page_dir))
        for i, crop in enumerate(crops):
            cv2.imwrite(str(page_dir / f"line_{i:03d}.png"), crop)

    print(f"Segmentation done → {args.out_dir}")


if __name__ == "__main__":
    main()

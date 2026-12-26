#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inference import run_inference
from src.utils import load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--split-csv", default=None)
    ap.add_argument("--images-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--segmentation-dir", default="results/segmentation")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    split_csv = args.split_csv or f"data/splits/{args.split}.csv"
    images_dir = args.images_dir or f"data/processed/{cfg.get('preprocessing_name', 'clahe_deskew')}"

    run_inference(
        model_name=cfg["model"],
        config=cfg,
        split_csv=split_csv,
        images_dir=images_dir,
        out_csv=args.out,
        preprocessing_steps=[],
        limit=args.limit,
        segmentation_dir=args.segmentation_dir,
    )


if __name__ == "__main__":
    main()

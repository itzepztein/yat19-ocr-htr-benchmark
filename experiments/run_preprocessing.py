#!/usr/bin/env python3
"""E2: сравнение вариантов предобработки на validation."""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

PREPROC_VARIANTS = {
    "original": ["original"],
    "grayscale": ["grayscale"],
    "clahe": ["clahe"],
    "otsu": ["otsu"],
    "sauvola": ["sauvola"],
    "upscale": ["upscale"],
    "denoise": ["denoise"],
    "clahe_deskew": ["clahe", "deskew"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["paddleocr", "tesseract", "kraken"])
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    rows = []
    for model in args.models:
        for name, steps in PREPROC_VARIANTS.items():
            out_dir = f"data/processed/{name}"
            # preprocess
            subprocess.run([
                sys.executable, "scripts/preprocess.py",
                "--config", f"configs/{model}.yaml",
                "--split", args.split,
                "--out", out_dir,
            ], check=True)
            # inference
            pred_csv = f"results/predictions/E2_{model}_{name}.csv"
            subprocess.run([
                sys.executable, "scripts/run_models.py",
                "--config", f"configs/{model}.yaml",
                "--split", args.split,
                "--images-dir", out_dir,
                "--out", pred_csv,
            ], check=True)
            # evaluation
            metrics_csv = f"results/metrics/E2_{model}_{name}.csv"
            subprocess.run([
                sys.executable, "scripts/evaluate.py",
                "--predictions", pred_csv,
                "--annotations", "data/extracted/annotations/transcriptions.csv",
                "--out", metrics_csv,
            ], check=True)

            df = pd.read_csv(metrics_csv)
            df.insert(0, "model", model)
            df.insert(1, "preprocessing", name)
            rows.append(df)

    summary = pd.concat(rows, ignore_index=True)
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    summary.to_csv("results/metrics/E2_summary.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()

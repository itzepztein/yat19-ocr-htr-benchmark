#!/usr/bin/env python3
"""Полный бенчмарк: 8 моделей на одном сплите. E1 (baseline) / E5 (best)."""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

CONFIGS = {
    "tesseract": "configs/tesseract.yaml",
    "easyocr": "configs/easyocr.yaml",
    "paddleocr": "configs/paddleocr.yaml",
    "doctr": "configs/doctr.yaml",
    "trocr": "configs/trocr.yaml",
    "kraken": "configs/kraken.yaml",
    "calamari": "configs/calamari.yaml",
    "surya": "configs/surya.yaml",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="E5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    models = args.only if args.only else list(CONFIGS.keys())
    metrics_dir = Path("results/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for m in models:
        cfg = CONFIGS[m]
        pred_csv = f"results/predictions/{args.experiment}_{m}.csv"
        metrics_csv = f"results/metrics/{args.experiment}_{m}.csv"

        subprocess.run([
            sys.executable, "scripts/run_models.py",
            "--config", cfg,
            "--split", args.split,
            "--out", pred_csv,
        ], check=True)

        subprocess.run([
            sys.executable, "scripts/evaluate.py",
            "--predictions", pred_csv,
            "--annotations", "data/extracted/annotations/transcriptions.csv",
            "--out", metrics_csv,
        ], check=True)

        df = pd.read_csv(metrics_csv)
        df.insert(0, "model", m)
        rows.append(df)

    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(metrics_dir / f"{args.experiment}_summary.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()

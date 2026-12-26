#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_loader import load_transcriptions, split_by_document
from src.utils import ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--annotations",
        default="data/extracted/annotations/transcriptions.csv",
    )
    ap.add_argument("--out-dir", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_transcriptions(args.annotations)
    train, val, test = split_by_document(df, seed=args.seed)

    ensure_dir(args.out_dir)
    train.to_csv(f"{args.out_dir}/train.csv", index=False)
    val.to_csv(f"{args.out_dir}/val.csv", index=False)
    test.to_csv(f"{args.out_dir}/test.csv", index=False)

    print(f"train={len(train)}  val={len(val)}  test={len(test)}")


if __name__ == "__main__":
    main()

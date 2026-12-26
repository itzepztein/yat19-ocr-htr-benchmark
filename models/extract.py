#!/usr/bin/env python3
import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    archive = Path(args.archive)
    out = Path(args.out)
    ensure_dir(str(out))

    print(f"Archive: {archive}")
    print(f"Size: {archive.stat().st_size / 1024**3:.2f} GB")

    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        print(f"testzip(): {bad}")
        entries = z.namelist()
        print(f"Entries: {len(entries)}")
        z.extractall(out)

    images_dir = out / "images"
    corrupted = []
    for p in sorted(images_dir.glob("*")):
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            corrupted.append(p.name)

    if corrupted:
        ensure_dir(str(out / "reports"))
        pd.DataFrame({"file": corrupted}).to_csv(
            out / "reports" / "corrupted_files.csv", index=False
        )
    print(f"Corrupted files: {len(corrupted)}")


if __name__ == "__main__":
    main()

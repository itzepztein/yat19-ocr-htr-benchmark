import numpy as np
import pandas as pd
from jiwer import cer, wer

from .utils import normalize_text


def compute_metrics(pred_csv: str, annotations_csv: str, out_csv: str) -> dict:
    pred = pd.read_csv(pred_csv)
    ref = pd.read_csv(annotations_csv)[["page_id", "transcription", "text_type"]]
    merged = pred.merge(ref, on="page_id", how="inner")
    merged["reference"] = merged["transcription"].fillna("").map(normalize_text)
    merged["hypothesis"] = merged["prediction"].fillna("").map(normalize_text)
    merged = merged[merged["reference"].str.len() > 0]

    cers, wers, exact = [], [], []
    for r, h in zip(merged["reference"], merged["hypothesis"]):
        try:
            c = cer(r, h)
            w = wer(r, h)
        except Exception:
            c, w = 1.0, 1.0
        cers.append(c)
        wers.append(w)
        exact.append(1 if r == h else 0)

    out = {
        "pages": len(merged),
        "CER": float(np.mean(cers)) if cers else 0.0,
        "WER": float(np.mean(wers)) if wers else 0.0,
        "ExactMatch": float(np.mean(exact)) if exact else 0.0,
    }

    for t in ("print", "handwritten", "mixed"):
        sub = merged[merged["text_type"] == t]
        if not len(sub):
            continue
        tc = [cer(r, h) for r, h in zip(sub["reference"], sub["hypothesis"]) if r]
        tw = [wer(r, h) for r, h in zip(sub["reference"], sub["hypothesis"]) if r]
        out[f"{t}_CER"] = float(np.mean(tc)) if tc else 0.0
        out[f"{t}_WER"] = float(np.mean(tw)) if tw else 0.0
        out[f"{t}_pages"] = len(sub)

    pd.DataFrame([out]).to_csv(out_csv, index=False)
    return out

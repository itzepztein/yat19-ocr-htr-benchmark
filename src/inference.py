from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .preprocessing import apply_pipeline
from .utils import ensure_dir, find_image


def get_model(name: str, config: dict):
    registry = {
        "tesseract": ("models.tesseract", "TesseractModel"),
        "easyocr": ("models.easyocr", "EasyOCRModel"),
        "paddleocr": ("models.paddleocr", "PaddleOCRModel"),
        "doctr": ("models.doctr", "DocTRModel"),
        "trocr": ("models.trocr", "TrOCRModel"),
        "kraken": ("models.kraken", "KrakenModel"),
        "calamari": ("models.calamari", "CalamariModel"),
        "surya": ("models.surya", "SuryaModel"),
    }
    if name not in registry:
        raise ValueError(f"Unknown model: {name}")
    module_name, class_name = registry[name]
    module = __import__(module_name, fromlist=[class_name])
    cls = getattr(module, class_name)
    return cls(config)


def segment_lines_kraken(image: np.ndarray):
    """Сегментация строк через kraken blla.segment. Возвращает список кропов."""
    from PIL import Image
    from kraken import blla

    if image.ndim == 2:
        pil = Image.fromarray(image).convert("L")
    else:
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert("L")

    seg = blla.segment(pil)
    crops = []
    for line in seg.lines:
        pts = line.boundary if line.boundary else line.baseline
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, x2 = int(min(xs)) - 5, int(max(xs)) + 5
        y1, y2 = int(min(ys)) - 5, int(max(ys)) + 5
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        if x2 > x1 and y2 > y1:
            crops.append(image[y1:y2, x1:x2])
    return crops


def run_inference(model_name: str, config: dict, split_csv: str,
                  images_dir: str, out_csv: str, preprocessing_steps,
                  limit: int = None, segmentation_dir: str = "results/segmentation"):
    df = pd.read_csv(split_csv)
    if limit:
        df = df.head(limit)

    model = get_model(model_name, config)
    results = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=model_name):
        page_id = row["page_id"]
        img_path = find_image(images_dir, page_id)
        if img_path is None:
            results.append({"page_id": page_id, "prediction": ""})
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            results.append({"page_id": page_id, "prediction": ""})
            continue

        try:
            if model.mode == "page":
                processed = apply_pipeline(img, preprocessing_steps)
                text = model.recognize_page(processed)
            else:
                seg_dir = Path(segmentation_dir) / page_id
                if seg_dir.exists():
                    crop_paths = sorted(seg_dir.glob("line_*.png"))
                    crops = [cv2.imread(str(c)) for c in crop_paths]
                    crops = [c for c in crops if c is not None]
                else:
                    processed = apply_pipeline(img, preprocessing_steps)
                    crops = segment_lines_kraken(processed)
                texts = []
                for crop in crops:
                    try:
                        texts.append(model.recognize_line(crop))
                    except Exception as e:
                        texts.append("")
                text = "\n".join(texts)
        except Exception as e:
            print(f"[ERROR] {page_id}: {e}")
            text = ""

        results.append({"page_id": page_id, "prediction": text})

    ensure_dir(str(Path(out_csv).parent))
    out_df = pd.DataFrame(results)
    out_df.to_csv(out_csv, index=False)
    return out_df

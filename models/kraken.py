import cv2
import numpy as np
from PIL import Image

from .base import OCRModel


class KrakenModel(OCRModel):
    name = "kraken"
    mode = "line"

    def __init__(self, config):
        super().__init__(config)
        from kraken.lib import models as k_models
        model_path = config.get("model_path")
        if not model_path:
            raise ValueError(
                "kraken: укажите model_path в конфиге (историческая HTR-модель)"
            )
        self.model = k_models.load_models([model_path])

    def recognize_line(self, image):
        from kraken import rpred
        from kraken.containers import BaselineLine, Segmentation

        if image.ndim == 2:
            pil = Image.fromarray(image).convert("L")
        else:
            pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert("L")

        w, h = pil.size
        # Искусственная базовая линия внизу — rpred распознает единственную строку
        baseline = [[0, h - 5], [w - 1, h - 5]]
        line = BaselineLine(id="line_0", baseline=baseline, boundary=None, text=None)
        seg = Segmentation(
            type="baseline", imagetype="1", lines=[line],
            script=None, region=None, line_orders=None, template=None, scale=1.0,
        )
        texts = []
        for rec in rpred.rpred(self.model, pil, seg):
            texts.append(rec.prediction)
        return " ".join(texts).strip()

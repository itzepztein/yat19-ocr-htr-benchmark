import cv2
from PIL import Image
import tempfile
import os

from .base import OCRModel


class CalamariModel(OCRModel):
    name = "calamari"
    mode = "line"

    def __init__(self, config):
        super().__init__(config)
        from calamari_ocr.ocr import Predictor
        model_path = config.get("model_path")
        if not model_path:
            raise ValueError(
                "calamari: укажите model_path в конфиге (историческая HTR-модель)"
            )
        self.predictor = Predictor(
            checkpoint=model_path,
            device=config.get("device", "cuda:0"),
            auto_connect=True,
        )

    def recognize_line(self, image):
        if image.ndim == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            Image.fromarray(gray).save(path)
            results = list(self.predictor.predict([path]))
        finally:
            if os.path.exists(path):
                os.remove(path)

        if results:
            try:
                return " ".join(results[0].prediction.sentence)
            except Exception:
                return str(results[0])
        return ""

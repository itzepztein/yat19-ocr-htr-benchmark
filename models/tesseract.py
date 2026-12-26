import numpy as np
import pytesseract
from PIL import Image

from .base import OCRModel
from src.preprocessing import to_grayscale


class TesseractModel(OCRModel):
    name = "tesseract"
    mode = "page"

    def __init__(self, config):
        super().__init__(config)
        self.lang = config.get("lang", "rus+eng")
        self.psm = config.get("psm", 3)
        self.oem = config.get("oem", 3)

    def recognize_page(self, image):
        gray = to_grayscale(image)
        cfg = f"--oem {self.oem} --psm {self.psm}"
        return pytesseract.image_to_string(
            Image.fromarray(gray), lang=self.lang, config=cfg
        )

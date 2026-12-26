import cv2
from PIL import Image

from .base import OCRModel


class SuryaModel(OCRModel):
    name = "surya"
    mode = "page"

    def __init__(self, config):
        super().__init__(config)
        from surya.model.detection.segformer import (
            load_model as load_det_model,
            load_processor as load_det_processor,
        )
        from surya.model.recognition.model import load_model as load_rec_model
        from surya.model.recognition.processor import load_processor as load_rec_processor

        self.langs = config.get("langs", ["ru", "en"])
        self.det_model = load_det_model()
        self.det_processor = load_det_processor()
        self.rec_model = load_rec_model()
        self.rec_processor = load_rec_processor()

    def recognize_page(self, image):
        from surya.ocr import run_ocr

        if image.ndim == 2:
            pil = Image.fromarray(image)
        else:
            pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        predictions = run_ocr(
            [pil], [self.langs],
            self.det_model, self.det_processor,
            self.rec_model, self.rec_processor,
        )
        if not predictions:
            return ""
        return "\n".join(line.text for line in predictions[0].text_lines)

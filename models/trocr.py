import cv2
import torch
from PIL import Image

from .base import OCRModel


class TrOCRModel(OCRModel):
    name = "trocr"
    mode = "line"

    def __init__(self, config):
        super().__init__(config)
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        variant = config.get("variant", "printed")
        model_name = (
            "microsoft/trocr-base-handwritten"
            if variant == "handwritten"
            else "microsoft/trocr-base-printed"
        )
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.device = config.get("device", "cuda:0")
        self.model.to(self.device).eval()

    def recognize_line(self, image):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pixel_values = self.processor(pil, return_tensors="pt").pixel_values.to(self.device)
        with torch.no_grad():
            ids = self.model.generate(pixel_values)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

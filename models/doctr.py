import cv2
import numpy as np

from .base import OCRModel


class DocTRModel(OCRModel):
    name = "doctr"
    mode = "page"

    def __init__(self, config):
        super().__init__(config)
        from doctr.models import ocr_predictor
        self.predictor = ocr_predictor(
            det_arch=config.get("det_arch", "db_resnet50"),
            reco_arch=config.get("reco_arch", "crnn_mobilenet_v3_small"),
            pretrained=True,
            assume_straight_pages=True,
        )

    def recognize_page(self, image):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.predictor([rgb])
        lines = []
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    words = [w.value for w in line.words]
                    lines.append(" ".join(words))
        return "\n".join(lines)

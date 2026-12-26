from .base import OCRModel


class PaddleOCRModel(OCRModel):
    name = "paddleocr"
    mode = "page"

    def __init__(self, config):
        super().__init__(config)
        from paddleocr import PaddleOCR
        self.lang = config.get("lang", "ru")
        self._ocr = PaddleOCR(
            use_angle_cls=config.get("use_angle_cls", True),
            lang=self.lang,
            det_db_thresh=config.get("det_thresh", 0.20),
            drop_score=config.get("rec_thresh", 0.65),
            max_text_length=config.get("max_text_length", 25),
        )

    def recognize_page(self, image):
        result = self._ocr.ocr(image, cls=True)
        if not result or not result[0]:
            return ""
        lines = []
        for page in result:
            if not page:
                continue
            for line in page:
                text = line[1][0]
                if text:
                    lines.append(text)
        return "\n".join(lines)

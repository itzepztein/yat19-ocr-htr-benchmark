from .base import OCRModel


class EasyOCRModel(OCRModel):
    name = "easyocr"
    mode = "page"

    def __init__(self, config):
        super().__init__(config)
        import easyocr
        self.langs = config.get("langs", ["ru", "en"])
        self._reader = easyocr.Reader(self.langs, gpu=config.get("gpu", True))

    def recognize_page(self, image):
        result = self._reader.readtext(image, detail=0, paragraph=False)
        return "\n".join(result)

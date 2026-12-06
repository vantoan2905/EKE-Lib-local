"""Adapter for PaddleOCR 3.x's prediction API."""
from pathlib import Path

from ._input import image_path
from .errors import OCRError, ProviderUnavailableError
from .models import OCRResult, TextRegion


class PaddleOCRProvider:
    def __init__(self, *, language: str = "en", device: str = "cpu", **options: object):
        self.language, self.device, self.options = language, device, options
        self._engine = None

    def recognize(self, image: str | Path) -> OCRResult:
        path = image_path(image)
        if self._engine is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise ProviderUnavailableError("Install eke-ocr-local[paddle] to use PaddleOCR") from exc
            try:
                self._engine = PaddleOCR(lang=self.language, device=self.device, **self.options)
            except Exception as exc:
                raise OCRError("Could not initialize PaddleOCR") from exc
        try:
            predictions = self._engine.predict(str(path))
            regions = []
            for prediction in predictions:
                texts = prediction["rec_texts"]
                scores = prediction["rec_scores"]
                polygons = prediction["rec_polys"]
                if not (len(texts) == len(scores) == len(polygons)):
                    raise ValueError("PaddleOCR result lengths differ")
                for text, score, polygon in zip(texts, scores, polygons):
                    regions.append(TextRegion(str(text), float(score),
                                              tuple((float(p[0]), float(p[1])) for p in polygon)))
            return OCRResult("paddleocr", tuple(regions), {"language": self.language})
        except Exception as exc:
            raise OCRError("PaddleOCR recognition failed") from exc

"""Adapter for PaddleOCR 3.x's prediction API."""
from pathlib import Path
from threading import Lock

from ._input import image_path
from .errors import OCRError, ProviderUnavailableError
from .models import OCRResult, TextRegion


class PaddleOCRProvider:
    """Thread-safe: one engine is created per instance, and calls on it are serialized.

    PaddlePaddle predictors are not documented as safe for concurrent use. For
    parallel OCR, use one provider instance per worker.
    """

    def __init__(self, *, language: str = "en", device: str = "cpu", **options: object):
        self.language, self.device, self.options = language, device, options
        self._engine = None
        self._lock = Lock()

    def recognize(self, image: str | Path) -> OCRResult:
        path = image_path(image)
        with self._lock:
            return self._recognize(path)

    def _recognize(self, path: Path) -> OCRResult:
        if self._engine is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise ProviderUnavailableError("Install eke-ocr-local[paddle] to use PaddleOCR") from exc
            try:
                options = dict(self.options)
                if self.device == "cpu":
                    options.setdefault("enable_mkldnn", False)
                self._engine = PaddleOCR(lang=self.language, device=self.device, **options)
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

    def to_markdown(self, result: OCRResult) -> str:
        """Return the Markdown view of a recognition result."""
        return result.md

    def extract_markdown(self, image: str | Path) -> str:
        """Recognize an image and return only its Markdown."""
        return self.recognize(image).md

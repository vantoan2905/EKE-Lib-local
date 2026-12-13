"""Provider-independent OCR results in image pixel coordinates."""
from .ocr_provider import OCRProvider
from .ocr_result import OCRResult
from .text_region import Point, TextRegion

__all__ = ["OCRProvider", "OCRResult", "Point", "TextRegion"]

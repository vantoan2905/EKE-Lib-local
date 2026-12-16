"""Provider-independent OCR models and contracts."""
from .ocr_provider import OCRProvider
from .ocr_result import OCRResult
from .text_region import Point, TextRegion

__all__ = ["OCRProvider", "OCRResult", "Point", "TextRegion"]

"""Contract that every OCR provider implements."""
from pathlib import Path
from typing import Protocol, runtime_checkable

from .ocr_result import OCRResult


@runtime_checkable
class OCRProvider(Protocol):
    def recognize(self, image: str | Path) -> OCRResult:
        """Recognize one local image file."""
        ...

"""Expose Marker PDF extraction through the shared OCR provider interface."""

from pathlib import Path

from .errors import InvalidImageError
from .models import OCRResult
from .pdf_passer import PDFPasser


class MarkerPDFProvider:
    def recognize(self, image: str | Path) -> OCRResult:
        path = Path(image)
        if path.suffix.lower() != ".pdf":
            raise InvalidImageError("Marker requires a PDF")
        return PDFPasser(path).extract_text()

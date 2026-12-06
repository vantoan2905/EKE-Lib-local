"""Local OCR provider contracts."""
from .errors import InvalidImageError, OCRError, ProviderUnavailableError
from .models import OCRProvider, OCRResult, TextRegion

__all__ = ["InvalidImageError", "OCRError", "OCRProvider", "OCRResult", "ProviderUnavailableError", "TextRegion"]

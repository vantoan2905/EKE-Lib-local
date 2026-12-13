"""Errors exposed by the local OCR library."""
from .invalid_image_error import InvalidImageError
from .ocr_error import OCRError
from .provider_unavailable_error import ProviderUnavailableError

__all__ = ["InvalidImageError", "OCRError", "ProviderUnavailableError"]

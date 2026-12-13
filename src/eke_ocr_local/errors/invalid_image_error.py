"""Error raised for an invalid input image path."""
from .ocr_error import OCRError


class InvalidImageError(OCRError):
    """The input image path is invalid."""

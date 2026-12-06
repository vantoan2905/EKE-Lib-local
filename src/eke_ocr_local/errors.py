"""Errors exposed by the local OCR library."""


class OCRError(Exception):
    """Local OCR failed."""


class ProviderUnavailableError(OCRError):
    """A provider or its runtime is not installed."""


class InvalidImageError(OCRError):
    """The input image path is invalid."""

"""Error raised when a provider or its runtime is not installed."""
from .ocr_error import OCRError


class ProviderUnavailableError(OCRError):
    """A provider or its runtime is not installed."""

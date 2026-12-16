from dataclasses import dataclass


@dataclass(frozen=True)
class MarkdownLocation:
    """Map a Markdown span to a PDF page and a normalized top-left rectangle."""

    start: int  # UTF-16 offsets, as used by browser Markdown parsers
    end: int
    page: int  # One-based PDF page number
    bbox: tuple[float, float, float, float]

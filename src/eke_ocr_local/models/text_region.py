"""One recognized region in image or PDF page coordinates."""
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class TextRegion:
    text: str
    confidence: float | None = None
    polygon: tuple[Point, ...] = ()
    page_id: int | None = None

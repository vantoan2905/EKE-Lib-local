"""One recognized text region in image pixel coordinates."""
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class TextRegion:
    text: str
    confidence: float | None = None
    polygon: tuple[Point, ...] = ()

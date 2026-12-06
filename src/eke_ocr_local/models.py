"""Provider-independent OCR results in image pixel coordinates."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

Point = tuple[float, float]


@dataclass(frozen=True)
class TextRegion:
    text: str
    confidence: float | None = None
    polygon: tuple[Point, ...] = ()


@dataclass(frozen=True)
class OCRResult:
    provider: str
    regions: tuple[TextRegion, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(region.text for region in self.regions)


@runtime_checkable
class OCRProvider(Protocol):
    def recognize(self, image: str | Path) -> OCRResult:
        """Recognize one local image file."""
        ...

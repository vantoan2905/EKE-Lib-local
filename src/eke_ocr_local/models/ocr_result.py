"""Provider-independent OCR result."""
from dataclasses import dataclass, field

from .text_region import TextRegion


@dataclass(frozen=True)
class OCRResult:
    provider: str
    regions: tuple[TextRegion, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(region.text for region in self.regions)

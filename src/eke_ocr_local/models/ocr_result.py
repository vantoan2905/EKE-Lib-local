"""Shared Markdown and JSON views of local OCR results."""
from dataclasses import dataclass, field

from .markdown_location import MarkdownLocation
from .text_region import TextRegion


def _lines_to_markdown(regions: tuple[TextRegion, ...]) -> str:
    """Order recognized lines by position and preserve paragraph breaks."""
    lines = [region for region in regions if region.text.strip()]
    if any(not region.polygon for region in lines):
        return "\n".join(region.text.strip() for region in lines)

    positioned = []
    for region in lines:
        xs, ys = zip(*region.polygon)
        positioned.append((min(ys), min(xs), max(ys), region.text.strip()))

    output = []
    previous_bottom = None
    previous_height = 0
    for top, _, bottom, text in sorted(positioned, key=lambda item: item[:2]):
        height = bottom - top
        if previous_bottom is not None and top - previous_bottom > 0.7 * max(previous_height, height):
            output.append("")
        output.append(text)
        previous_bottom, previous_height = bottom, height
    return "\n".join(output)


@dataclass(frozen=True)
class OCRResult:
    provider: str
    regions: tuple[TextRegion, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)
    markdown: str | None = field(default=None, kw_only=True, repr=False)
    images: dict[str, object] = field(default_factory=dict, kw_only=True, repr=False)
    source_locations: tuple[MarkdownLocation, ...] = field(default=(), kw_only=True, repr=False)

    @property
    def text(self) -> str:
        return "\n".join(region.text for region in self.regions)

    @property
    def md(self) -> str:
        """Use native Markdown when available, otherwise format OCR lines."""
        if self.markdown is not None:
            return self.markdown
        return _lines_to_markdown(self.regions)

    @property
    def json(self) -> dict[str, object]:
        """Return the structured result without binary image data."""
        regions = []
        for region in self.regions:
            item = {
                "text": region.text,
                "confidence": region.confidence,
                "polygon": [[x, y] for x, y in region.polygon],
            }
            if region.page_id is not None:
                item["page_id"] = region.page_id
            regions.append(item)
        return {
            "provider": self.provider,
            "markdown": self.md,
            "text": self.text,
            "regions": regions,
            "metadata": dict(self.metadata),
        }

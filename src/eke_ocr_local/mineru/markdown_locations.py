"""Match rendered MinerU blocks to locations without modifying the Markdown."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from ..models.markdown_location import MarkdownLocation

if TYPE_CHECKING:
    from docvortex.schema import PageInfo, PageBlock


def markdown_locations(
    markdown: str,
    pages: "Iterable[PageInfo]",
    render_block: "Callable[[PageBlock], str]",
) -> tuple[MarkdownLocation, ...]:
    candidates = defaultdict(list)
    for page in pages:
        for block in page.blocks:
            if block.bbox is None:
                continue
            fragment = render_block(block).strip("\n")
            if fragment.strip():
                candidates[fragment].append((page.page_idx + 1, block.bbox))

    starts = defaultdict(list)
    offset = 0
    for chunk in markdown.split("\n\n"):
        starts[chunk].append(offset)
        offset += len(chunk) + 2

    matches = []
    for fragment, sources in candidates.items():
        offsets = starts.get(fragment.split("\n\n", 1)[0], ())
        spans = [
            (start, start + len(fragment)) for start in offsets
            if markdown.startswith(fragment, start)
            and (start + len(fragment) == len(markdown)
                 or markdown.startswith("\n\n", start + len(fragment)))
        ]
        # A continued block can be merged or omitted by the document renderer.
        # Only associate repeated text when every occurrence has a source.
        if len(spans) == len(sources):
            matches.extend(zip(spans, sources))

    locations = []
    previous_end = utf16_end = 0
    for (start, end), (page, bbox) in sorted(matches, key=lambda match: (match[0][0], -match[0][1])):
        if start < previous_end:
            continue
        utf16_start = utf16_end + _utf16_length(markdown[previous_end:start])
        utf16_end = utf16_start + _utf16_length(markdown[start:end])
        locations.append(MarkdownLocation(utf16_start, utf16_end, page, bbox))
        previous_end = end
    return tuple(locations)


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2

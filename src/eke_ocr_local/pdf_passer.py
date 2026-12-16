"""Extract Markdown and text regions from a local PDF with Marker."""
from functools import cache
from pathlib import Path

from .errors import OCRError, ProviderUnavailableError
from .models import OCRResult, TextRegion


@cache
def _get_converter():
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
    except ImportError as exc:
        raise ProviderUnavailableError("Install marker-pdf to process PDFs") from exc

    try:
        return PdfConverter(artifact_dict=create_model_dict())
    except Exception as exc:
        raise OCRError("Could not initialize Marker") from exc


class PDFPasser:
    def __init__(self, pdf_path: str | Path):
        self.pdf_path = Path(pdf_path).expanduser()

    def extract_text(self) -> OCRResult:
        """Build the document once for both Markdown and page-level text regions."""
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF file does not exist: {self.pdf_path}")

        converter = _get_converter()
        try:
            document = converter.build_document(str(self.pdf_path.resolve()))
            renderer = converter.resolve_dependencies(converter.renderer)
            rendered = renderer(document)
            regions = []
            for page in document.pages:
                for block in page.structure_blocks(document):
                    if block.ignore_for_output or block.removed:
                        continue
                    text = block.raw_text(document).strip()
                    if text:
                        regions.append(TextRegion(
                            text,
                            polygon=tuple((x, y) for x, y in block.polygon.polygon),
                            page_id=page.page_id,
                        ))

            metadata = rendered.model_dump(mode="json", include={"metadata"})["metadata"]
            metadata["image_names"] = list(rendered.images)
            metadata["pages"] = len(document.pages)
            return OCRResult(
                "marker",
                tuple(regions),
                metadata,
                markdown=rendered.markdown,
                images=rendered.images,
            )
        except Exception as exc:
            raise OCRError("Marker PDF extraction failed") from exc

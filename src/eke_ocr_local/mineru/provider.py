"""GPU document OCR backed by the local MinerU Basic parser."""

from pathlib import Path
from threading import Lock

from ..errors import OCRError, ProviderUnavailableError
from ..models import OCRResult, TextRegion
from .markdown_locations import markdown_locations


class MinerUProvider:
    """Run one local inference and expose its Markdown and structured text."""

    def __init__(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise ValueError("MinerUProvider requires device='cuda'")
        self.device = device
        self._lock = Lock()

    def recognize(self, image: str | Path) -> OCRResult:
        path = Path(image).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            import torch
            from docvortex.export import (
                materialize_middle,
                validate_materialized_assets,
            )
            from docvortex.render.markdown import render_single_block
            from mineru import parse
            from mineru.config import config
            from mineru.model.runtime.device import (
                get_device,
                resolve_small_model_backend,
            )
            from mineru.parser import ParseResult
            from mineru.render import render_content_list
        except (ImportError, OSError) as exc:
            raise ProviderUnavailableError("Install eke-ocr-local[mineru-gpu]") from exc

        if not torch.cuda.is_available() or get_device().split(":")[0] != self.device:
            raise ProviderUnavailableError(
                "MinerU requires an available NVIDIA CUDA device"
            )
        if resolve_small_model_backend() != "torch":
            raise ProviderUnavailableError("Set MINERU_MODEL_SMALL_BACKEND=torch")
        with self._lock:
            try:
                parsed = parse(path, tier="basic")
                document, images = materialize_middle(parsed.middle_json)
                validate_materialized_assets(document, images)
                exported = ParseResult(middle_json=document)
                markdown = exported.markdown()
                regions = tuple(
                    TextRegion(item["text"], page_id=item.get("page_idx"))
                    for item in render_content_list(document)
                    if item.get("text")
                )
                locations = ()
                if path.suffix.lower() == ".pdf":
                    locations = markdown_locations(
                        markdown,
                        document.pages,
                        lambda block: render_single_block(
                            block, delimiters=config.render.latex_delimiters, asset_base_url=""
                        ),
                    )
                return OCRResult(
                    "mineru",
                    regions,
                    {"pages": len(parsed.pages), "device": self.device},
                    markdown=markdown,
                    images=images,
                    source_locations=locations,
                )
            except (ImportError, OSError) as exc:
                raise ProviderUnavailableError(
                    "Check the MinerU runtime and model files"
                ) from exc
            except Exception as exc:
                raise OCRError("MinerU document recognition failed") from exc

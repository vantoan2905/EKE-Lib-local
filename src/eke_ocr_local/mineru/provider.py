"""GPU document OCR backed by the local MinerU Basic parser."""
from pathlib import Path
from threading import Lock

from ..errors import OCRError, ProviderUnavailableError
from ..models import OCRResult, TextRegion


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
            from mineru import parse
            from mineru.model.runtime.device import (
                get_device,
                resolve_small_model_backend,
            )
            from mineru.render import render_content_list
        except (ImportError, OSError) as exc:
            raise ProviderUnavailableError("Install eke-ocr-local[mineru-gpu]") from exc

        if not torch.cuda.is_available() or get_device().split(":")[0] != self.device:
            raise ProviderUnavailableError("MinerU requires an available NVIDIA CUDA device")
        if resolve_small_model_backend() != "torch":
            raise ProviderUnavailableError("Set MINERU_MODEL_SMALL_BACKEND=torch")
        with self._lock:
            try:
                parsed = parse(path, tier="basic")
                regions = tuple(
                    TextRegion(item["text"], page_id=item.get("page_idx"))
                    for item in render_content_list(parsed.middle_json)
                    if item.get("text")
                )
                return OCRResult(
                    "mineru", regions, {"pages": len(parsed.pages), "device": self.device},
                    markdown=parsed.markdown(),
                )
            except (ImportError, OSError) as exc:
                raise ProviderUnavailableError("Check the MinerU runtime and model files") from exc
            except Exception as exc:
                raise OCRError("MinerU document recognition failed") from exc

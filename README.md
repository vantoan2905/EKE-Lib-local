# Local OCR library

A Python 3.12+ library for local image OCR and PDF extraction. PaddleOCR, Tesseract and Marker return an `OCRResult` with Markdown and JSON views of the same recognition run.

## Install with pip

From the EKE-Ops workspace, use Python 3.12 or later in a virtual environment:

```bash
python -m pip install ./EKE-Lib-local
```

From inside the library repository, use `python -m pip install .`. For
development, use `python -m pip install -e ".[test]"` and run
`python -m pytest`. The distribution name is `eke-ocr-local` and the Python
import name is `eke_ocr_local`.

To distribute a wheel internally, run these commands from the library repository
and copy the resulting `.whl` file to the target environment:

```bash
python -m pip wheel --no-deps --wheel-dir dist .
```

Install the wheel on the target with `python -m pip install /path/to/package.whl`,
using the actual wheel filename.

## Markdown and JSON

Use `result.md` for Markdown and `result.json` for a JSON-compatible Python dictionary.
Reading both properties runs recognition only once.

```python
import json
from pathlib import Path

from eke_ocr_local.pdf_passer import PDFPasser

result = PDFPasser("document.pdf").extract_text()
Path("document.md").write_text(result.md, encoding="utf-8")
Path("document.json").write_text(
    json.dumps(result.json, ensure_ascii=False, indent=2), encoding="utf-8"
)
```

The JSON object contains the same `markdown` as `result.md` plus `provider`, `text`, `regions`, and `metadata`. Each region
has text, a confidence score from 0 to 1 when available, and polygon coordinates.
Image coordinates are in pixels. PDF regions use Marker page coordinates and
include a zero-based `page_id`. The plain text follows the provider's region order.

`PDFPasser.extract_text()` now returns an `OCRResult`. To migrate from tuple
unpacking, use `result.md` and `result.images`. Marker loads on first use and
may download model files. Embedded images stay in `result.images`, keyed by
the filenames referenced in Markdown. Save them alongside the Markdown file
to display them. JSON includes the filenames in `metadata.image_names`.

## Tesseract

Install the Tesseract executable and the language data you need on the host. Then use the installed Python adapter:

```python
from eke_ocr_local.tesseract import TesseractProvider

result = TesseractProvider(language="eng").recognize("page.png")
print(result.md)
print(result.json["regions"])
```

Use `language="vie+eng"` with the corresponding Tesseract language data installed. Each region is a recognized word. Set `executable` to use a specific Tesseract binary and `timeout` to limit execution time.

## PaddleOCR

From the library repository, run `python -m pip install '.[paddle]'` and see the PaddlePaddle installation instructions for the appropriate CPU or GPU runtime. This adapter targets PaddleOCR 3.x:

```python
from eke_ocr_local.paddle import PaddleOCRProvider

result = PaddleOCRProvider(language="en", device="cpu").recognize("page.png")
print(result.md)
print(result.json["regions"])
```

PaddleOCR may download model files on first use. For an offline deployment, supply local model directories through PaddleOCR's initialization options and provision the models in advance. Each region is a recognized text line. The engine is initialized on first use and reused by the provider instance.

## Custom and ONNX/TensorRT models

Import `OCRProvider`, `OCRResult` and `TextRegion` from `eke_ocr_local.models`
and exceptions from `eke_ocr_local.errors`. Each class lives in its own module.
The package root also exports these classes.

Implement `OCRProvider.recognize()` and return an `OCRResult` with `TextRegion`
values and JSON-compatible metadata. Pass `markdown=` to supply native Markdown.
Otherwise the library formats lines using region positions. ONNX and TensorRT
models need an adapter for their preprocessing, output decoding and vocabulary.

## MinerU GPU OCR

The `eke_ocr_local.mineru` module runs MinerU Basic locally on an NVIDIA GPU.
On Linux x86-64 the GPU extra selects PyTorch with CUDA 12.8. From this directory,
install the extra and prepare the model cache once:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-mineru
export MINERU_HOME="$HOME/.cache/eke-mineru"
uv sync --locked --python 3.12 --extra mineru-gpu
uv run --locked --extra mineru-gpu mineru-models-download --tier basic --small-backend torch
```

Run this example as a Python script. The main guard allows MinerU to launch its
page-rendering worker processes.

```python
from eke_ocr_local.mineru import MinerUProvider

if __name__ == "__main__":
    result = MinerUProvider(device="cuda").recognize("document.pdf")
    print(result.md)
    print(result.json)
```

The provider accepts PDFs and document images. The JSON includes the page count,
device, and text regions with zero-based page IDs. Markdown preserves the layout
from MinerU. Applications using EKE-Core or EKE-Skd can select the installed
provider with `OCRConfig(provider="mineru", device="cuda")`.

To use the same module from a GPU-enabled container, start the API with the
`EKE-Server/compose.gpu.yaml` override. The image includes the local library and
CUDA dependencies. From EKE-Server, check the container with:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml run --rm --no-deps api python -c "import torch; from eke_ocr_local.mineru import MinerUProvider; print(torch.cuda.get_device_name(), MinerUProvider().device)"
```

# Local OCR library

A standalone Python library for local image OCR. Providers implement `OCRProvider` and return `OCRResult`, allowing OCR core to integrate them without a dependency on an API service.

Requires Python 3.12 or later. Results contain text regions, optional confidence in the range 0–1 and polygons in image pixel coordinates. This package handles local image files; document conversion, routing and privacy policy belong to higher layers.

## Tesseract

Install the Tesseract executable and the language data you need separately, then install this package with `pip install -e ./ocr_local_lib`. For example:

```python
from eke_ocr_local.tesseract import TesseractProvider

result = TesseractProvider(language="eng").recognize("page.png")
print(result.text)
```

Use `language="vie+eng"` with the corresponding Tesseract language data installed. Each region is a recognized word. Set `executable` to use a specific Tesseract binary and `timeout` to limit execution time.

## PaddleOCR

Install `pip install -e './ocr_local_lib[paddle]'` and see the PaddlePaddle installation instructions for the appropriate CPU or GPU runtime. This adapter targets PaddleOCR 3.x:

```python
from eke_ocr_local.paddle import PaddleOCRProvider

result = PaddleOCRProvider(language="en", device="cpu").recognize("page.png")
print(result.text)
```

PaddleOCR may download model files on first use. For an offline deployment, supply local model directories through PaddleOCR's initialization options and provision the models in advance. Each region is a recognized text line. The engine is initialized on first use and reused by the provider instance.

## Custom and ONNX/TensorRT models

Implement `OCRProvider.recognize()` and return an `OCRResult` with `TextRegion` values. ONNX and TensorRT models have model-specific preprocessing, output decoding and vocabularies; they require an adapter for the chosen model and are not generic OCR engines included here. No core, SDK, REST or MCP integration is included yet.

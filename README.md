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

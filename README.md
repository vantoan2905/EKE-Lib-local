# Local OCR library

A standalone Python library for local image OCR. Providers implement `OCRProvider` and return `OCRResult`, allowing OCR core to integrate them without a dependency on an API service.

Requires Python 3.12 or later. Results contain text regions, optional confidence in the range 0–1 and polygons in image pixel coordinates. This package handles local image files; document conversion, routing and privacy policy belong to higher layers.

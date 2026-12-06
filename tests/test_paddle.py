import sys
from types import SimpleNamespace

import pytest

from eke_ocr_local import OCRError
from eke_ocr_local.paddle import PaddleOCRProvider


def test_paddle_maps_results_and_reuses_engine(tmp_path, monkeypatch):
    image = tmp_path / "page.png"
    image.touch()
    created = []
    class Engine:
        def __init__(self, **kwargs):
            created.append(kwargs)
        def predict(self, path):
            assert path == str(image)
            return [{"rec_texts": ["Hello"], "rec_scores": [0.9],
                     "rec_polys": [[[1, 2], [3, 2], [3, 4], [1, 4]]]}]
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=Engine))
    provider = PaddleOCRProvider(language="en", device="cpu")
    result = provider.recognize(image)
    provider.recognize(image)
    assert len(created) == 1
    assert result.text == "Hello"
    assert result.regions[0].polygon[0] == (1.0, 2.0)
    assert result.regions[0].confidence == 0.9


def test_paddle_rejects_mismatched_results(tmp_path, monkeypatch):
    image = tmp_path / "page.png"
    image.touch()
    engine = SimpleNamespace(predict=lambda _: [{"rec_texts": ["a"], "rec_scores": [], "rec_polys": []}])
    provider = PaddleOCRProvider()
    provider._engine = engine
    with pytest.raises(OCRError):
        provider.recognize(image)

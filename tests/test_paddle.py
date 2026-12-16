import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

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


def test_paddle_markdown_and_json_share_one_prediction(tmp_path):
    image = tmp_path / "page.png"
    image.touch()
    provider = PaddleOCRProvider(language="vi")
    provider._engine = Mock()
    provider._engine.predict.return_value = [{
        "rec_texts": ["Đoạn sau", "Dòng đầu", "Dòng kế"],
        "rec_scores": [0.9, 0.8, 0.7],
        "rec_polys": [
            [[0, 50], [50, 50], [50, 60], [0, 60]],
            [[0, 0], [50, 0], [50, 10], [0, 10]],
            [[0, 12], [50, 12], [50, 22], [0, 22]],
        ],
    }]

    result = provider.recognize(image)
    assert result.md == "Dòng đầu\nDòng kế\n\nĐoạn sau"
    assert provider.to_markdown(result) == result.md
    assert result.json["text"] == result.text == "Đoạn sau\nDòng đầu\nDòng kế"
    assert result.json["metadata"] == {"language": "vi"}
    assert result.json["regions"][0] == {
        "text": "Đoạn sau",
        "confidence": 0.9,
        "polygon": [[0, 50], [50, 50], [50, 60], [0, 60]],
    }
    assert json.loads(json.dumps(result.json, allow_nan=False)) == result.json
    provider._engine.predict.assert_called_once_with(str(image))


def test_paddle_preserves_text_without_coordinates(tmp_path):
    image = tmp_path / "page.png"
    image.touch()
    provider = PaddleOCRProvider()
    provider._engine = Mock()
    provider._engine.predict.return_value = [
        {"rec_texts": ["Xin chào"], "rec_scores": [0.9], "rec_polys": [[]]}
    ]
    assert provider.extract_markdown(image) == "Xin chào"
    provider._engine.predict.return_value = []
    result = provider.recognize(image)
    assert result.md == ""
    assert result.json["regions"] == []


def test_paddle_is_safe_with_concurrent_threads(tmp_path, monkeypatch):
    image = tmp_path / "page.png"
    image.touch()
    created, state = [], {"active": 0, "peak": 0}
    guard = threading.Lock()
    class Engine:
        def __init__(self, **kwargs):
            sleep(0.05)  # widen the window in which a second engine could be created
            created.append(kwargs)
        def predict(self, path):
            with guard:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            sleep(0.02)
            with guard:
                state["active"] -= 1
            return [{"rec_texts": ["Hello"], "rec_scores": [0.9], "rec_polys": [[[1, 2], [3, 2], [3, 4], [1, 4]]]}]
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=Engine))
    provider = PaddleOCRProvider()
    barrier = threading.Barrier(8)
    def call(_):
        barrier.wait()
        return provider.recognize(image).text
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(call, range(8))) == ["Hello"] * 8
    assert len(created) == 1
    assert state["peak"] == 1

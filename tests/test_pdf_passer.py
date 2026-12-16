import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eke_ocr_local import OCRError, OCRResult
from eke_ocr_local import pdf_passer
from eke_ocr_local.pdf_passer import PDFPasser


def test_pdf_returns_both_views_from_one_document(tmp_path, monkeypatch):
    path = tmp_path / "tài liệu.pdf"
    path.touch()
    polygon = [[0, 1], [2, 1], [2, 3], [0, 3]]

    def page(page_id, text):
        block = SimpleNamespace(
            polygon=SimpleNamespace(polygon=polygon),
            raw_text=lambda document: text,
            ignore_for_output=False,
            removed=False,
        )
        return SimpleNamespace(page_id=page_id, structure_blocks=lambda document: [block])

    document = SimpleNamespace(pages=[page(0, "Mục 1"), page(1, "Nội dung")])
    rendered = SimpleNamespace(
        markdown="# Mục 1\n\nNội dung\n\n![](figure.png)",
        images={"figure.png": object()},
        model_dump=lambda **kwargs: {"metadata": {"page_stats": [{"page_id": 0}, {"page_id": 1}]}},
    )
    converter = Mock()
    converter.build_document.return_value = document
    renderer = converter.resolve_dependencies.return_value
    renderer.return_value = rendered
    monkeypatch.setattr(pdf_passer, "_get_converter", lambda: converter)

    result = PDFPasser(path).extract_text()
    assert isinstance(result, OCRResult)
    assert result.md == rendered.markdown
    assert result.images == rendered.images
    payload = json.loads(json.dumps(result.json, allow_nan=False))
    assert payload["provider"] == "marker"
    assert payload["markdown"] == result.md
    assert payload["text"] == "Mục 1\nNội dung"
    assert payload["metadata"]["image_names"] == ["figure.png"]
    assert payload["metadata"]["pages"] == 2
    assert [item["page_id"] for item in payload["regions"]] == [0, 1]
    assert payload["regions"][0]["polygon"] == polygon
    converter.build_document.assert_called_once_with(str(path))
    renderer.assert_called_once_with(document)


def test_missing_pdf_does_not_load_models(tmp_path, monkeypatch):
    load = Mock()
    monkeypatch.setattr(pdf_passer, "_get_converter", load)
    with pytest.raises(FileNotFoundError):
        PDFPasser(tmp_path / "missing.pdf").extract_text()
    load.assert_not_called()


def test_pdf_wraps_conversion_errors(tmp_path, monkeypatch):
    path = tmp_path / "broken.pdf"
    path.touch()
    converter = Mock()
    converter.build_document.side_effect = ValueError("bad PDF")
    monkeypatch.setattr(pdf_passer, "_get_converter", lambda: converter)
    with pytest.raises(OCRError, match="Marker PDF extraction failed") as exc:
        PDFPasser(path).extract_text()
    assert isinstance(exc.value.__cause__, ValueError)

import subprocess
from types import SimpleNamespace

import pytest

from eke_ocr_local import InvalidImageError, OCRError, ProviderUnavailableError
from eke_ocr_local.tesseract import TesseractProvider


def test_tesseract_parses_tsv_and_passes_path_safely(tmp_path, monkeypatch):
    image = tmp_path / "page with spaces.png"
    image.touch()
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stderr="", stdout=(
            "left\ttop\twidth\theight\tconf\ttext\n"
            "2\t3\t10\t5\t87.5\tHello\n0\t0\t0\t0\t-1\t\n"))
    monkeypatch.setattr(subprocess, "run", run)
    result = TesseractProvider(language="vie+eng").recognize(image)
    assert result.text == "Hello"
    assert result.regions[0].confidence == 0.875
    assert result.regions[0].polygon == ((2, 3), (12, 3), (12, 8), (2, 8))
    assert calls[0][0][1] == str(image)
    assert calls[0][0][4] == "vie+eng"


def test_tesseract_reports_input_and_runtime_errors(tmp_path, monkeypatch):
    provider = TesseractProvider()
    with pytest.raises(InvalidImageError):
        provider.recognize(tmp_path / "missing.png")
    image = tmp_path / "image.png"
    image.touch()
    def missing(*args, **kwargs):
        raise FileNotFoundError()
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(ProviderUnavailableError):
        provider.recognize(image)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="bad image", stdout=""))
    with pytest.raises(OCRError, match="bad image"):
        provider.recognize(image)

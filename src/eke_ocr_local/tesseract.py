"""Tesseract CLI adapter; no shell or temporary image upload is used."""
import csv
import io
import subprocess
from pathlib import Path

from ._input import image_path
from .errors import OCRError, ProviderUnavailableError
from .models import OCRResult, TextRegion


class TesseractProvider:
    def __init__(self, *, language: str = "eng", executable: str = "tesseract", timeout: float = 120):
        if not language or timeout <= 0:
            raise ValueError("language must be nonempty and timeout must be positive")
        self.language, self.executable, self.timeout = language, executable, timeout

    def recognize(self, image: str | Path) -> OCRResult:
        path = image_path(image)
        try:
            process = subprocess.run(
                [self.executable, str(path), "stdout", "-l", self.language, "tsv"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=self.timeout, check=False,
            )
        except FileNotFoundError as exc:
            raise ProviderUnavailableError("Tesseract executable was not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise OCRError("Tesseract timed out") from exc
        except OSError as exc:
            raise OCRError("Could not start Tesseract") from exc
        if process.returncode:
            raise OCRError(f"Tesseract failed: {process.stderr.strip()}")
        regions = []
        markdown = []
        previous_line = None
        try:
            for row in csv.DictReader(io.StringIO(process.stdout), delimiter="\t"):
                text = row["text"].strip()
                if not text:
                    continue
                confidence = float(row["conf"])
                x, y, w, h = (int(row[key]) for key in ("left", "top", "width", "height"))
                regions.append(TextRegion(text, confidence / 100 if confidence >= 0 else None,
                                          ((x, y), (x + w, y), (x + w, y + h), (x, y + h))))
                line = tuple(row.get(key) for key in ("page_num", "block_num", "par_num", "line_num"))
                if previous_line is not None:
                    if line == previous_line:
                        markdown.append(" ")
                    elif line[:3] == previous_line[:3]:
                        markdown.append("\n")
                    else:
                        markdown.append("\n\n")
                markdown.append(text)
                previous_line = line
        except (KeyError, ValueError, TypeError) as exc:
            raise OCRError("Tesseract returned invalid TSV output") from exc
        return OCRResult(
            "tesseract", tuple(regions), {"language": self.language}, markdown="".join(markdown)
        )

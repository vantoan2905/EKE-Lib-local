from pathlib import Path

from .errors import InvalidImageError


def image_path(image: str | Path) -> Path:
    path = Path(image).expanduser()
    if not path.is_file():
        raise InvalidImageError(f"Image file does not exist: {path}")
    return path.resolve()

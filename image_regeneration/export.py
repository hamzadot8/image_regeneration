"""Save individuals as picture files."""

from pathlib import Path

import numpy as np
from PIL import Image

from image_regeneration.config import InputError
from image_regeneration.renderers import CpuRenderer


def save_png(renderer: CpuRenderer, genes: np.ndarray, size: int, path: Path) -> None:
    """Draw an individual from its genes with `size` as the longest side and save it."""
    height, width = renderer.target.shape[:2]
    scale = size / max(height, width)
    picture = renderer.render(
        genes[np.newaxis], max(1, round(width * scale)), max(1, round(height * scale))
    )[0]
    try:
        Image.fromarray((picture * 255).round().astype(np.uint8)).save(path)
    except OSError as error:
        raise InputError(f"Cannot write {path}: {error.strerror or error}") from error

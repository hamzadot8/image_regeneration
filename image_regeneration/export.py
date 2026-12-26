"""Save individuals as picture files."""

import base64
import math
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

from image_regeneration.config import InputError
from image_regeneration.images import TEXTURE_SIZE, SvgBlock
from image_regeneration.renderers import CpuRenderer


def _picture_size(renderer: CpuRenderer, size: int) -> tuple[int, int]:
    """Return the width and height of a picture with `size` as the longest side."""
    height, width = renderer.target.shape[:2]
    scale = size / max(height, width)
    return max(1, round(width * scale)), max(1, round(height * scale))


def save_png(renderer: CpuRenderer, genes: np.ndarray, size: int, path: Path) -> None:
    """Draw an individual from its genes with `size` as the longest side and save it."""
    picture = renderer.render(genes[np.newaxis], *_picture_size(renderer, size))[0]
    try:
        Image.fromarray((picture * 255).round().astype(np.uint8)).save(path)
    except OSError as error:
        raise InputError(f"Cannot write {path}: {error.strerror or error}") from error


def save_svg(
    renderer: CpuRenderer,
    blocks: list[SvgBlock],
    genes: np.ndarray,
    size: int,
    path: Path,
) -> None:
    """Save an individual as an SVG that looks like its PNG and stays sharp at any size.

    Each block is stored once, as an image of its own. That keeps the ids and styles of
    different blocks apart, and viewers neither run scripts nor load files from inside it.
    """
    width, height = _picture_size(renderer, size)
    background = bytes((renderer.background * 255).round().astype(np.uint8)).hex()
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" color-interpolation-filters="sRGB">',
        "<defs>",
    ]
    for index, block in enumerate(blocks):
        # Centered on 0, 0 with the same rounding as the block's texture.
        left = (TEXTURE_SIZE - block.width) // 2 - TEXTURE_SIZE // 2
        top = (TEXTURE_SIZE - block.height) // 2 - TEXTURE_SIZE // 2
        parts.append(
            f'<image id="block{index}" x="{left}" y="{top}" width="{block.width}" '
            f'height="{block.height}" href="data:image/svg+xml;base64,'
            f'{base64.b64encode(block.source.encode()).decode()}"/>'
        )
    parts.append(f'</defs>\n<rect width="100%" height="100%" fill="#{background}"/>')
    for index, gene in enumerate(genes.tolist()):
        kind, x, y, scale, rotation, red, green, blue, opacity = gene
        use = (
            f'<use href="#block{int(kind)}" '
            f'transform="translate({x * width:.3f} {y * height:.3f}) '
            f"rotate({math.degrees(rotation):.3f}) "
            f'scale({scale * max(width, height) / TEXTURE_SIZE:.6g})"'
        )
        if renderer.blocks.own_colors[int(kind)]:
            parts.append(f'{use} opacity="{opacity:.4g}"/>')
            continue
        grey = " ".join(f"{factor:.6g}" for factor in blocks[int(kind)].grey)
        # The first matrix puts the block's grey in the red channel and cuts it off at 1.
        parts.append(
            f'<filter id="tint{index}">'
            f'<feColorMatrix values="{grey} 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0"/>'
            f'<feColorMatrix values="{red:.4g} 0 0 0 0 {green:.4g} 0 0 0 0 {blue:.4g} 0 0 0 0 '
            f'0 0 0 {opacity:.4g} 0"/></filter>'
            f'<g filter="url(#tint{index})">{use}/></g>'
        )
    parts.append("</svg>\n")
    try:
        path.write_text("\n".join(parts), encoding="utf-8")
    except OSError as error:
        raise InputError(f"Cannot write {path}: {error.strerror or error}") from error


def check_output(output: Path, inputs: Iterable[Path]) -> None:
    """Raise InputError for a file that cannot be written or is one of the input images."""
    try:
        # samefile also catches the same name in another case, which macOS treats as one file.
        if output.exists() and any(
            # The originals of a resumed run may be gone.
            path.exists() and output.samefile(path)
            for path in inputs
        ):
            raise InputError(f"Output would overwrite an input image: {output}")
        if output.is_dir():
            raise InputError(f"Cannot write {output}: it is a folder")
    except OSError as error:
        raise InputError(f"Cannot write {output}: {error.strerror or error}") from error
    if not os.access(output if output.exists() else output.parent, os.W_OK):
        raise InputError(f"Cannot write {output}: missing folder or no permission")

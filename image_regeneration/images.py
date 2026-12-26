"""Load targets and turn block images into tintable textures."""

import gzip
import io
import math
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import resvg_py
from PIL import Image, ImageOps

from image_regeneration.config import InputError

TEXTURE_SIZE = 512
SMALLEST_TEXTURE = 4
LUMINANCE = np.array([0.2126, 0.7152, 0.0722], np.float32)

# Tags that make resvg open other files.
SVG_IMAGES = {"image", "feImage"}
SVG_ANIMATIONS = {"animate", "animateMotion", "animateTransform", "set"}
PIXELS_PER_UNIT = {
    "": 1,
    "px": 1,
    "in": 96,
    "cm": 96 / 2.54,
    "mm": 96 / 25.4,
    "pt": 96 / 72,
    "pc": 16,
    "em": 16,
    "ex": 8,
}


@dataclass(frozen=True)
class SvgBlock:
    """A block kept as vectors. It matches the block's texture from `load_blocks`."""

    source: str  # SVG document of width x height pixels, the longest being TEXTURE_SIZE
    width: int
    height: int
    grey: tuple[float, ...]  # factors for red, green, blue and alpha, then an offset


def _draw_svg(source: str) -> Image.Image:
    """Draw SVG text at its own size."""
    return Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=source, dpi=96)))


def _svg_length(text: str) -> float | None:
    """Return an SVG length in pixels, or None if it is missing, relative or unreadable."""
    match = re.fullmatch(r"\s*\+?((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-z]*)\s*", text)
    if match is None or match[2] not in PIXELS_PER_UNIT:
        return None
    return float(match[1]) * PIXELS_PER_UNIT[match[2]]


def _read_svg(path: Path, size: int) -> str:
    """Return an SVG file as text that resvg and browsers draw alike.

    It is wrapped in an SVG of whole pixels with `size` as the longest side. Parts that
    resvg skips but a browser would run, animate or show are taken out.
    """
    data = path.read_bytes()
    root = ElementTree.fromstring(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    if root.tag.rpartition("}")[2] != "svg":
        raise ValueError(f"it starts with <{root.tag}>, not <svg>")
    for element in list(root.iter()):
        for name in [name for name in element.attrib if name.startswith("on")]:
            del element.attrib[name]
        for child in element.findall("{*}script") + element.findall("{*}foreignObject"):
            element.remove(child)
        if element.tag.rpartition("}")[2] in SVG_ANIMATIONS:
            # Removing it would also remove the text that follows it.
            element.tag = "metadata"

    width, height = _svg_length(root.get("width", "")), _svg_length(root.get("height", ""))
    try:
        box = [float(number) for number in re.split(r"[\s,]+", root.get("viewBox", "").strip())]
        ratio = box[2] / box[3]
    except (ValueError, IndexError, ZeroDivisionError):
        ratio = 0
    if ratio > 0:
        width = width or (height or box[3]) * ratio
        height = height or width / ratio
    elif not (width and height):
        # resvg measures the drawing itself.
        width, height = _draw_svg(ElementTree.tostring(root, "unicode")).size
    root.set("width", str(width))
    root.set("height", str(height))
    # Only a nested SVG has a position.
    root.attrib.pop("x", None)
    root.attrib.pop("y", None)
    scale = size / max(width, height)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{max(1, round(width * scale))}" '
        f'height="{max(1, round(height * scale))}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none">{ElementTree.tostring(root, "unicode")}</svg>'
    )


def _load_rgba(path: Path, svg_size: int) -> Image.Image:
    """Load a PNG, JPG or SVG. SVGs are drawn with `svg_size` as their longest side."""
    try:
        if path.suffix.lower() == ".svg":
            opened = _draw_svg(_read_svg(path, svg_size))
        else:
            opened = Image.open(path, formats=["PNG", "JPEG"])
        with opened as image:
            upright = ImageOps.exif_transpose(image)
            if upright.mode.startswith("I"):
                # Pillow clips 16-bit greys to white instead of scaling them.
                upright = Image.fromarray((np.asarray(upright) >> 8).astype(np.uint8))
            return upright.convert("RGBA")
    except FileNotFoundError as error:
        raise InputError(f"File not found: {path}") from error
    # Pillow reports damaged files with any of these, depending on where the damage is.
    except (
        OSError,
        ValueError,
        TypeError,
        EOFError,
        zlib.error,
        SyntaxError,
        struct.error,
        Image.DecompressionBombError,
    ) as error:
        raise InputError(f"Cannot read {path} as a PNG, JPG or SVG image: {error}") from error


def load_target(path: Path, resolution: int) -> np.ndarray:
    """Return the target as float32 RGB in 0..1, shape (height, width, 3).

    Transparency is flattened onto white. The longest side is at most `resolution`;
    a smaller PNG or JPG keeps its own size.
    """
    image = _load_rgba(path, resolution)
    flat = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
    flat.thumbnail((resolution, resolution), Image.Resampling.LANCZOS)
    return np.asarray(flat, np.float32) / 255


def shrink(target: np.ndarray, size: int) -> np.ndarray:
    """Return a target from `load_target` with a longest side of at most `size`."""
    image = Image.fromarray((target * 255).round().astype(np.uint8))
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image, np.float32) / 255


def _grey_scale(grey: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
    """Return a divisor and offset that make a block's lightest area white."""
    # The 99th percentile ignores stray bright pixels.
    lightest = float(np.percentile(grey[alpha >= alpha.max() / 2], 99))
    # A black block has no shading to scale up, so it becomes a plain white shape.
    return (lightest, 0) if lightest >= 1 / 255 else (math.inf, 1)


def _load_block(path: Path) -> np.ndarray:
    """Return a block as a square (TEXTURE_SIZE, TEXTURE_SIZE, 2) texture.

    The channels are premultiplied grey and alpha. Grey is scaled so the block's
    lightest area is white. The longest side fills the square, the rest is transparent.
    """
    rgba = np.asarray(_load_rgba(path, TEXTURE_SIZE), np.float32) / 255
    alpha = rgba[..., 3]
    if not alpha.any():
        raise InputError(f"Block {path} is fully transparent.")

    grey = rgba[..., :3] @ LUMINANCE
    divisor, offset = _grey_scale(grey, alpha)
    grey = np.minimum(grey / divisor + offset, 1)

    height, width = alpha.shape
    scale = TEXTURE_SIZE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left, top = (TEXTURE_SIZE - size[0]) // 2, (TEXTURE_SIZE - size[1]) // 2
    texture = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 2), np.float32)
    texture[top : top + size[1], left : left + size[0]] = np.stack(
        [
            Image.fromarray(channel).resize(size, Image.Resampling.BILINEAR)
            for channel in (grey * alpha, alpha)
        ],
        axis=-1,
    )
    return texture


def load_blocks(paths: list[Path]) -> tuple[np.ndarray, ...]:
    """Return all blocks at every texture size, each half the size of the one before.

    Each array has shape (blocks, size + 2, size + 2, 2). The extra texel on every side
    is transparent, so sampling fades out at the block's edge. Small blocks are drawn
    from small textures, which keeps them free of aliasing.
    """
    textures = np.stack([_load_block(path) for path in paths])
    levels = []
    size = TEXTURE_SIZE
    while True:
        levels.append(np.pad(textures, ((0, 0), (1, 1), (1, 1), (0, 0))))
        if size == SMALLEST_TEXTURE:
            return tuple(levels)
        size //= 2
        textures = textures.reshape(len(paths), size, 2, size, 2, 2).mean((2, 4))


def load_svg_blocks(paths: list[Path]) -> list[SvgBlock]:
    """Return all blocks as vectors. Raise InputError if one is a PNG or needs other files."""
    blocks = []
    for path in paths:
        if path.suffix.lower() != ".svg":
            raise InputError(
                f"Cannot export an SVG: block {path} is not an SVG. Save a .png instead."
            )
        rgba = np.asarray(_load_rgba(path, TEXTURE_SIZE), np.float32) / 255
        source = _read_svg(path, TEXTURE_SIZE)
        for element in ElementTree.fromstring(source).iter():
            link = element.get("href", element.get("{http://www.w3.org/1999/xlink}href", "#"))
            if element.tag.rpartition("}")[2] in SVG_IMAGES and not link.strip().startswith(
                ("#", "data:")
            ):
                raise InputError(
                    f"Cannot export an SVG: block {path} links to another file, {link}. "
                    "Embed that image in the block or save a .png instead."
                )
        divisor, offset = _grey_scale(rgba[..., :3] @ LUMINANCE, rgba[..., 3])
        height, width = rgba.shape[:2]
        blocks.append(
            SvgBlock(source, width, height, (*(LUMINANCE / divisor).tolist(), 0, offset))
        )
    return blocks

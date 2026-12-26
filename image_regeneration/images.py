"""Load targets and turn block images into tintable textures."""

import io
import struct
from pathlib import Path

import numpy as np
import resvg_py
from PIL import Image, ImageOps

from image_regeneration.config import InputError

TEXTURE_SIZE = 512
SMALLEST_TEXTURE = 4
LUMINANCE = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _load_rgba(path: Path, svg_size: int) -> Image.Image:
    """Load a PNG, JPG or SVG. SVGs are drawn with `svg_size` as their longest side."""
    try:
        # Check access here, because resvg does not say why it cannot open a file.
        path.open("rb").close()
        if path.suffix.lower() == ".svg":
            source = io.BytesIO(
                resvg_py.svg_to_bytes(
                    svg_path=str(path), width=svg_size, height=svg_size, dpi=96
                )
            )
        else:
            source = path
        with Image.open(source, formats=["PNG", "JPEG"]) as image:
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
    # The 99th percentile ignores stray bright pixels.
    lightest = np.percentile(grey[alpha >= alpha.max() / 2], 99)
    # A black block has no shading to scale up, so it becomes a plain white shape.
    grey = np.minimum(grey / lightest, 1) if lightest >= 1 / 255 else np.ones_like(grey)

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

"""Load targets and turn block images into textures."""

import gzip
import io
import math
import re
import signal
import struct
import subprocess
import sys
import threading
import zlib
from collections.abc import Container, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from image_regeneration.config import InputError

TEXTURE_SIZE = 512
SMALLEST_TEXTURE = 4
CORNERS = 8  # of the outline around a block
LUMINANCE = np.array([0.2126, 0.7152, 0.0722], np.float32)

SVG_NAMESPACE = "http://www.w3.org/2000/svg"
SVG_SECONDS = 30
CANCEL_SECONDS = 0.05
# The alarm also ends a drawing whose app is gone. The default Ctrl+C does not wait for resvg.
DRAW_SVG = f"""
import signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.alarm({SVG_SECONDS})
import resvg_py
try:
    picture = resvg_py.svg_to_bytes(svg_string=sys.stdin.buffer.read().decode(), dpi=96)
except BaseException as error:
    sys.exit(str(error))
sys.stdout.buffer.write(picture)
"""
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


class Blocks(NamedTuple):
    """All blocks at every texture size, each half the size of the one before.

    Each array of `textures` has shape (textures, size + 2, size + 2, 2). The channels are
    premultiplied. A block that may be recolored has one texture, with grey and alpha. One that
    keeps its colors has red and alpha there, and green and blue in a second texture after
    those of all blocks.
    """

    textures: tuple[np.ndarray, ...]
    own_colors: np.ndarray  # index of each block's second texture, 0 if it may be recolored
    outlines: np.ndarray  # from `_outline_blocks`


@dataclass(frozen=True)
class SvgBlock:
    """A block kept as vectors. It matches the block's texture from `load_blocks`."""

    source: str  # SVG document of width x height pixels, the longest being TEXTURE_SIZE
    width: int
    height: int
    grey: tuple[float, ...]  # factors for red, green, blue and alpha, then an offset


def _draw_svg(source: str, cancel: threading.Event | None) -> Image.Image:
    """Draw SVG text at its own size, in a process of its own.

    resvg keeps every thread of its process waiting, and some drawings crash it. Setting
    `cancel` ends the drawing with an error.
    """
    with subprocess.Popen(
        [sys.executable, "-I", "-c", DRAW_SVG],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # Python opens no files that a child would inherit. Without closing them, it need not
        # copy the whole process first, which macOS warns about once there is a window.
        close_fds=False,
    ) as process:
        text = source.encode()
        while True:
            try:
                picture, problem = process.communicate(text, timeout=CANCEL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                text = None  # already on its way
                if cancel is not None and cancel.is_set():
                    process.kill()
                    raise InterruptedError("loading was stopped") from None
            except BaseException:
                process.kill()
                raise
    if process.returncode == -signal.SIGALRM:
        raise ValueError(f"drawing it takes longer than {SVG_SECONDS} seconds")
    if process.returncode < 0:
        raise ValueError("it is too complex to draw")
    if process.returncode > 0:
        raise ValueError(problem.decode(errors="replace").strip().rpartition("\n")[2])
    return Image.open(io.BytesIO(picture))


def _svg_length(text: str) -> float | None:
    """Return an SVG length in pixels, or None if it is missing, relative or unreadable."""
    match = re.fullmatch(r"\s*\+?((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-z]*)\s*", text)
    if match is None or match[2] not in PIXELS_PER_UNIT:
        return None
    return float(match[1]) * PIXELS_PER_UNIT[match[2]]


def _measure_svg(
    root: ElementTree.Element, cancel: threading.Event | None
) -> tuple[float, float]:
    """Return the size resvg gives a drawing that does not state one."""
    tag, root.tag = root.tag, "g"
    drawing = ElementTree.tostring(root, "unicode")
    root.tag = tag
    # Start tiny and zoom in until rounding to whole pixels no longer matters, because a
    # huge drawing at full size would fill the memory. An empty one never grows.
    scale = 2.0**-30
    for _ in range(8):
        width, height = _draw_svg(
            f'<svg xmlns="{SVG_NAMESPACE}"><g transform="scale({scale})">{drawing}</g></svg>',
            cancel,
        ).size
        zoom = 2 ** int(math.log2(2048 / max(width, height)))
        if zoom <= 1:
            break
        scale *= zoom
    return width / scale, height / scale


def _read_svg(path: Path, size: int, cancel: threading.Event | None = None) -> str:
    """Return an SVG file as text that resvg and browsers draw alike.

    The root gets a size in whole pixels, with `size` as the longest side, and a viewBox.
    Scripts, animations and embedded HTML, which resvg skips, are taken out.
    """
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    try:
        # Like resvg, prefer UTF-8 over the encoding the file declares.
        root = ElementTree.fromstring(data.decode("utf-8-sig").lstrip())
    except UnicodeDecodeError:
        root = ElementTree.fromstring(data)
    if root.tag.rpartition("}")[2] != "svg":
        raise ValueError(f"it starts with <{root.tag}>, not <svg>")
    if root.tag == "svg":
        # Browsers need the namespace that resvg can do without.
        root.set("xmlns", SVG_NAMESPACE)
    for element in list(root.iter()):
        for name in [name for name in element.attrib if name.startswith("on")]:
            del element.attrib[name]
        for child in element.findall("{*}script") + element.findall("{*}foreignObject"):
            element.remove(child)
        tag = element.tag.rpartition("}")[2]
        if tag in SVG_ANIMATIONS:
            # Removing it would also remove the text that follows it.
            element.tag = "metadata"
        elif tag == "style" and element.text:
            # Without its keyframes, a CSS animation does nothing.
            element.text = re.sub(r"@(-\w+-)?keyframes", "@unused", element.text, flags=re.I)

    # resvg does not draw these, but browsers do.
    root.set("style", f"{root.get('style', '')};background:none!important;border:0!important")
    transform = root.attrib.pop("transform", "")
    width, height = _svg_length(root.get("width", "")), _svg_length(root.get("height", ""))
    try:
        left, top, box_width, box_height = map(
            float, re.split(r"[\s,]+", root.get("viewBox", "").strip())
        )
    except ValueError:
        box_width = box_height = 0
    if box_width > 0 and box_height > 0:
        ratio = box_width / box_height
        width = width or (height or box_height) * ratio
        height = height or width / ratio
        fills = math.isclose(width / height, ratio, rel_tol=1e-3)
    else:
        if not (width and height):
            measured_width, measured_height = _measure_svg(root, cancel)
            width, height = width or measured_width, height or measured_height
        left, top, box_width, box_height = 0, 0, width, height
        root.set("viewBox", f"0 0 {width} {height}")
        fills = True
    if fills:
        # Rounding to whole pixels must not leave a gap at the edges.
        root.set("preserveAspectRatio", "none")
    if transform:
        # It turns the whole drawing around its center, in pixels of the stated size. Safari
        # ignores it on the root, so it moves to a group and into the units of the viewBox.
        zoom = min(width / box_width, height / box_height)
        x, y = left + box_width / 2, top + box_height / 2
        group = ElementTree.Element(
            f"{{{SVG_NAMESPACE}}}g",
            transform=f"translate({x} {y}) scale({1 / zoom}) {transform} "
            f"scale({zoom}) translate({-x} {-y})",
        )
        group.extend(root)
        root[:] = [group]
    scale = size / max(width, height)
    root.set("width", str(max(1, round(width * scale))))
    root.set("height", str(max(1, round(height * scale))))
    return ElementTree.tostring(root, "unicode")


def load_rgba(
    path: Path, svg_size: int, cancel: threading.Event | None = None
) -> Image.Image:
    """Load a PNG, JPG or SVG. SVGs are drawn with `svg_size` as their longest side."""
    try:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("loading was stopped")
        if path.suffix.lower() == ".svg":
            opened = _draw_svg(_read_svg(path, svg_size, cancel), cancel)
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
    except UnidentifiedImageError as error:
        raise InputError(f"Cannot read {path}: it is not a PNG, JPG or SVG image") from error
    except RecursionError as error:
        raise InputError(f"Cannot read {path}: it is too complex to draw") from error
    # Pillow reports damaged files with any of these, depending on where the damage is.
    except (
        OSError,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        EOFError,
        zlib.error,
        SyntaxError,
        struct.error,
        Image.DecompressionBombError,
    ) as error:
        raise InputError(f"Cannot read {path} as a PNG, JPG or SVG image: {error}") from error


def load_target(
    path: Path, resolution: int, cancel: threading.Event | None = None
) -> np.ndarray:
    """Return the target as float32 RGB in 0..1, shape (height, width, 3).

    Transparency is flattened onto white. The longest side is at most `resolution`;
    a smaller PNG or JPG keeps its own size. Setting `cancel` ends a slow SVG with InputError.
    """
    image = load_rgba(path, resolution, cancel)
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


def _load_block(
    path: Path, cancel: threading.Event | None, keep_colors: bool
) -> list[np.ndarray]:
    """Return a block's textures, as in `Blocks`, of shape (TEXTURE_SIZE, TEXTURE_SIZE, 2).

    Grey is scaled so the block's lightest area is white. The longest side fills the square,
    the rest is transparent.
    """
    rgba = np.asarray(load_rgba(path, TEXTURE_SIZE, cancel), np.float32) / 255
    alpha = rgba[..., 3]
    if not alpha.any():
        raise InputError(f"Block {path} is fully transparent.")

    if keep_colors:
        red, green, blue = (rgba[..., :3] * alpha[..., np.newaxis]).transpose(2, 0, 1)
        channels = [red, alpha, green, blue]
    else:
        grey = rgba[..., :3] @ LUMINANCE
        divisor, offset = _grey_scale(grey, alpha)
        channels = [np.minimum(grey / divisor + offset, 1) * alpha, alpha]

    height, width = alpha.shape
    scale = TEXTURE_SIZE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left, top = (TEXTURE_SIZE - size[0]) // 2, (TEXTURE_SIZE - size[1]) // 2
    texture = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, len(channels)), np.float32)
    texture[top : top + size[1], left : left + size[0]] = np.stack(
        [
            Image.fromarray(channel).resize(size, Image.Resampling.BILINEAR)
            for channel in channels
        ],
        axis=-1,
    )
    return np.split(texture, len(channels) // 2, axis=-1)


def _outline_blocks(textures: Sequence[np.ndarray], count: int) -> np.ndarray:
    """Return an octagon around the visible part of the first `count` textures, at every size.

    Drawing only inside it skips most of a block's transparent pixels. The shape is (sizes,
    count, CORNERS, 2). A corner is (x, y) from the block's center, in fractions of its side,
    and the corners go around clockwise.
    """
    angles = np.arange(CORNERS) * 2 * np.pi / CORNERS
    facing = np.stack([np.cos(angles), np.sin(angles)])
    outlines = np.empty((len(textures), count, CORNERS, 2), np.float32)
    for level, blocks in enumerate(textures):
        middle = (blocks.shape[1] - 1) / 2
        for block in range(count):
            visible = blocks[block, ..., 1] > 0
            rows = np.flatnonzero(visible.any(1))
            # The octagon can only touch the first and last visible texel of a row.
            first = visible[rows].argmax(1)
            last = visible.shape[1] - 1 - visible[rows, ::-1].argmax(1)
            texels = np.stack([np.append(first, last), np.append(rows, rows)], 1) - middle
            # A texel shows up to one texel away on both axes. The 1% is for rounding errors.
            reach = (texels @ facing).max(0) + 1.01 * np.abs(facing).sum(0)
            # Each side ends where it meets the next one, which is turned by 45 degrees.
            along = np.roll(reach, -1) * math.sqrt(2) - reach
            corners = reach * facing + along * np.stack([-facing[1], facing[0]])
            outlines[level, block] = corners.T / (blocks.shape[1] - 2)
    return outlines


def load_blocks(
    paths: list[Path],
    cancel: threading.Event | None = None,
    keep_colors: Container[Path] = (),
) -> Blocks:
    """Return all blocks. Those whose path is in `keep_colors` may not be recolored.

    The extra texel on every side of a texture is transparent, so sampling fades out at the
    block's edge. Small blocks are drawn from small textures, which keeps them free of
    aliasing. `cancel` works as in `load_target`.
    """
    firsts, seconds, own_colors = [], [], []
    for path in paths:
        first, *second = _load_block(path, cancel, path in keep_colors)
        own_colors.append(len(paths) + len(seconds) if second else 0)
        firsts.append(first)
        seconds += second
    textures = np.stack(firsts + seconds)
    levels = []
    size = TEXTURE_SIZE
    while True:
        levels.append(np.pad(textures, ((0, 0), (1, 1), (1, 1), (0, 0))))
        if size == SMALLEST_TEXTURE:
            return Blocks(tuple(levels), np.array(own_colors), _outline_blocks(levels, len(paths)))
        size //= 2
        textures = textures.reshape(len(textures), size, 2, size, 2, 2).mean((2, 4))


def load_svg_blocks(paths: list[Path]) -> list[SvgBlock]:
    """Return all blocks as vectors. Raise InputError if one is a PNG or needs other files."""
    blocks = []
    for path in paths:
        if path.suffix.lower() != ".svg":
            raise InputError(
                f"Cannot export an SVG: block {path} is not an SVG. Save a .png instead."
            )
        rgba = np.asarray(load_rgba(path, TEXTURE_SIZE), np.float32) / 255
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

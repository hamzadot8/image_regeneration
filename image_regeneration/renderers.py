"""Draw individuals and score them against the target."""

import math

import numpy as np
from numba import njit

from image_regeneration.genes import BLOCK, BLUE, GREEN, OPACITY, RED, ROTATION, SCALE, X, Y
from image_regeneration.images import Blocks


def similarity(picture: np.ndarray, target: np.ndarray, background: np.ndarray) -> float:
    """Return 1 for an identical picture and 0 for one no better than the plain background."""
    error = _rmse(picture, target)
    background_error = _rmse(background, target)
    if background_error == 0:
        # Single-color target: count a picture as identical if it is once saved in 8 bits.
        return float(error < 0.5 / 255)
    return max(0.0, 1 - error / background_error)


def _rmse(picture: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((picture - target) ** 2, dtype=np.float64)))


class CpuRenderer:
    """Draws and scores a population, shape (individuals, genes, GENE_SIZE), on one CPU thread."""

    def __init__(self, target: np.ndarray, blocks: Blocks) -> None:
        """Take a target from `load_target` and blocks from `load_blocks`."""
        self.target = target
        self.blocks = blocks
        self.background = target.mean((0, 1), dtype=np.float64).astype(np.float32)

    def render(self, population: np.ndarray, width: int, height: int) -> np.ndarray:
        """Return float32 RGB pictures in 0..1, shape (individuals, height, width, 3)."""
        pictures = np.empty((len(population), height, width, 3), np.float32)
        everything = np.array([0, 0, width, height])
        for picture, genes in zip(pictures, population):
            draw(picture, everything, genes, self.blocks, self.background)
        return pictures

    def score(self, population: np.ndarray) -> np.ndarray:
        """Return each individual's similarity to the target, 0..1, at the target's size."""
        height, width = self.target.shape[:2]
        return np.array(
            [
                similarity(picture, self.target, self.background)
                for picture in self.render(population, width, height)
            ]
        )


@njit(nogil=True, fastmath=True, cache=True)
def squared_error(picture: np.ndarray, target: np.ndarray, area: np.ndarray) -> float:
    """Return the summed squared difference inside an area (left, top, right, bottom).

    Summing in float64 keeps millions of partial updates from drifting off a full sum.
    """
    total = 0.0
    for row in range(area[1], area[3]):
        for column in range(area[0], area[2]):
            for channel in range(3):
                difference = picture[row, column, channel] - target[row, column, channel]
                total += difference * difference
    return total


@njit(nogil=True, fastmath=True, cache=True)
def _placement(
    gene: np.ndarray, textures: tuple[np.ndarray, ...], width: int, height: int
) -> tuple[int, float, float, float, float]:
    """Return a block's texture level, cos, sin, half its side and its reach, in pixels."""
    size = gene[SCALE] * max(height, width)
    level = 0
    while level < len(textures) - 1 and textures[level + 1].shape[1] - 2 >= size:
        level += 1
    texels = textures[level].shape[1] - 2
    cos = np.float32(math.cos(gene[ROTATION]))
    sin = np.float32(math.sin(gene[ROTATION]))
    # Half the block plus the half texel over which its edge fades out.
    half = size * (texels + 1) / (2 * texels)
    return level, cos, sin, half, half * (abs(cos) + abs(sin))


@njit(nogil=True, fastmath=True, cache=True)
def covered_area(
    gene: np.ndarray, blocks: Blocks, width: int, height: int
) -> tuple[int, int, int, int]:
    """Return the pixels a gene can touch as (left, top, right, bottom), empty if none."""
    reach = _placement(gene, blocks.textures, width, height)[4]
    center_x = np.float32(gene[X] * width - 0.5)
    center_y = np.float32(gene[Y] * height - 0.5)
    return (
        max(0, math.ceil(center_x - reach)),
        max(0, math.ceil(center_y - reach)),
        min(width, math.floor(center_x + reach) + 1),
        min(height, math.floor(center_y + reach) + 1),
    )


@njit(nogil=True, fastmath=True, cache=True)
def draw(
    canvas: np.ndarray,
    area: np.ndarray,
    genes: np.ndarray,
    blocks: Blocks,
    background: np.ndarray,
) -> None:
    """Redraw an area (left, top, right, bottom) of the canvas from the background up.

    Each gene's block is blended over it, visiting only the pixels the block covers.
    """
    height, width = canvas.shape[:2]
    area_left, area_top, area_right, area_bottom = area[0], area[1], area[2], area[3]
    for row in range(area_top, area_bottom):
        for column in range(area_left, area_right):
            for channel in range(3):
                canvas[row, column, channel] = background[channel]
    # Taken apart once, because doing it for every gene makes small stages 40% slower.
    textures, own_colors = blocks
    # Reach of a block of size 1, at 45 degrees with the smallest texture's wide edge.
    smallest_texels = textures[-1].shape[1] - 2
    longest_reach = np.float32((smallest_texels + 1) / (2 * smallest_texels) * math.sqrt(2))
    for index in range(len(genes)):
        gene = genes[index]
        # Block center, measured from the center of pixel 0.
        center_x = np.float32(gene[X] * width - 0.5)
        center_y = np.float32(gene[Y] * height - 0.5)
        # Most blocks miss a small area, so rule them out before the slower trigonometry.
        reach = gene[SCALE] * max(height, width) * longest_reach
        if (
            center_x + reach < area_left
            or center_x - reach > area_right
            or center_y + reach < area_top
            or center_y - reach > area_bottom
        ):
            continue
        level, cos, sin, half, reach = _placement(gene, textures, width, height)
        kind = int(gene[BLOCK])
        texture = textures[level][kind]
        place = center_x, center_y, cos, sin, half, reach
        if own_colors[kind]:
            green_blue = textures[level][own_colors[kind]]
            _draw_block(canvas, area, gene, place, texture, green_blue)
        else:
            _draw_block(canvas, area, gene, place, texture, None)


@njit(nogil=True, fastmath=True, cache=True)
def _draw_block(
    canvas: np.ndarray,
    area: np.ndarray,
    gene: np.ndarray,
    place: tuple[float, float, float, float, float, float],
    texture: np.ndarray,
    green_blue: np.ndarray | None,
) -> None:
    """Blend one block over an area, tinted if there is no `green_blue` texture.

    Numba compiles a separate version for None, so tinted blocks do not get slower.

    Canvas pixels are mapped back into the texture and sampled bilinearly, with pixel
    centers at +0.5. The explicit float32 values keep Numba from switching to float64,
    which would be slower.
    """
    height, width = canvas.shape[:2]
    area_left, area_top, area_right, area_bottom = area[0], area[1], area[2], area[3]
    center_x, center_y, cos, sin, half, reach = place
    one = np.float32(1)
    texels = texture.shape[0] - 2
    top = max(area_top, math.ceil(center_y - reach))
    bottom = min(area_bottom, math.floor(center_y + reach) + 1)

    texels_per_pixel = np.float32(texels / (gene[SCALE] * max(height, width)))
    # Texture center in the bordered texture, measured from the center of texel 0.
    middle = np.float32((texels + 1) / 2)
    last = np.float32(texels + 1)
    opacity = gene[OPACITY]
    for row in range(top, bottom):
        dy = np.float32(row) - center_y
        # Clip the row to the rotated square: |slope * dx + offset| <= half on both axes.
        first_x = max(area_left, center_x - reach)
        last_x = min(area_right - 1.0, center_x + reach)
        for slope, offset in ((cos, sin * dy), (-sin, cos * dy)):
            if abs(slope) > 1e-6:
                edge_a = center_x + (-half - offset) / slope
                edge_b = center_x + (half - offset) / slope
                first_x = max(first_x, min(edge_a, edge_b))
                last_x = min(last_x, max(edge_a, edge_b))
        for column in range(math.ceil(first_x), math.floor(last_x) + 1):
            dx = np.float32(column) - center_x
            u = (cos * dx + sin * dy) * texels_per_pixel + middle
            v = (cos * dy - sin * dx) * texels_per_pixel + middle
            u = min(max(u, np.float32(0)), last)
            v = min(max(v, np.float32(0)), last)
            left = min(int(u), texels)
            upper = min(int(v), texels)
            right_part = u - np.float32(left)
            lower_part = v - np.float32(upper)
            w00 = (one - right_part) * (one - lower_part)
            w01 = right_part * (one - lower_part)
            w10 = (one - right_part) * lower_part
            w11 = right_part * lower_part
            grey = opacity * (
                texture[upper, left, 0] * w00
                + texture[upper, left + 1, 0] * w01
                + texture[upper + 1, left, 0] * w10
                + texture[upper + 1, left + 1, 0] * w11
            )
            keep = one - opacity * (
                texture[upper, left, 1] * w00
                + texture[upper, left + 1, 1] * w01
                + texture[upper + 1, left, 1] * w10
                + texture[upper + 1, left + 1, 1] * w11
            )
            if green_blue is None:
                red, green, blue = grey * gene[RED], grey * gene[GREEN], grey * gene[BLUE]
            else:
                red = grey  # the first texture holds red instead
                green = opacity * (
                    green_blue[upper, left, 0] * w00
                    + green_blue[upper, left + 1, 0] * w01
                    + green_blue[upper + 1, left, 0] * w10
                    + green_blue[upper + 1, left + 1, 0] * w11
                )
                blue = opacity * (
                    green_blue[upper, left, 1] * w00
                    + green_blue[upper, left + 1, 1] * w01
                    + green_blue[upper + 1, left, 1] * w10
                    + green_blue[upper + 1, left + 1, 1] * w11
                )
            canvas[row, column, 0] = canvas[row, column, 0] * keep + red
            canvas[row, column, 1] = canvas[row, column, 1] * keep + green
            canvas[row, column, 2] = canvas[row, column, 2] * keep + blue

"""Draw individuals and score them against the target."""

import math
from typing import Protocol

import numpy as np
from numba import njit

from image_regeneration.genes import BLOCK, BLUE, GREEN, OPACITY, RED, ROTATION, SCALE, X, Y


class Renderer(Protocol):
    """Draws and scores a population, shape (individuals, genes, GENE_SIZE)."""

    def render(self, population: np.ndarray, width: int, height: int) -> np.ndarray:
        """Return float32 RGB pictures in 0..1, shape (individuals, height, width, 3)."""
        ...

    def score(self, population: np.ndarray) -> np.ndarray:
        """Return each individual's similarity to the target, 0..1, at the target's size."""
        ...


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
    """Renderer that runs compiled code on one CPU thread."""

    def __init__(self, target: np.ndarray, blocks: tuple[np.ndarray, ...]) -> None:
        """Take a target from `load_target` and blocks from `load_blocks`."""
        self.target = target
        self.blocks = blocks
        self.background = target.mean((0, 1), dtype=np.float64).astype(np.float32)

    def render(self, population: np.ndarray, width: int, height: int) -> np.ndarray:
        """See Renderer.render."""
        pictures = np.empty((len(population), height, width, 3), np.float32)
        pictures[:] = self.background
        for picture, genes in zip(pictures, population):
            _draw(picture, genes, self.blocks)
        return pictures

    def score(self, population: np.ndarray) -> np.ndarray:
        """See Renderer.score."""
        height, width = self.target.shape[:2]
        return np.array(
            [
                similarity(picture, self.target, self.background)
                for picture in self.render(population, width, height)
            ]
        )


@njit(nogil=True, fastmath=True, cache=True)
def _draw(canvas: np.ndarray, genes: np.ndarray, blocks: tuple[np.ndarray, ...]) -> None:
    """Blend each gene's block over the canvas, visiting only the pixels it covers.

    Canvas pixels are mapped back into the texture and sampled bilinearly, with pixel
    centers at +0.5. The explicit float32 values keep Numba from switching to float64,
    which would be slower and would not match a GPU.
    """
    height, width = canvas.shape[:2]
    one = np.float32(1)
    for index in range(len(genes)):
        gene = genes[index]
        size = gene[SCALE] * max(height, width)
        level = 0
        while level < len(blocks) - 1 and blocks[level + 1].shape[1] - 2 >= size:
            level += 1
        texture = blocks[level][int(gene[BLOCK])]
        texels = texture.shape[0] - 2

        cos = np.float32(math.cos(gene[ROTATION]))
        sin = np.float32(math.sin(gene[ROTATION]))
        # Block center, measured from the center of pixel 0.
        center_x = np.float32(gene[X] * width - 0.5)
        center_y = np.float32(gene[Y] * height - 0.5)
        # Half the block plus the half texel over which its edge fades out.
        half = size * (texels + 1) / (2 * texels)
        reach = half * (abs(cos) + abs(sin))
        top = max(0, math.ceil(center_y - reach))
        bottom = min(height, math.floor(center_y + reach) + 1)

        texels_per_pixel = np.float32(texels / size)
        # Texture center in the bordered texture, measured from the center of texel 0.
        middle = np.float32((texels + 1) / 2)
        last = np.float32(texels + 1)
        opacity = gene[OPACITY]
        for row in range(top, bottom):
            dy = np.float32(row) - center_y
            # Clip the row to the rotated square: |slope * dx + offset| <= half on both axes.
            first_x = max(0.0, center_x - reach)
            last_x = min(width - 1.0, center_x + reach)
            for slope, offset in ((cos, sin * dy), (-sin, cos * dy)):
                if abs(slope) > 1e-6:
                    edge_a = center_x + (-half - offset) / slope
                    edge_b = center_x + (half - offset) / slope
                    first_x = max(first_x, min(edge_a, edge_b))
                    last_x = min(last_x, max(edge_a, edge_b))
                elif abs(offset) > half:
                    last_x = -1.0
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
                canvas[row, column, 0] = canvas[row, column, 0] * keep + grey * gene[RED]
                canvas[row, column, 1] = canvas[row, column, 1] * keep + grey * gene[GREEN]
                canvas[row, column, 2] = canvas[row, column, 2] * keep + grey * gene[BLUE]

"""Gene layout and random individuals.

An individual is a float32 array of shape (genes, GENE_SIZE), drawn from first to last.
Nothing in it depends on the canvas resolution, so it can be drawn at any size.
"""

import numpy as np
from numba import njit

from image_regeneration.config import Settings

BLOCK = 0  # index of the block image
X = 1  # block center, fraction of the canvas width
Y = 2  # block center, fraction of the canvas height
SCALE = 3  # block's longest side, fraction of the canvas's longest side
ROTATION = 4  # radians, clockwise
RED = 5  # tint, 0..1, followed by green and blue. Unused if the block keeps its own colors
GREEN = 6
BLUE = 7
OPACITY = 8  # 0..1
GENE_SIZE = 9


def scale_limits(settings: Settings, target: np.ndarray) -> tuple[float, float]:
    """Return the smallest and largest SCALE a gene may have on this target."""
    smallest = settings.min_block_px / max(target.shape[:2])
    # On a tiny target the pixel minimum can exceed the fraction maximum.
    return smallest, max(smallest, settings.max_block_fraction)


def random_individual(
    settings: Settings, block_kinds: int, target: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return randomly placed blocks, tinted from the target or at random."""
    genes = np.empty((settings.block_count, GENE_SIZE), np.float32)
    randomize(
        genes,
        block_kinds,
        scale_limits(settings, target),
        target,
        settings.colors_from_target,
        rng,
    )
    return genes


@njit(nogil=True, cache=True)
def randomize(
    genes: np.ndarray,
    block_kinds: int,
    limits: tuple[float, float],
    target: np.ndarray,
    colors_from_target: bool,
    rng: np.random.Generator,
) -> None:
    """Overwrite every gene with a random one."""
    smallest, largest = limits
    for gene in genes:
        gene[BLOCK] = rng.integers(0, block_kinds)
        gene[X] = rng.random()
        gene[Y] = rng.random()
        gene[SCALE] = smallest * (largest / smallest) ** rng.random()
        gene[ROTATION] = rng.uniform(0, 2 * np.pi)
        tint(gene, target, colors_from_target, rng)
        gene[OPACITY] = rng.uniform(0.3, 1)


@njit(nogil=True, cache=True)
def tint(
    gene: np.ndarray, target: np.ndarray, colors_from_target: bool, rng: np.random.Generator
) -> None:
    """Give a gene the target's color at its center, or a random one."""
    if colors_from_target:
        height, width = target.shape[:2]
        # A position can round up to exactly 1.0, one past the last pixel.
        row = min(int(gene[Y] * height), height - 1)
        column = min(int(gene[X] * width), width - 1)
        gene[RED : BLUE + 1] = target[row, column]
    else:
        for channel in (RED, GREEN, BLUE):
            gene[channel] = rng.random()

"""Gene layout and random individuals.

An individual is a float32 array of shape (genes, GENE_SIZE), drawn from first to last.
Nothing in it depends on the canvas resolution, so it can be drawn at any size.
"""

import numpy as np

from image_regeneration.config import Settings

# Numba caches compiled code per source file, so delete __pycache__ after changing these.
BLOCK = 0  # index of the block image
X = 1  # block center, fraction of the canvas width
Y = 2  # block center, fraction of the canvas height
SCALE = 3  # block's longest side, fraction of the canvas's longest side
ROTATION = 4  # radians, clockwise
RED = 5  # tint, 0..1, followed by green and blue
GREEN = 6
BLUE = 7
OPACITY = 8  # 0..1
GENE_SIZE = 9


def random_individual(
    settings: Settings, block_kinds: int, target: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return randomly placed blocks, tinted from the target or at random."""
    count = settings.block_count
    height, width = target.shape[:2]
    smallest = settings.min_block_px / max(height, width)
    # On a tiny target the pixel minimum can exceed the fraction maximum.
    largest = max(smallest, settings.max_block_fraction)

    genes = np.empty((count, GENE_SIZE), np.float32)
    genes[:, BLOCK] = rng.integers(block_kinds, size=count)
    genes[:, [X, Y]] = rng.random((count, 2))
    genes[:, SCALE] = smallest * (largest / smallest) ** rng.random(count)
    genes[:, ROTATION] = rng.uniform(0, 2 * np.pi, count)
    if settings.colors_from_target:
        # A position can round up to exactly 1.0, one past the last pixel.
        rows = np.minimum(genes[:, Y] * height, height - 1).astype(int)
        columns = np.minimum(genes[:, X] * width, width - 1).astype(int)
        genes[:, RED : BLUE + 1] = target[rows, columns]
    else:
        genes[:, RED : BLUE + 1] = rng.random((count, 3))
    genes[:, OPACITY] = rng.uniform(0.3, 1, count)
    return genes

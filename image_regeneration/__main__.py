"""Command line entry point: python -m image_regeneration TARGET BLOCK... -o OUTPUT."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from image_regeneration.config import InputError, Settings
from image_regeneration.genes import random_individual
from image_regeneration.images import load_blocks, load_target
from image_regeneration.renderers import CpuRenderer, Renderer

logger = logging.getLogger("image_regeneration")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m image_regeneration",
        description="Draw a target picture out of randomly placed, tinted blocks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("target", type=Path, help="PNG, JPG or SVG picture to rebuild")
    parser.add_argument("blocks", type=Path, nargs="+", help="PNG or SVG block images")
    parser.add_argument("-o", "--output", type=Path, required=True, help="PNG file to write")
    parser.add_argument(
        "--block-count", type=int, default=Settings.block_count, help="number of blocks"
    )
    parser.add_argument(
        "--resolution", type=int, default=Settings.resolution, help="longest side in pixels"
    )
    parser.add_argument(
        "--min-block-px", type=float, default=Settings.min_block_px, help="smallest block size"
    )
    parser.add_argument(
        "--max-block-fraction",
        type=float,
        default=Settings.max_block_fraction,
        help="largest block size, as a fraction of the longest side",
    )
    parser.add_argument(
        "--random-colors", action="store_true", help="ignore the target's colors when tinting"
    )
    parser.add_argument(
        "--seed", type=int, default=Settings.seed, help="same seed, same picture"
    )
    return parser.parse_args(argv)


def _run(args: argparse.Namespace) -> None:
    """Draw one random individual, save it and log its similarity."""
    settings = Settings(
        block_count=args.block_count,
        resolution=args.resolution,
        min_block_px=args.min_block_px,
        max_block_fraction=args.max_block_fraction,
        colors_from_target=not args.random_colors,
        seed=args.seed,
    )
    if args.output.suffix.lower() != ".png":
        raise InputError(f"Output must be a .png file, got {args.output}")

    target = load_target(args.target, settings.resolution)
    renderer: Renderer = CpuRenderer(target, load_blocks(args.blocks))
    population = random_individual(
        settings, len(args.blocks), target, np.random.default_rng(settings.seed)
    )[np.newaxis]
    height, width = target.shape[:2]
    picture = renderer.render(population, width, height)[0]
    try:
        # samefile also catches the same name in another case, which macOS treats as one file.
        if args.output.exists() and any(
            args.output.samefile(path) for path in (args.target, *args.blocks)
        ):
            raise InputError(f"Output would overwrite an input image: {args.output}")
        Image.fromarray((picture * 255).round().astype(np.uint8)).save(args.output)
    except OSError as error:
        raise InputError(f"Cannot write {args.output}: {error.strerror or error}") from error
    logger.info("Similarity: %.1f%%", renderer.score(population)[0] * 100)
    logger.info("Saved %s (%d x %d px)", args.output, width, height)


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        _run(_parse_args(argv))
    except InputError as error:
        logger.error("Error: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

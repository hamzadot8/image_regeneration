"""Command line entry point: python -m image_regeneration TARGET BLOCK... -o OUTPUT."""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from image_regeneration.config import InputError, Settings
from image_regeneration.engine import Island
from image_regeneration.export import save_png, save_svg
from image_regeneration.images import load_blocks, load_svg_blocks, load_target
from image_regeneration.renderers import CpuRenderer

LOG_SECONDS = 2
BATCH_SECONDS = 0.2

logger = logging.getLogger("image_regeneration")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m image_regeneration",
        description="Rebuild a target picture out of tinted, overlapping blocks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("target", type=Path, help="PNG, JPG or SVG picture to rebuild")
    parser.add_argument("blocks", type=Path, nargs="+", help="PNG or SVG block images")
    parser.add_argument("-o", "--output", type=Path, required=True, help="PNG or SVG file to write")
    parser.add_argument(
        "--block-count", type=int, default=Settings.block_count, help="number of blocks"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=Settings.resolution,
        help="longest side in pixels in the final stage",
    )
    parser.add_argument(
        "--output-size",
        type=int,
        default=argparse.SUPPRESS,
        help="longest side of the saved picture in pixels (default: the size of the final stage)",
    )
    parser.add_argument(
        "--generations", type=int, default=Settings.generations, help="length of the run"
    )
    parser.add_argument(
        "--population", type=int, default=Settings.population, help="number of individuals"
    )
    parser.add_argument(
        "--mutated-genes",
        type=int,
        default=Settings.mutated_genes,
        help="blocks changed in each mutated child",
    )
    parser.add_argument(
        "--min-block-px",
        type=float,
        default=Settings.min_block_px,
        help="smallest block size, in pixels of the current stage",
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


def _check_output(args: argparse.Namespace) -> None:
    """Raise InputError for an output that cannot be saved, before a long run is wasted."""
    output: Path = args.output
    try:
        # samefile also catches the same name in another case, which macOS treats as one file.
        if output.exists() and any(output.samefile(path) for path in (args.target, *args.blocks)):
            raise InputError(f"Output would overwrite an input image: {output}")
        if output.is_dir():
            raise InputError(f"Cannot write {output}: it is a folder")
    except OSError as error:
        raise InputError(f"Cannot write {output}: {error.strerror or error}") from error
    if not os.access(output if output.exists() else output.parent, os.W_OK):
        raise InputError(f"Cannot write {output}: missing folder or no permission")


def _evolve(island: Island) -> None:
    """Run the island to the end, logging every few seconds and when the size changes."""
    total = island.settings.generations

    def log_progress() -> None:
        logger.info(
            "Generation %d of %d at %d px: similarity %.1f%%",
            island.generation,
            total,
            max(island.renderer.target.shape[:2]),
            island.renderer.score(island.best[np.newaxis])[0] * 100,
        )

    log_progress()
    logged, stage = time.perf_counter(), island.renderer
    batch = 1
    while island.generation < total:
        started = time.perf_counter()
        if started - logged >= LOG_SECONDS or island.renderer is not stage:
            log_progress()
            logged, stage = started, island.renderer
        island.evolve(batch)
        elapsed = time.perf_counter() - started
        batch = min(2 * batch, int(batch * BATCH_SECONDS / elapsed) + 1)
    log_progress()


def _run(args: argparse.Namespace) -> None:
    """Evolve one island and save its best individual."""
    settings = Settings(
        block_count=args.block_count,
        resolution=args.resolution,
        min_block_px=args.min_block_px,
        max_block_fraction=args.max_block_fraction,
        colors_from_target=not args.random_colors,
        population=args.population,
        generations=args.generations,
        mutated_genes=args.mutated_genes,
        seed=args.seed,
    )
    output_type = args.output.suffix.lower()
    if output_type not in (".png", ".svg"):
        raise InputError(f"Output must be a .png or .svg file, got {args.output}")

    renderer = CpuRenderer(
        load_target(args.target, settings.resolution), load_blocks(args.blocks)
    )
    output_size = getattr(args, "output_size", max(renderer.target.shape[:2]))
    if not 1 <= output_size <= 4096:
        raise InputError(f"Output size must be from 1 to 4096 px, got {output_size}.")
    _check_output(args)
    svg_blocks = load_svg_blocks(args.blocks) if output_type == ".svg" else []

    island = Island(settings, renderer, np.random.default_rng(settings.seed))
    _evolve(island)
    if output_type == ".svg":
        save_svg(renderer, svg_blocks, island.best, output_size, args.output)
    else:
        save_png(renderer, island.best, output_size, args.output)
    logger.info("Saved %s", args.output)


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

"""Entry point. It opens the window, or works on the command line when there are arguments.

python -m image_regeneration
python -m image_regeneration TARGET BLOCK... -o OUTPUT
python -m image_regeneration --resume -o OUTPUT
"""

import argparse
import logging
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np

from image_regeneration import checkpoint, memory
from image_regeneration.config import InputError, Settings
from image_regeneration.export import check_output, save_png, save_svg
from image_regeneration.images import load_blocks, load_svg_blocks, load_target
from image_regeneration.islands import Run
from image_regeneration.renderers import CpuRenderer

LOG_SECONDS = 2

logger = logging.getLogger("image_regeneration")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m image_regeneration",
        description="Rebuild a target picture out of tinted, overlapping blocks. "
        "Without any arguments, a window opens instead.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,  # a shortened --resume would get past the check below
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="PNG or SVG file to write")
    parser.add_argument(
        "--output-size",
        type=int,
        default=argparse.SUPPRESS,
        help="longest side of the saved picture in pixels (default: the size of the final stage)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=argparse.SUPPRESS,
        help="continue the latest run, with its images and settings; takes only the options above",
    )
    if "--resume" in argv:
        # Without the other arguments, giving one is an error instead of being ignored.
        return parser.parse_args(argv)
    parser.add_argument("target", type=Path, help="PNG, JPG or SVG picture to rebuild")
    parser.add_argument("blocks", type=Path, nargs="+", help="PNG or SVG block images")
    parser.add_argument(
        "--block-count", type=int, default=Settings.block_count, help="number of blocks"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=Settings.resolution,
        help="working resolution: longest side in pixels in the final stage",
    )
    parser.add_argument(
        "--generations", type=int, default=Settings.generations, help="length of the run"
    )
    parser.add_argument(
        "--islands",
        type=int,
        default=Settings.islands,
        help="populations that evolve at the same time",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=Settings.population,
        help="island population: number of individuals on each island",
    )
    parser.add_argument(
        "--migration-interval",
        type=int,
        default=Settings.migration_interval,
        help="generations between copies of each island's best to the next island",
    )
    parser.add_argument(
        "--mutated-genes",
        type=int,
        default=Settings.mutated_genes,
        help="mutation rate: blocks changed in each mutated child",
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
        "--keep-colors",
        action="extend",
        type=Path,
        nargs="*",
        metavar="BLOCK",
        default=argparse.SUPPRESS,
        help="blocks to show in their original colors, by path or file name; without names, all "
        "blocks (default: every block may be recolored)",
    )
    parser.add_argument(
        "--seed", type=int, default=Settings.seed, help="same seed, same picture"
    )
    return parser.parse_args(argv)


def _evolve(run: Run, generations: int) -> tuple[np.ndarray, bool]:
    """Return the best genes of a run and whether it failed, logging progress.

    Ctrl+C ends the run early.
    """
    logged, size = -math.inf, 0
    try:
        run.start()
        while True:
            update = run.updates.get()
            if update.error is not None:
                if update.genes is None:
                    raise update.error
                logger.error(
                    "The run failed, saving the best picture so far", exc_info=update.error
                )
                return update.genes, True
            if (
                update.finished
                or update.size != size
                or update.elapsed - logged >= LOG_SECONDS
            ):
                logged, size = update.elapsed, update.size
                logger.info(
                    "Generation %d of %d at %d px: similarity %.1f%%, %d generations/s",
                    update.generation,
                    generations,
                    update.size,
                    update.similarity * 100,
                    update.generations_per_second,
                )
            if update.finished:
                return update.genes, False
    except KeyboardInterrupt:
        genes = run.stop()
        if genes is None:
            raise
        logger.info(
            "Stopped early, saving the best picture so far%s",
            ". --resume continues this run" if run.saved else "",
        )
        return genes, False
    finally:
        run.stop()


def _check_memory(
    args: argparse.Namespace,
    settings: Settings,
    target: np.ndarray,
    block_images: int,
    keeping_colors: int,
) -> None:
    """Log the estimated memory of a run, with a warning if it is heavy.

    Raise InputError if it cannot fit.
    """
    height, width = target.shape[:2]
    # An SVG has no pixels to draw.
    is_png = args.output.suffix.lower() == ".png"
    output_size = getattr(args, "output_size", None) if is_png else None
    run = settings, width, height, block_images, output_size, keeping_colors
    logger.info("Estimated memory: %s", memory.estimate(*run))
    if warning := memory.check(*run, resumed="resume" in args):
        logger.warning("Warning: %s", warning)


def _keeping_colors(args: argparse.Namespace) -> set[Path]:
    """Return the paths of the blocks that may not be recolored."""
    if "keep_colors" not in args:
        return set()
    if not args.keep_colors:
        return set(args.blocks)
    keeping = set()
    for name in args.keep_colors:
        found = {path for path in args.blocks if path.resolve() == name.resolve()} or {
            path for path in args.blocks if path.name == str(name)
        }
        if not found:
            raise InputError(f"Cannot keep the colors of {name}: it is not one of the blocks.")
        keeping |= found
    return keeping


def _load_inputs(
    args: argparse.Namespace,
) -> tuple[Settings, CpuRenderer, tuple[Path, bytes], list[tuple[Path, bytes]]]:
    """Return the parts of a Checkpoint that a new run has from the start."""
    settings = Settings(
        block_count=args.block_count,
        resolution=args.resolution,
        min_block_px=args.min_block_px,
        max_block_fraction=args.max_block_fraction,
        colors_from_target=not args.random_colors,
        islands=args.islands,
        population=args.population,
        generations=args.generations,
        migration_interval=args.migration_interval,
        mutated_genes=args.mutated_genes,
        seed=args.seed,
    )
    keeping = _keeping_colors(args)
    target = load_target(args.target, settings.resolution)
    # First, as many blocks alone can be heavy.
    _check_memory(
        args, settings, target, len(args.blocks), sum(path in keeping for path in args.blocks)
    )
    return (
        settings,
        CpuRenderer(target, load_blocks(args.blocks, keep_colors=keeping)),
        (args.target.absolute(), args.target.read_bytes()),
        [(path.absolute(), path.read_bytes()) for path in args.blocks],
    )


def _run(args: argparse.Namespace) -> int:
    """Evolve all islands, save the best individual and return the exit code."""
    output_type = args.output.suffix.lower()
    if output_type not in (".png", ".svg"):
        raise InputError(f"Output must be a .png or .svg file, got {args.output}")
    output_size = getattr(args, "output_size", None)
    if output_size is not None and not 1 <= output_size <= 4096:
        raise InputError(f"Output size must be from 1 to 4096 px, got {output_size}.")
    resume = "resume" in args
    settings, renderer, target_file, block_files, state = (
        checkpoint.load() if resume else (*_load_inputs(args), None)
    )
    # Before the long run, so that it is not wasted.
    check_output(args.output, [path for path, _ in (target_file, *block_files)])
    if output_type == ".png":
        svg_blocks = []
    elif resume:
        svg_blocks = checkpoint.svg_blocks(block_files)
    else:
        svg_blocks = load_svg_blocks(args.blocks)

    if state:
        own_colors = renderer.blocks.own_colors
        _check_memory(
            args, settings, renderer.target, len(own_colors), np.count_nonzero(own_colors)
        )
        logger.info(
            "Resuming at generation %d of %d", state.history[-1].generation, settings.generations
        )
    run = Run(
        settings,
        renderer,
        state,
        partial(checkpoint.save, settings, renderer, target_file, block_files),
    )
    genes, failed = _evolve(run, settings.generations)
    output_size = output_size or max(renderer.target.shape[:2])
    if output_type == ".svg":
        save_svg(renderer, svg_blocks, genes, output_size, args.output)
    else:
        save_png(renderer, genes, output_size, args.output)
    logger.info("Saved %s", args.output)
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    """Open the window or run the command line, and return the exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argv = sys.argv[1:] if argv is None else argv
    try:
        if not argv:
            # Imported here so that the command line works without Tk.
            from image_regeneration.ui import Window

            Window().run()
            return 0
        return _run(_parse_args(argv))
    except InputError as error:
        logger.error("Error: %s", error)
        return 1
    except KeyboardInterrupt:
        logger.info("Stopped, nothing was saved")
        return 130


if __name__ == "__main__":
    sys.exit(main())

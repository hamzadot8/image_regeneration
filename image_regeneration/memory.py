"""Estimate the memory of a run before it starts, and warn or refuse when it is too much."""

import ctypes
import os
from dataclasses import replace
from typing import NamedTuple

from image_regeneration.config import InputError, Settings
from image_regeneration.engine import smaller_stages
from image_regeneration.genes import GENE_SIZE
from image_regeneration.images import SMALLEST_TEXTURE, TEXTURE_SIZE
from image_regeneration.islands import MAX_HISTORY, MAX_HISTORY_BYTES, SCORE_SIZE

FLOAT = 4  # bytes
# Python, the libraries and compiled code, measured. Compiling, once after each update, briefly
# takes about 200 MB more.
APP = 130 * 2**20
HEAVY = 0.5  # share of the Mac's memory that leaves other apps enough room
MOST = 0.75  # share of the Mac's memory; macOS itself needs most of the rest


class Estimate(NamedTuple):
    """Peak memory of a run in bytes, by what needs it. The total is their sum."""

    pictures: int  # canvases of all individuals, targets and copies
    genes: int  # populations, history and copies for updates and checkpoints
    blocks: int  # block images
    app: int

    def __str__(self) -> str:
        """Return the total and its parts in words."""
        return (
            f"{readable(sum(self))} ({readable(self.pictures)} pictures, "
            f"{readable(self.genes)} genes, {readable(self.blocks)} block images, "
            f"{readable(self.app)} app)"
        )


def readable(size: float) -> str:
    """Return a number of bytes in MB or GB, counted like macOS counts memory."""
    return f"{size / 2**30:.1f} GB" if size >= 2**30 else f"{size / 2**20:.0f} MB"


def estimate(
    settings: Settings,
    width: int,
    height: int,
    block_images: int,
    output_size: int | None = None,
    keeping_colors: int = 0,
) -> Estimate:
    """Return the peak memory of a run on a target of this size, without loading anything.

    A target larger than the resolution counts as shrunk to it. `output_size` is the longest
    side of the PNG saved at the end, the size of the final stage by default. `keeping_colors`
    is how many of the block images may not be recolored.
    """
    longest = max(width, height)

    def picture(size: int) -> float:
        return 3 * FLOAT * width * height * (size / longest) ** 2

    final = min(longest, settings.resolution)
    smaller = [size for size, _ in smaller_stages(settings, final)]
    individuals = settings.islands * settings.population
    # Each island also has a scratch canvas or a migrant. The last one is the target.
    pictures = (individuals + settings.islands + 1) * picture(final)
    # Saving happens while the canvases are still there. A PNG takes the picture, two scaled
    # copies and two of one byte per value, one of them padded. A checkpoint takes less.
    pictures += (3 + 1 / 4 + 1 / 3) * picture(max(final, output_size or 0))
    pictures += 4 * picture(min(final, SCORE_SIZE))  # scoring for updates
    pictures += settings.islands * sum(map(picture, smaller))  # targets
    if smaller:
        # The canvases of a stage are only freed once those of the next are drawn.
        pictures += individuals * picture(smaller[-1])
        # macOS holds on to what each thread used to shrink the target.
        pictures += min(settings.islands, os.process_cpu_count() or 1) * picture(final)

    genes = settings.block_count * GENE_SIZE * FLOAT
    texture_sizes = [TEXTURE_SIZE]
    while texture_sizes[-1] > SMALLEST_TEXTURE:
        texture_sizes.append(texture_sizes[-1] // 2)
    return Estimate(
        pictures=int(pictures),
        genes=(
            # In the island, its last two published states, the one being saved, the copy for
            # its file, and the checkpoint a resumed run came from.
            6 * individuals * genes
            # Each island's child, last two bests and the one in the latest update.
            + 4 * settings.islands * genes
            # Kept, and copied for the file.
            + 2 * min(MAX_HISTORY * genes, max(2 * genes, MAX_HISTORY_BYTES))
        ),
        # Grey and alpha, or twice that for a block in its own colors. Loading makes three
        # copies of the largest size and two of the others, and macOS holds on to that memory.
        blocks=(block_images + keeping_colors)
        * 2
        * FLOAT
        * (TEXTURE_SIZE**2 + 2 * sum((size + 2) ** 2 for size in texture_sizes)),
        app=APP,
    )


def check(
    settings: Settings,
    width: int,
    height: int,
    block_images: int,
    output_size: int | None = None,
    keeping_colors: int = 0,
    resumed: bool = False,
) -> str | None:
    """Return a warning if a run is heavy for this Mac. Raise InputError if it cannot fit.

    Takes the same arguments as `estimate`. A resumed run cannot change its settings, and its
    block images are in memory already.
    """
    needs = estimate(settings, width, height, block_images, output_size, keeping_colors)
    needed, loaded = sum(needs), needs.blocks if resumed else 0
    total, available = total_memory(), available_memory()

    def remedy(limit: float) -> list[str]:
        if not resumed:
            return _advice(settings, width, height, block_images, output_size, keeping_colors)
        at_run_size = estimate(settings, width, height, block_images, None, keeping_colors)
        if sum(at_run_size) <= limit:
            return [f"lower the output size (now {output_size})"]
        return ["start a new run with lower settings"]

    if needed > MOST * total:
        raise InputError(
            f"This run needs about {readable(needed)} of memory, too much for a Mac with "
            f"{readable(total)}.{_to('start it', remedy(MOST * total))}"
        )
    if needed > HEAVY * total:
        return (
            f"This run needs about {readable(needed)} of memory, more than half of this Mac's "
            f"{readable(total)}, so other apps may become slow."
            f"{_to('avoid that', remedy(HEAVY * total))}"
        )
    if needed - loaded > available:
        return (
            f"This run is about to take {readable(needed - loaded)} of memory, but only "
            f"{readable(available)} is available now, so this Mac may become slow."
            f"{_to('avoid that', ['close other apps', *remedy(available + loaded)])}"
        )
    return None


def _to(purpose: str, remedies: list[str]) -> str:
    return f" To {purpose}, {' or '.join(remedies)}." if remedies else ""


def _advice(
    settings: Settings,
    width: int,
    height: int,
    block_images: int,
    output_size: int | None,
    keeping_colors: int,
) -> list[str]:
    """Say which one setting to lower, or nothing if none would help.

    It is the one that saves most, down to its default. A setting that is already near or
    below its default counts as halved.
    """
    # Limits that could make a lower value invalid. They hardly affect memory.
    settings = replace(settings, min_block_px=1, max_block_fraction=1, mutated_genes=1)
    needs = {
        f"use fewer block images (now {block_images})": estimate(
            settings,
            width,
            height,
            max(1, block_images // 2),
            output_size,
            # A single block cannot become fewer.
            keeping_colors // 2 if block_images > 1 else keeping_colors,
        ),
        f"lower the output size (now {output_size})": estimate(
            settings, width, height, block_images, None, keeping_colors
        ),
    }
    for name in ("resolution", "population", "islands", "block_count"):
        value = getattr(settings, name)
        lower = max(1, min(getattr(Settings, name), value // 2))
        if name == "resolution":
            lower = max(16, lower)  # the smallest allowed
        needs[f"lower the {name.replace('_', ' ')} setting (now {value})"] = estimate(
            replace(settings, **{name: lower}),
            width,
            height,
            block_images,
            output_size,
            keeping_colors,
        )
    advice = min(needs, key=lambda change: sum(needs[change]))
    # Settings at their minimum save nothing.
    now = estimate(settings, width, height, block_images, output_size, keeping_colors)
    saves = sum(needs[advice]) < sum(now)
    return [advice] if saves else []


def total_memory() -> int:
    """Return the memory of this Mac in bytes."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def available_memory() -> int:
    """Return the bytes that no app uses now, as in Activity Monitor: free and cached files."""
    libc = ctypes.CDLL(None)
    pages = 0
    for name in (b"free", b"pageable_external", b"purgeable"):
        count = ctypes.c_uint64()
        size = ctypes.c_size_t(ctypes.sizeof(count))
        if libc.sysctlbyname(
            b"vm.page_%s_count" % name, ctypes.byref(count), ctypes.byref(size), None, 0
        ):
            return total_memory()  # a macOS that does not tell is no reason to warn
        pages += count.value
    return pages * os.sysconf("SC_PAGE_SIZE")

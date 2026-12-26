"""Save the latest run to one file and load it again.

The file is an .npz with the arrays and a JSON text for everything else. It holds copies of
the images, so a run can continue after the original files have moved.
"""

import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from image_regeneration.config import InputError, Settings
from image_regeneration.engine import IslandState
from image_regeneration.genes import GENE_SIZE
from image_regeneration.images import Blocks, SvgBlock, load_svg_blocks
from image_regeneration.islands import HistoryPoint, RunState
from image_regeneration.renderers import CpuRenderer

VERSION = 2  # raise it when the file's content or the meaning of the genes changes


class Checkpoint(NamedTuple):
    """Everything needed to continue a run and export its picture."""

    settings: Settings
    renderer: CpuRenderer
    target_path: Path  # where the target was, absolute like the paths of the blocks
    block_files: Sequence[tuple[Path, bytes]]  # each original block image and its content
    state: RunState


class Summary(NamedTuple):
    """What the latest run is, for offering to resume it."""

    target: str  # file name
    generation: int
    generations: int
    elapsed: float


def checkpoint_path() -> Path:
    """Return the file of the latest run. IMAGE_REGENERATION_DATA can name another folder."""
    folder = os.environ.get("IMAGE_REGENERATION_DATA")
    return (
        Path(folder)
        if folder
        else Path.home() / "Library" / "Application Support" / "image-regeneration"
    ) / "last-run.npz"


def save(
    settings: Settings,
    renderer: CpuRenderer,
    target_path: Path,
    block_files: Sequence[tuple[Path, bytes]],
    state: RunState,
) -> None:
    """Replace the checkpoint. If this fails or is cut short, the previous one stays intact."""
    details = {
        "version": VERSION,
        "settings": asdict(settings),
        "texture_levels": len(renderer.blocks.textures),
        "target_path": str(target_path),
        "block_paths": [str(path) for path, _ in block_files],
        "goal": state.goal,
        "elapsed": state.elapsed,
        "generations": [island.generation for island in state.islands],
        "randoms": [island.random for island in state.islands],
        "history": [point[:3] for point in state.history],
    }
    arrays = {
        "details": np.frombuffer(json.dumps(details).encode(), np.uint8),
        # Targets come from 8-bit pictures, so this loses nothing.
        "target": (renderer.target * 255).round().astype(np.uint8),
        "populations": np.stack([island.population for island in state.islands]),
        "errors": np.stack([island.errors for island in state.islands]),
        "history_genes": np.stack([point.genes for point in state.history]),
        "own_colors": renderer.blocks.own_colors,
    }
    for level, textures in enumerate(renderer.blocks.textures):
        arrays[f"textures{level}"] = textures
    for index, (_, content) in enumerate(block_files):
        arrays[f"block_file{index}"] = np.frombuffer(content, np.uint8)

    path = checkpoint_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        # Two runs at once must not write to the same unfinished file. Closing unlocks.
        fcntl.flock(folder, fcntl.LOCK_EX)
        try:
            with unfinished.open("wb") as file:
                np.savez(file, allow_pickle=False, **arrays)
                file.flush()
                # On macOS, fsync alone can leave the data in the drive's own cache.
                fcntl.fcntl(file, fcntl.F_FULLFSYNC)
            unfinished.replace(path)
        except BaseException:
            unfinished.unlink(missing_ok=True)  # a full disk needs the space back
            raise
    finally:
        os.close(folder)


def summary() -> Summary | None:
    """Return what the latest run is without loading it, or None if there is none to resume."""
    try:
        with np.load(checkpoint_path(), allow_pickle=False) as arrays:
            details = json.loads(arrays["details"].tobytes())
        if details["version"] != VERSION:
            return None
        return Summary(
            Path(details["target_path"]).name,
            details["history"][-1][0],
            details["settings"]["generations"],
            details["elapsed"],
        )
    # Damage can surface as almost any error, and `load` explains it.
    except Exception:
        return None


def load() -> Checkpoint:
    """Return the latest run. Raise InputError if there is none or it cannot be used."""
    path = checkpoint_path()
    try:
        with path.open("rb") as file, np.load(file, allow_pickle=False) as arrays:
            # Loading an array skips its checksum if damage made the array look smaller.
            if damaged := arrays.zip.testzip():
                raise ValueError(f"wrong checksum for {damaged}")
            # The file is as it was written, so an error now means different content.
            with contextlib.suppress(KeyError, TypeError, ValueError):
                details = json.loads(arrays["details"].tobytes())
                if details["version"] == VERSION:
                    return _checkpoint(details, arrays)
    except FileNotFoundError as error:
        raise InputError("There is no earlier run to resume.") from error
    except PermissionError as error:
        raise InputError(f"Cannot read the last run, {path}: {error.strerror}") from error
    # Damage can surface as almost any error, depending on where it is.
    except Exception as error:
        raise InputError(
            f"The last run cannot be resumed because its file is damaged: {path} ({error})"
        ) from error
    raise InputError(
        f"The last run cannot be resumed because another version of this app saved it: {path}"
    )


def svg_blocks(block_files: Sequence[tuple[Path, bytes]]) -> list[SvgBlock]:
    """Return `load_svg_blocks` of a checkpoint's block files."""
    blocks = []
    with tempfile.TemporaryDirectory() as folder:
        for original, content in block_files:
            copy = Path(folder, original.name)
            copy.write_bytes(content)
            try:
                blocks += load_svg_blocks([copy])
            except InputError as error:
                raise InputError(str(error).replace(str(copy), str(original))) from error
    return blocks


def _checkpoint(details: dict, arrays: np.lib.npyio.NpzFile) -> Checkpoint:
    """Rebuild a run from the content of its file."""
    settings = Settings(**details["settings"])
    populations = arrays["populations"]
    shape = (settings.islands, settings.population, settings.block_count, GENE_SIZE)
    # Compiled code does not check bounds, so a wrong shape would crash the app.
    if populations.shape != shape:
        raise ValueError(f"genes have shape {populations.shape}, not {shape}")
    return Checkpoint(
        settings,
        CpuRenderer(
            arrays["target"].astype(np.float32) / 255,
            Blocks(
                tuple(arrays[f"textures{level}"] for level in range(details["texture_levels"])),
                arrays["own_colors"],
            ),
        ),
        Path(details["target_path"]),
        [
            (Path(path), arrays[f"block_file{index}"].tobytes())
            for index, path in enumerate(details["block_paths"])
        ],
        RunState(
            details["goal"],
            details["elapsed"],
            [
                IslandState(*island)
                for island in zip(
                    details["generations"],
                    populations,
                    arrays["errors"],
                    details["randoms"],
                    strict=True,
                )
            ],
            tuple(
                HistoryPoint(*point, genes)
                for point, genes in zip(
                    details["history"], arrays["history_genes"], strict=True
                )
            ),
        ),
    )

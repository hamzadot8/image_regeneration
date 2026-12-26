"""Save the latest run to one file and load it again.

The file is an .npz with the arrays and a JSON text for everything else. It holds copies of
the images, so a run can continue after the original files have moved. The textures of the
blocks are made again from those, because they are up to a thousand times larger.
"""

import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from image_regeneration.config import InputError, Settings
from image_regeneration.engine import IslandState
from image_regeneration.genes import GENE_SIZE
from image_regeneration.images import Blocks, SvgBlock, load_blocks, load_svg_blocks
from image_regeneration.islands import HistoryPoint, RunState
from image_regeneration.renderers import CpuRenderer

VERSION = 3  # raise it when the content changes, or what genes or block images turn into


class Checkpoint(NamedTuple):
    """Everything needed to continue a run and export its picture."""

    settings: Settings
    renderer: CpuRenderer
    # The original images: where they were, as absolute paths, and their content.
    target_file: tuple[Path, bytes]
    block_files: Sequence[tuple[Path, bytes]]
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
    target_file: tuple[Path, bytes],
    block_files: Sequence[tuple[Path, bytes]],
    state: RunState,
) -> None:
    """Replace the checkpoint. If this fails or is cut short, the previous one stays intact."""
    details = {
        "version": VERSION,
        "settings": asdict(settings),
        "target_path": str(target_file[0]),
        "block_paths": [str(path) for path, _ in block_files],
        "keeps_colors": [bool(index) for index in renderer.blocks.own_colors],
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
        "target_file": np.frombuffer(target_file[1], np.uint8),
        "populations": np.stack([island.population for island in state.islands]),
        "errors": np.stack([island.errors for island in state.islands]),
        "history_genes": np.stack([point.genes for point in state.history]),
    }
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
    """Return what the latest run is without loading all of it, or None if there is none.

    Raise InputError if it cannot be used.
    """
    if not checkpoint_path().exists():
        return None
    return _read(
        lambda details, _: Summary(
            Path(details["target_path"]).name,
            details["history"][-1][0],
            details["settings"]["generations"],
            details["elapsed"],
        )
    )


def make_textures(block_files: Sequence[tuple[Path, bytes]], keeps_colors: list[bool]) -> Blocks:
    """Return `load_blocks` of a checkpoint's block files."""
    with tempfile.TemporaryDirectory() as folder:
        copies = [
            Path(folder, f"{index}{path.suffix}") for index, (path, _) in enumerate(block_files)
        ]
        for copy, (_, content) in zip(copies, block_files, strict=True):
            copy.write_bytes(content)
        return load_blocks(
            copies,
            keep_colors={copy for copy, keeps in zip(copies, keeps_colors, strict=True) if keeps},
        )


def load(
    make_textures: Callable[[Sequence[tuple[Path, bytes]], list[bool]], Blocks] = make_textures,
) -> Checkpoint:
    """Return the latest run. Raise InputError if there is none or it cannot be used.

    `make_textures` gets the block files and whether each block keeps its colors.
    """
    settings, target, target_file, block_files, keeps_colors, state = _read(_parts)
    return Checkpoint(
        settings,
        CpuRenderer(target, make_textures(block_files, keeps_colors)),
        target_file,
        block_files,
        state,
    )


def _read[Content](parse: Callable[[dict, np.lib.npyio.NpzFile], Content]) -> Content:
    """Return what `parse` makes of the file. Raise InputError if it cannot be used."""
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
                    return parse(details, arrays)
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


def _parts(
    details: dict, arrays: np.lib.npyio.NpzFile
) -> tuple[
    Settings, np.ndarray, tuple[Path, bytes], list[tuple[Path, bytes]], list[bool], RunState
]:
    """Return a run without the textures of its blocks."""
    settings = Settings(**details["settings"])
    populations = arrays["populations"]
    shape = (settings.islands, settings.population, settings.block_count, GENE_SIZE)
    # Compiled code does not check bounds, so a wrong shape would crash the app.
    if populations.shape != shape:
        raise ValueError(f"genes have shape {populations.shape}, not {shape}")
    return (
        settings,
        arrays["target"].astype(np.float32) / 255,
        (Path(details["target_path"]), arrays["target_file"].tobytes()),
        [
            (Path(path), arrays[f"block_file{index}"].tobytes())
            for index, path in enumerate(details["block_paths"])
        ],
        details["keeps_colors"],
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

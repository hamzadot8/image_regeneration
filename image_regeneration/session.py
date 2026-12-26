"""What the window shows and does, kept apart from Tk so that it runs without a display."""

import contextlib
import io
import itertools
import logging
import math
import queue
import re
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum, auto
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from image_regeneration import checkpoint, memory
from image_regeneration.config import InputError, Settings, unmet_limits
from image_regeneration.engine import smaller_stages
from image_regeneration.export import check_output, save_png
from image_regeneration.images import (
    TEXTURE_SIZE,
    Blocks,
    load_blocks,
    load_rgba,
    load_target,
    shrink,
)
from image_regeneration.islands import HistoryPoint, Run, RunState, Update
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
PIXELS_PER_POINT = 2  # Retina; other screens scale the picture down
TARGET_SIZE = 2048  # longest side of the target kept for showing it, or more if it evolves larger
PREVIEW_WIDTH = 112  # at most, in points, so that wide pictures leave room for several
PREVIEW_GAP = 10
PREVIEW_PITCH = 64  # at least, so that the labels of narrow pictures stay apart
THUMBNAIL = 36  # points of each side
THUMBNAIL_LEVEL = 3  # the texture of 64 px
THUMBNAIL_GREYS = 0.5, 0.62  # of the checkerboard behind a block, so that no block vanishes
LOADING_THREADS = 4
LONG_RUN = 300  # seconds of evolving, from which on losing a run hurts
STOPPED_EARLY = "Stopped before the first picture"
# What a setting's limit depends on.
LIMITED_BY = {
    "min_block_px": ("resolution", "max_block_fraction"),
    "mutated_genes": ("block_count",),
}
SETTLE_SECONDS = 0.3  # without moving through the history, before a sharp picture is worth it

logger = logging.getLogger(__name__)


class Phase(Enum):
    """What the session is busy with. Only one of these can happen at a time."""

    READY = auto()
    LOADING = auto()
    PREPARING = auto()  # started, but not evolving yet
    RUNNING = auto()
    PAUSED = auto()
    STOPPING = auto()  # or saving the run after its end
    SAVING = auto()


class Picture(NamedTuple):
    """A picture file ready to show, and its size on screen in points."""

    path: Path  # a PPM has one pixel per point, a JPG PIXELS_PER_POINT
    size: tuple[int, int]


class Block(NamedTuple):
    """A block image. What was loaded is what evolves, even if the file changes later."""

    path: Path
    content: bytes  # of the file
    drawing: bytes  # an SVG as a PNG, because drawing it takes a while, or else the content
    original: Picture
    grey: Picture  # what gets recolored
    unused: Picture  # the grey one, crossed out
    recolorable: bool = True


class Setup(NamedTuple):
    """What a run was started with."""

    settings: Settings
    target: Path
    blocks: tuple[Block, ...]
    renderer: CpuRenderer


class Previews(NamedTuple):
    """The best of several islands next to each other, `preview_gap` apart."""

    picture: Picture
    size: tuple[int, int]  # of each one, in points
    islands: list[int]  # their numbers, from 0
    best: int  # number of the island with the best picture of all


class Job(NamedTuple):
    """Work on the worker thread, and what to do with its result on the main thread."""

    work: Future
    use: Callable
    paths: Iterable[Path]  # files that an error may name
    drawing: tuple[int, int] | None  # size of the picture, if this only draws one


class Session:
    """The chosen images and settings, the current run and its pictures.

    Call it only from the main thread. Nothing here waits, except `close`: slow work goes to
    one worker thread, and `poll` picks up the results.
    """

    def __init__(self, settings: Settings = Settings()) -> None:
        """Load the sample images."""
        self.phase = Phase.READY
        self.message = ""
        self.failed = False  # whether the message is an error
        self.target: Path | None = None
        self.blocks: tuple[Block, ...] = ()
        self.settings = settings  # the last valid ones
        self.entries: dict[str, str] = {}  # the numbers among the settings, as typed
        self.problems: dict[str, str] = {}  # what is wrong with each invalid entry
        self.notice = ""  # what Start needs, in memory or before it can be pressed
        self.is_warning = False  # whether the notice deserves attention
        self.saved: checkpoint.Summary | None = None  # the run that can be resumed
        self.update: Update | None = None  # newest of the latest run
        self.history: tuple[HistoryPoint, ...] = ()  # of the run that `update` belongs to
        self.moment: HistoryPoint | None = None  # looked at instead of the newest
        self.view = (0, 0)  # room for each picture in points, set by the window
        self.preview_room = (0, 0)  # for all previews together, set by the window
        self.target_picture: Picture | None = None
        self.best_picture: Picture | None = None  # or the one of `moment`
        self.previews: Previews | None = None
        # The loaded images are what evolves, even if their files change later.
        self._original: np.ndarray | None = None
        self._fits = False  # whether this Mac has the memory for a run
        self._shown: Setup | None = None  # of the run that `update` belongs to
        self._next: Setup | None = None  # of a run without a picture yet
        self._replacing = False  # whether a new run is about to replace the one of `update`
        self._run: Run | None = None
        self._unsaved: Exception | None = None  # why the run could not be saved
        self._loading = ""  # message of the worker thread
        self._cancel_loading = threading.Event()
        self._drawn_genes: np.ndarray | None = None
        self._drawn_size = (0, 0)
        self._drawn_sharp = False
        self._drawn_at = 0.0  # elapsed seconds of the run
        self._moved_at = 0.0  # when `moment` last changed
        self._previewed: Update | None = None
        self._previewed_room = (0, 0)
        self._undrawable: tuple[int, int] | None = None  # size at which drawing failed
        self._folder = tempfile.TemporaryDirectory(
            prefix="image-regeneration-", ignore_cleanup_errors=True
        )
        self._file_numbers = itertools.count()
        self._worker = ThreadPoolExecutor(1, "window")
        self._jobs: deque[Job] = deque()
        self._use_settings(settings)
        target, blocks = SAMPLES / "landscape.svg", sorted((SAMPLES / "blocks").glob("*.svg"))
        self._load(
            "Loading the samples…",
            lambda cancel: (
                checkpoint.summary(),
                self._read_target(target, settings.resolution, cancel),
                self._read_blocks([(path, None) for path in blocks], cancel),
            ),
            self._use_samples,
            [target],
        )

    @property
    def can_edit(self) -> bool:
        """Whether the images and settings can be changed."""
        return self.phase is Phase.READY

    @property
    def can_start(self) -> bool:
        """Whether a run can start."""
        return (
            self.phase is Phase.READY
            and self.target is not None
            and bool(self.blocks)
            and not self.problems
            and self._fits
        )

    @property
    def can_pause(self) -> bool:
        """Whether there is a run to pause."""
        return self.phase is Phase.RUNNING

    @property
    def can_resume(self) -> bool:
        """Whether there is a paused run."""
        return self.phase is Phase.PAUSED

    @property
    def can_resume_last(self) -> bool:
        """Whether there is a saved run, other than one shown here that is finished."""
        return (
            self.phase is Phase.READY
            and self.saved is not None
            and (not self.finished or self.is_previous)
        )

    @property
    def can_stop(self) -> bool:
        """Whether there is a run, or loading that can take long, to stop."""
        return self.phase in (Phase.LOADING, Phase.PREPARING, Phase.RUNNING, Phase.PAUSED)

    @property
    def can_export(self) -> bool:
        """Whether a run has ended with a picture. A running one would change meanwhile."""
        return self.phase is Phase.READY and self.update is not None

    @property
    def loses_long_run(self) -> bool:
        """Whether a new run would replace a saved one that took long."""
        return self.saved is not None and self.saved.elapsed >= LONG_RUN

    @property
    def recoloring(self) -> bool | None:
        """Whether the blocks may be recolored, or None if that differs between them."""
        allowed = {block.recolorable for block in self.blocks}
        return allowed.pop() if len(allowed) == 1 else None

    @property
    def changed_settings(self) -> int:
        """How many settings are not at their default."""
        return sum(
            name in self.problems or self._values[name] != value
            for name, value in vars(Settings()).items()
        )

    @property
    def colors_from_target(self) -> bool:
        """Whether new blocks take their color from the target."""
        return self._values["colors_from_target"]

    @property
    def run_settings(self) -> Settings:
        """The settings of the run that is shown, which can differ from those of the next."""
        return self._shown.settings if self._shown else self.settings

    @property
    def is_previous(self) -> bool:
        """Whether the run that is shown is not the one that the images and settings describe."""
        return self._shown is not None and (
            self._replacing
            or bool(self.problems)
            or (self.settings, self.blocks) != (self._shown.settings, self._shown.blocks)
        )

    @property
    def finished(self) -> bool:
        """Whether the latest run went through all its generations."""
        return (
            self.update is not None and self.update.generation == self.run_settings.generations
        )

    @property
    def shown(self) -> Update | HistoryPoint | None:
        """What the best picture shows and Export saves: `moment`, or else the newest."""
        return self.moment or self.update

    @property
    def picture_size(self) -> tuple[int, int]:
        """The size in points at which both pictures fit their room."""
        return self._fit(*self.view)

    @property
    def preview_size(self) -> tuple[int, int]:
        """The size in points of each preview."""
        return self._fit(min(PREVIEW_WIDTH, self.preview_room[0]), self.preview_room[1])

    @property
    def preview_count(self) -> int:
        """How many islands have room for a preview."""
        width = self.preview_size[0]
        if width == 0:
            return 0
        return min(
            self.run_settings.islands,
            (self.preview_room[0] + PREVIEW_GAP) // (width + preview_gap(width)),
        )

    @property
    def steps(self) -> dict[int, HistoryPoint]:
        """The moment at which each step from low to high resolution began, if several."""
        steps = {}
        if self.history and self._smaller_sizes():
            for point in self.history:
                steps.setdefault(self._step_at(point.size), point)
        return steps

    def look_at(self, generation: float) -> None:
        """Show the best picture of the moment nearest to a generation. The run goes on."""
        if self.history:
            nearest = min(self.history, key=lambda point: abs(point.generation - generation))
            if nearest is self.history[-1]:
                self.look_at_newest()
            elif nearest is not self.moment:
                self.moment, self._moved_at = nearest, time.perf_counter()

    def look_at_neighbor(self, direction: int) -> None:
        """Show the moment before (-1) or after (1) the one that is shown."""
        now = self.shown
        beyond = [
            point.generation
            for point in self.history
            if direction * (point.generation - now.generation) > 0
        ]
        if beyond:
            self.look_at(min(beyond) if direction > 0 else max(beyond))

    def look_at_newest(self) -> None:
        """Follow the run again."""
        self.moment = None
        self._drawn_at = 0.0  # draw it now

    def choose_target(self, path: Path) -> None:
        """Load another target. The current one stays if that fails."""
        if self.can_edit:
            resolution = self.settings.resolution
            self._load(
                f"Loading {path.name}…",
                lambda cancel: self._read_target(path, resolution, cancel),
                lambda original: self._use_target(path, original),
                [path],
            )

    def add_blocks(self, paths: Iterable[Path]) -> None:
        """Add blocks to the current ones, except those that are there already."""
        if self.can_edit:
            present = {block.path for block in self.blocks}
            files = [(path, None) for path in dict.fromkeys(paths) if path not in present]
            if files:
                self._load(
                    "Loading blocks…",
                    lambda cancel: self._read_blocks(files, cancel),
                    self._add_loaded,
                )
            else:
                self._begin(Phase.READY, "Those blocks are already in the list")

    def remove_block(self, index: int) -> None:
        """Take one block out of the list."""
        if self.can_edit:
            self._keep_blocks(self.blocks[:index] + self.blocks[index + 1 :])

    def remove_all_blocks(self) -> None:
        """Empty the list."""
        if self.can_edit:
            self._keep_blocks(())

    def allow_recoloring(self, allowed: bool, index: int | None = None) -> None:
        """Say whether one block may be recolored, or all of them."""
        if self.can_edit:
            self.blocks = tuple(
                block._replace(recolorable=allowed) if index in (None, number) else block
                for number, block in enumerate(self.blocks)
            )
            self._assess()

    def set_entry(self, name: str, text: str) -> None:
        """Change one of the numbers among the settings, which can make it invalid."""
        if self.can_edit:
            self.entries[name] = text
            self._read_entries()

    def tidy_entry(self, name: str) -> None:
        """Write a valid number like the others, once it is typed."""
        if name not in self.problems:
            self.entries[name] = _as_text(name, self._values[name])

    def start_with_target_colors(self, from_target: bool) -> None:
        """Say whether new blocks take their color from the target."""
        if self.can_edit:
            self._values["colors_from_target"] = from_target
            self._read_entries()

    def restore_defaults(self) -> None:
        """Set every setting to its default."""
        if self.can_edit:
            self._use_settings(Settings())
            self._assess()

    def start(self) -> None:
        """Start a run with the chosen images. An earlier picture stays until its first one."""
        if self.can_start:
            self._begin(Phase.PREPARING, "Preparing. The first run takes a few seconds longer.")
            self._replacing = True
            self._cancel_loading = cancel = threading.Event()
            settings, target, blocks = self.settings, self.target, self.blocks
            original, earlier = self._original, self._shown

            def prepare() -> tuple[Setup, Run]:
                if earlier and earlier.blocks == blocks:
                    textures = earlier.renderer.blocks
                else:
                    textures = _load_textures(blocks, cancel)
                renderer = CpuRenderer(shrink(original, settings.resolution), textures)
                setup = Setup(settings, target, blocks, renderer)
                return setup, self._new_run(setup)

            self._submit(prepare, self._evolve)

    def pause(self) -> None:
        """Let the run wait without using the CPU."""
        if self.can_pause:
            self._run.pause()
            self._begin(Phase.PAUSED, self._step("Paused"))

    def resume(self) -> None:
        """Continue a paused run."""
        if self.can_resume:
            self._run.resume()
            self._begin(Phase.RUNNING, self._step("Evolving"))

    def resume_last(self) -> None:
        """Continue the saved run with its own images and settings, and show those."""
        if self.can_resume_last:
            self._load("Opening the last run…", self._read_last_run, self._continue)

    def stop(self) -> None:
        """End the run, keeping its best picture so far, or end loading."""
        if self.can_stop:
            self._begin(Phase.STOPPING, "Stopping…")
            self._cancel_loading.set()
            if self._run is not None:
                self._worker.submit(self._run.stop)

    def export(self, path: Path, size: int) -> None:
        """Save the picture that is shown as a PNG with `size` as its longest side."""
        if self.can_export:
            self._begin(Phase.SAVING, f"Saving {path.name}…")
            renderer, genes = self._shown.renderer, self.shown.genes
            inputs = [self._shown.target, *(block.path for block in self._shown.blocks)]
            what = f"generation {self.moment.generation:,} as " if self.moment else ""
            self._submit(
                lambda: _export(renderer, genes, size, path, inputs),
                lambda _: self._begin(Phase.READY, f"Saved {what}{path.name}"),
                [path, *inputs],
            )

    def poll(self) -> bool:
        """Take in what other threads have done. Returns whether anything changed."""
        changed = self._read_updates()
        if self.phase is Phase.LOADING and self.message != self._loading:
            self.message, changed = self._loading, True
        while self._jobs and self._jobs[0].work.done():
            changed = True
            job = self._jobs.popleft()
            try:
                result = job.work.result()
            except Exception as error:
                if job.drawing:
                    # Whatever else is going on does not depend on this picture.
                    self._undrawable = job.drawing
                    self._explain(error)
                elif self.phase is Phase.STOPPING:
                    self._begin(Phase.READY, STOPPED_EARLY if self._replacing else "Stopped")
                else:
                    self._begin(Phase.READY, "")
                    self._explain(error, job.paths)
            else:
                job.use(result)
        self._draw()
        return changed

    def close(self) -> None:
        """End everything and wait for it. What is being saved is finished first."""
        self._cancel_loading.set()
        if self._run is not None:
            self._run.stop()
            self._run.wait()
        self._worker.shutdown()
        self._folder.cleanup()

    def _begin(self, phase: Phase, message: str) -> None:
        self.phase, self.message, self.failed = phase, message, False
        if phase is Phase.READY:
            self._replacing = False
        self._assess()

    def _submit(
        self,
        work: Callable,
        use: Callable,
        paths: Iterable[Path] = (),
        drawing: tuple[int, int] | None = None,
    ) -> None:
        self._jobs.append(Job(self._worker.submit(work), use, paths, drawing))

    def _load(
        self, message: str, work: Callable, use: Callable, paths: Iterable[Path] = ()
    ) -> None:
        """Load files with `work`, which gets the event that cancels it."""
        self._begin(Phase.LOADING, message)
        self._loading = message
        self._cancel_loading = cancel = threading.Event()
        self._submit(lambda: work(cancel), use, paths)

    def _use_settings(self, settings: Settings) -> None:
        """Take valid settings over into the entries."""
        self.settings, self._values, self.problems = settings, dict(vars(settings)), {}
        self.entries = {
            name: _as_text(name, value)
            for name, value in self._values.items()
            if name != "colors_from_target"
        }

    def _read_entries(self) -> None:
        """Turn the entries into settings, or into problems if any of them is invalid."""
        self.problems = {}
        for name, text in self.entries.items():
            try:
                self._values[name] = _as_number(name, text)
            except ValueError as error:
                self.problems[name] = str(error)
        for name, limit in unmet_limits(self._values).items():
            if name == "max_block_fraction":
                limit = "above 0% and at most 100%"
            # Mark the cause, not also what it makes impossible.
            if self.problems.keys().isdisjoint(LIMITED_BY.get(name, ())):
                self.problems.setdefault(name, f"Must be {limit}")
        if not self.problems:
            self.settings = Settings(**self._values)
        self._assess()

    def _assess(self) -> None:
        """Say what stands in the way of a run, or else how much memory it needs."""
        if self._original is None:
            return
        height, width = self._original.shape[:2]
        run = self.settings, width, height, len(self.blocks), None, self._keeping_colors()
        self._fits, self.is_warning = True, False
        self.notice = f"Needs about {memory.readable(sum(memory.estimate(*run)))} of memory"
        if self.phase is not Phase.READY:
            return
        warning = None
        if self.problems:
            count = len(self.problems)
            what = "marked setting" if count == 1 else f"{count} marked settings"
            warning = f"Correct the {what} to start"
        elif not self.blocks:
            warning = "Add at least one block to start"
        else:
            try:
                warning = memory.check(*run)
            except InputError as error:
                warning, self._fits = str(error), False
        if warning:
            self.notice, self.is_warning = warning, True

    def _keep_blocks(self, blocks: tuple[Block, ...]) -> None:
        self.blocks = blocks
        # What was added before is no longer news. How a run ended still is.
        self._begin(Phase.READY, self.message if self.update else "")

    def _keeping_colors(self) -> int:
        return sum(not block.recolorable for block in self.blocks)

    def _read_target(
        self, path: Path, resolution: int, cancel: threading.Event
    ) -> np.ndarray:
        return load_target(path, max(TARGET_SIZE, resolution), cancel)

    def _read_blocks(
        self, files: Sequence[tuple[Path, bytes | None]], cancel: threading.Event
    ) -> tuple[list[Block], list[InputError]]:
        """Return the blocks that can be used, and what is wrong with each of the others.

        A file that comes without its content is read.
        """
        blocks, problems = [], []

        def read(file: tuple[Path, bytes | None]) -> Block | InputError:
            try:
                return self._read_block(*file, cancel)
            except InputError as error:
                return error

        with ThreadPoolExecutor(LOADING_THREADS, "blocks") as pool:
            for count, block in enumerate(pool.map(read, files), 1):
                (blocks if isinstance(block, Block) else problems).append(block)
                if len(files) > 1:
                    self._loading = f"Loading blocks, {count} of {len(files)}…"
        if cancel.is_set():
            raise InterruptedError("loading was stopped")
        return blocks, problems

    def _read_block(self, path: Path, content: bytes | None, cancel: threading.Event) -> Block:
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder, path.name)
            try:
                drawing = content = path.read_bytes() if content is None else content
                copy.write_bytes(content)
                if path.suffix.lower() == ".svg":
                    picture = io.BytesIO()
                    load_rgba(copy, TEXTURE_SIZE, cancel).save(picture, "PNG", compress_level=1)
                    drawing = picture.getvalue()
                    copy = Path(folder, "drawing.png")
                    copy.write_bytes(drawing)
                original = _thumbnail(load_blocks([copy], cancel, [copy]))
                grey = _thumbnail(load_blocks([copy], cancel))
            except OSError as error:
                raise InputError(f"Cannot read {path.name}: {error.strerror}") from error
            except InputError as error:
                raise InputError(str(error).replace(str(copy), path.name)) from error
        return Block(
            path,
            content,
            drawing,
            *(
                self._save(thumbnail, (THUMBNAIL, THUMBNAIL))
                for thumbnail in (original, grey, _cross_out(grey))
            ),
        )

    def _read_last_run(
        self, cancel: threading.Event
    ) -> tuple[Setup, np.ndarray, RunState]:
        """Return the saved run and its target, as sharp as possible."""
        last = checkpoint.load()
        blocks, problems = self._read_blocks(last.block_files, cancel)
        if problems:
            raise problems[0]
        original = last.renderer.target
        # The run only kept a small copy of its target.
        with contextlib.suppress(InputError):
            file = self._read_target(last.target_path, last.settings.resolution, cancel)
            if np.array_equal(shrink(file, last.settings.resolution), original):
                original = file
        blocks = tuple(
            block._replace(recolorable=not own_colors)
            for block, own_colors in zip(blocks, last.renderer.blocks.own_colors, strict=True)
        )
        setup = Setup(last.settings, last.target_path, blocks, last.renderer)
        return setup, original, last.state

    def _explain(self, error: Exception, paths: Iterable[Path] = ()) -> None:
        """Show an error in plain words, naming files without their folders."""
        self.failed = True
        if isinstance(error, InputError):
            self.message = str(error)
            for path in paths:
                self.message = self.message.replace(str(path), path.name)
        else:
            logger.error("Unexpected error", exc_info=error)
            self.message = (
                f"Unexpected problem: {str(error) or type(error).__name__}. "
                "The terminal shows the details."
            )

    def _forget_run(self) -> None:
        self.update = self.best_picture = self._shown = self._drawn_genes = None
        self.moment = self.previews = self._previewed = None
        self.history = ()
        self._drawn_at = 0.0
        self._undrawable = None

    def _use_samples(
        self,
        loaded: tuple[
            checkpoint.Summary | None, np.ndarray, tuple[list[Block], list[InputError]]
        ],
    ) -> None:
        self.saved, original, (blocks, _) = loaded
        self.blocks = tuple(blocks)
        self._use_target(SAMPLES / "landscape.svg", original)

    def _use_target(self, path: Path, original: np.ndarray) -> None:
        self._forget_run()
        self.target, self._original, self.target_picture = path, original, None
        self._begin(Phase.READY, "")

    def _add_loaded(self, loaded: tuple[list[Block], list[InputError]]) -> None:
        blocks, problems = loaded
        self.blocks += tuple(blocks)
        added = "1 block" if len(blocks) == 1 else f"{len(blocks)} blocks"
        self._begin(Phase.READY, f"Added {added}")
        if problems:
            self.failed = True
            others = len(problems) - 1
            self.message += f". {problems[0]}" + (
                f", and {others} more could not be used" if others else ""
            )

    def _continue(self, loaded: tuple[Setup, np.ndarray, RunState]) -> None:
        """Show a saved run and go on with it."""
        if self.phase is not Phase.LOADING:
            self._begin(Phase.READY, "Stopped")
            return
        setup, original, state = loaded
        if self.update and np.array_equal(self.update.genes, state.history[-1].genes):
            self._shown = setup  # it never left the window
            self.look_at_newest()
        else:
            self._forget_run()
            self.target, self._original, self.target_picture = setup.target, original, None
        self.blocks = setup.blocks
        self._use_settings(setup.settings)
        height, width = setup.renderer.target.shape[:2]
        try:
            warning = memory.check(
                setup.settings,
                width,
                height,
                len(setup.blocks),
                keeping_colors=self._keeping_colors(),
                resumed=True,
            )
        except InputError as error:
            self._begin(Phase.READY, "")
            self._explain(error)
            return
        self._begin(Phase.PREPARING, "Preparing. The first run takes a few seconds longer.")
        if warning:
            self.message, self.failed = warning, True
        self._submit(lambda: (setup, self._new_run(setup, state)), self._evolve)

    def _new_run(self, setup: Setup, state: RunState | None = None) -> Run:
        self._unsaved = None
        return Run(setup.settings, setup.renderer, state, partial(self._save_run, setup))

    def _save_run(self, setup: Setup, state: RunState) -> None:
        """Save the run, on a thread of its own."""
        try:
            checkpoint.save(
                setup.settings,
                setup.renderer,
                setup.target.absolute(),
                [(block.path.absolute(), block.content) for block in setup.blocks],
                state,
            )
        except Exception as error:
            self._unsaved = error
            raise
        self._unsaved = None

    def _evolve(self, prepared: tuple[Setup, Run]) -> None:
        if self.phase is not Phase.PREPARING:
            self._begin(Phase.READY, STOPPED_EARLY)
            return
        self._next, self._run = prepared
        self._run.start()

    def _read_updates(self) -> bool:
        """Take the newest update of the run, skipping older ones."""
        newest, run = None, self._run
        while self._run is not None:
            try:
                newest = run.updates.get_nowait()
            except queue.Empty:
                break
            if newest.finished:
                self._run = None
        if newest is None:
            return False
        if newest.genes is not None:
            if self._next is not None:
                if self._replacing or self.update is None:
                    self._forget_run()
                self._shown, self._next, self._replacing = self._next, None, False
            self.update, self.history = newest, run.history
        if newest.finished:
            self._next = None
            self._undrawable = None  # the last picture is worth another try
            self._begin(Phase.STOPPING, "Saving the run…")
            self._submit(
                lambda: (run.wait(), checkpoint.summary())[1], partial(self._end, newest)
            )
        elif self.phase in (Phase.PREPARING, Phase.RUNNING) and newest.generation > 0:
            self.phase = Phase.RUNNING
            if self._unsaved is not None and not self.failed:
                self.message = f"This run cannot be saved for resuming: {self._unsaved}"
                self.failed = True
            if not self.failed:
                self.message = self._step("Evolving")
        return True

    def _end(self, last: Update, saved: checkpoint.Summary | None) -> None:
        """Become ready again after the last update of a run and its last save."""
        self.saved = saved
        if last.genes is None:
            message = STOPPED_EARLY
        else:
            outcome = "Finished" if self.finished else "Stopped"
            message = f"{outcome} after {clock(last.elapsed)}"
        self._begin(Phase.READY, message)
        if last.error is not None:
            self._explain(last.error)
        elif self._unsaved is not None:
            self.message += f", but it cannot be resumed later: {self._unsaved}"
            self.failed = True

    def _step(self, activity: str) -> str:
        """Say which of the stages from low to high resolution the run is in."""
        smaller = self._smaller_sizes()
        if not smaller:
            return activity
        return f"{activity}, step {self._step_at(self.update.size)} of {len(smaller) + 1}"

    def _step_at(self, size: int) -> int:
        return 1 + sum(smaller < size for smaller in self._smaller_sizes())

    def _smaller_sizes(self) -> list[int]:
        """Return the sizes of the stages before the last one."""
        longest_side = max(self._shown.renderer.target.shape[:2])
        return [size for size, _ in smaller_stages(self._shown.settings, longest_side)]

    def _fit(self, room_width: int, room_height: int) -> tuple[int, int]:
        """Return the largest size of the target that fits the room."""
        if self._original is None:
            return 0, 0
        height, width = self._original.shape[:2]
        return fit(width, height, room_width, room_height)

    def _draw(self) -> None:
        """Redraw one picture that is out of date, unless the worker is still busy."""
        size = self.picture_size
        if self._jobs or 0 in size or size == self._undrawable:
            return
        if self.target_picture is None or self.target_picture.size != size:
            original = self._original
            self._submit(
                lambda: self._save(shrink(original, PIXELS_PER_POINT * max(size)), size),
                lambda picture: self._show_target(original, picture),
                drawing=size,
            )
            return
        if self.update is None:
            return
        shown = self.shown
        sharp = self.moment is None or time.perf_counter() - self._moved_at > SETTLE_SECONDS
        if (
            self._drawn_size != size
            or sharp > self._drawn_sharp
            or (
                self._drawn_genes is not shown.genes
                and (self.moment is not None or self._is_worth_drawing(self._drawn_at))
            )
        ):
            renderer = self._shown.renderer
            self._drawn_genes, self._drawn_size, self._drawn_sharp = shown.genes, size, sharp
            self._drawn_at = self.update.elapsed
            self._submit(
                lambda: self._save(
                    _render(renderer, [shown.genes], size, PIXELS_PER_POINT if sharp else 1)[0],
                    size,
                    sharp,
                ),
                lambda picture: self._show_best(renderer, picture),
                drawing=size,
            )
        elif self.preview_count and (
            self._previewed_room != self.preview_room
            or (
                self._previewed is not self.update
                and self._is_worth_drawing(self._previewed.elapsed if self._previewed else 0.0)
            )
        ):
            self._draw_previews()

    def _is_worth_drawing(self, last: float) -> bool:
        """Whether a new picture is due when the last one is of this second of the run.

        shortcut: Tk leaks the file of every sharp picture it shows, about 0.2 MB. Drawing ever
        less often keeps an hour of evolving below 150 MB. Drop this once Tk frees them.
        """
        return self._run is None or self.update.elapsed - last >= self.update.elapsed / 100

    def _draw_previews(self) -> None:
        """Draw the first islands in one picture. The best one takes the last place if needed."""
        update, renderer, size = self.update, self._shown.renderer, self.preview_size
        self._previewed, self._previewed_room = update, self.preview_room
        # A run that ends early may not have a picture of every island.
        drawable = [n for n, genes in enumerate(update.island_genes) if genes is not None]
        best = next(n for n in drawable if update.island_genes[n] is update.genes)
        islands = drawable[: self.preview_count]
        if best not in islands:
            islands[-1] = best
        gap = preview_gap(size[0])
        whole = len(islands) * (size[0] + gap) - gap, size[1]

        def draw() -> Previews:
            pictures = _render(
                renderer, [update.island_genes[n] for n in islands], size, PIXELS_PER_POINT
            )
            padding = ((0, 0), (0, 0), (0, PIXELS_PER_POINT * gap), (0, 0))
            row = np.hstack(np.pad(pictures, padding))[:, : PIXELS_PER_POINT * whole[0]]
            return Previews(self._save(row, whole), size, islands, best)

        self._submit(
            draw,
            lambda previews: self._show_previews(renderer, previews),
            drawing=self.picture_size,
        )

    def _save(self, picture: np.ndarray, size: tuple[int, int], sharp: bool = True) -> Picture:
        name = f"{next(self._file_numbers)}.{'jpg' if sharp else 'ppm'}"
        path = Path(self._folder.name, name)
        path.parent.mkdir(exist_ok=True)  # macOS empties its temporary folder now and then
        Image.fromarray((picture * 255).round().astype(np.uint8)).save(
            path, quality=90, subsampling=0
        )
        return Picture(path, size)

    def _show_target(self, original: np.ndarray, picture: Picture) -> None:
        if original is self._original:  # not replaced in the meantime
            self.target_picture = picture

    def _show_best(self, renderer: CpuRenderer, picture: Picture) -> None:
        if self._shown and renderer is self._shown.renderer:  # still the same run
            self.best_picture = picture

    def _show_previews(self, renderer: CpuRenderer, previews: Previews) -> None:
        if self._shown and renderer is self._shown.renderer:
            self.previews = previews


def _load_textures(blocks: Iterable[Block], cancel: threading.Event) -> Blocks:
    with tempfile.TemporaryDirectory() as folder:
        copies = {Path(folder, f"{number}.png"): block for number, block in enumerate(blocks)}
        for copy, block in copies.items():
            copy.write_bytes(block.drawing)
        return load_blocks(
            list(copies),
            cancel,
            {copy for copy, block in copies.items() if not block.recolorable},
        )


def _thumbnail(block: Blocks) -> np.ndarray:
    """Return a picture of a single block, in its own colors if it keeps them."""
    first, *second = block.textures[THUMBNAIL_LEVEL]
    margin = (PIXELS_PER_POINT * THUMBNAIL - len(first)) // 2
    texture = np.pad(
        np.concatenate([first, *second], -1), ((margin, margin), (margin, margin), (0, 0))
    )
    color, alpha = texture[..., [0, 2, 3] if second else [0, 0, 0]], texture[..., 1:2]
    return color + (1 - alpha) * _checkerboard()


def _checkerboard() -> np.ndarray:
    rows, columns = np.indices(2 * [PIXELS_PER_POINT * THUMBNAIL]) // (THUMBNAIL // 3)
    return np.choose((rows + columns) % 2, THUMBNAIL_GREYS)[..., np.newaxis]


def _cross_out(thumbnail: np.ndarray) -> np.ndarray:
    rows, columns = np.indices(thumbnail.shape[:2])
    distance = np.abs(rows + columns - len(thumbnail) + 1) / math.sqrt(2)
    line = np.clip(PIXELS_PER_POINT + 0.5 - distance, 0, 1)[..., np.newaxis]
    background = _checkerboard()
    faded = background + (thumbnail - background) / 4
    return faded + line * (0.1 - faded)


def _as_number(name: str, text: str) -> int | float:
    """Return a typed number. Raise ValueError with what to type instead."""
    text = text.strip().removesuffix("%").removesuffix("px").rstrip()
    try:
        if name == "max_block_fraction":
            return float(text.replace(",", ".")) / 100
        if name == "min_block_px":
            return float(text.replace(",", "."))
        if re.fullmatch(r"\d{1,3}(,\d{3})+", text):
            text = text.replace(",", "")
        return int(text)
    except ValueError:
        kind = "number" if name in ("max_block_fraction", "min_block_px") else "whole number"
        example = _as_text(name, getattr(Settings, name))
        raise ValueError(f"Enter a {kind}, such as {example}") from None


def _as_text(name: str, value: float) -> str:
    if name == "max_block_fraction":
        return f"{100 * value:.12g}"
    return f"{value:,}" if isinstance(value, int) else f"{value:.12g}"


def _render(
    renderer: CpuRenderer, genes: list[np.ndarray], size: tuple[int, int], pixels_per_point: int
) -> np.ndarray:
    width, height = size
    return renderer.render(np.stack(genes), pixels_per_point * width, pixels_per_point * height)


def _export(
    renderer: CpuRenderer, genes: np.ndarray, size: int, path: Path, inputs: list[Path]
) -> None:
    if path.suffix.lower() != ".png":
        raise InputError(f"Choose a name that ends in .png, not {path.name}")
    check_output(path, inputs)
    save_png(renderer, genes, size, path)


def fit(width: int, height: int, room_width: int, room_height: int) -> tuple[int, int]:
    """Return the largest size with the shape of `width` x `height` that fits the room."""
    if min(room_width, room_height) < 1:
        return 0, 0
    scale = min(room_width / width, room_height / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def clock(seconds: float) -> str:
    """Return a duration as 1:05, or 1:01:05 from an hour on."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


def readouts(update: Update | None, generations: int) -> dict[str, str]:
    """Return the labels and values that describe the progress of a run."""
    if update is None:
        return dict.fromkeys(("Similarity", "Generation", "Generations/s", "Time"), "–")
    return {
        "Similarity": f"{update.similarity:.1%}",
        "Generation": f"{update.generation:,} of {generations:,}",
        "Generations/s": f"{update.generations_per_second:,.0f}",
        "Time": clock(update.elapsed),
    }


def preview_gap(width: int) -> int:
    """Return the space in points between previews of this width."""
    return max(PREVIEW_GAP, PREVIEW_PITCH - width)


def ticks(end: int, most: int = 6) -> list[int]:
    """Return up to `most` round numbers from 0 to `end`, more than `end / most` apart."""
    step = next(
        step
        for power in itertools.count()
        for step in (10**power, 2 * 10**power, 5 * 10**power)
        if end // step < most
    )
    return list(range(0, end + 1, step))


def place_labels(
    lines: list[float], widths: list[float], right: float, gap: float = 4
) -> list[float | None]:
    """Return the left edge of the label after each vertical line, from left to right.

    None means that there is no room before the next line or the right edge.
    """
    ends = [*lines, right + gap][1:]
    return [
        line + gap if line + 2 * gap + width <= end else None
        for line, width, end in zip(lines, widths, ends, strict=True)
    ]


def bends(points: list[tuple[float, int]]) -> list[tuple[float, int]]:
    """Return the points that a line needs when heights are rounded to whole numbers.

    A slow rise by single points becomes a slope instead of stairs. Before a larger jump, the
    end of the flat part stays, or the jump would look like a slope too.
    """
    return [
        point
        for index, point in enumerate(points)
        if index in (0, len(points) - 1)
        or point[1] != points[index - 1][1]
        or abs(points[index + 1][1] - point[1]) > 1
    ]

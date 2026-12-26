"""What the window shows and does, kept apart from Tk so that it runs without a display."""

import itertools
import logging
import queue
import tempfile
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum, auto
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from image_regeneration.config import InputError, Settings
from image_regeneration.export import check_output, save_png
from image_regeneration.images import load_blocks, load_target, shrink
from image_regeneration.islands import Run, Update
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
PIXELS_PER_POINT = 2  # Retina; other screens scale the picture down
TARGET_SIZE = 2048  # longest side of the target kept for showing it

logger = logging.getLogger(__name__)


class Phase(Enum):
    """What the session is busy with. Only one of these can happen at a time."""

    READY = auto()
    LOADING = auto()
    PREPARING = auto()  # started, but not evolving yet
    RUNNING = auto()
    STOPPING = auto()
    SAVING = auto()


class Picture(NamedTuple):
    """A picture file ready to show, and its size on screen in points."""

    path: Path
    size: tuple[int, int]


class Session:
    """The chosen images, the current run and its pictures.

    Call it only from the main thread. Nothing here waits, except `close`: slow work goes to
    one worker thread, and `poll` picks up the results.
    """

    def __init__(self, settings: Settings = Settings()) -> None:
        """Choose the sample images."""
        self.settings = settings
        self.phase = Phase.READY
        self.message = ""
        self.failed = False  # whether the message is an error
        self.target: Path | None = None
        self.blocks = sorted((SAMPLES / "blocks").glob("*.svg"))
        self.update: Update | None = None  # newest of the latest run
        self.view = (0, 0)  # room for each picture in points, set by the window
        self.target_picture: Picture | None = None
        self.best_picture: Picture | None = None
        self._original: np.ndarray | None = None
        self._renderer: CpuRenderer | None = None
        self._run: Run | None = None
        self._drawn_genes: np.ndarray | None = None
        self._drawn_size = (0, 0)
        self._drawn_at = 0.0  # elapsed seconds of the run
        self._folder = tempfile.TemporaryDirectory(prefix="image-regeneration-")
        self._file_numbers = itertools.count()
        self._worker = ThreadPoolExecutor(1, "window")
        self._jobs: deque[tuple[Future, Callable, Iterable[Path]]] = deque()
        self.choose_target(SAMPLES / "landscape.svg")

    @property
    def can_choose(self) -> bool:
        """Whether the target and blocks can be changed."""
        return self.phase is Phase.READY

    @property
    def can_start(self) -> bool:
        """Whether a run can start."""
        return self.phase is Phase.READY and self.target is not None and bool(self.blocks)

    @property
    def can_stop(self) -> bool:
        """Whether there is a run to stop."""
        return self.phase in (Phase.PREPARING, Phase.RUNNING)

    @property
    def can_export(self) -> bool:
        """Whether a run has ended with a picture. A running one would change meanwhile."""
        return self.phase is Phase.READY and self.update is not None

    @property
    def finished(self) -> bool:
        """Whether the latest run went through all its generations."""
        return self.update is not None and self.update.generation == self.settings.generations

    @property
    def picture_size(self) -> tuple[int, int]:
        """The size in points at which both pictures fit their room."""
        if self._original is None:
            return 0, 0
        height, width = self._original.shape[:2]
        return fit(width, height, *self.view)

    def choose_target(self, path: Path) -> None:
        """Load another target. The current one stays if that fails."""
        if self.can_choose:
            self._begin(Phase.LOADING, f"Loading {path.name}…")
            self._submit(
                lambda: load_target(path, TARGET_SIZE),
                lambda original: self._use_target(path, original),
                [path],
            )

    def choose_blocks(self, paths: list[Path]) -> None:
        """Check and use other blocks. The current ones stay if that fails."""
        if self.can_choose:
            self._begin(Phase.LOADING, "Loading blocks…")
            self._submit(lambda: load_blocks(paths), lambda _: self._use_blocks(paths), paths)

    def start(self) -> None:
        """Start a run with the chosen images."""
        if self.can_start:
            self._forget_run()
            self._begin(Phase.PREPARING, "Preparing. The first run takes a few seconds longer.")
            target, blocks = self.target, self.blocks
            self._submit(lambda: self._prepare(target, blocks), self._evolve, [target, *blocks])

    def stop(self) -> None:
        """End the run. Its best picture so far stays."""
        if self.can_stop:
            self._begin(Phase.STOPPING, "Stopping…")
            if self._run is not None:
                self._worker.submit(self._run.stop)

    def export(self, path: Path, size: int) -> None:
        """Save the best picture as a PNG with `size` as its longest side."""
        if self.can_export:
            self._begin(Phase.SAVING, f"Saving {path.name}…")
            renderer, genes, inputs = self._renderer, self.update.genes, [self.target, *self.blocks]
            self._submit(
                lambda: _export(renderer, genes, size, path, inputs),
                lambda _: self._begin(Phase.READY, f"Saved {path.name}"),
                [path, *inputs],
            )

    def poll(self) -> bool:
        """Take in what other threads have done. Returns whether anything changed."""
        changed = self._read_updates()
        while self._jobs and self._jobs[0][0].done():
            changed = True
            job, use, paths = self._jobs.popleft()
            try:
                result = job.result()
            except Exception as error:
                self._fail(error, paths)
            else:
                use(result)
        self._draw()
        return changed

    def close(self) -> None:
        """End everything and wait for it. A picture that is being saved is finished first."""
        if self._run is not None:
            self._run.stop()
        self._worker.shutdown()
        self._folder.cleanup()

    def _begin(self, phase: Phase, message: str) -> None:
        self.phase, self.message, self.failed = phase, message, False

    def _submit(self, work: Callable, use: Callable, paths: Iterable[Path] = ()) -> None:
        """Do `work` on the worker thread, then `use` its result on the main thread."""
        self._jobs.append((self._worker.submit(work), use, paths))

    def _fail(self, error: Exception, paths: Iterable[Path] = ()) -> None:
        """Show an error in plain words, naming files without their folders."""
        if self._run is None:
            self.phase = Phase.READY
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
        self.update = self.best_picture = self._renderer = self._drawn_genes = None
        self._drawn_at = 0.0

    def _use_target(self, path: Path, original: np.ndarray) -> None:
        self._forget_run()
        self.target, self._original, self.target_picture = path, original, None
        self._begin(Phase.READY, "Ready")

    def _use_blocks(self, paths: list[Path]) -> None:
        self.blocks = paths
        self._begin(Phase.READY, "Ready")

    def _prepare(self, target: Path, blocks: list[Path]) -> tuple[CpuRenderer, Run]:
        renderer = CpuRenderer(load_target(target, self.settings.resolution), load_blocks(blocks))
        return renderer, Run(self.settings, renderer)

    def _evolve(self, prepared: tuple[CpuRenderer, Run]) -> None:
        if self.phase is not Phase.PREPARING:
            self._begin(Phase.READY, "Stopped before the first picture")
            return
        self._renderer, self._run = prepared
        self._run.start()

    def _read_updates(self) -> bool:
        """Take the newest update of the run, skipping older ones."""
        newest = None
        while self._run is not None:
            try:
                newest = self._run.updates.get_nowait()
            except queue.Empty:
                break
            if newest.finished:
                self._run = None
        if newest is None:
            return False
        if newest.genes is not None:
            self.update = newest
        if newest.finished:
            if self.update is None:
                message = "Stopped before the first picture"
            else:
                outcome = "Finished" if self.finished else "Stopped"
                message = f"{outcome} after {clock(newest.elapsed)}"
            self._begin(Phase.READY, message)
            if newest.error is not None:
                self._fail(newest.error)
        elif self.can_stop and newest.generation > 0:
            self._begin(Phase.RUNNING, f"Evolving at {newest.size} px")
        return True

    def _draw(self) -> None:
        """Redraw one picture that is out of date, unless the worker is still busy."""
        size = self.picture_size
        if self._jobs or 0 in size:
            return
        if self.target_picture is None or self.target_picture.size != size:
            original = self._original
            self._submit(
                lambda: self._save(shrink(original, PIXELS_PER_POINT * max(size)), size),
                lambda picture: self._show_target(original, picture),
            )
            return
        if self.update is None:
            return
        # shortcut: Tk leaks the file of every picture it shows, about 0.2 MB. Drawing ever less
        # often keeps an hour of evolving below 150 MB. Drop this once Tk frees them.
        too_soon = (
            self._run is not None
            and self.update.elapsed - self._drawn_at < self.update.elapsed / 100
        )
        improved = self._drawn_genes is not self.update.genes
        if self._drawn_size != size or (improved and not too_soon):
            renderer, genes = self._renderer, self.update.genes
            self._drawn_genes, self._drawn_size = genes, size
            self._drawn_at = self.update.elapsed
            width, height = size
            self._submit(
                lambda: self._save(
                    renderer.render(
                        genes[np.newaxis], PIXELS_PER_POINT * width, PIXELS_PER_POINT * height
                    )[0],
                    size,
                ),
                lambda picture: self._show_best(renderer, picture),
            )

    def _save(self, picture: np.ndarray, size: tuple[int, int]) -> Picture:
        path = Path(self._folder.name, f"{next(self._file_numbers)}.jpg")
        Image.fromarray((picture * 255).round().astype(np.uint8)).save(
            path, quality=90, subsampling=0
        )
        return Picture(path, size)

    def _show_target(self, original: np.ndarray, picture: Picture) -> None:
        if original is self._original:  # not replaced in the meantime
            self.target_picture = picture

    def _show_best(self, renderer: CpuRenderer, picture: Picture) -> None:
        if renderer is self._renderer:  # still the same run
            self.best_picture = picture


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

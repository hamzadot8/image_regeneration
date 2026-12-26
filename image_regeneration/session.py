"""What the window shows and does, kept apart from Tk so that it runs without a display."""

import itertools
import logging
import queue
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum, auto
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from image_regeneration.config import InputError, Settings
from image_regeneration.engine import smaller_stages
from image_regeneration.export import check_output, save_png
from image_regeneration.images import load_blocks, load_target, shrink
from image_regeneration.islands import Run, Update
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
PIXELS_PER_POINT = 2  # Retina; other screens scale the picture down
TARGET_SIZE = 2048  # longest side of the target kept for showing it, or more if it evolves larger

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


class Job(NamedTuple):
    """Work on the worker thread, and what to do with its result on the main thread."""

    work: Future
    use: Callable
    paths: Iterable[Path]  # files that an error may name
    drawing: tuple[int, int] | None  # size of the picture, if this only draws one


class Session:
    """The chosen images, the current run and its pictures.

    Call it only from the main thread. Nothing here waits, except `close`: slow work goes to
    one worker thread, and `poll` picks up the results.
    """

    def __init__(self, settings: Settings = Settings()) -> None:
        """Load the sample images."""
        self.settings = settings
        self.phase = Phase.READY
        self.message = ""
        self.failed = False  # whether the message is an error
        self.target: Path | None = None
        self.blocks: list[Path] = []
        self.update: Update | None = None  # newest of the latest run
        self.view = (0, 0)  # room for each picture in points, set by the window
        self.target_picture: Picture | None = None
        self.best_picture: Picture | None = None
        # The loaded images are what evolves, even if their files change later.
        self._original: np.ndarray | None = None
        self._textures: tuple[np.ndarray, ...] = ()
        self._renderer: CpuRenderer | None = None  # of the run that `update` belongs to
        self._next_renderer: CpuRenderer | None = None  # of a new run without a picture yet
        self._run: Run | None = None
        self._cancel_loading = threading.Event()
        self._drawn_genes: np.ndarray | None = None
        self._drawn_size = (0, 0)
        self._drawn_at = 0.0  # elapsed seconds of the run
        self._undrawable: tuple[int, int] | None = None  # size at which drawing failed
        self._folder = tempfile.TemporaryDirectory(
            prefix="image-regeneration-", ignore_cleanup_errors=True
        )
        self._file_numbers = itertools.count()
        self._worker = ThreadPoolExecutor(1, "window")
        self._jobs: deque[Job] = deque()
        target, blocks = SAMPLES / "landscape.svg", sorted((SAMPLES / "blocks").glob("*.svg"))
        self._load(
            "Loading the samples…",
            lambda cancel: (self._read_target(target, cancel), load_blocks(blocks, cancel)),
            lambda loaded: (
                self._use_target(target, loaded[0]),
                self._use_blocks(blocks, loaded[1]),
            ),
            [target, *blocks],
        )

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
        """Whether there is a run, or loading that can take long, to stop."""
        return self.phase in (Phase.LOADING, Phase.PREPARING, Phase.RUNNING)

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
            self._load(
                f"Loading {path.name}…",
                lambda cancel: self._read_target(path, cancel),
                lambda original: self._use_target(path, original),
                [path],
            )

    def choose_blocks(self, paths: list[Path]) -> None:
        """Check and use other blocks. The current ones stay if that fails."""
        if self.can_choose:
            self._load(
                "Loading blocks…",
                lambda cancel: load_blocks(paths, cancel),
                lambda textures: self._use_blocks(paths, textures),
                paths,
            )

    def start(self) -> None:
        """Start a run with the chosen images. An earlier picture stays until its first one."""
        if self.can_start:
            self._begin(Phase.PREPARING, "Preparing. The first run takes a few seconds longer.")
            original, textures = self._original, self._textures
            self._submit(lambda: self._prepare(original, textures), self._evolve)

    def stop(self) -> None:
        """End the run, keeping its best picture so far, or end loading."""
        if self.can_stop:
            self._begin(Phase.STOPPING, "Stopping…")
            self._cancel_loading.set()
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
                    self._begin(Phase.READY, "Stopped")
                else:
                    self.phase = Phase.READY
                    self._explain(error, job.paths)
            else:
                job.use(result)
        self._draw()
        return changed

    def close(self) -> None:
        """End everything and wait for it. A picture that is being saved is finished first."""
        self._cancel_loading.set()
        if self._run is not None:
            self._run.stop()
        self._worker.shutdown()
        self._folder.cleanup()

    def _begin(self, phase: Phase, message: str) -> None:
        self.phase, self.message, self.failed = phase, message, False

    def _submit(
        self,
        work: Callable,
        use: Callable,
        paths: Iterable[Path] = (),
        drawing: tuple[int, int] | None = None,
    ) -> None:
        self._jobs.append(Job(self._worker.submit(work), use, paths, drawing))

    def _load(self, message: str, work: Callable, use: Callable, paths: Iterable[Path]) -> None:
        """Load files with `work`, which gets the event that cancels it."""
        self._begin(Phase.LOADING, message)
        self._cancel_loading = cancel = threading.Event()
        self._submit(lambda: work(cancel), use, paths)

    def _read_target(self, path: Path, cancel: threading.Event) -> np.ndarray:
        return load_target(path, max(TARGET_SIZE, self.settings.resolution), cancel)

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
        self.update = self.best_picture = self._renderer = self._drawn_genes = None
        self._drawn_at = 0.0
        self._undrawable = None

    def _use_target(self, path: Path, original: np.ndarray) -> None:
        self._forget_run()
        self.target, self._original, self.target_picture = path, original, None
        self._begin(Phase.READY, "Ready")

    def _use_blocks(self, paths: list[Path], textures: tuple[np.ndarray, ...]) -> None:
        self.blocks, self._textures = paths, textures
        self._begin(Phase.READY, "Ready")

    def _prepare(
        self, original: np.ndarray, textures: tuple[np.ndarray, ...]
    ) -> tuple[CpuRenderer, Run]:
        renderer = CpuRenderer(shrink(original, self.settings.resolution), textures)
        return renderer, Run(self.settings, renderer)

    def _evolve(self, prepared: tuple[CpuRenderer, Run]) -> None:
        if self.phase is not Phase.PREPARING:
            self._begin(Phase.READY, "Stopped before the first picture")
            return
        self._next_renderer, self._run = prepared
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
            if self._next_renderer is not None:
                self._forget_run()
                self._renderer, self._next_renderer = self._next_renderer, None
            self.update = newest
        if newest.finished:
            self._next_renderer = None
            self._undrawable = None  # the last picture is worth another try
            if newest.genes is None:
                message = "Stopped before the first picture"
            else:
                outcome = "Finished" if self.finished else "Stopped"
                message = f"{outcome} after {clock(newest.elapsed)}"
            self._begin(Phase.READY, message)
            if newest.error is not None:
                self._explain(newest.error)
        elif self.phase in (Phase.PREPARING, Phase.RUNNING) and newest.generation > 0:
            self.phase = Phase.RUNNING
            if not self.failed:
                self.message = self._step()
        return True

    def _step(self) -> str:
        """Say which of the stages from low to high resolution the run is in."""
        smaller = smaller_stages(self.settings, max(self._renderer.target.shape[:2]))
        if not smaller:
            return "Evolving"
        step = 1 + sum(size < self.update.size for size, _ in smaller)
        return f"Evolving, step {step} of {len(smaller) + 1}"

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
                drawing=size,
            )

    def _save(self, picture: np.ndarray, size: tuple[int, int]) -> Picture:
        path = Path(self._folder.name, f"{next(self._file_numbers)}.jpg")
        path.parent.mkdir(exist_ok=True)  # macOS empties its temporary folder now and then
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

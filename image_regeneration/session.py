"""What the window shows and does, kept apart from Tk so that it runs without a display."""

import itertools
import logging
import queue
import tempfile
import threading
import time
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
from image_regeneration.islands import HistoryPoint, Run, Update
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
PIXELS_PER_POINT = 2  # Retina; other screens scale the picture down
TARGET_SIZE = 2048  # longest side of the target kept for showing it, or more if it evolves larger
PREVIEW_WIDTH = 112  # at most, in points, so that wide pictures leave room for several
PREVIEW_GAP = 10
PREVIEW_PITCH = 64  # at least, so that the labels of narrow pictures stay apart
SETTLE_SECONDS = 0.3  # without moving through the history, before a sharp picture is worth it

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

    path: Path  # a PPM has one pixel per point, a JPG PIXELS_PER_POINT
    size: tuple[int, int]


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
        self.history: tuple[HistoryPoint, ...] = ()  # of the run that `update` belongs to
        self.moment: HistoryPoint | None = None  # looked at instead of the newest
        self.view = (0, 0)  # room for each picture in points, set by the window
        self.preview_room = (0, 0)  # for all previews together, set by the window
        self.target_picture: Picture | None = None
        self.best_picture: Picture | None = None  # or the one of `moment`
        self.previews: Previews | None = None
        # The loaded images are what evolves, even if their files change later.
        self._original: np.ndarray | None = None
        self._textures: tuple[np.ndarray, ...] = ()
        self._renderer: CpuRenderer | None = None  # of the run that `update` belongs to
        self._next_renderer: CpuRenderer | None = None  # of a new run without a picture yet
        self._run: Run | None = None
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
            self.settings.islands,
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
        """Save the picture that is shown as a PNG with `size` as its longest side."""
        if self.can_export:
            self._begin(Phase.SAVING, f"Saving {path.name}…")
            renderer, genes, inputs = self._renderer, self.shown.genes, [self.target, *self.blocks]
            what = f"generation {self.moment.generation:,} as " if self.moment else ""
            self._submit(
                lambda: _export(renderer, genes, size, path, inputs),
                lambda _: self._begin(Phase.READY, f"Saved {what}{path.name}"),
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
        self.moment = self.previews = self._previewed = None
        self.history = ()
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
            if self._next_renderer is not None:
                self._forget_run()
                self._renderer, self._next_renderer = self._next_renderer, None
            self.update, self.history = newest, run.history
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
        smaller = self._smaller_sizes()
        if not smaller:
            return "Evolving"
        return f"Evolving, step {self._step_at(self.update.size)} of {len(smaller) + 1}"

    def _step_at(self, size: int) -> int:
        return 1 + sum(smaller < size for smaller in self._smaller_sizes())

    def _smaller_sizes(self) -> list[int]:
        """Return the sizes of the stages before the last one."""
        longest_side = max(self._renderer.target.shape[:2])
        return [size for size, _ in smaller_stages(self.settings, longest_side)]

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
            renderer = self._renderer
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
        update, renderer, size = self.update, self._renderer, self.preview_size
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
        if renderer is self._renderer:  # still the same run
            self.best_picture = picture

    def _show_previews(self, renderer: CpuRenderer, previews: Previews) -> None:
        if renderer is self._renderer:
            self.previews = previews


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
    """Return the left edge of the label beside each vertical line, from left to right.

    A label goes right of its line, or else left of it, where it is clear of other labels and
    lines. The newest lines come first. None means that there is no room.
    """
    places: list[float | None] = [None] * len(lines)
    taken = [(line, line) for line in lines]
    for index, (line, width) in reversed(list(enumerate(zip(lines, widths, strict=True)))):
        for left in (line + gap, line - gap - width):
            if 0 <= left <= right - width and all(
                end + gap <= left or left + width + gap <= start for start, end in taken
            ):
                places[index] = left
                taken.append((left, left + width))
                break
    return places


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

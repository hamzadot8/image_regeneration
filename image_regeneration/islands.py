"""Evolve several islands at once and share their best individuals.

A `Run` is controlled from any thread and reports through a bounded queue, so the command
line and a window can both drive it. The picture for a seed does not depend on thread
timing: islands only affect each other when all of them have reached the same generation.
"""

import logging
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from image_regeneration import gpu
from image_regeneration.config import InputError, Settings
from image_regeneration.engine import Island, IslandState
from image_regeneration.images import shrink
from image_regeneration.renderers import CpuRenderer

# Mutation size of each island, repeating when there are more. The first keeps the default.
MUTATION_SCALES = (1.0, 0.7, 1.3, 0.8, 1.2, 0.9)
BATCH_SECONDS = 0.1  # compiled code cannot be interrupted, so this bounds pause and stop
STOP_SECONDS = 0.8
UPDATE_SECONDS = 0.5
SCORE_SIZE = 640  # keeps updates quick when the target is larger
MAX_UPDATES = 10
SAVE_SECONDS = 10
MAX_HISTORY = 200
MAX_HISTORY_BYTES = 64_000_000  # less than MAX_HISTORY above 8900 blocks, keeps saves quick

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Update:
    """The state of a run. Gene arrays are never changed after they are published."""

    generation: int  # average over the islands
    size: int  # longest side in pixels that every island has reached, 0 before the first
    similarity: float  # of `genes`, measured at the same size in every stage
    elapsed: float  # seconds, without pauses
    generations_per_second: float  # lately, or over the whole run at the end
    island_genes: tuple[np.ndarray | None, ...]  # each island's best
    genes: np.ndarray | None  # best of all, None if the run ended before there was one
    device: str  # "cpu" or "gpu", whichever evolves the current stage
    finished: bool  # no more updates follow
    error: Exception | None  # what ended the run early, if anything


class HistoryPoint(NamedTuple):
    """The best individual at one moment of a run."""

    generation: int  # average over the islands
    size: int  # as in Update
    similarity: float
    genes: np.ndarray


class RunState(NamedTuple):
    """A moment of a run, from which it can continue.

    Islands can be at different generations, but all have taken part in the same migrations.
    """

    goal: int  # generation at which the islands wait for each other next
    elapsed: float
    islands: Sequence[IslandState]
    history: tuple[HistoryPoint, ...]


class _Best(NamedTuple):
    """The best individual of an island when it last finished a batch."""

    genes: np.ndarray
    error: float  # mean square, because islands can be at different canvas sizes
    generation: int
    size: int  # longest side of the canvas
    state: IslandState  # of the whole island


class Run:
    """All islands of one run, on threads that leave at least one CPU core free."""

    def __init__(
        self,
        settings: Settings,
        renderer: CpuRenderer,
        state: RunState | None = None,
        save: Callable[[RunState], None] | None = None,
    ) -> None:
        """Prepare a run, or the rest of one from its `state`. Nothing runs before `start`.

        `save` is called on a thread of its own every SAVE_SECONDS and after the last update.
        """
        self.updates: queue.Queue[Update] = queue.Queue(MAX_UPDATES)
        # Best individuals at up to MAX_HISTORY moments, spread evenly over the generations so
        # far. Any thread may read it: it is replaced, never changed.
        self.history: tuple[HistoryPoint, ...] = state.history if state else ()
        self.saved = state is not None  # whether there is a checkpoint of this run
        self._settings = settings
        self._renderer = renderer
        self._rngs = np.random.default_rng(settings.seed).spawn(settings.islands)
        self._islands: list[Island | None] = [None] * settings.islands
        self._states = state.islands if state else [None] * settings.islands
        self._save = save
        self._batches = [1] * settings.islands
        self._device = settings.device  # becomes "cpu" when the GPU cannot be used
        self._device_in_use = "cpu"
        self._gpu: gpu.GpuRenderer | None = None  # set while the GPU evolves all islands
        self._chosen_until = 0  # generation at which to choose a device again
        self._threads: list[threading.Thread] = []
        self._scorer = CpuRenderer(shrink(renderer.target, SCORE_SIZE), renderer.blocks)
        self._elapsed = state.elapsed if state else 0.0  # before `start`
        self._started = 0.0
        self._similarity = 0.0
        self._speed = 0.0
        self._speed_since = (0, 0.0)  # generation and elapsed seconds

        # Guards everything below and wakes threads when any of it changes.
        self._changed = threading.Condition()
        self._bests: list[_Best | None] = [None] * settings.islands
        self._waiting: deque[list[int]] = deque()  # islands that need a thread
        self._arrived = 0  # islands that reached the goal or the next choice of device
        self._goal = (
            state.goal if state else min(settings.migration_interval, settings.generations)
        )
        self._paused_at: float | None = None
        self._ended = False
        self._error: Exception | None = None

    def start(self) -> None:
        """Start evolving in the background."""
        with self._changed:
            now = time.perf_counter()
            self._started = now - self._elapsed
            if self._paused_at is not None:
                self._paused_at = now
        self._thread_count = min(
            self._settings.islands, max(1, (os.process_cpu_count() or 1) - 1)
        )
        workers = [
            threading.Thread(target=self._work, name=f"island-{number}")
            for number in range(self._thread_count)
        ]
        self._queue(list(range(self._settings.islands)))
        progress = threading.Thread(target=self._report, args=(workers,), name="progress")
        self._threads = [*workers, progress]
        if self._save:
            self._threads.append(
                threading.Thread(target=self._keep_saving, args=(progress,), name="checkpoint")
            )
        for thread in self._threads:
            thread.start()

    def pause(self) -> None:
        """Let every island finish its current batch, then wait without using the CPU."""
        with self._changed:
            if self._paused_at is None:
                self._paused_at = time.perf_counter()

    def resume(self) -> None:
        """Continue after a pause."""
        with self._changed:
            if self._paused_at is not None:
                self._started += time.perf_counter() - self._paused_at
                self._paused_at = None
                self._changed.notify_all()

    def stop(self) -> np.ndarray | None:
        """End the run and return the best genes so far, or None if there are none yet.

        Returns within a second. A thread in the middle of a single generation or a first
        drawing that takes longer than that ends by itself right after it.
        """
        self._end()
        deadline = time.perf_counter() + STOP_SECONDS
        for thread in self._threads:
            # `start` may still be starting them on another thread.
            if thread.is_alive():
                thread.join(max(0, deadline - time.perf_counter()))
        with self._changed:
            best = _fittest(self._bests)
        return best and best.genes

    def _end(self, error: Exception | None = None) -> None:
        """Tell every thread to finish. Only the first error is kept."""
        with self._changed:
            self._ended = True
            self._error = self._error or error
            self._changed.notify_all()

    def _work(self) -> None:
        """Advance whichever island is next, one batch at a time, until the run ends.

        Sharing threads this way keeps them all busy when there are more islands than
        threads, and when some threads are on slower cores. The GPU needs one thread, which
        advances all islands together.
        """
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(
                        lambda: self._ended or (self._waiting and self._paused_at is None)
                    )
                    if self._ended:
                        return
                    indexes = self._waiting.popleft()
                self._advance(indexes)
                self._hand_back(indexes)
        except Exception as error:
            self._end(error)

    def _queue(self, indexes: list[int]) -> None:
        """Ask for a thread: one for all islands on the GPU, one for each on the CPU."""
        with self._changed:
            self._waiting.extend([indexes] if self._gpu else [[index] for index in indexes])
            self._changed.notify_all()

    def _advance(self, indexes: list[int]) -> None:
        """Create an island, or evolve one or all of them for about BATCH_SECONDS."""
        first = indexes[0]
        island = self._islands[first]
        if island is None:
            if self._device == "gpu":
                gpu.load_torch()  # raises before there is a first picture that would be saved
            self._islands[first] = Island(
                self._settings,
                self._renderer,
                self._rngs[first],
                MUTATION_SCALES[first % len(MUTATION_SCALES)],
                self._states[first],
            )
            return
        # Do not run on into the next stage, where a batch of this size would take much longer.
        stop = min(self._goal, self._chosen_until)
        batch = min(self._batches[first], stop - island.generation)
        started = time.perf_counter()
        if self._gpu:
            try:
                self._gpu.evolve(self._islands, batch)
            except RuntimeError as error:
                self._leave_gpu(error)
                return
            if island.generation == self._chosen_until < self._settings.generations:
                # Enter the next stage now, so that a saved state never has the old errors.
                with ThreadPoolExecutor(self._thread_count) as pool:
                    list(pool.map(lambda island: island.evolve(0), self._islands))
        else:
            island.evolve(batch)
        elapsed = time.perf_counter() - started
        self._batches[first] = min(
            2 * self._batches[first], int(batch * BATCH_SECONDS / elapsed) + 1
        )

    def _hand_back(self, indexes: list[int]) -> None:
        """Publish the best of the islands and queue them again, or wait for the others."""
        bests = [_best_of(self._islands[index]) for index in indexes]
        with self._changed:
            # All at once, because the GPU can only resume islands at the same generation.
            for index, best in zip(indexes, bests):
                self._bests[index] = best
            self._changed.notify_all()
            if bests[0].generation < min(self._goal, self._chosen_until):
                self._queue(indexes)
                return
            self._arrived += len(indexes)
            if self._arrived < len(self._islands):
                return
            self._arrived = 0
        # No other thread holds an island now, so this needs no lock.
        self._continue_together()

    def _continue_together(self) -> None:
        """Migrate at the goal, choose a device for a new stage, and queue all islands."""
        generations = [island.generation for island in self._islands]
        if min(generations) == self._goal:
            if self._goal == self._settings.generations:
                self._end()
                return
            _migrate(self._islands)
            bests = [_best_of(island) for island in self._islands]
            with self._changed:
                # Together with the goal, so that a saved state is never halfway a migration.
                self._bests = bests
                self._goal = min(
                    self._goal + self._settings.migration_interval, self._settings.generations
                )
        if min(generations) < max(generations):
            # Saved on the CPU. The GPU needs equal generations, so they catch up there first.
            self._chosen_until = max(generations)
        elif generations[0] >= self._chosen_until:
            self._chosen_until = self._islands[0].stage_end
            self._batches = [1] * len(self._islands)
            self._gpu = self._choose_gpu()
            self._device_in_use = "gpu" if self._gpu else "cpu"
        self._queue(list(range(len(self._islands))))

    def _choose_gpu(self) -> gpu.GpuRenderer | None:
        """Return a renderer if the GPU should evolve the coming stage, or None."""
        if self._device == "cpu":
            return None
        try:
            gpu.load_torch()
            renderer = gpu.GpuRenderer(self._islands[0].renderer.target, self._renderer.blocks)
            if self._device == "gpu" or gpu.is_faster(
                renderer, self._islands, self._thread_count
            ):
                return renderer
        except InputError as error:
            if self._device == "gpu":
                raise
            self._device = "cpu"
            logger.info("Using the CPU. %s", error)
        except RuntimeError as error:
            self._leave_gpu(error)
        return None

    def _leave_gpu(self, error: RuntimeError) -> None:
        """Continue on the CPU after running out of GPU memory. Raise any other error."""
        if not gpu.out_of_memory(error):
            raise error
        logger.warning("Out of GPU memory, continuing on the CPU")
        self._gpu = None
        self._device = self._device_in_use = "cpu"
        gpu.release_memory(error)

    def _report(self, workers: list[threading.Thread]) -> None:
        """Send updates while the run lasts, and a last one when every island thread is done."""
        with self._changed:
            self._changed.wait_for(lambda: self._ended or None not in self._bests)
        while not self._ended:
            size = self._send_update()
            with self._changed:
                self._changed.wait_for(lambda: self._ended or self._paused_at is None)
                self._changed.wait_for(
                    lambda: self._ended or _smallest(self._bests) != size, UPDATE_SECONDS
                )
        for worker in workers:
            worker.join()
        self._gpu = None
        gpu.release_memory(self._error)
        self._send_update(finished=True)

    def _send_update(self, finished: bool = False) -> int:
        """Queue the current state, dropping the oldest update if nobody reads them.

        Returns the size that every island has reached.
        """
        with self._changed:
            bests = tuple(self._bests)
            elapsed = self._elapsed_now()
        best = _fittest(bests)
        if best is not None:
            try:
                self._similarity = float(self._scorer.score(best.genes[np.newaxis])[0])
            except Exception as error:
                # The reader waits for a last update, so it must arrive even now.
                self._end(error)
        generation = sum(best.generation for best in bests if best) // len(bests)
        last_generation, last_elapsed = (0, 0.0) if finished else self._speed_since
        # Around a pause, updates can be too close together to measure speed.
        if finished or elapsed - last_elapsed >= UPDATE_SECONDS / 2:
            self._speed = (generation - last_generation) / (elapsed - last_elapsed)
            self._speed_since = (generation, elapsed)
        size = _smallest(bests)
        if best is not None and self._error is None:
            self._remember(HistoryPoint(generation, size, self._similarity, best.genes))
        if self.updates.full():
            try:
                self.updates.get_nowait()
            except queue.Empty:
                pass  # read in the meantime
        self.updates.put_nowait(
            Update(
                generation=generation,
                size=size,
                similarity=self._similarity,
                elapsed=elapsed,
                generations_per_second=self._speed,
                island_genes=tuple(best and best.genes for best in bests),
                genes=best and best.genes,
                device=self._device_in_use,
                finished=finished,
                error=self._error,
            )
        )
        return size

    def _elapsed_now(self) -> float:
        """Return the seconds of the run without pauses. Needs the lock."""
        now = time.perf_counter() if self._paused_at is None else self._paused_at
        return now - self._started

    def _remember(self, point: HistoryPoint) -> None:
        """Add a point to the history, thinning it out evenly when it is full."""
        points = [*(old for old in self.history if old.generation < point.generation), point]
        if len(points) > max(2, min(MAX_HISTORY, MAX_HISTORY_BYTES // point.genes.nbytes)):
            # Drop the one that leaves the smallest gap. The first and last always stay.
            del points[
                min(
                    range(1, len(points) - 1),
                    key=lambda i: points[i + 1].generation - points[i - 1].generation,
                )
            ]
        self.history = tuple(points)

    def _state(self) -> RunState | None:
        """Return the state of the run, or None before the first update."""
        history = self.history
        with self._changed:
            if not history or None in self._bests:
                return None
            return RunState(
                self._goal, self._elapsed_now(), [best.state for best in self._bests], history
            )

    def _keep_saving(self, progress: threading.Thread) -> None:
        """Save regularly while the run lasts, and once more after the last update."""
        saved = None
        ended = False
        while not ended:
            with self._changed:
                ended = self._changed.wait_for(lambda: self._ended, SAVE_SECONDS)
            if ended:
                progress.join()
            state = self._state()
            if state is None:
                continue
            moment = (
                state.goal,
                state.history[-1].generation,
                [island.generation for island in state.islands],
            )
            if moment == saved:
                continue  # paused
            try:
                self._save(state)
                saved = moment
                self.saved = True
            except Exception as error:
                logger.warning("Could not save the run for resuming: %s", error)


def _best_of(island: Island) -> _Best:
    """Return the best of an island and a copy of its state, as the island keeps changing."""
    target = island.renderer.target
    return _Best(
        island.best.copy(),
        island.errors.min() / target.size,
        island.generation,
        max(target.shape[:2]),
        island.state(),
    )


def _smallest(bests: Iterable[_Best | None]) -> int:
    """Return the smallest canvas size, or 0 if an island has none yet."""
    return min(best.size if best else 0 for best in bests)


def _fittest(bests: Iterable[_Best | None]) -> _Best | None:
    """Return the best of the islands that have one."""
    return min(filter(None, bests), key=lambda best: best.error, default=None)


def _migrate(islands: list[Island]) -> None:
    """Copy each island's best over the weakest of the next island, if it is better.

    All islands must be at the same generation, so that their canvases match.
    """
    if len(islands) == 1:
        return
    migrants = []
    for island in islands:
        best = island.errors.argmin()
        # Copies, because with a population of 1 the best is also the one to be replaced.
        canvas = None if island.canvases is None else island.canvases[best].copy()
        migrants.append((island.population[best].copy(), island.errors[best], canvas))
    for index, island in enumerate(islands):
        genes, error, canvas = migrants[index - 1]
        weakest = island.errors.argmax()
        if error < island.errors[weakest]:
            island.population[weakest] = genes
            island.errors[weakest] = error
            if canvas is not None:
                island.canvases[weakest] = canvas

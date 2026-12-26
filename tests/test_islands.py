"""Tests for migration, run control, progress updates, errors and clean shutdown."""

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_regeneration import islands
from image_regeneration.__main__ import main
from image_regeneration.config import Settings
from image_regeneration.engine import Island
from image_regeneration.images import load_blocks, load_target
from image_regeneration.islands import MAX_UPDATES, Run, Update, _migrate
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
LANDSCAPE = SAMPLES / "landscape.svg"
BLOCKS = sorted((SAMPLES / "blocks").glob("*.svg"))
ENDLESS = 10**9


@pytest.fixture(scope="module")
def renderer() -> CpuRenderer:
    """Return a small landscape with the sample blocks, and compile the engine."""
    renderer = CpuRenderer(load_target(LANDSCAPE, 96), load_blocks(BLOCKS))
    Island(settings(), renderer, np.random.default_rng(0)).evolve(1)
    return renderer


@pytest.fixture(autouse=True)
def no_threads_left() -> Iterator[None]:
    """Check that every test ends all the threads it started."""
    before = set(threading.enumerate())
    yield
    assert set(threading.enumerate()) <= before


def settings(**changes: float | str) -> Settings:
    """Return settings that are quick to evolve."""
    return Settings(
        **{
            "block_count": 80,
            "resolution": 96,
            "islands": 3,
            "generations": 600,
            "migration_interval": 100,
            "device": "cpu",
        }
        | changes
    )


def finish(run: Run) -> Update:
    """Return the last update of a run once its threads are gone."""
    while not (update := run.updates.get(timeout=30)).finished:
        pass
    run.stop()
    return update


def evolved(renderer: CpuRenderer, count: int, **changes: float) -> list[Island]:
    """Return islands that have evolved separately for a while."""
    separate = [
        Island(settings(**changes), renderer, np.random.default_rng(seed)) for seed in range(count)
    ]
    for island in separate:
        island.evolve(50)
    return separate


def test_best_replaces_the_weakest_of_the_next_island(renderer: CpuRenderer) -> None:
    separate = evolved(renderer, 3)
    # The second island is behind, so its best has nothing to offer the third.
    separate[1] = Island(settings(), renderer, np.random.default_rng(9))
    separate[2].evolve(550)
    before = [(i.population.copy(), i.errors.copy()) for i in separate]
    _migrate(separate)
    for index in (0, 1):
        population, errors = before[index]
        weakest = errors.argmax()
        kept = np.arange(len(errors)) != weakest
        source, source_errors = before[index - 1]
        assert (separate[index].population[weakest] == source[source_errors.argmin()]).all()
        assert separate[index].errors[weakest] == source_errors.min()
        assert (separate[index].population[kept] == population[kept]).all()
    assert (separate[2].population == before[2][0]).all()
    height, width = renderer.target.shape[:2]
    for island in separate:
        pictures = renderer.render(island.population, width, height)
        assert np.abs(island.canvases - pictures).max() < 1e-5


def test_migration_with_one_individual_keeps_the_best(renderer: CpuRenderer) -> None:
    separate = evolved(renderer, 4, population=1)
    errors = [island.errors[0] for island in separate]
    _migrate(separate)
    # Each gets its neighbor's original, not one that was just overwritten.
    assert [island.errors[0] for island in separate] == [
        min(errors[index], errors[index - 1]) for index in range(4)
    ]


def test_migration_happens_at_the_interval(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def record(separate: list[Island]) -> None:
        seen.append([island.generation for island in separate])
        _migrate(separate)

    monkeypatch.setattr(islands, "_migrate", record)
    run = Run(settings(generations=250), renderer)
    run.start()
    assert finish(run).generation == 250
    assert seen == [[100] * 3, [200] * 3]


def test_result_does_not_depend_on_thread_timing(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def genes(**changes: float) -> np.ndarray:
        run = Run(settings(islands=5, **changes), renderer)
        run.start()
        return np.stack(finish(run).island_genes)

    many_threads = genes()
    assert not np.array_equal(many_threads, genes(seed=1))
    assert not np.array_equal(many_threads, genes(migration_interval=ENDLESS))
    monkeypatch.setattr(os, "process_cpu_count", lambda: 3)
    monkeypatch.setattr(islands, "BATCH_SECONDS", 0.001)
    assert np.array_equal(many_threads, genes())


def test_islands_change_size_together(renderer: CpuRenderer) -> None:
    staged = CpuRenderer(load_target(LANDSCAPE, 400), renderer.blocks)
    # Stages end between migrations, at generations 640 and 950.
    chosen = settings(resolution=400, generations=1000, migration_interval=300, islands=4)
    expected = None
    for _ in range(2):
        run = Run(chosen, staged)
        run.start()
        updates = []
        while not updates or not updates[-1].finished:
            updates.append(run.updates.get(timeout=30))
        run.stop()
        sizes = [update.size for update in updates]
        assert sizes[0] == 128 and sizes == sorted(sizes) and sizes[-1] == 400
        # One size for all scores keeps them comparable across stages.
        assert updates[-1].similarity == staged.score(updates[-1].genes[np.newaxis])[0]
        assert expected is None or np.array_equal(updates[-1].genes, expected)
        expected = updates[-1].genes


@pytest.mark.parametrize(("cpus", "threads"), [(1, 1), (4, 3), (64, 8)])
def test_a_core_stays_free(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch, cpus: int, threads: int
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus)
    run = Run(settings(islands=8), renderer)
    run.start()
    assert sum(thread.name.startswith("island") for thread in run._threads) == threads
    # Every island runs all generations, even without a thread of its own.
    assert finish(run).generation == 600


def test_islands_differ_and_the_first_keeps_the_defaults(renderer: CpuRenderer) -> None:
    run = Run(settings(islands=4), renderer)
    run.start()
    finish(run)
    scales = [island.mutation_scale for island in run._islands]
    assert scales[0] == 1 and len(set(scales)) == 4
    assert len({island.best.tobytes() for island in run._islands}) > 1


def test_pause_uses_no_cpu_and_changes_nothing(renderer: CpuRenderer) -> None:
    chosen = settings(generations=20_000, migration_interval=1000)
    whole = Run(chosen, renderer)
    whole.start()
    expected = finish(whole)

    run = Run(chosen, renderer)
    started = time.perf_counter()
    run.start()
    run.updates.get(timeout=30)
    run.pause()
    time.sleep(0.8)  # the batch in progress still finishes, and one more update is sent
    generations = [island.generation for island in run._islands]
    assert max(generations) < 20_000
    cpu = time.process_time()
    time.sleep(1)
    assert time.process_time() - cpu < 0.02
    assert [island.generation for island in run._islands] == generations
    run.resume()
    update = finish(run)
    assert update.elapsed < time.perf_counter() - started - 1.8
    assert np.array_equal(update.genes, expected.genes)


@pytest.mark.parametrize("paused", [False, True])
def test_stop_returns_the_best_so_far(renderer: CpuRenderer, paused: bool) -> None:
    run = Run(settings(generations=ENDLESS), renderer)
    run.start()
    first = run.updates.get(timeout=30)
    time.sleep(0.3)
    if paused:
        run.pause()
    started = time.perf_counter()
    genes = run.stop()
    assert time.perf_counter() - started < 1
    assert not any(thread.is_alive() for thread in run._threads)
    last = finish(run)
    assert last.error is None
    assert np.array_equal(last.genes, genes)
    assert last.similarity > first.similarity
    assert last.similarity == renderer.score(genes[np.newaxis])[0]


def test_stop_does_not_wait_for_a_slow_generation(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Island, "evolve", lambda self, generations: time.sleep(2))
    run = Run(settings(), renderer)
    run.start()
    run.updates.get(timeout=30)
    started = time.perf_counter()
    assert run.stop() is not None
    assert time.perf_counter() - started < 1
    assert finish(run).error is None


def test_stop_before_the_first_picture(renderer: CpuRenderer) -> None:
    run = Run(settings(), renderer)
    assert run.stop() is None
    run.start()
    assert finish(run).genes is None


def test_stop_while_starting(renderer: CpuRenderer) -> None:
    run = Run(settings(), renderer)
    run._threads = [threading.Thread()]  # `start` has listed it but not started it yet
    assert run.stop() is None


def test_pause_before_start_does_not_count(renderer: CpuRenderer) -> None:
    run = Run(settings(generations=200), renderer)
    run.pause()
    run._paused_at -= 100  # as if it was a while ago
    run.start()
    run.resume()
    assert finish(run).elapsed >= 0


def test_unread_updates_never_block(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(islands, "UPDATE_SECONDS", 0.001)
    run = Run(settings(generations=10_000), renderer)
    run.start()
    run._threads[-1].join(30)
    updates = [run.updates.get_nowait() for _ in range(run.updates.qsize())]
    assert len(updates) == MAX_UPDATES
    assert updates[0].generation > 0
    assert [update.finished for update in updates] == [False] * (MAX_UPDATES - 1) + [True]
    assert updates[-1].generation == 10_000


@pytest.mark.parametrize("fails", ["__init__", "evolve"])
def test_an_error_in_one_island_ends_the_run(
    renderer: CpuRenderer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    fails: str,
) -> None:
    original = getattr(Island, fails)

    def fail(self: Island, *args: object) -> None:
        scale = args[3] if fails == "__init__" else self.mutation_scale
        if scale == islands.MUTATION_SCALES[1]:
            raise MemoryError("no room")
        original(self, *args)

    monkeypatch.setattr(Island, fails, fail)
    run = Run(settings(generations=ENDLESS), renderer)
    run.start()
    assert isinstance(finish(run).error, MemoryError)

    if fails == "evolve":  # so there is a picture to save
        output = tmp_path / "a.png"
        argv = [str(LANDSCAPE), *map(str, BLOCKS), "-o", str(output)]
        assert main([*argv, "--resolution", "96", "--block-count", "80"]) == 1
        assert output.exists()
        assert "no room" in caplog.text


def test_an_error_while_scoring_still_ends_the_run(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(population: np.ndarray) -> None:
        raise MemoryError("no room")

    run = Run(settings(generations=ENDLESS), renderer)
    monkeypatch.setattr(run._scorer, "score", fail)
    run.start()
    assert isinstance(finish(run).error, MemoryError)


def test_ctrl_c_saves_the_best_picture(tmp_path: Path) -> None:
    output = tmp_path / "a.png"
    options = f"--resolution 96 --block-count 80 --generations {ENDLESS} --device cpu"
    # Shells ignore Ctrl+C in background jobs, and the command would inherit that.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    process = subprocess.Popen(
        [
            *(sys.executable, "-m", "image_regeneration", LANDSCAPE, *BLOCKS),
            *("-o", output, *options.split()),
        ],
        cwd=SAMPLES.parent,
        stderr=subprocess.PIPE,
        text=True,
    )
    signal.signal(signal.SIGINT, previous)
    try:
        assert "similarity" in process.stderr.readline()
        process.send_signal(signal.SIGINT)
        log = process.communicate(timeout=30)[1]
    finally:
        process.kill()
    assert process.returncode == 0
    assert "Traceback" not in log
    with Image.open(output) as picture:
        assert max(picture.size) == 96

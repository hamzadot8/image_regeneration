"""Tests for drawing, scoring and evolving on the Apple GPU, and for the choice of device."""

import copy
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from image_regeneration import gpu, islands
from image_regeneration.__main__ import main
from image_regeneration.config import InputError, Settings
from image_regeneration.engine import Island
from image_regeneration.genes import random_individual
from image_regeneration.gpu import GpuRenderer
from image_regeneration.images import load_blocks, load_target
from image_regeneration.islands import Run, RunState, Update
from image_regeneration.renderers import CpuRenderer

try:
    import torch
except ImportError:
    torch = None

SAMPLES = Path(__file__).parent.parent / "samples"
LANDSCAPE = SAMPLES / "landscape.svg"
BLOCKS = sorted((SAMPLES / "blocks").glob("*.svg"))
ENDLESS = 10**9
NO_MEMORY = "MPS backend out of memory (MPS allocated: 1 GB, max allowed: 1 GB)."

HAS_GPU = torch is not None and torch.backends.mps.is_available()
needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="needs an Apple GPU and uv run --extra gpu")


@pytest.fixture(scope="module")
def renderer() -> CpuRenderer:
    """Return a landscape that goes through every stage, and load the GPU if there is one."""
    if HAS_GPU:
        gpu.load_torch()
    return CpuRenderer(load_target(LANDSCAPE, 400), load_blocks(BLOCKS))


def settings(**changes: float | str) -> Settings:
    """Return settings that are quick to evolve."""
    return Settings(
        **{
            "block_count": 100,
            "resolution": 400,
            "islands": 3,
            "generations": 1000,
            "migration_interval": 300,
            "device": "gpu",
        }
        | changes
    )


def new_islands(renderer: CpuRenderer, **changes: float | str) -> list[Island]:
    """Return islands that have not evolved yet."""
    chosen = settings(**changes)
    return [
        Island(chosen, renderer, np.random.default_rng(seed)) for seed in range(chosen.islands)
    ]


def updates(run: Run) -> list[Update]:
    """Run to the end and return every update."""
    run.start()
    received = []
    while not received or not received[-1].finished:
        received.append(run.updates.get(timeout=60))
    run.stop()
    return received


def genes(renderer: CpuRenderer, **changes: float | str) -> np.ndarray:
    """Return the best genes of every island after a whole run."""
    last = updates(Run(settings(**changes), renderer))[-1]
    assert last.error is None
    return np.stack(last.island_genes)


@needs_gpu
@pytest.mark.parametrize(("width", "height"), [(33, 200), (128, 85), (640, 427)])
def test_pictures_and_scores_match_the_cpu(
    renderer: CpuRenderer, width: int, height: int
) -> None:
    # Blocks from a few pixels to the whole canvas use every texture size.
    chosen = Settings(block_count=300, max_block_fraction=1.0, min_block_px=1)
    population = np.stack(
        [
            random_individual(chosen, len(BLOCKS), renderer.target, np.random.default_rng(seed))
            for seed in range(3)
        ]
    )
    on_gpu = GpuRenderer(renderer.target, renderer.blocks)
    expected = renderer.render(population, width, height)
    pictures = on_gpu.render(population, width, height)
    assert pictures.dtype == np.float32 and pictures.shape == expected.shape
    assert np.abs(pictures - expected).max() < 1e-4
    assert np.ptp(expected) > 0.5
    assert on_gpu.score(population) == pytest.approx(renderer.score(population), abs=1e-5)


@needs_gpu
@pytest.mark.parametrize("mutated_genes", [1, 5])
def test_errors_match_a_full_redraw_on_the_cpu(
    renderer: CpuRenderer, mutated_genes: int
) -> None:
    evolving = new_islands(renderer, mutated_genes=mutated_genes, max_block_fraction=0.5)
    on_gpu = GpuRenderer(evolving[0].renderer.target, renderer.blocks)
    start = [island.errors.copy() for island in evolving]
    for _ in range(20):
        before = [island.errors.copy() for island in evolving]
        on_gpu.evolve(evolving, 25)
        for island, errors in zip(evolving, before):
            assert (island.errors <= errors).all()
    for island, errors in zip(evolving, start):
        assert island.generation == 500
        assert island.errors.max() < 0.95 * errors.min()
        target = island.renderer.target
        pictures = island.renderer.render(island.population, *target.shape[1::-1])
        assert island.errors == pytest.approx(
            ((pictures - target) ** 2).sum((1, 2, 3), dtype=np.float64), rel=1e-5
        )


@needs_gpu
def test_result_does_not_depend_on_how_a_stage_is_split(renderer: CpuRenderer) -> None:
    whole, split = new_islands(renderer), new_islands(renderer)
    on_gpu = GpuRenderer(whole[0].renderer.target, renderer.blocks)
    on_gpu.evolve(whole, ENDLESS)
    assert whole[0].generation == 640
    for generations in (1, 1, 198, 440):
        on_gpu.evolve(split, generations)
    for one, other in zip(whole, split):
        assert np.array_equal(one.population, other.population)
        assert np.array_equal(one.errors, other.errors)


@needs_gpu
@pytest.mark.parametrize(
    "changes",
    [
        # Many of these children have nothing to draw.
        {"block_count": 1, "population": 1, "islands": 1},
        {"generations": 1},
        {"population": 2, "block_count": 33, "mutated_genes": 33, "max_block_fraction": 1.0},
    ],
    ids=str,
)
@pytest.mark.parametrize("device", ["gpu", "auto"])
def test_unusual_settings_run(
    renderer: CpuRenderer, changes: dict[str, float], device: str
) -> None:
    last = updates(Run(settings(device=device, **changes), renderer))[-1]
    assert last.error is None
    assert last.generation == changes.get("generations", 1000)


@needs_gpu
def test_a_seed_gives_the_same_picture(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = genes(renderer)
    assert not np.array_equal(first, genes(renderer, seed=1))
    monkeypatch.setattr(islands, "BATCH_SECONDS", 0.001)
    assert np.array_equal(first, genes(renderer))


@needs_gpu
def test_a_run_uses_the_gpu_in_every_stage(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    migrated = []
    migrate = islands._migrate
    monkeypatch.setattr(
        islands, "_migrate", lambda all: (migrated.append(all[0].generation), migrate(all))
    )
    received = updates(Run(settings(), renderer))
    sizes = [update.size for update in received]
    assert sizes == sorted(sizes) and set(sizes) == {128, 320, 400}
    assert migrated == [300, 600, 900]
    assert received[-1].device == "gpu"
    assert received[-1].generation == 1000
    assert received[-1].similarity == renderer.score(received[-1].genes[np.newaxis])[0]
    assert received[-1].similarity > received[0].similarity


@needs_gpu
def test_less_memory_means_smaller_batches_and_the_same_result(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    expected, evolving = new_islands(renderer), new_islands(renderer)
    GpuRenderer(expected[0].renderer.target, renderer.blocks).evolve(expected, 100)
    empty = torch.empty

    def limited(size: int | tuple[int, ...], **options: object) -> torch.Tensor:
        # Of the memory taken while evolving, only the masks are this type and this large.
        if options.get("dtype") == torch.uint32 and sys._getframe(1).f_code.co_name == "_draw":
            if size > 5 * 4:  # 5 tiles, 32 genes to a number
                raise RuntimeError(NO_MEMORY)
        return empty(size, **options)

    monkeypatch.setattr(torch, "empty", limited)
    on_gpu = GpuRenderer(evolving[0].renderer.target, renderer.blocks)
    on_gpu.evolve(evolving, 100)
    batches = [int(count) for count in re.findall(r"drawing (\d+) tiles", caplog.text)]
    assert len(batches) > 1 and batches[-1] in (3, 4, 5)
    assert all(later == earlier // 2 for earlier, later in zip(batches, batches[1:]))
    for island, other in zip(evolving, expected):
        assert np.array_equal(island.population, other.population)
        assert np.array_equal(island.errors, other.errors)


@needs_gpu
@pytest.mark.parametrize("message", [NO_MEMORY, "Invalid buffer size: 40.00 GB"])
@pytest.mark.parametrize("calls", [0, 5])
def test_without_enough_memory_the_cpu_continues_from_the_best(
    renderer: CpuRenderer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    message: str,
    calls: int,
) -> None:
    draw, evolve = GpuRenderer._draw, GpuRenderer.evolve
    kept = []

    def evolve_and_count(self: GpuRenderer, evolving: list[Island], generations: int) -> None:
        kept[:] = copy.deepcopy([(island.best, island.errors.min()) for island in evolving])
        kept.append(evolving[0].generation)
        if evolving[0].generation > calls:
            monkeypatch.setattr(GpuRenderer, "_draw", fail)
        evolve(self, evolving, generations)

    def fail(self: GpuRenderer, *args: object) -> None:
        raise RuntimeError(message)

    if calls == 0:
        monkeypatch.setattr(GpuRenderer, "_draw", fail)
    monkeypatch.setattr(GpuRenderer, "evolve", evolve_and_count)
    resumed = []
    cpu_evolve = Island.evolve

    def record(self: Island, generations: int) -> None:
        if self.generation == kept[-1]:
            resumed.append((self.best.copy(), self.errors.min()))
        cpu_evolve(self, generations)

    monkeypatch.setattr(Island, "evolve", record)
    last = updates(Run(settings(), renderer))[-1]
    assert caplog.text.count("continuing on the CPU") == 1
    assert last.error is None and last.device == "cpu" and last.generation == 1000
    assert (kept[-1] > 0) == (calls > 0)
    best_genes, best_error = min(kept[:-1], key=lambda best: best[1])
    assert any(np.array_equal(best_genes, found) for found, _ in resumed)
    assert min(error for _, error in resumed) == best_error
    assert last.similarity > renderer.score(best_genes[np.newaxis])[0]
    assert draw is not GpuRenderer._draw


@needs_gpu
def test_other_gpu_errors_end_the_run(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: GpuRenderer, *args: object) -> None:
        raise RuntimeError("shader is broken")

    monkeypatch.setattr(GpuRenderer, "_draw", fail)
    gpu.release_memory()
    before = torch.mps.driver_allocated_memory()
    error = updates(Run(settings(), renderer))[-1].error
    assert str(error) == "shader is broken"
    assert torch.mps.driver_allocated_memory() < before + 2**20  # Metal keeps a little


@needs_gpu
@pytest.mark.parametrize("paused", [False, True])
def test_stop_is_quick_and_frees_the_memory(renderer: CpuRenderer, paused: bool) -> None:
    gpu.release_memory()
    before = torch.mps.driver_allocated_memory()
    large = CpuRenderer(load_target(LANDSCAPE, 640), renderer.blocks)
    # Without smaller stages, the first one runs at full size.
    chosen = settings(
        block_count=2000, resolution=640, min_block_px=60, population=20, generations=ENDLESS
    )
    run = Run(chosen, large)
    run.start()
    while (update := run.updates.get(timeout=60)).generation < 100:
        pass
    assert update.device == "gpu" and update.size == 640
    assert torch.mps.driver_allocated_memory() > before
    if paused:
        run.pause()
        time.sleep(0.5)
        generations = [island.generation for island in run._islands]
        time.sleep(0.3)
        assert [island.generation for island in run._islands] == generations
    started = time.perf_counter()
    best = run.stop()
    assert time.perf_counter() - started < 1
    assert not any(thread.is_alive() for thread in run._threads)
    assert large.score(best[np.newaxis])[0] >= update.similarity
    assert torch.mps.driver_allocated_memory() < before + 2**20  # Metal keeps a little


@needs_gpu
@pytest.mark.parametrize(("cpu", "device"), [(0.001, "cpu"), (0.1, "gpu")])
def test_auto_times_both_devices_at_each_stage(
    renderer: CpuRenderer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    cpu: float,
    device: str,
) -> None:
    caplog.set_level("INFO")
    is_faster = gpu.is_faster

    def check(on_gpu: GpuRenderer, evolving: list[Island], threads: int) -> bool:
        before = copy.deepcopy([(i.population, i.errors, i.generation) for i in evolving])
        states = [copy.deepcopy(i.rng.bit_generator.state) for i in evolving]
        assert on_gpu.target.shape == evolving[0].renderer.target.shape
        is_faster(on_gpu, evolving, threads)
        for island, (population, errors, generation) in zip(evolving, before):
            assert np.array_equal(island.population, population)
            assert np.array_equal(island.errors, errors)
            assert island.generation == generation
        assert [i.rng.bit_generator.state for i in evolving] == states
        return device == "gpu"

    monkeypatch.setattr(gpu, "is_faster", check)
    last = updates(Run(settings(device="auto"), renderer))[-1]
    assert last.device == device
    timed = re.findall(r"at (\d+) px: CPU [\d.]+ ms, GPU [\d.]+ ms", caplog.text)
    assert timed == ["128", "320", "400"]
    # Timing must not change what a seed gives.
    assert np.array_equal(np.stack(last.island_genes), genes(renderer, device=device))


def record(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch, device: str
) -> tuple[np.ndarray, list[RunState]]:
    """Return the final genes of a run and its state after every batch."""
    states = []
    hand_back = Run._hand_back

    def hand_back_and_record(self: Run, indexes: list[int]) -> None:
        hand_back(self, indexes)
        # There is no state before the first update, which the islands could outrun.
        while None not in self._bests and not self.history:
            time.sleep(0.001)
        states.append(self._state())

    with monkeypatch.context() as patch:
        # One thread and small batches, so that no kind of moment is missed.
        patch.setattr(os, "process_cpu_count", lambda: 1)
        patch.setattr(islands, "BATCH_SECONDS", 0.005)
        patch.setattr(Run, "_hand_back", hand_back_and_record)
        final = genes(renderer, device=device)
    return final, [state for state in states if state]


def resume(renderer: CpuRenderer, state: RunState, device: str) -> Update:
    """Return the last update of a run that continues from a state."""
    return updates(Run(settings(device=device), renderer, state))[-1]


def generations(state: RunState) -> list[int]:
    """Return the generation of each island."""
    return [island.generation for island in state.islands]


@needs_gpu
def test_resuming_on_the_gpu_gives_the_same_picture(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole, states = record(renderer, monkeypatch, "gpu")
    assert all(len(set(generations(state))) == 1 for state in states)
    seen = {generations(state)[0]: state for state in states}
    # Stages end at 640 and 950, migrations are at 300, 600 and 900.
    middle = next(generation for generation in seen if 0 < generation < 300)
    for generation in (0, middle, 300, 640, 900, 950, 1000):
        last = resume(renderer, seen[generation], "gpu")
        assert last.error is None and last.generation == 1000
        assert np.array_equal(np.stack(last.island_genes), whole), generation


@needs_gpu
def test_resuming_on_another_device(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    for device, other in (("gpu", "cpu"), ("cpu", "gpu")):
        _, states = record(renderer, monkeypatch, device)
        for low, high in ((0, 300), (640, 900), (950, 1000)):
            state = next(
                state
                for state in states
                if low < min(generations(state)) < high
                # Islands on the CPU are not always at the same generation.
                and (device == "gpu" or len(set(generations(state))) > 1)
            )
            last = resume(renderer, state, other)
            assert last.error is None
            assert last.generation == 1000 and last.device == other
            assert last.similarity >= state.history[-1].similarity


@needs_gpu
def test_timing_in_the_middle_of_a_stage_changes_nothing(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole, states = record(renderer, monkeypatch, "cpu")
    state = next(state for state in states if set(generations(state)) == {900})
    is_faster = gpu.is_faster
    monkeypatch.setattr(gpu, "is_faster", lambda *args: is_faster(*args) and False)
    assert np.array_equal(np.stack(resume(renderer, state, "auto").island_genes), whole)


@pytest.fixture(params=["no PyTorch", "no GPU"])
def unavailable(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Take away PyTorch or the GPU, and return what the user should be told."""
    if request.param == "no PyTorch":
        monkeypatch.setitem(sys.modules, "torch", None)
        return "uv run --extra gpu python -m image_regeneration"
    if torch is None:
        pytest.skip("needs PyTorch")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    return "no Apple GPU"


def test_auto_uses_the_cpu_and_says_why(
    renderer: CpuRenderer, unavailable: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    last = updates(Run(settings(device="auto"), renderer))[-1]
    assert last.error is None and last.device == "cpu" and last.generation == 1000
    assert caplog.text.count(unavailable) == 1


def test_asking_for_a_missing_gpu_is_an_error(
    unavailable: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    argv = [str(LANDSCAPE), *map(str, BLOCKS), "-o", str(tmp_path / "a.png")]
    options = "--device gpu --resolution 96 --block-count 80"
    assert main([*argv, *options.split()]) == 1
    assert unavailable in caplog.text
    assert not (tmp_path / "a.png").exists()


def test_unknown_device_is_refused() -> None:
    with pytest.raises(InputError, match="auto, cpu, gpu, got tpu"):
        Settings(device="tpu")

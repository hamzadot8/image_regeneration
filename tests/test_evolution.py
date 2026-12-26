"""Tests for crossover, mutation, selection, partial redraws, reproducibility and export."""

import copy
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_regeneration import engine
from image_regeneration.__main__ import main
from image_regeneration.config import Settings
from image_regeneration.engine import Island
from image_regeneration.export import save_png
from image_regeneration.genes import (
    BLOCK,
    BLUE,
    OPACITY,
    RED,
    SCALE,
    X,
    Y,
    random_individual,
    scale_limits,
)
from image_regeneration.images import load_blocks, load_target
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
LANDSCAPE = SAMPLES / "landscape.svg"
BLOCKS = sorted((SAMPLES / "blocks").glob("*.svg"))


@pytest.fixture(scope="module")
def renderer() -> CpuRenderer:
    """Return a small landscape with the sample blocks."""
    return CpuRenderer(load_target(LANDSCAPE, 96), load_blocks(BLOCKS))


def island(renderer: CpuRenderer, seed: int = 0, **changes: float) -> Island:
    """Return an island that is quick to evolve."""
    settings = Settings(**{"block_count": 80, "generations": 400, "resolution": 96} | changes)
    return Island(settings, renderer, np.random.default_rng(seed))


def mutate(renderer: CpuRenderer, genes: np.ndarray, step: float, rng: np.random.Generator) -> None:
    """Mutate one gene in place."""
    engine._mutate(
        genes,
        step,
        renderer.blocks,
        scale_limits(Settings(), renderer.target),
        renderer.target,
        True,
        np.empty((2, 4), np.int64),
        0,
        rng,
    )


def test_crossover_takes_every_gene_from_one_of_two_parents() -> None:
    rng = np.random.default_rng(0)
    first, second = rng.random((2, 40, 9), np.float32)
    taken = []
    for _ in range(200):
        child = first.copy()
        engine._cross(child, second, rng)
        from_second = (child == second).all(1)
        assert child.shape == first.shape
        assert ((child == first).all(1) ^ from_second).all()
        taken.append(from_second.sum())
    assert min(taken) >= 1 and max(taken) == 10


def test_mutation_changes_one_gene_and_uses_every_kind(renderer: CpuRenderer) -> None:
    rng = np.random.default_rng(0)
    settings = Settings(block_count=50)
    parent = random_individual(settings, len(BLOCKS), renderer.target, rng)
    kinds = set()
    for _ in range(2000):
        child = parent.copy()
        mutate(renderer, child, 0.1, rng)
        assert child.shape == parent.shape
        changed = (child != parent).any(1)
        if sorted(map(tuple, child)) == sorted(map(tuple, parent)):
            kinds.add("order" if changed.any() else "none")
        else:
            assert changed.sum() == 1
            kinds.add(tuple(np.flatnonzero((child != parent)[changed][0]).tolist()))
        assert child[:, [X, Y]].min() >= 0 and child[:, [X, Y, *range(RED, OPACITY + 1)]].max() <= 1
        smallest, largest = np.float32(scale_limits(settings, renderer.target))
        assert smallest <= child[:, SCALE].min() and child[:, SCALE].max() <= largest
    # Position, scale, rotation, tint, opacity, block swap, replacement and draw order.
    assert kinds >= {(1, 2), (3,), (4,), (5, 6, 7), (8,), (0,), tuple(range(9)), "order"}


def test_mutation_steps_shrink_over_the_run() -> None:
    steps = [engine._step_size(progress) for progress in (0, 0.5, 1)]
    assert steps == pytest.approx([0.1, 0.1**1.5, 0.01])

    def mean_move(step: float) -> float:
        rng = np.random.default_rng(0)
        moves = []
        for _ in range(500):
            gene = np.full(9, 0.5, np.float32)
            engine._nudge(gene, step, (0.01, 1.0), rng)
            moves.append(np.abs(gene - 0.5).max())
        return float(np.mean(moves))

    assert mean_move(steps[2]) == pytest.approx(mean_move(steps[0]) / 10, rel=0.1)


def test_step_follows_progress_of_the_whole_run(renderer: CpuRenderer) -> None:
    # The same generation of a longer run is earlier in it, so its steps are larger.
    short, long = island(renderer), island(renderer, generations=4000)
    short.evolve(400)
    long.evolve(400)
    assert not np.array_equal(short.population, long.population)


@pytest.mark.parametrize("colors_from_target", [True, False])
def test_both_color_modes_improve(renderer: CpuRenderer, colors_from_target: bool) -> None:
    evolving = island(renderer, colors_from_target=colors_from_target, generations=4000)
    before = renderer.score(evolving.best[np.newaxis])[0]
    evolving.evolve(4000)
    assert renderer.score(evolving.best[np.newaxis])[0] > before + 0.1


@pytest.mark.parametrize("from_target", [True, False])
def test_replaced_genes_follow_the_color_mode(renderer: CpuRenderer, from_target: bool) -> None:
    settings = Settings(block_count=500, colors_from_target=from_target)
    genes = random_individual(settings, len(BLOCKS), renderer.target, np.random.default_rng(0))
    height, width = renderer.target.shape[:2]
    under = renderer.target[(genes[:, Y] * height).astype(int), (genes[:, X] * width).astype(int)]
    assert (genes[:, RED : BLUE + 1] == under).all() == from_target
    assert set(genes[:, BLOCK]) == set(range(len(BLOCKS)))


def test_no_individual_ever_gets_worse(renderer: CpuRenderer) -> None:
    # A bright start on random colors scores 0%, where similarity could not rank anyone.
    evolving = island(renderer, colors_from_target=False)
    assert renderer.score(evolving.population).max() == 0
    start = evolving.errors.copy()
    for _ in range(400):
        before = evolving.errors.copy()
        evolving.evolve(1)
        assert (evolving.errors <= before).all()
    assert evolving.errors.max() < start.min()


def test_winner_overwrites_only_weaker_individuals(renderer: CpuRenderer) -> None:
    evolving = island(renderer)
    best = evolving.best.copy()
    areas = np.empty((160, 4), np.int64)
    for _ in range(100):
        engine._spread_winner(
            evolving.population,
            evolving.errors,
            evolving.canvases,
            renderer.blocks,
            areas,
            evolving.rng,
        )
        assert np.array_equal(evolving.best, best)
    assert (evolving.population == best).all()
    assert (evolving.canvases == evolving.canvases[0]).all()


@pytest.mark.parametrize("mutated_genes", [1, 5])
def test_partial_redraws_match_full_ones(renderer: CpuRenderer, mutated_genes: int) -> None:
    evolving = island(
        renderer, mutated_genes=mutated_genes, max_block_fraction=0.5, generations=5000
    )
    evolving.evolve(5000)
    height, width = renderer.target.shape[:2]
    pictures = renderer.render(evolving.population, width, height)
    assert np.abs(evolving.canvases - pictures).max() < 1e-5
    errors = ((pictures - renderer.target) ** 2).sum((1, 2, 3), dtype=np.float64)
    assert evolving.errors == pytest.approx(errors, rel=1e-6)


def test_overlapping_areas_are_merged() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        areas, count = np.empty((12, 4), np.int64), 0
        wanted = np.zeros((40, 40), bool)
        for _ in range(12):
            left, top = rng.integers(0, 40, 2).tolist()
            right, bottom = (rng.integers(0, 12, 2) + (left, top)).clip(max=40).tolist()
            wanted[top:bottom, left:right] = True
            count = engine._add_area(areas, count, (left, top, right, bottom))
        covered = np.zeros((40, 40), int)
        for left, top, right, bottom in areas[:count]:
            covered[top:bottom, left:right] += 1
        assert covered.max() <= 1
        assert (covered[wanted] == 1).all()


def test_same_seed_gives_the_same_run_however_it_is_split(renderer: CpuRenderer) -> None:
    whole, split, other = island(renderer), island(renderer), island(renderer, seed=1)
    whole.evolve(400)
    other.evolve(400)
    split.evolve(150)
    # Random state can be saved and restored in the middle.
    state = copy.deepcopy(split.rng.bit_generator.state)
    split.rng = np.random.default_rng(99)
    split.rng.bit_generator.state = state
    split.evolve(1)
    split.evolve(10_000)
    assert split.generation == 400
    assert np.array_equal(whole.population, split.population)
    assert np.array_equal(whole.errors, split.errors)
    assert not np.array_equal(whole.population, other.population)


@pytest.mark.parametrize("changes", [{"population": 1}, {"block_count": 1}], ids=str)
def test_smallest_settings_evolve(renderer: CpuRenderer, changes: dict[str, int]) -> None:
    evolving = island(renderer, **changes)
    before = evolving.errors.min()
    evolving.evolve(400)
    assert evolving.errors.min() < before


def test_export_is_drawn_from_genes_at_its_own_size(tmp_path: Path) -> None:
    square = CpuRenderer(
        np.zeros((16, 32, 3), np.float32), load_blocks([SAMPLES / "blocks" / "square.svg"])
    )
    genes = np.array([[0, 0.5, 0.5, 0.25, 0, 1, 1, 1, 1]], np.float32)
    save_png(square, genes, 640, tmp_path / "a.png")
    with Image.open(tmp_path / "a.png") as image:
        picture = np.asarray(image)
    assert picture.shape == (320, 640, 3)
    # Enlarging the 32 px picture would blur the edge over about 20 px.
    row = picture[160, :, 0]
    assert row.max() == 255
    assert ((row > 0) & (row < 255)).sum() <= 6


def test_command_logs_climbing_similarity(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    argv = [str(LANDSCAPE), *map(str, BLOCKS), "-o", str(tmp_path / "a.png")]
    options = "--generations 300 --resolution 96 --block-count 200 --output-size 500"
    assert main([*argv, *options.split()]) == 0
    scores = [float(score) for score in re.findall(r"similarity ([\d.]+)%", caplog.text)]
    assert scores[-1] > scores[0]
    with Image.open(tmp_path / "a.png") as picture:
        assert max(picture.size) == 500


def test_many_changed_areas_are_merged_without_overlap() -> None:
    areas = np.empty((1000, 4), np.int64)
    corners = np.random.default_rng(0).integers(0, 1000, (500, 2))
    count = 0
    for left, top in corners:
        count = engine._add_area(areas, count, (left, top, left + 3, top + 3))
    covered = np.zeros((1003, 1003), int)
    for left, top, right, bottom in areas[:count]:
        covered[top:bottom, left:right] += 1
    assert count <= engine.MAX_AREAS
    assert covered.max() == 1
    assert all(covered[top : top + 3, left : left + 3].all() for left, top in corners)

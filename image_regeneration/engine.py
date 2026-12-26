"""Evolve one population with mutation, crossover and selection.

A child differs from its parent in a few places, so only those areas are redrawn and
scored. Selection compares squared error: similarity stops at 0% and could not rank
individuals that are worse than the plain background.
"""

import math
from typing import Any, NamedTuple

import numpy as np
from numba import njit

from image_regeneration.config import Settings
from image_regeneration.genes import (
    BLOCK,
    BLUE,
    GREEN,
    OPACITY,
    RED,
    ROTATION,
    SCALE,
    X,
    Y,
    random_individual,
    randomize,
    scale_limits,
    tint,
)
from image_regeneration.images import Blocks, shrink
from image_regeneration.renderers import CpuRenderer, covered_area, draw, squared_error

# Longest side in pixels of each smaller stage, and the share of the generations after which
# it ends. The rest runs at full size. Small generations are quicker, so the stages take
# about 45%, 40% and 15% of the time at 640 px.
SMALLER_STAGES = ((128, 0.64), (320, 0.95))
FIRST_STEP = 0.1  # size of a mutation at the start and end of a run
LAST_STEP = 0.01
CROSSOVER_RATE = 0.05  # share of children in the smaller stages
MOVE_RATE = 0.05  # share of mutations that change the draw order
REPLACE_RATE = 0.06
SWAP_RATE = 0.03
TOURNAMENT_SIZE = 3
MIN_OPACITY = 0.05
MAX_AREAS = 64


def smaller_stages(settings: Settings, final_size: int) -> list[tuple[int, float]]:
    """Return the entries of SMALLER_STAGES that a run ending at `final_size` px goes through."""
    return [
        (size, end)
        for size, end in SMALLER_STAGES
        # Skip a stage so small that its smallest block would exceed the largest allowed.
        if size < final_size and settings.min_block_px <= settings.max_block_fraction * size
    ]


class IslandState(NamedTuple):
    """What an island needs to continue exactly where it was.

    Canvases are redrawn from the genes. Errors cannot be summed again, because the running
    totals differ from a fresh sum in the last digits.
    """

    generation: int
    population: np.ndarray
    errors: np.ndarray
    random: dict[str, Any]  # state of the random generator


class Island:
    """One population evolving on one CPU thread, from low to high resolution.

    `renderer`, `canvases` and `errors` are those of the current stage, which depends only
    on `generation`.
    """

    def __init__(
        self,
        settings: Settings,
        renderer: CpuRenderer,
        rng: np.random.Generator,
        mutation_scale: float = 1.0,
        state: IslandState | None = None,
    ) -> None:
        """Start from random individuals, or continue from an earlier `state`.

        All later randomness also comes from `rng`. `renderer` holds the target at its final
        size. `mutation_scale` multiplies the size of every mutation.
        """
        self.settings = settings
        self.mutation_scale = mutation_scale
        self.rng = rng
        self.generation = state.generation if state else 0
        self._stages = [
            (
                CpuRenderer(shrink(renderer.target, size), renderer.blocks),
                int(end * settings.generations),
            )
            for size, end in smaller_stages(settings, max(renderer.target.shape[:2]))
        ]
        self._stages.append((renderer, settings.generations))
        self.renderer, _ = self._stage()
        if state:
            rng.bit_generator.state = state.random
            self.population = state.population.copy()
            self._score_everyone()
            self.errors = state.errors.copy()
            return
        target = self.renderer.target
        self.population = np.stack(
            [
                random_individual(settings, len(renderer.blocks.own_colors), target, rng)
                for _ in range(settings.population)
            ]
        )
        self._score_everyone()

    def state(self) -> IslandState:
        """Return a copy of the current state."""
        return IslandState(
            self.generation,
            self.population.copy(),
            self.errors.copy(),
            self.rng.bit_generator.state,
        )

    def _stage(self) -> tuple[CpuRenderer, int]:
        """Return the current stage's renderer and the generation at which it ends."""
        return next(
            (stage for stage in self._stages if self.generation < stage[1]), self._stages[-1]
        )

    @property
    def stage_end(self) -> int:
        """The generation at which the current stage ends."""
        return self._stage()[1]

    def _score_everyone(self) -> None:
        """Redraw and score the whole population at the current stage's size."""
        target = self.renderer.target
        height, width = target.shape[:2]
        self.canvases = self.renderer.render(self.population, width, height)
        everything = np.array([0, 0, width, height])
        self.errors = np.array(
            [squared_error(canvas, target, everything) for canvas in self.canvases]
        )

    @property
    def best(self) -> np.ndarray:
        """The genes of the best individual."""
        return self.population[self.errors.argmin()]

    def evolve(self, generations: int) -> None:
        """Advance by some generations, but not past the end of the run.

        The result does not depend on how a run is split into calls. The GIL is released
        during a call, which cannot be interrupted, so keep calls short.
        """
        stop = min(self.generation + generations, self.settings.generations)
        while self.generation < stop:
            _, stage_end = self._stage()
            stage_stop = min(stop, stage_end)
            _evolve(
                self.population,
                self.errors,
                self.canvases,
                self.renderer.target,
                self.renderer.background,
                self.renderer.blocks,
                scale_limits(self.settings, self.renderer.target),
                self.settings.colors_from_target,
                self.settings.mutated_genes,
                # At full size a crossover child costs almost a full redraw.
                0.0 if self.renderer is self._stages[-1][0] else CROSSOVER_RATE,
                self.mutation_scale,
                self.generation,
                stage_stop,
                self.settings.generations,
                self.rng,
            )
            self.generation = stage_stop
            renderer, _ = self._stage()
            if renderer is not self.renderer:
                self.renderer = renderer
                self._score_everyone()


@njit(nogil=True, cache=True)
def _evolve(
    population: np.ndarray,
    errors: np.ndarray,
    canvases: np.ndarray,
    target: np.ndarray,
    background: np.ndarray,
    blocks: Blocks,
    limits: tuple[float, float],
    colors_from_target: bool,
    mutated_genes: int,
    crossover_rate: float,
    mutation_scale: float,
    start: int,
    stop: int,
    generations: int,
    rng: np.random.Generator,
) -> None:
    """Run generations `start` to `stop` of a run of `generations`, updating in place."""
    child = np.empty_like(population[0])
    scratch = np.empty_like(target)
    # A changed gene adds at most two areas: where it was and where it is now.
    areas = np.empty((2 * len(child), 4), np.int64)
    for generation in range(start, stop):
        step = mutation_scale * _step_size(generation / generations)
        _spread_winner(population, errors, canvases, blocks, areas, rng)
        for index in range(len(population)):
            parent = population[index]
            _copy_genes(child, parent)
            area_count = 0
            if len(population) > 1 and rng.random() < crossover_rate:
                partner = _tournament(errors, rng)
                if partner == index:
                    partner = (index + 1) % len(population)
                _cross(child, population[partner], rng)
                area_count = _changed_areas(parent, child, blocks, target, areas)
            else:
                for _ in range(mutated_genes):
                    area_count = _mutate(
                        child,
                        step,
                        blocks,
                        limits,
                        target,
                        colors_from_target,
                        areas,
                        area_count,
                        rng,
                    )
            change = 0.0
            for area in areas[:area_count]:
                draw(scratch, area, child, blocks, background)
                change += squared_error(scratch, target, area)
                change -= squared_error(canvases[index], target, area)
            if change < 0:
                _copy_genes(parent, child)
                errors[index] += change
                _copy_areas(canvases[index], scratch, areas[:area_count])


@njit(nogil=True, cache=True)
def _step_size(progress: float) -> float:
    """Return the mutation size at a point in the run, from 0 to 1."""
    return FIRST_STEP * (LAST_STEP / FIRST_STEP) ** progress


@njit(nogil=True, cache=True)
def _tournament(errors: np.ndarray, rng: np.random.Generator) -> int:
    """Return the best of a few randomly picked individuals."""
    winner = rng.integers(0, len(errors))
    for _ in range(TOURNAMENT_SIZE - 1):
        rival = rng.integers(0, len(errors))
        if errors[rival] < errors[winner]:
            winner = rival
    return winner


@njit(nogil=True, cache=True)
def _spread_winner(
    population: np.ndarray,
    errors: np.ndarray,
    canvases: np.ndarray,
    blocks: Blocks,
    areas: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Overwrite the weaker of two random individuals with a tournament winner, if better."""
    winner = _tournament(errors, rng)
    loser = rng.integers(0, len(errors))
    other = rng.integers(0, len(errors))
    if errors[other] > errors[loser]:
        loser = other
    if errors[winner] < errors[loser]:
        # The two are often close relatives, so copying only their differences is faster.
        count = _changed_areas(population[loser], population[winner], blocks, canvases[0], areas)
        _copy_areas(canvases[loser], canvases[winner], areas[:count])
        _copy_genes(population[loser], population[winner])
        errors[loser] = errors[winner]


@njit(nogil=True, cache=True)
def _cross(child: np.ndarray, partner: np.ndarray, rng: np.random.Generator) -> None:
    """Replace a random run of up to a quarter of the genes with the partner's."""
    first = rng.integers(0, len(child))
    stop = first + 1 + rng.integers(0, max(1, len(child) // 4))
    child[first:stop] = partner[first:stop]


@njit(nogil=True, cache=True)
def _mutate(
    genes: np.ndarray,
    step: float,
    blocks: Blocks,
    limits: tuple[float, float],
    target: np.ndarray,
    colors_from_target: bool,
    areas: np.ndarray,
    area_count: int,
    rng: np.random.Generator,
) -> int:
    """Change one random gene, add the area this affects and return the area count."""
    height, width = target.shape[:2]
    index = rng.integers(0, len(genes))
    gene = genes[index]
    area_count = _add_area(areas, area_count, covered_area(gene, blocks, width, height))
    kind = rng.random()
    if kind < MOVE_RATE:
        _move(genes, index, rng.integers(0, len(genes)))
        return area_count
    if kind < MOVE_RATE + REPLACE_RATE:
        randomize(
            genes[index : index + 1],
            len(blocks.own_colors),
            limits,
            target,
            colors_from_target,
            rng,
        )
    elif kind < MOVE_RATE + REPLACE_RATE + SWAP_RATE:
        had_tint = _recolorable(gene, blocks)
        gene[BLOCK] = rng.integers(0, len(blocks.own_colors))
        if _recolorable(gene, blocks) and not had_tint:
            tint(gene, target, colors_from_target, rng)
    else:
        _nudge(gene, step, limits, _recolorable(gene, blocks), rng)
    return _add_area(areas, area_count, covered_area(gene, blocks, width, height))


@njit(nogil=True, cache=True)
def _recolorable(gene: np.ndarray, blocks: Blocks) -> bool:
    """Tell whether a gene's block uses its tint."""
    return blocks.own_colors[int(gene[BLOCK])] == 0


@njit(nogil=True, cache=True)
def _nudge(
    gene: np.ndarray,
    step: float,
    limits: tuple[float, float],
    recolorable: bool,
    rng: np.random.Generator,
) -> None:
    """Change the position, scale, rotation, opacity or, if it is used, the tint a little."""
    kind = rng.integers(0, 5 if recolorable else 4)
    if kind == 0:
        for axis in (X, Y):
            gene[axis] = min(max(gene[axis] + rng.normal(0, step / 2), 0), 1)
    elif kind == 1:
        scale = gene[SCALE] * math.exp(rng.normal(0, step * 2))
        gene[SCALE] = min(max(scale, limits[0]), limits[1])
    elif kind == 2:
        gene[ROTATION] += rng.normal(0, step * math.pi)
    elif kind == 3 and recolorable:
        for channel in (RED, GREEN, BLUE):
            gene[channel] = min(max(gene[channel] + rng.normal(0, step), 0), 1)
    else:
        gene[OPACITY] = min(max(gene[OPACITY] + rng.normal(0, step), MIN_OPACITY), 1)


@njit(nogil=True, cache=True)
def _move(genes: np.ndarray, source: int, destination: int) -> None:
    """Move a gene to another place in the draw order."""
    moved = genes[source].copy()
    if source < destination:
        genes[source:destination] = genes[source + 1 : destination + 1]
    else:
        genes[destination + 1 : source + 1] = genes[destination:source]
    genes[destination] = moved


@njit(nogil=True, cache=True)
def _changed_areas(
    before: np.ndarray,
    after: np.ndarray,
    blocks: Blocks,
    canvas: np.ndarray,
    areas: np.ndarray,
) -> int:
    """Fill `areas` with the places where two individuals can differ and return the count."""
    height, width = canvas.shape[:2]
    count = 0
    for index in range(len(before)):
        # Written out because a whole-row comparison would allocate an array per gene.
        changed = False
        for value in range(before.shape[1]):
            changed |= before[index, value] != after[index, value]
        if changed:
            count = _add_area(areas, count, covered_area(before[index], blocks, width, height))
            count = _add_area(areas, count, covered_area(after[index], blocks, width, height))
    return count


@njit(nogil=True, cache=True)
def _add_area(areas: np.ndarray, count: int, area: tuple[int, int, int, int]) -> int:
    """Add an area to the first `count` and return the new count.

    Overlapping areas are merged into one, so that no pixel is scored twice. Areas
    past MAX_AREAS are merged too, because each one costs a pass over every gene.
    """
    left, top, right, bottom = area
    if left >= right or top >= bottom:
        return count
    index = 0
    while index < count:
        other = areas[index]
        overlaps = left < other[2] and other[0] < right and top < other[3] and other[1] < bottom
        if overlaps or count == MAX_AREAS:
            left, top = min(left, other[0]), min(top, other[1])
            right, bottom = max(right, other[2]), max(bottom, other[3])
            count -= 1
            areas[index] = areas[count]
            index = 0
        else:
            index += 1
    areas[count] = (left, top, right, bottom)
    return count + 1


@njit(nogil=True, cache=True)
def _copy_genes(destination: np.ndarray, source: np.ndarray) -> None:
    """Copy an individual. A flat loop is about five times faster than an array assignment."""
    destination, source = destination.ravel(), source.ravel()
    for index in range(len(source)):
        destination[index] = source[index]


@njit(nogil=True, cache=True)
def _copy_areas(canvas: np.ndarray, source: np.ndarray, areas: np.ndarray) -> None:
    for left, top, right, bottom in areas:
        canvas[top:bottom, left:right] = source[top:bottom, left:right]

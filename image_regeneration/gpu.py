"""Evolve all islands together with an Apple GPU.

One thread creates the children on the CPU with the operators of `engine`. The GPU then
draws and scores every changed area in one batch. It keeps the genes but no canvases: a
parent and its child share almost all blocks, so drawing both at once costs little more
than drawing one.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import numpy as np
from numba import njit

from image_regeneration.config import InputError
from image_regeneration.engine import (
    MAX_AREAS,
    Island,
    breed,
    differs,
    pick_winner_and_loser,
    step_size,
)
from image_regeneration.genes import GENE_SIZE
from image_regeneration.renderers import CpuRenderer

TIMING_SECONDS = 0.05  # each device needs up to a few times this to be timed
TILE = 16  # pixels; areas are drawn as squares of this size
MASK_BYTES = 2**28  # most memory for the bits that tell which blocks touch each tile
CHUNK = 32  # genes compared at once
BLOCK_FLOATS = 12  # size of a prepared gene, `Block` in the shaders
MEMORY_SHARE = 0.5  # of what macOS recommends, because the GPU shares the Mac's memory
# Squared errors are summed as integers. Their sum does not depend on the order in which the
# GPU finishes, so a seed always gives the same picture, and it never drifts.
ERROR_STEPS = 2**23

SHADERS = """
#include <metal_stdlib>
using namespace metal;

constant uint TILE = TILE_SIZE;

struct Frame { uint width, height, genes, levels, first_change; };
struct Tile { uint row, left, top, right, bottom, first_change, last_change; };

struct Block {
    float2 center;     // measured from the center of pixel 0
    float2 axis;       // cos and sin, in texels per pixel
    float reach;       // pixels
    float opacity;
    packed_float3 tint;
    uint texture;      // index of its first texel
    uint side;         // texels, with the transparent border
};

// Prepares genes for drawing. The same arithmetic as in renderers._placement.
kernel void place(
    device Block* blocks [[buffer(0)]], device const uint* slots [[buffer(1)]],
    device const float* genes [[buffer(2)]], constant Frame& frame [[buffer(3)]],
    constant uint* levels [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    device const float* gene = genes + i * 9;
    float size = gene[3] * max(frame.width, frame.height);
    uint level = 0;
    while (level + 1 < frame.levels && levels[2 * level + 3] - 2 >= size) level++;
    uint side = levels[2 * level + 1];
    float texels = side - 2, c = cos(gene[4]), s = sin(gene[4]);
    Block block;
    block.center = float2(gene[1] * frame.width, gene[2] * frame.height) - 0.5f;
    block.axis = float2(c, s) * (texels / size);
    block.reach = size * (texels + 1) / (2 * texels) * (abs(c) + abs(s));
    block.opacity = gene[8];
    block.tint = packed_float3(gene[5], gene[6], gene[7]);
    block.texture = levels[2 * level] + uint(gene[0]) * side * side;
    block.side = side;
    blocks[slots[i]] = block;
}

static bool touches(device const Block& block, Tile tile) {
    return block.center.x + block.reach >= tile.left && block.center.x - block.reach < tile.right
        && block.center.y + block.reach >= tile.top && block.center.y - block.reach < tile.bottom;
}

// Sets a bit for each gene of a tile's row that the parent or the child draws in the tile.
// One thread does 32 genes, because a single long loop per tile would be slow.
kernel void find_blocks(
    device const Block* blocks [[buffer(0)]], device const uint* changed [[buffer(1)]],
    device const Tile* tiles [[buffer(2)]], device uint* masks [[buffer(3)]],
    constant Frame& frame [[buffer(4)]], uint2 at [[thread_position_in_grid]],
    uint2 size [[threads_per_grid]]) {
    Tile tile = tiles[at.y];
    uint slot = tile.row * frame.genes + 32 * at.x, bits = 0;
    uint change = tile.first_change, last = tile.last_change;
    while (change < last) {  // binary search for the first change from here on
        uint middle = (change + last) / 2;
        if (changed[middle] < slot) change = middle + 1; else last = middle;
    }
    for (uint bit = 0; bit < min(32u, frame.genes - 32 * at.x); bit++, slot++) {
        bool found = touches(blocks[slot], tile);
        if (change < tile.last_change && changed[change] == slot)
            found |= touches(blocks[frame.first_change + change++], tile);
        bits |= uint(found) << bit;
    }
    masks[at.y * size.x + at.x] = bits;
}

// What a block adds to a pixel, and in the last channel how much of the pixel it keeps.
static float4 layer(device const Block& block, device const float2* texels, float2 pixel) {
    float2 d = pixel - block.center, axis = block.axis;
    float2 at = float2(dot(axis, d), axis.x * d.y - axis.y * d.x) + 0.5f * (block.side - 1);
    if (any(at < 0) || any(at > block.side - 1)) return float4(0, 0, 0, 1);
    uint2 corner = min(uint2(at), block.side - 2);
    float2 part = at - float2(corner);
    device const float2* texel = texels + block.texture + corner.y * block.side + corner.x;
    float2 sample = block.opacity * mix(
        mix(texel[0], texel[1], part.x),
        mix(texel[block.side], texel[block.side + 1], part.x), part.y);
    return float4(sample.x * float3(block.tint), 1 - sample.y);
}

struct Pair { float3 parent, child; };

// Blends all blocks over one pixel of the parent and the child.
static Pair blend(
    device const Block* blocks, device const uint* changed, Tile tile, device const uint* masks,
    constant Frame& frame, device const float2* texels, float3 background, float2 pixel) {
    Pair colors = {background, background};
    uint change = tile.first_change, first = tile.row * frame.genes;
    for (uint word = 0; word * 32 < frame.genes; word++) {
        for (uint bits = masks[word]; bits; bits &= bits - 1) {
            uint slot = first + 32 * word + ctz(bits);
            float4 parent = layer(blocks[slot], texels, pixel), child = parent;
            while (change < tile.last_change && changed[change] < slot) change++;
            if (change < tile.last_change && changed[change] == slot)
                child = layer(blocks[frame.first_change + change], texels, pixel);
            colors.parent = colors.parent * parent.w + parent.xyz;
            colors.child = colors.child * child.w + child.xyz;
        }
    }
    return colors;
}

static int steps(float3 color, float3 target) {
    return int(rint(length_squared(color - target) * ERROR_STEPS));
}

// Adds how much each child's error differs from its parent's, as 64-bit integers.
kernel void compare(
    device const Block* blocks [[buffer(0)]], device const uint* changed [[buffer(1)]],
    device const Tile* tiles [[buffer(2)]], device const uint* masks [[buffer(3)]],
    constant Frame& frame [[buffer(4)]], device const float2* texels [[buffer(5)]],
    constant packed_float3& background [[buffer(6)]],
    device const packed_float3* target [[buffer(7)]], device atomic_uint* sums [[buffer(8)]],
    uint2 at [[thread_position_in_grid]]) {
    Tile tile = tiles[at.y];
    uint x = tile.left + at.x % TILE, y = tile.top + at.x / TILE;
    if (x >= tile.right || y >= tile.bottom) return;
    Pair colors = blend(
        blocks, changed, tile, masks + at.y * ((frame.genes + 31) / 32), frame, texels, background,
        float2(x, y));
    float3 wanted = target[y * frame.width + x];
    int sum = simd_sum(steps(colors.child, wanted) - steps(colors.parent, wanted));
    if (simd_is_first()) {
        device atomic_uint* total = sums + 2 * tile.row;
        uint before = atomic_fetch_add_explicit(total, uint(sum), memory_order_relaxed);
        uint carry = before + uint(sum) < before;
        atomic_fetch_add_explicit(total + 1, uint(sum >> 31) + carry, memory_order_relaxed);
    }
}

// Draws a whole picture.
kernel void paint(
    device const Block* blocks [[buffer(0)]], device const uint* changed [[buffer(1)]],
    device const Tile* tiles [[buffer(2)]], device const uint* masks [[buffer(3)]],
    constant Frame& frame [[buffer(4)]], device const float2* texels [[buffer(5)]],
    constant packed_float3& background [[buffer(6)]],
    device packed_float3* picture [[buffer(7)]], uint2 at [[thread_position_in_grid]]) {
    Tile tile = tiles[at.y];
    uint x = tile.left + at.x % TILE, y = tile.top + at.x / TILE;
    if (x >= tile.right || y >= tile.bottom) return;
    picture[y * frame.width + x] = blend(
        blocks, changed, tile, masks + at.y * ((frame.genes + 31) / 32), frame, texels, background,
        float2(x, y)).parent;
}
""".replace("TILE_SIZE", str(TILE)).replace("ERROR_STEPS", str(ERROR_STEPS))

logger = logging.getLogger(__name__)

torch: ModuleType | None = None  # imported by `load_torch`, because it is optional and slow


def load_torch() -> None:
    """Import PyTorch, which takes about a second. Raises InputError without a usable GPU."""
    global torch
    # By default a tensor of 10 MB takes 1 GB from the system. Read once, on first use.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "mps_large_alloc_threshold_mb:1")
    try:
        import torch as module
    except ImportError as error:
        raise InputError(
            "The GPU needs PyTorch, which is not installed. "
            "To include it, start the app with: uv run --extra gpu python -m image_regeneration"
        ) from error
    if not module.backends.mps.is_available():
        raise InputError("PyTorch finds no Apple GPU on this computer.")
    module.mps.set_per_process_memory_fraction(MEMORY_SHARE)
    torch = module


def release_memory(error: Exception | None = None) -> None:
    """Return the GPU memory of renderers that are gone, or stopped by `error`, to the system."""
    if error:
        traceback.clear_frames(error.__traceback__)
    if torch:
        # Commands that were never sent still hold memory. They may fail like the ones before.
        with contextlib.suppress(RuntimeError):
            torch.mps.synchronize()
        torch.mps.empty_cache()


def out_of_memory(error: RuntimeError) -> bool:
    """Tell memory errors apart from PyTorch's other plain RuntimeErrors."""
    return any(
        text in str(error)
        # The last is Metal's own, for a command that no longer fits when it runs.
        for text in ("MPS backend out of memory", "Invalid buffer size", "ErrorOutOfMemory")
    )


class GpuRenderer(CpuRenderer):
    """Renderer that runs Metal kernels. Call `load_torch` first."""

    def __init__(self, target: np.ndarray, blocks: tuple[np.ndarray, ...]) -> None:
        """Copy the images to the GPU."""
        super().__init__(target, blocks)
        self._kernels = torch.mps.compile_shader(SHADERS)
        firsts = np.cumsum([0, *(level.size // 2 for level in blocks)])[:-1]
        sides = [level.shape[1] for level in blocks]
        self._levels = _copy(np.stack([firsts, sides], axis=1).astype(np.uint32))
        self._images = (
            _copy(np.concatenate([level.ravel() for level in blocks])),
            _copy(self.background),
        )
        self._target = _copy(target)
        self._shared: dict[str, tuple[torch.Tensor, np.ndarray]] = {}
        self._masks: torch.Tensor | None = None
        self._batch = 2**31  # most tiles to draw at once, less after running out of memory

    def _share(self, name: str, values: np.ndarray) -> torch.Tensor:
        """Write values straight into GPU memory, which is faster than a copy command.

        Only safe while the GPU is idle.
        """
        tensor, host = self._shared.pop(name, (None, np.empty(0)))
        if tensor is None or len(host) < values.size:
            size = max(1, values.size, 2 * len(host))
            del tensor, host
            tensor = torch.empty(size, dtype=torch.from_numpy(values[:0]).dtype, device="mps")
            alias = torch.mps._host_alias_storage(tensor.untyped_storage())
            host = torch.empty(0, dtype=tensor.dtype).set_(alias).numpy()
        host[: values.size] = values.ravel()
        self._shared[name] = tensor, host
        return tensor

    def _place(
        self, blocks: torch.Tensor, frame: torch.Tensor, slots: np.ndarray, genes: np.ndarray
    ) -> None:
        """Write genes to their slots in `blocks`, prepared for drawing."""
        if len(slots):
            self._kernels.place(
                blocks,
                self._share("slots", slots),
                self._share("genes", genes),
                frame,
                self._levels,
                threads=len(slots),
            )

    def _draw(
        self,
        kernel: Callable[..., None],
        tiles: np.ndarray,
        blocks: torch.Tensor,
        changed: torch.Tensor,
        frame: torch.Tensor,
        genes: int,
        *buffers: torch.Tensor,
    ) -> None:
        """Run a kernel on every pixel of the tiles, in batches that fit in memory.

        Results do not depend on the batch size.
        """
        words = (genes + 31) // 32
        all_tiles = self._share("tiles", tiles)
        done = 0
        while done < len(tiles):
            count = min(len(tiles) - done, self._batch, max(1, MASK_BYTES // (4 * words)))
            try:
                if self._masks is None or len(self._masks) < count * words:
                    self._masks = None  # free it before taking more
                    self._masks = torch.empty(count * words, dtype=torch.uint32, device="mps")
                common = blocks, changed, all_tiles[done * tiles.shape[1] :], self._masks, frame
                self._kernels.find_blocks(*common, threads=(words, count))
                kernel(
                    *common,
                    *self._images,
                    *buffers,
                    threads=(TILE * TILE, count),
                    group_size=(TILE * TILE, 1),
                )
            except RuntimeError as error:
                if not out_of_memory(error) or count == 1:
                    raise
                self._batch = count // 2
                logger.warning("Out of GPU memory, drawing %d tiles at once", self._batch)
                torch.mps.empty_cache()
            else:
                done += count

    def render(self, population: np.ndarray, width: int, height: int) -> np.ndarray:
        """See Renderer.render."""
        count, genes, _ = population.shape
        frame = _copy(np.array([width, height, genes, len(self.blocks), 0], np.uint32))
        blocks = torch.empty(count * genes * BLOCK_FLOATS, device="mps")
        self._place(blocks, frame, np.arange(count * genes, dtype=np.uint32), population)
        lefts, tops = np.meshgrid(np.arange(0, width, TILE), np.arange(0, height, TILE))
        tiles = np.zeros((lefts.size, 7), np.uint32)
        tiles[:, 1:5] = np.stack(
            [lefts, tops, np.minimum(lefts + TILE, width), np.minimum(tops + TILE, height)], axis=-1
        ).reshape(-1, 4)
        picture = torch.empty((height, width, 3), device="mps")
        pictures = np.empty((count, height, width, 3), np.float32)
        for row in range(count):
            tiles[:, 0] = row
            self._draw(self._kernels.paint, tiles, blocks, self._levels, frame, genes, picture)
            pictures[row] = picture.cpu().numpy()
        return pictures

    def evolve(self, islands: list[Island], generations: int) -> None:
        """Advance islands that are at the same generation, but not past the end of their stage.

        The result does not depend on how a stage is split into calls. If this raises, the
        islands keep the individuals they had.
        """
        population = np.stack([island.population for island in islands])
        errors = np.stack([island.errors for island in islands])
        children = population.copy()
        genes = population.shape[2]
        slots = population.size // GENE_SIZE
        rows = slots // genes
        # The worst case is large, but memory that is never written to costs nothing.
        height, width = self.target.shape[:2]
        most_tiles = (width // TILE + 1 + MAX_AREAS) * (height // TILE + 1 + MAX_AREAS)
        tiles = np.empty((rows * most_tiles, 7), np.uint32)
        areas = np.empty((2 * genes, 4), np.int64)
        changed = np.empty(slots, np.uint32)
        updated = np.empty(slots + len(islands) * genes, np.uint32)
        ends = np.zeros(rows + 1, np.int64)

        frame = _copy(np.array([width, height, genes, len(self.blocks), slots], np.uint32))
        blocks = torch.empty(2 * slots * BLOCK_FLOATS, device="mps")
        self._place(blocks, frame, np.arange(slots, dtype=np.uint32), population)
        torch.mps.synchronize()

        first = islands[0]
        stop = min(first.generation + generations, first.stage_end)
        updates = 0
        for generation in range(first.generation, stop):
            step = step_size(generation / first.settings.generations)
            tile_count = 0
            for index, island in enumerate(islands):
                updates, tile_count = _breed_island(
                    population[index],
                    children[index],
                    errors[index],
                    index * len(island.population),
                    island.mutation_scale * step,
                    island.rng,
                    island.breeding,
                    areas,
                    updated,
                    updates,
                    changed,
                    ends,
                    tiles,
                    tile_count,
                )
            changes = ends[-1]
            self._place(
                blocks,
                frame,
                np.concatenate(
                    [updated[:updates], np.arange(slots, slots + changes, dtype=np.uint32)]
                ),
                np.concatenate(
                    [
                        population.reshape(-1, GENE_SIZE)[updated[:updates]],
                        children.reshape(-1, GENE_SIZE)[changed[:changes]],
                    ]
                ),
            )
            sums = self._share("sums", np.zeros(rows, np.int64))
            self._draw(
                self._kernels.compare,
                tiles[:tile_count],
                blocks,
                self._share("changed", changed[:changes]),
                frame,
                genes,
                self._target,
                sums,
            )
            torch.mps.synchronize()
            updates = _select(
                population.reshape(rows, genes, GENE_SIZE),
                children.reshape(rows, genes, GENE_SIZE),
                errors.reshape(rows),
                self._shared["sums"][1],
                changed,
                ends,
                updated,
            )
        for island, evolved, scores in zip(islands, population, errors):
            island.population = evolved
            island.errors = scores
            island.canvases = None
            island.generation = stop


def is_faster(renderer: GpuRenderer, islands: list[Island], threads: int) -> bool:
    """Time the coming generations on the GPU and on CPU threads, and log the result.

    The islands keep their state. Their canvases are lost, so the CPU has to draw them again,
    which takes less memory than a copy.
    """
    remaining = islands[0].stage_end - islands[0].generation

    def seconds_per_generation(evolve: Callable[[list[Island], int], object]) -> float:
        trial = [copy.copy(island) for island in islands]
        for island in trial:
            island.population = island.population.copy()
            island.errors = island.errors.copy()
            island.rng = copy.deepcopy(island.rng)
        evolve(trial, 1)  # not timed, because it may have to load compiled code
        generations = 1
        while True:
            for island in trial:
                island.generation = islands[0].generation
            started = time.perf_counter()
            evolve(trial, generations)
            elapsed = time.perf_counter() - started
            # Stay inside the stage, because the next one has another size.
            if elapsed > TIMING_SECONDS or 2 * generations >= remaining:
                return elapsed / generations
            generations *= 2

    with ThreadPoolExecutor(threads) as pool:
        cpu = seconds_per_generation(
            lambda trial, generations: list(
                pool.map(lambda island: island.evolve(generations), trial)
            )
        )
    for island in islands:
        island.canvases = None
    gpu = seconds_per_generation(renderer.evolve)
    logger.info(
        "Timed a generation at %d px: CPU %.2f ms, GPU %.2f ms. Using the %s",
        max(renderer.target.shape[:2]),
        cpu * 1000,
        gpu * 1000,
        "GPU" if gpu < cpu else "CPU",
    )
    return gpu < cpu


def _copy(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(values)).to("mps")


@njit(nogil=True, cache=True)
def _breed_island(
    population: np.ndarray,
    children: np.ndarray,
    errors: np.ndarray,
    first_row: int,
    step: float,
    rng: np.random.Generator,
    breeding: tuple,
    areas: np.ndarray,
    updated: np.ndarray,
    updates: int,
    changed: np.ndarray,
    ends: np.ndarray,
    tiles: np.ndarray,
    tile_count: int,
) -> tuple[int, int]:
    """Overwrite a loser, then turn each copy in `children` into a child.

    Adds the slots that differ from the GPU's copy to `updated`, those that differ between
    parent and child to `changed`, and the places to draw to `tiles`. `ends` holds where
    each row's part of `changed` ends. Returns the counts of `updated` and `tiles`.
    """
    genes = population.shape[1]
    winner, loser = pick_winner_and_loser(errors, rng)
    if errors[winner] < errors[loser]:
        errors[loser] = errors[winner]
        start = updates
        updates = _find_changes(
            population[winner], population[loser], (first_row + loser) * genes, updated, updates
        )
        for slot in updated[start:updates]:
            gene = slot % genes
            population[loser, gene] = population[winner, gene]
            children[loser, gene] = population[winner, gene]
    for index in range(len(population)):
        row = first_row + index
        area_count = breed(children[index], index, population, errors, step, areas, rng, *breeding)
        end = _find_changes(population[index], children[index], row * genes, changed, ends[row])
        for left, top, right, bottom in areas[:area_count]:
            for tile_top in range(top, bottom, TILE):
                for tile_left in range(left, right, TILE):
                    tile = tiles[tile_count]
                    tile[0] = row
                    tile[1] = tile_left
                    tile[2] = tile_top
                    tile[3] = min(tile_left + TILE, right)
                    tile[4] = min(tile_top + TILE, bottom)
                    tile[5] = ends[row]
                    tile[6] = end
                    tile_count += 1
        ends[row + 1] = end
    return updates, tile_count


@njit(nogil=True, cache=True)
def _find_changes(
    before: np.ndarray, after: np.ndarray, first_slot: int, slots: np.ndarray, count: int
) -> int:
    """Add the slot of each gene that differs to the first `count` and return the new count."""
    for start in range(0, len(before), CHUNK):
        # Few genes differ, so rule out many at once.
        if differs(before[start : start + CHUNK].ravel(), after[start : start + CHUNK].ravel()):
            for gene in range(start, min(start + CHUNK, len(before))):
                if differs(before[gene], after[gene]):
                    slots[count] = first_slot + gene
                    count += 1
    return count


@njit(nogil=True, cache=True)
def _select(
    population: np.ndarray,
    children: np.ndarray,
    errors: np.ndarray,
    sums: np.ndarray,
    changed: np.ndarray,
    ends: np.ndarray,
    updated: np.ndarray,
) -> int:
    """Let children that score better replace their parents, then make all children copies.

    Fills `updated` with the slots that changed in `population` and returns their count.
    """
    genes = population.shape[1]
    updates = 0
    for row in range(len(population)):
        better = sums[row] < 0
        if better:
            errors[row] += sums[row] / ERROR_STEPS
        for slot in changed[ends[row] : ends[row + 1]]:
            gene = slot % genes
            if better:
                population[row, gene] = children[row, gene]
                updated[updates] = slot
                updates += 1
            else:
                children[row, gene] = population[row, gene]
    return updates

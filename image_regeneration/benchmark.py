"""Measure how many generations per second this Mac reaches with the default settings.

python -m image_regeneration.benchmark
"""

import ctypes
import logging
import os
import platform
import subprocess
import time
from dataclasses import replace
from itertools import pairwise
from statistics import median

import numba
import numpy as np

from image_regeneration.config import Settings
from image_regeneration.engine import Island, IslandState
from image_regeneration.images import load_blocks, load_target
from image_regeneration.islands import Run, RunState
from image_regeneration.renderers import CpuRenderer
from image_regeneration.session import SAMPLES

WARM_UP = 4000  # generations, after which a population costs as much to evolve as later ones
SECONDS = 6  # of each measurement
BUSY_CORES = 0.5  # used by other apps, from which they slow a run down

logger = logging.getLogger("image_regeneration")


def _cpu_seconds() -> float:
    """Return the CPU time that all apps together have used since the Mac started."""
    ticks = (ctypes.c_uint * 4)()  # user, system, idle, nice
    libc = ctypes.CDLL(None)
    libc.host_statistics(libc.mach_host_self(), 3, ticks, ctypes.byref(ctypes.c_uint(4)))
    return (ticks[0] + ticks[1] + ticks[3]) / os.sysconf("SC_CLK_TCK")


def _stage_starts(settings: Settings, renderer: CpuRenderer) -> list[tuple[int, IslandState]]:
    """Return the longest side of every stage and an island at its start."""
    island = Island(settings, renderer, np.random.default_rng(settings.seed))
    starts = []
    while True:
        size = max(island.canvases.shape[1:3])
        island.evolve(WARM_UP)
        starts.append((size, island.state()))
        if island.stage_end == settings.generations:
            return starts
        # Skip to the last generation of the stage, and evolve that one to enter the next.
        last = island.state()._replace(generation=island.stage_end - 1)
        island = Island(settings, renderer, island.rng, state=last)
        island.evolve(1)


def _measure(settings: Settings, renderer: CpuRenderer, start: IslandState) -> tuple[float, float]:
    """Return the median generations per second of a run and the CPU cores other apps used."""
    interval = settings.migration_interval
    goal = (start.generation // interval + 1) * interval
    run = Run(settings, renderer, RunState(goal, 0.0, [start] * settings.islands, ()))
    began, cpu = time.perf_counter(), _cpu_seconds() - time.process_time()
    updates = []
    run.start()
    try:
        while not (update := run.updates.get()).finished and update.elapsed < SECONDS:
            updates.append(update)
    finally:
        run.stop()
    if update.error:
        raise update.error
    others = _cpu_seconds() - time.process_time() - cpu
    return (
        # The first update comes while batches are still growing to their full size.
        median(
            (after.generation - before.generation) / (after.elapsed - before.elapsed)
            for before, after in pairwise(updates[1:])
        ),
        max(0, others / (time.perf_counter() - began)),
    )


def main() -> None:
    """Log this Mac, the settings and the speed of one island and of all at every size."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    chip, performance, efficiency, memory = (
        subprocess.check_output(["sysctl", "-n", name], text=True).strip()
        for name in (
            "machdep.cpu.brand_string",
            "hw.perflevel0.physicalcpu",
            "hw.perflevel1.physicalcpu",
            "hw.memsize",
        )
    )
    logger.info(
        "%s, %s performance and %s efficiency cores, %d GB, macOS %s",
        chip,
        performance,
        efficiency,
        int(memory) >> 30,
        platform.mac_ver()[0],
    )
    logger.info(
        "Python %s, NumPy %s, Numba %s",
        platform.python_version(),
        np.__version__,
        numba.__version__,
    )
    settings = Settings()
    logger.info("%s", settings)
    logger.info("Load average %.1f. This takes under a minute.", os.getloadavg()[0])
    renderer = CpuRenderer(
        load_target(SAMPLES / "landscape.svg", settings.resolution),
        load_blocks(sorted((SAMPLES / "blocks").glob("*.svg"))),
    )
    # Longer, or a faster Mac could reach the end of the run during the last measurement. The
    # speed is that of a default run, because steps depend on the share of the run that is done.
    settings = replace(settings, generations=10 * settings.generations)
    busiest = 0.0
    for size, start in _stage_starts(settings, renderer):
        for islands in (1, settings.islands):
            speed, others = _measure(replace(settings, islands=islands), renderer, start)
            busiest = max(busiest, others)
            logger.info(
                "%d px, %d island%s: %d generations/s (other apps used %.1f cores)",
                size,
                islands,
                "" if islands == 1 else "s",
                speed,
                others,
            )
    if busiest > BUSY_CORES:
        logger.warning(
            "Warning: other apps were busy, so the real speed is higher. "
            "Close them and measure again."
        )


if __name__ == "__main__":
    main()

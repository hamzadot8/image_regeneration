# Plan

This plan is finished. It stays as a record of what was built, in which order and why. The [README](README.md) explains how to use the app.

A Python and Tkinter desktop app for macOS that rebuilds a target image from tinted, rotated, overlapping block images. Speed comes first, and the app must never freeze or overload the computer.

## Measured before planning

Throwaway prototypes on an M2 Pro (10 cores, 32 GB), 128 px synthetic face target, 4 simple blocks. Each quality figure is a single seed, so gaps under about 0.3 points are noise. Similarity here is `1 - RMSE`, where a flat background already scores 79.9%.

**Quality after 60 seconds, 6 CPU threads**

| Setup | Similarity | Generations/s |
|---|---|---|
| 4 islands x 50, 200 blocks, 2% of genes mutated | 96.6%, patchy | 32 |
| 6 islands x 10, 200 blocks, 1 gene mutated per child | 98.3% | 907 |
| 6 islands x 10, 400 blocks, 1 gene mutated per child | 98.7%, clean | 653 |
| 6 islands x 10, 200 blocks, 1 gene per child, random tints | 97.4% | 843 |

The last three redraw only the area where a child differs from its parent. The first differs from them in several settings, including block size, so its gap has more than one cause.

**Full redraw, 200 blocks, milliseconds per generation**

| Size and total population | Metal kernel | CPU, 9 processes | Plain PyTorch, best of 2 |
|---|---|---|---|
| 128 px, 120 | 6 | 18 | 493 |
| 128 px, 400 | 19 | 49 | 1420 |
| 256 px, 120 | 20 | 92 | 1568 |

Metal and CPU pixels match to 3.3e-6.

**Changed area only, 60 individuals, 400 blocks, milliseconds per generation**

| Size | GPU | CPU, 1 core | CPU, 8 threads (estimate) |
|---|---|---|---|
| 128 px | 1.5 | 2.2 | 0.4 |
| 256 px | 1.4 | 6.4 | 1.1 |
| 512 px | 2.6 | 22 | 3.6 |
| 1000 px | 6.2 | 81 | 13 |

The CPU wins at small sizes and the GPU from about 512 px. These children have one mutated gene and no crossover. Crossover children need close to a full redraw.

**Triangles only, 2000 blocks, scored at 640 px with the similarity formula below**

| Target | 5 s | 10 s | 20 s | 30 s | 60 s |
|---|---|---|---|---|---|
| Cat photo | 61.8% | 65.5% | 67.7% | 70.5% | 73.4% |
| Coffee photo | 66.8% | 69.0% | 70.1% | 72.6% | 75.7% |
| Drawn face | 83.9% | 87.2% | 88.3% | 91.1% | 93.4% |

6 islands x 4 on 6 threads. Both photos are recognisable at 5 seconds. Fine texture such as fur and whiskers is lost. On the cat, going 128, 320, 640 px scored 73.4%, against 68.4% for evolving at 128 px only and re-rendering.

## Modules

| Module | Job |
|---|---|
| `config` | Validated settings dataclass |
| `images` | Load and rasterize images, prepare block textures |
| `genes` | Gene layout and random individuals |
| `renderers` | Rendering and scoring |
| `engine` | Selection, crossover, mutation for one island |
| `islands` | Run all islands, migrate, pause, stop, keep the history |
| `memory` | Estimate the memory of a run, warn or refuse when it is too much |
| `checkpoint` | Save the latest run to one file and load it again |
| `export` | High-resolution PNG and SVG from genes |
| `benchmark` | Report real generations per second on this Mac |
| `session` | What the window shows and does, without Tk; talks to `islands` only through a bounded queue |
| `ui` | Tkinter window; draws the session |

Everything except `ui` runs without a window. The command line entry point does not use `session`.

Libraries: Python 3.13, NumPy, Numba, Pillow and resvg-py.

## Vertical slices

The app was built in slices that could each be run and checked by themselves. The numbers are those of the GitHub issues. Number 6, a GPU version, was built and then left out, as explained under Device below.

| # | Slice | After it you can | Needs |
|---|---|---|---|
| 1 | First picture | Give a target and blocks on the command line and get a scored PNG of randomly placed blocks. Includes a sample target and simple blocks. | - |
| 2 | One island evolves | Watch similarity climb over a run, in both color modes, and get a sharp PNG re-rendered from genes | 1 |
| 3 | Low to high resolution | Evolve small first, then refine, with everyone re-scored at each step | 2 |
| 4 | Many islands | Run islands in parallel with migration, stop quickly and leave nothing behind | 2 |
| 5 | Checkpoint and resume | Stop a run and continue it later | 3, 4 |
| 7 | Benchmark | Get real generations per second, with the biggest bottleneck fixed | 3, 4 |
| 8 | Memory check | See a warning before a run that is too heavy | 4 |
| 9 | First window | Pick images, start, watch target and best side by side, stop | 4 |
| 10 | Full settings and controls | Change every setting, see thumbnails and warnings, pause and resume | 5, 8, 9, 21 |
| 11 | Live details | See island previews, the fitness chart and the history slider | 9 |
| 12 | SVG export | Export an SVG when all blocks are SVGs | 2 |
| 21 | Blocks keep their colors | Choose for each block whether it may be recolored | 4 |
| 13 | README | Set the app up and understand each setting from the README, and export an SVG from the window | 7, 10, 11, 12 |

Tests were part of the slice they cover.

## Decisions

- **Targets:** any picture, such as landscapes, faces or animals. No tuning for one kind.
- **Size:** evolution runs at 128, then 320, then 640 px on the longest side, for about 45%, 40% and 15% of the time. That is 64%, 31% and 5% of the generations: a generation of 4 individuals took 0.09, 0.17 and 0.40 ms at those sizes on one M2 Pro core. Stages at or above the final or target size are skipped, as are those where the smallest block would exceed the largest.
- **Evolution:** 6 islands of 4 individuals, 2000 blocks, one gene mutated per child, 160,000 generations (about half a minute on an M2 Pro). All adjustable.
- **Islands:** each has its own random numbers and mutation sizes from 0.7 to 1.3 times the default. Every 1000 generations all islands wait for each other, then each one's best replaces the weakest of the next if it is better. Waiting at fixed generations makes a seed repeatable.
- **Drawing:** a child only redraws the area it changes, and a block only the pixels inside an octagon around its visible part. A scan over all 2000 blocks finds those that touch the area. It is about a tenth of the time at 128 px and less above, so there is no spatial index.
- **Selection:** a child replaces its own parent only if it scores better. Once per generation a tournament winner overwrites a weaker individual.
- **Block size:** from 3 px at the current stage up to 12% of the longest side.
- **Mutation step:** shrinks from 0.1 to 0.01 over the run.
- **Crossover:** 5% of children in the small stages, off in the final stage, where a crossover child costs almost a full redraw. A run with one stage has no crossover.
- **Similarity:** `1 - RMSE / RMSE of the plain background`, never below 0%. A plain background is 0% and an identical picture is 100%.
- **Threads:** islands run on threads inside one process, in Numba code that releases the GIL. There are no worker processes or shared memory. Only SVGs are drawn in a short-lived process each, because resvg keeps all threads waiting and can crash. A hard crash in compiled code closes the app, and the run resumes from its checkpoint.
- **Device:** CPU only. A finished GPU version was slower at 128 and 320 px and level at 640 px with the default settings, for a large PyTorch download. It is kept on the `apple-gpu` branch.
- **Block colors:** each block has a setting for whether it may be recolored, on by default. Without it, a block keeps its original colors and is only moved, resized, rotated, faded and reordered. No block is ever stretched or skewed.
- **Checkpoints:** saved every 10 seconds and at the end, latest run only, with a "Resume last run" button. The file holds copies of the images. A resumed run ends with the same picture as an uninterrupted one. Resuming a finished run only saves its picture again.
- **History:** genes of the best individual at up to 200 points in the run (fewer above about 8900 blocks, to keep checkpoints small), redrawn when the slider moves.
- **Memory, heavy:** a run that needs more than is free now, or more than half of the Mac's memory, starts with a warning, because the Mac or other apps could slow down.
- **Memory, cannot fit:** a run that needs more than three quarters of the Mac's memory is refused, because macOS needs most of the rest and would swap all the time.
- **Starter blocks:** triangles, a circle and a square. More blocks come from the user.
- **Platform:** macOS on Apple silicon. Windows, Linux and GPUs are out of scope. Tests run locally, with no GitHub Actions.
- **Start:** one terminal command. `uv run` installs what is missing from the locked versions in `uv.lock`.
- **License:** MIT.
- **Merging:** one pull request per ticket, merged after an independent review and passing tests.

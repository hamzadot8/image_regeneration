# Plan

A Python and Tkinter desktop app that rebuilds a target image from tinted, rotated, overlapping block images. Speed comes first, and the app must never freeze or overload the computer.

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

- The Metal kernel scores about 20,000 individuals per second. The CPU with partial redraw scores about 54,000 (6 x 10 x 907). Block sizes differ a little between the two runs.
- Metal and CPU pixels match to 3.3e-6.
- CUDA, Windows, Linux and photo targets have not been measured.

## Modules

| Module | Job |
|---|---|
| `config` | Validated settings dataclass |
| `images` | Load and rasterize images, prepare grayscale blocks |
| `renderers` | CPU and GPU rendering and scoring behind one interface |
| `engine` | Selection, crossover, mutation for one island |
| `islands` | Run all islands, migrate, pause, stop, checkpoint |
| `export` | High-resolution PNG and SVG from genes |
| `ui` | Tkinter window; talks to `islands` only through a bounded queue |

Everything except `ui` runs without a window, through a command line entry point.

Libraries: Python 3.13, NumPy, Numba, Pillow and resvg-py. PyTorch is optional and only needed for the GPU.

## Vertical slices

Each slice can be run and checked by itself.

| # | Slice | After it you can | Needs |
|---|---|---|---|
| 1 | First picture | Give a target and blocks on the command line and get a scored PNG of randomly placed blocks. Includes sample images. | - |
| 2 | One island evolves | Watch similarity climb over a run, in both color modes, and get a sharp PNG re-rendered from genes | 1 |
| 3 | Low to high resolution | Evolve small first, then refine, with everyone re-scored at each step | 2 |
| 4 | Many islands | Run islands in parallel with migration, stop quickly and leave nothing behind | 2 |
| 5 | Checkpoint and resume | Stop a run and continue it later | 3, 4 |
| 6 | Apple GPU | Choose the device, with smaller batches and then CPU if memory runs out | 4 |
| 7 | Benchmark | Get CPU and GPU generations per second, with the biggest bottleneck fixed | 3, 6 |
| 8 | Memory check | See a warning before a run that is too heavy | 4, 6 |
| 9 | First window | Pick images, start, watch target and best side by side, stop | 4 |
| 10 | Full settings and controls | Change every setting, see thumbnails and warnings, pause and resume | 5, 6, 8, 9 |
| 11 | Live details | See island previews, the fitness chart and the history slider | 9 |
| 12 | SVG export | Export an SVG when all blocks are SVGs | 2 |
| 13 | README | Set the app up and understand each setting from the README | 7, 10, 11, 12 |

Tests ship inside the slice they cover.

## Open decisions

These are settled in the grilling session before any ticket is created: evolution defaults, the role of the GPU, CUDA, threads or processes, the similarity formula, license, and how work gets merged.

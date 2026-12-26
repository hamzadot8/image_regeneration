# Image Regeneration

A desktop app that recreates a target image out of smaller "building block" images, using a genetic algorithm.

Status: early. A window shows several populations evolving in parallel and exports the best picture. See [PLAN.md](PLAN.md).

## Setup

Needs macOS on Apple silicon and [uv](https://docs.astral.sh/uv/). There is nothing else to install: the first `uv run` sets up Python and the libraries. Run every command from this folder.

## Run

```sh
uv run python -m image_regeneration
```

This opens the window with a sample target and blocks, so Start works right away. The first run after installing or updating compiles code for several seconds before it evolves. When the run finishes or you press Stop, choose a size and export the picture as a PNG.

### Command line

With arguments, the same command works without a window:

```sh
uv run python -m image_regeneration samples/landscape.svg samples/blocks/*.svg -o picture.png
```

The run starts at 128 px, moves to 320 px and finishes at `--resolution` (640 px). The similarity is logged while it runs, always measured at up to 640 px. A default run takes about a minute and leaves at least one CPU core free. Press Ctrl+C to stop early and save the best picture so far. For a quick look, add `--resolution 128 --generations 20000`. The PNG is redrawn from the blocks, so `--output-size 2048` stays sharp whatever size it evolved at.

When every block is an SVG, `-o picture.svg` saves a picture that stays sharp at any zoom. Large exports open fastest in Chrome.

Add `--help` to see every setting.

### Resume the last run

```sh
uv run python -m image_regeneration --resume -o picture.png
```

This continues the latest run with its own images and settings, and exports a PNG or SVG, even if the original files have moved. `--output-size` and `--device` are the only other options it takes. If the run was stopped or lost, it ends with the same picture as if it had never been interrupted, as long as it continues on the same device. If it had already finished, its picture is saved again without evolving further, which is a quick way to get it at another size or as an SVG.

Runs on the command line are saved every 10 seconds and when they stop, to `~/Library/Application Support/image-regeneration/last-run.npz`. Runs in the window are not saved yet. A new run replaces it at its own first save. With two runs at once, the file holds whichever saved last. Set `IMAGE_REGENERATION_DATA` to use another folder.

### Use the Apple GPU

```sh
uv run --extra gpu python -m image_regeneration
```

This opens the window, and takes the same arguments as the command line. The first time, it installs PyTorch (about 500 MB). Each stage then starts by timing the CPU and the GPU for a moment and continues on the faster one. On the command line, `--device cpu` or `--device gpu` chooses for you. With the default settings the CPU is faster up to 320 px and they are about equal at 640 px. The GPU wins at larger sizes, and sooner with a larger `--population` or `--block-count`. A seed gives a different picture on each device.

## Test

```sh
uv run --extra gpu python -m pytest
```

Without `--extra gpu`, the tests that need the GPU are skipped.

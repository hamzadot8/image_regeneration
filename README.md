# Image Regeneration

A desktop app that recreates a target image out of smaller "building block" images, using a genetic algorithm.

Status: early. A window shows several populations evolving in parallel and exports the best picture. See [PLAN.md](PLAN.md).

## Setup

Needs macOS on Apple silicon and [uv](https://docs.astral.sh/uv/). There is nothing else to install: the first `uv run` sets up Python and the libraries. Run every command from this folder.

## Run

```sh
uv run python -m image_regeneration
```

This opens the window with a sample target and blocks, so Start works right away. The first run after installing or updating compiles code for several seconds before it evolves. Pause lets a run wait without using the CPU. When the run finishes or you press Stop, choose a size and export the picture as a PNG.

On the left are the images and settings:

- **Blocks** shows each block as it is and as the grey version that gets recolored. Add as many PNG or SVG images as you like. To start over with your own, press Remove all first. Turn off Allow recoloring for blocks that should keep their own colors, or for all of them at once. With the keyboard, the arrow keys go through the list, Space switches recoloring and Delete removes a block.
- **Settings** explains every setting and marks values that cannot work. The defaults are a good start.

Above Start, the window shows how much memory the run needs, with a warning when that is a lot for your Mac.

Below the pictures, the window shows the best picture of each island and how the similarity has improved. Move the History slider to look at an earlier picture while the run goes on, and press Back to live to return. After the run, Export saves the picture that is shown, so an earlier one if the slider points at it. A low window hides the island pictures first and then the chart.

The latest run is saved while it goes on and when it ends. Resume last run continues it with its own images and settings, also after closing the window. Only one run is kept, so a new one replaces it. The window asks first if the last one evolved for 5 minutes or more. It also asks before resuming would replace images or settings that you changed.

### Command line

With arguments, the same command works without a window:

```sh
uv run python -m image_regeneration samples/landscape.svg samples/blocks/*.svg -o picture.png
```

The run starts at 128 px, moves to 320 px and finishes at `--resolution` (640 px). The similarity is logged while it runs, always measured at up to 640 px. A default run takes about half a minute on an M2 Pro and leaves at least one CPU core free. Press Ctrl+C to stop early and save the best picture so far. For a quick look, add `--resolution 128 --generations 20000`. The PNG is redrawn from the blocks, so `--output-size 2048` stays sharp whatever size it evolved at.

When every block is an SVG, `-o picture.svg` saves a picture that stays sharp at any zoom. Large exports open fastest in Chrome.

Each run first logs how much memory it is estimated to need. A run that is heavy for your Mac starts with a warning that names the setting to lower, and one that cannot fit does not start.

Blocks are recolored to fit the target. To show some of them in their original colors, such as a logo or a photo, name them after `--keep-colors`:

```sh
uv run python -m image_regeneration target.jpg blocks/*.svg -o picture.png --keep-colors logo.svg flag.svg
```

Without names, `--keep-colors` applies to all blocks. The picture can then only use the colors they already have.

Add `--help` to see every setting.

### Resume the last run

```sh
uv run python -m image_regeneration --resume -o picture.png
```

This continues the latest run, also one from the window, with its own images and settings, and exports a PNG or SVG, even if the original files have moved. `--output-size` is the only other option it takes. If the run was stopped or lost, it ends with the same picture as if it had never been interrupted. If it had already finished, its picture is saved again without evolving further, which is a quick way to get it at another size or as an SVG.

Runs in the window and on the command line are saved every 10 seconds and when they stop, to `~/Library/Application Support/image-regeneration/last-run.npz`. A new run replaces it at its own first save. With two runs at once, the file holds whichever saved last. Set `IMAGE_REGENERATION_DATA` to use another folder.

## Benchmark

```sh
uv run python -m image_regeneration.benchmark
```

This takes under a minute and reports how many generations per second your Mac reaches with the default settings at 128, 320 and 640 px, for one island and for all of them together. Close other apps first: they slow it down, and it warns when they used the CPU.

## Test

```sh
uv run python -m pytest
```

# Image Regeneration

A desktop app that recreates a target image out of smaller "building block" images, using a genetic algorithm.

Status: early. One command evolves several populations in parallel and saves the best picture. See [PLAN.md](PLAN.md).

## Setup

Needs macOS on Apple silicon and [uv](https://docs.astral.sh/uv/).

```sh
uv venv -p 3.13
uv pip install -r requirements.txt
```

## Run

```sh
.venv/bin/python -m image_regeneration samples/landscape.svg samples/blocks/*.svg -o picture.png
```

The run starts at 128 px, moves to 320 px and finishes at `--resolution` (640 px). The similarity is logged while it runs, always measured at up to 640 px. A default run takes about a minute and leaves at least one CPU core free. Press Ctrl+C to stop early and save the best picture so far. For a quick look, add `--resolution 128 --generations 20000`. The PNG is redrawn from the blocks, so `--output-size 2048` stays sharp whatever size it evolved at.

When every block is an SVG, `-o picture.svg` saves a picture that stays sharp at any zoom. Large exports open fastest in Chrome.

Add `--help` to see every setting.

## Test

```sh
uv pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

# Image Regeneration

A desktop app that recreates a target image out of smaller "building block" images, using a genetic algorithm.

Status: early. One command evolves a single population and saves its best picture. See [PLAN.md](PLAN.md).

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

The similarity is logged while it runs. A default run takes a minute or two. For a quick look, add `--resolution 128 --generations 20000`. The PNG is redrawn from the blocks, so `--output-size 2048` stays sharp whatever size it evolved at.

Add `--help` to see every setting.

## Test

```sh
uv pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

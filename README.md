# Image Regeneration

A desktop app that recreates a target image out of smaller "building block" images, using a genetic algorithm.

Status: early. One command draws a random picture and scores it; evolution comes next. See [PLAN.md](PLAN.md).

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

Add `--help` to see every setting.

## Test

```sh
uv pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

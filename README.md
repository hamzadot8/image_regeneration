# Image Regeneration

A Mac app that rebuilds a picture out of many small images. You choose a target picture and some "building blocks", such as triangles, circles or your own drawings. The app places, turns, resizes and recolors thousands of copies until together they look like the target. It finds the arrangement by trial and error, with a genetic algorithm.

![The window after a run. The target is on the left and the picture made of blocks on the right.](docs/window.png)

A result with the sample landscape and blocks:

![A lake with mountains, trees and a sun, made of overlapping triangles, squares and circles.](docs/landscape.jpg)

## Setup

You need a Mac with Apple silicon (M1 or later) and [uv](https://docs.astral.sh/uv/getting-started/installation/), a free tool that installs the right Python and libraries for you. Open the Terminal app and install uv, unless you already have it. Then open a new Terminal window.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Download the project. If macOS offers to install developer tools for `git`, accept and run the command again.

```sh
git clone https://github.com/hamzadot8/image_regeneration.git
```

Go to the folder and open the app. Keep Terminal open while you use it.

```sh
cd image_regeneration
uv run python -m image_regeneration
```

The first start is slower because it downloads Python and the libraries. The first run after that takes some seconds longer to begin, because the app prepares its code for your Mac. Next time, only the last two commands are needed.

## Using the window

A sample target and five blocks are already loaded, so you can press **Start** right away.

1. **Choose a target.** Any PNG, JPG or SVG picture works.
2. **Pick the blocks.** Press Add to choose PNG or SVG images, and Remove all first if you don't want the samples. Images with a transparent background work best, because everything else in them counts as part of the block.
3. **Decide about colors.** Each block is shown as it is and as the grey version that gets recolored. Turn off **Allow recoloring** to keep a block's own colors, for example for a logo or a photo. The switch at the top changes all blocks at once. If no block may be recolored, the picture can only use the colors the blocks already have. With the keyboard, the arrow keys go through the list, Space switches recoloring and Delete removes a block.
4. **Change settings if you like.** The defaults are a good start. See [Settings](#settings).
5. **Press Start** and watch. A default run takes about half a minute on an M2 Pro. You can pause at any time, and a paused run does not use the CPU. Stop ends the run and keeps the best picture so far.

Above Start you see how much memory the run needs. The app warns you when that is a lot for your Mac, and refuses a run that cannot fit.

**History.** Drag the slider to see how the picture looked earlier. The run goes on meanwhile. Back to live returns to it, and is called Back to latest once the run has ended. Below the slider are the best picture of each island ([what is an island?](#how-it-works)) and a chart of the similarity. A low window hides these two.

**Export.** When the run has finished or stopped, export the picture that is shown. If the slider is at an earlier moment, you get that one.

- **Export PNG** saves an ordinary picture with the longest side you choose. It is drawn again from the blocks, so it stays sharp when it is larger than the picture that evolved. Small PNG blocks can look soft in a large export.
- **Export SVG** saves a drawing that you can enlarge without limit. It needs blocks that are all SVGs. Otherwise the button is off, and the text beside it names a block that is not. Large SVGs open fastest in Chrome.

**Resume last run.** The app saves a run while it goes on, so you can close the window and continue later. The button brings back the run with its own images and settings, even if you have moved the files. For a finished run it says Open last run, which is useful to export it again. Only the latest run is kept. The app asks before replacing one that evolved for 5 minutes or more, and before the last run replaces images or settings you have changed.

## Settings

All of these are on the Settings tab, except the last two. The options in the last column are for the [command line](#command-line).

| Setting | Default | What it does and when to change it | Option |
|---|---|---|---|
| Generations | 160,000 | Rounds of evolving. Raise it for a better picture, lower it for a quick look. | `--generations` |
| Block count | 2,000 | How many blocks make up the picture. Raise it together with the generations for finer details, which takes longer. Lower it so that single blocks stand out. | `--block-count` |
| Working resolution | 640 px | Longest side of the picture while it evolves. Raise it if small details are missing, which takes longer. A target with fewer pixels evolves at its own size. The export can be larger. | `--resolution` |
| Smallest block | 3 px | In pixels of the picture while it evolves. Raise it to avoid tiny blocks. | `--min-block-px` |
| Largest block | 12% | Compared with the longest side of the picture. Raise it for bolder shapes, lower it for an even texture. | `--max-block-fraction 0.12` |
| Start with target colors | On | New blocks take the target's color at their place. When off, they get random colors, and the picture takes longer to become similar. | `--random-colors` turns it off |
| Islands | 6 | Groups of pictures that evolve apart from each other. More of them try more ideas, but take longer when there are more than your Mac's free CPU cores. | `--islands` |
| Island population | 4 | Pictures in each group. Raise it for more variety. Every generation then takes longer. | `--population` |
| Migration interval | 1,000 | Generations after which each island passes its best picture on. Lower it to spread good pictures sooner, raise it to keep the islands different for longer. | `--migration-interval` |
| Mutation rate | 1 | Blocks that change in each new picture. Several changes at once are less likely to be an improvement, so 1 is a good value for most pictures. | `--mutated-genes` |
| Seed | 0 | Starting point of the random numbers. The same seed, images and settings give the same picture again. Change it for another variation. | `--seed` |
| Allow recoloring | On | On the Blocks tab, for each block. See [Using the window](#using-the-window). | `--keep-colors` turns it off |
| Export size | 2048 px | Beside Export PNG. The command line uses the size at which the picture evolved unless you set another, up to 4096. | `--output-size` |

### Finer details

If small details matter, lower Largest block to 8% first. That helps more than adding blocks. Then give the run more time. On an M2 Pro, these are good values:

| Time | Block count | Generations | Largest block |
|---|---|---|---|
| About 1 minute | 2,000 | 485,000 | 8% |
| Just under 2 minutes | 3,000 | 650,000 | 8% |

Closing other apps makes every run faster.

## Command line

With arguments, the app works without a window. Give it the target, the blocks and the file to save:

```sh
uv run python -m image_regeneration samples/landscape.svg samples/blocks/*.svg -o picture.png
```

Press Ctrl+C to stop early and save the best picture so far. Name the output `picture.svg` to get an SVG, if all blocks are SVGs. For a quick look, make the run small:

```sh
uv run python -m image_regeneration samples/landscape.svg samples/blocks/*.svg -o quick.png --resolution 128 --generations 20000
```

To keep the colors of some blocks, name them after `--keep-colors`. Without names, it applies to all blocks:

```sh
uv run python -m image_regeneration samples/landscape.svg samples/blocks/*.svg -o picture.png --keep-colors circle.svg square.svg
```

Continue the last run, also one from the window, or save the picture of a finished one again in another size or as an SVG:

```sh
uv run python -m image_regeneration --resume -o large.png --output-size 4096
```

`--output-size` is the only other option that `--resume` takes, because the run brings its own images and settings. It ends with the same picture as if it had never been interrupted.

Each run first logs how much memory it needs, with the same warnings as the window. This lists all options:

```sh
uv run python -m image_regeneration --help
```

## Where the last run is saved

Runs from the window and the command line share one file, `~/Library/Application Support/image-regeneration/last-run.npz`. It is saved every 10 seconds and at the end, and holds copies of your images. A new run replaces it. With two runs at once, it holds whichever saved last. Set `IMAGE_REGENERATION_DATA` to the path of another folder to keep it there.

## Speed

A default run takes about half a minute on an M2 Pro (6 performance and 4 efficiency cores, 32 GB). With all 6 islands, that Mac reached these speeds in several measurements:

| Size of the picture while it evolves | Generations per second |
|---|---|
| 128 px | 5,770 to 7,080 |
| 320 px | 3,280 to 3,760 |
| 640 px | 1,580 to 1,840 |

Measure your own Mac in under a minute:

```sh
uv run python -m image_regeneration.benchmark
```

Close other apps first, because they slow it down. The benchmark warns you when they were busy.

## How it works

**Genes.** A picture is a list of blocks. Each block has genes for its shape, place, size, rotation, color, transparency and whether it lies above or below the others.

**Selection.** Each round makes a new version of every picture with a small random change. A new version replaces the old one only if it is more similar to the target. In each round, a good picture can also replace a weaker one, and now and then two pictures are mixed.

**Islands.** Several groups of pictures evolve at the same time on different CPU cores. At least one core stays free for your other apps. Because they are apart, they try different ideas. From time to time each one passes its best picture to the next.

**Low to high resolution.** A run starts at 128 px, where a round is quick and the large shapes fall into place. It goes on at 320 px and ends at the working resolution, where the details matter.

**Similarity.** The percentage compares the pixels with the target. 0% is as far off as a plain background in the target's average color, and 100% is an identical picture. A result can look good well below 100%.

[PLAN.md](PLAN.md) has the design decisions and the measurements behind the defaults.

## Not supported

Intel Macs, Windows and Linux. The app also does not use the GPU.

## Tests

```sh
uv run python -m pytest
```

## License

[MIT](LICENSE)

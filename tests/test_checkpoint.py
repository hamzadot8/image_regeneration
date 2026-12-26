"""Tests for saving runs, resuming them, unusable files and the history."""

import dataclasses
import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_regeneration import checkpoint, islands
from image_regeneration.__main__ import main
from image_regeneration.config import InputError, Settings
from image_regeneration.engine import Island
from image_regeneration.images import load_blocks, load_target
from image_regeneration.islands import HistoryPoint, Run, RunState, Update, _migrate
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
LANDSCAPE = SAMPLES / "landscape.svg"
BLOCKS = sorted((SAMPLES / "blocks").glob("*.svg"))
TARGET_FILE = LANDSCAPE, LANDSCAPE.read_bytes()
BLOCK_FILES = [(path, path.read_bytes()) for path in BLOCKS]
# Stages end at generations 1280 and 1900, both between migrations.
SETTINGS = Settings(
    block_count=80, resolution=400, islands=4, generations=2000, migration_interval=300, seed=3
)


@pytest.fixture(scope="module")
def renderer() -> CpuRenderer:
    """Return a landscape with the sample blocks that goes through all three stages."""
    return CpuRenderer(load_target(LANDSCAPE, 400), load_blocks(BLOCKS))


def finish(run: Run) -> Update:
    """Run to the end and return the last update."""
    run.start()
    while not (update := run.updates.get(timeout=30)).finished:
        pass
    for thread in run._threads:
        thread.join(30)
    return update


@pytest.fixture(scope="module")
def recorded(renderer: CpuRenderer) -> tuple[Update, list[RunState]]:
    """Return the end of an uninterrupted run and states from all along it."""
    run = Run(SETTINGS, renderer)
    states = []

    def migrate(separate: list[Island]) -> None:
        states.append(run._state())  # everyone has arrived
        _migrate(separate)

    def hand_back(self: Run, index: int) -> None:
        original(self, index)
        states.append(self._state())

    original = Run._hand_back
    with pytest.MonkeyPatch.context() as patch:
        # One thread and tiny batches, so that no kind of moment is missed.
        patch.setattr(os, "process_cpu_count", lambda: 1)
        patch.setattr(islands, "BATCH_SECONDS", 0.0002)
        patch.setattr(islands, "_migrate", migrate)
        patch.setattr(Run, "_hand_back", hand_back)
        return finish(run), [state for state in states if state]


def generations(state: RunState) -> list[int]:
    return [island.generation for island in state.islands]


@pytest.mark.parametrize(
    "matches",
    [
        pytest.param(lambda g, goal: 0 < min(g) and max(g) < 300, id="before any migration"),
        pytest.param(lambda g, goal: set(g) == {600} and goal == 600, id="about to migrate"),
        pytest.param(lambda g, goal: set(g) == {600} and goal == 900, id="just migrated"),
        pytest.param(
            lambda g, goal: 600 < min(g) < max(g) < 900, id="in a stage, between migrations"
        ),
        pytest.param(lambda g, goal: 1280 < min(g) and max(g) < 1500, id="second stage"),
        pytest.param(lambda g, goal: 1900 < min(g) < 2000, id="last stage"),
    ],
)
def test_resuming_gives_the_same_picture(
    renderer: CpuRenderer,
    recorded: tuple[Update, list[RunState]],
    matches: Callable[[list[int], int], bool],
) -> None:
    whole, states = recorded
    state = next(state for state in states if matches(generations(state), state.goal))
    checkpoint.save(SETTINGS, renderer, TARGET_FILE, BLOCK_FILES, state)
    loaded = checkpoint.load()
    rest = Run(loaded.settings, loaded.renderer, loaded.state)
    update = finish(rest)
    assert np.array_equal(update.island_genes, whole.island_genes)
    assert update.similarity == whole.similarity
    assert update.elapsed > state.elapsed
    assert rest.history[: len(state.history) - 1] == loaded.state.history[:-1]


def test_everything_is_restored(
    renderer: CpuRenderer, recorded: tuple[Update, list[RunState]]
) -> None:
    state = recorded[1][len(recorded[1]) // 2]
    settings = dataclasses.replace(SETTINGS, colors_from_target=False, min_block_px=2.5)
    checkpoint.save(settings, renderer, TARGET_FILE, BLOCK_FILES, state)
    loaded = checkpoint.load()
    assert loaded.settings == settings
    assert loaded.target_file == TARGET_FILE
    assert loaded.block_files == BLOCK_FILES
    assert loaded.renderer.target.dtype == np.float32
    assert np.array_equal(loaded.renderer.target, renderer.target)
    assert np.array_equal(loaded.renderer.blocks.own_colors, renderer.blocks.own_colors)
    textures = renderer.blocks.textures
    assert len(loaded.renderer.blocks.textures) == len(textures)
    assert all(map(np.array_equal, loaded.renderer.blocks.textures, textures))
    assert loaded.state.goal == state.goal
    assert loaded.state.elapsed == state.elapsed
    for ours, theirs in zip(loaded.state.islands, state.islands, strict=True):
        assert ours.generation == theirs.generation
        assert ours.random == theirs.random
        assert np.array_equal(ours.population, theirs.population)
        assert np.array_equal(ours.errors, theirs.errors)
    for ours, theirs in zip(loaded.state.history, state.history, strict=True):
        assert ours[:3] == theirs[:3]
        assert np.array_equal(ours.genes, theirs.genes)


def test_saves_while_running_but_not_while_paused(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(islands, "SAVE_SECONDS", 0.05)
    states = []
    run = Run(dataclasses.replace(SETTINGS, generations=10**9), renderer, save=states.append)
    run.start()
    time.sleep(1.5)
    assert len(states) > 3
    run.pause()
    time.sleep(1)
    count = len(states)
    time.sleep(0.3)
    assert len(states) == count
    run.resume()
    time.sleep(0.3)
    assert len(states) > count
    genes = run.stop()
    # What was stopped is what can be resumed.
    assert np.array_equal(states[-1].history[-1].genes, genes)
    assert any(np.array_equal(genes, i.population[i.errors.argmin()]) for i in states[-1].islands)


def test_textures_are_made_again_instead_of_saved(
    recorded: tuple[Update, list[RunState]], tmp_path: Path
) -> None:
    dots = []
    for number, mode in enumerate(("RGBA", "L", "P")):
        noise = Image.effect_noise((90 + 700 * number, 60), 90)
        noise.convert(mode).save(dot := tmp_path / f"{number}.png")
        dots.append(dot)
    paths = [*BLOCKS, *dots, LANDSCAPE]
    keeping = {BLOCKS[1], dots[0], LANDSCAPE}
    renderer = CpuRenderer(load_target(LANDSCAPE, 400), load_blocks(paths, keep_colors=keeping))
    files = [(path, path.read_bytes()) for path in paths]
    checkpoint.save(SETTINGS, renderer, TARGET_FILE, files, recorded[1][-1])
    loaded = checkpoint.load().renderer.blocks
    assert loaded.own_colors.tolist() == renderer.blocks.own_colors.tolist()
    assert all(map(np.array_equal, loaded.textures, renderer.blocks.textures))
    # Megabytes for each block otherwise.
    state = sum(point.genes.nbytes for point in recorded[1][-1].history) + 2_000_000
    assert checkpoint.checkpoint_path().stat().st_size < state + sum(
        len(content) for _, content in files
    )


def test_a_slow_save_does_not_delay_stop(renderer: CpuRenderer) -> None:
    run = Run(
        dataclasses.replace(SETTINGS, generations=10**9),
        renderer,
        save=lambda state: time.sleep(1.5),
    )
    run.start()
    run.updates.get(timeout=30)
    started = time.perf_counter()
    assert run.stop() is not None
    assert time.perf_counter() - started < 1
    run._threads[-1].join(30)


def test_a_failed_save_keeps_the_run_and_the_previous_file(
    renderer: CpuRenderer,
    recorded: tuple[Update, list[RunState]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    data_folder: Path,
) -> None:
    whole, states = recorded
    checkpoint.save(SETTINGS, renderer, TARGET_FILE, BLOCK_FILES, states[0])
    before = checkpoint.checkpoint_path().read_bytes()

    def fill_disk(file: object, **arrays: object) -> None:
        file.write(b"half a file")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez", fill_disk)
    monkeypatch.setattr(islands, "SAVE_SECONDS", 0.05)
    update = finish(
        Run(SETTINGS, renderer, save=partial(checkpoint.save, SETTINGS, renderer, TARGET_FILE, BLOCK_FILES))
    )
    assert update.error is None
    assert np.array_equal(update.genes, whole.genes)
    assert "Could not save the run" in caplog.text and "No space left" in caplog.text
    assert checkpoint.checkpoint_path().read_bytes() == before
    assert len(list(data_folder.iterdir())) == 1


def test_a_killed_save_leaves_the_previous_file(
    renderer: CpuRenderer, recorded: tuple[Update, list[RunState]], data_folder: Path
) -> None:
    states = recorded[1]
    checkpoint.save(SETTINGS, renderer, TARGET_FILE, BLOCK_FILES, states[0])
    process = subprocess.Popen(
        [
            *(sys.executable, "-c"),
            "from image_regeneration import checkpoint\n"
            "last = checkpoint.load()\n"
            "print(flush=True)\n"
            "while True: checkpoint.save(*last)",
        ],
        cwd=SAMPLES.parent,
        stdout=subprocess.PIPE,
    )
    process.stdout.readline()
    unfinished = data_folder / "last-run.tmp"
    while not unfinished.exists():
        assert process.poll() is None
    process.kill()
    process.communicate()
    assert generations(checkpoint.load().state) == generations(states[0])
    # Whatever was left behind does not get in the way.
    checkpoint.save(SETTINGS, renderer, TARGET_FILE, BLOCK_FILES, states[-1])
    assert generations(checkpoint.load().state) == generations(states[-1])
    assert not unfinished.exists()


def test_a_missing_or_unreadable_file(data_folder: Path) -> None:
    with pytest.raises(InputError, match="no earlier run"):
        checkpoint.load()
    data_folder.mkdir()
    checkpoint.checkpoint_path().touch(0o000)
    with pytest.raises(InputError, match="Permission denied"):
        checkpoint.load()


def test_a_damaged_file(renderer: CpuRenderer, recorded: tuple[Update, list[RunState]]) -> None:
    checkpoint.save(SETTINGS, renderer, TARGET_FILE, BLOCK_FILES, recorded[1][-1])
    path = checkpoint.checkpoint_path()
    whole = path.read_bytes()
    middle = len(whole) // 2
    for damaged in (
        b"",
        b"not a checkpoint",
        whole[:middle],
        whole[:-1],
        whole[:middle] + bytes([whole[middle] ^ 1]) + whole[middle + 1 :],
        # Still a valid array, but with fewer individuals.
        whole.replace(b"'shape': (4, 4, 80, 9)", b"'shape': (4, 1, 80, 9)"),
    ):
        path.write_bytes(damaged)
        with pytest.raises(InputError, match="damaged"):
            checkpoint.load()
    np.save(path.open("wb"), np.zeros(3))
    with pytest.raises(InputError, match="damaged"):
        checkpoint.load()


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"settings": {"block_count": 90}},
        {"settings": {"unknown": 1}},
        {"generations": [1]},
    ],
)
def test_an_incompatible_file(
    renderer: CpuRenderer,
    recorded: tuple[Update, list[RunState]],
    change: dict[str, object],
) -> None:
    checkpoint.save(SETTINGS, renderer, TARGET_FILE, BLOCK_FILES, recorded[1][-1])
    path = checkpoint.checkpoint_path()
    with np.load(path) as file:
        arrays = dict(file)
    details = json.loads(arrays["details"].tobytes())
    arrays["details"] = np.frombuffer(json.dumps(details | change).encode(), np.uint8)
    np.savez(path, **arrays)
    with pytest.raises(InputError, match="another version"):
        checkpoint.load()


def test_history_stays_small_and_evenly_spread(
    renderer: CpuRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    genes = np.zeros((80, 9), np.float32)
    run = Run(SETTINGS, renderer)
    for generation in range(0, 50_000, 10):
        run._remember(HistoryPoint(generation, 128, 0.5, genes))
        assert len(run.history) <= 200
    kept = [point.generation for point in run.history]
    assert len(kept) == 200 and kept[0] == 0 and kept[-1] == 49_990
    assert np.diff(kept).max() <= 3 * 50_000 / 200

    monkeypatch.setattr(islands, "MAX_HISTORY_BYTES", 10 * genes.nbytes)
    run = Run(SETTINGS, renderer)
    for generation in range(100):
        run._remember(HistoryPoint(generation, 128, 0.5, genes))
    assert len(run.history) == 10


def test_ctrl_c_and_resume_match_an_uninterrupted_run(tmp_path: Path) -> None:
    options = "--resolution 96 --block-count 80 --generations 30000 --islands 3".split()
    originals = tmp_path / "originals"
    originals.mkdir()
    inputs = [originals / path.name for path in (LANDSCAPE, *BLOCKS)]
    for source, copy in zip((LANDSCAPE, *BLOCKS), inputs):
        copy.write_bytes(source.read_bytes())
    whole, half, rest = (tmp_path / f"{name}.png" for name in ("whole", "half", "rest"))
    assert main([*map(str, inputs), "-o", str(whole), *options]) == 0

    # Shells ignore Ctrl+C in background jobs, and the command would inherit that.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    process = subprocess.Popen(
        [sys.executable, "-m", "image_regeneration", *inputs, "-o", half, *options],
        cwd=SAMPLES.parent,
        stderr=subprocess.PIPE,
        text=True,
    )
    signal.signal(signal.SIGINT, previous)
    while "similarity" not in process.stderr.readline():
        assert process.poll() is None
    process.send_signal(signal.SIGINT)
    assert "Stopped early" in process.communicate(timeout=30)[1]
    assert process.returncode == 0
    assert max(generations(checkpoint.load().state)) < 30_000

    originals.rename(tmp_path / "moved")
    assert main(["--resume", "-o", str(rest)]) == 0
    assert rest.read_bytes() == whole.read_bytes() != half.read_bytes()


@pytest.mark.parametrize("fails", [False, True])
def test_ctrl_c_offers_to_resume_only_a_saved_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, fails: bool
) -> None:
    caplog.set_level(logging.INFO)
    save = checkpoint.save
    pressed = False

    def save_and_press_ctrl_c(*parts: object) -> None:
        nonlocal pressed
        if not fails:
            save(*parts)
        if not pressed:
            pressed = True
            os.kill(os.getpid(), signal.SIGINT)
        if fails:
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpoint, "save", save_and_press_ctrl_c)
    monkeypatch.setattr(islands, "SAVE_SECONDS", 0.05)
    options = f"--resolution 96 --block-count 80 --generations {10**9}".split()
    output = tmp_path / "a.png"
    # A shell's background job, which pytest may be, ignores Ctrl+C.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        assert main([str(LANDSCAPE), *map(str, BLOCKS), "-o", str(output), *options]) == 0
    finally:
        signal.signal(signal.SIGINT, previous)
    assert output.exists()
    assert "Stopped early" in caplog.text
    assert ("--resume continues this run" in caplog.text) is not fails


def test_resuming_does_not_overwrite_an_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    target, block = Path("photo.png"), Path("dot.png")
    Image.new("RGB", (32, 24), "teal").save(target)
    Image.new("RGB", (8, 8), "white").save(block)
    options = "--resolution 32 --block-count 80 --generations 300".split()
    assert main([str(target), str(block), "-o", "a.png", *options]) == 0
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    for original in (tmp_path / target, tmp_path / block):
        before = original.read_bytes()
        assert main(["--resume", "-o", str(original)]) == 1
        assert original.read_bytes() == before
    assert caplog.text.count("Output would overwrite an input image") == 2
    (tmp_path / target).unlink()
    assert main(["--resume", "-o", str(tmp_path / "a.png")]) == 0


def test_resuming_a_finished_run_saves_its_picture_again(tmp_path: Path) -> None:
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    options = "--resolution 96 --block-count 80 --generations 300".split()
    assert main([str(LANDSCAPE), *map(str, BLOCKS), "-o", str(first), *options]) == 0
    assert main(["--resume", "-o", str(second), "--output-size", "300"]) == 0
    with Image.open(second) as picture:
        assert max(picture.size) == 300
    assert main(["--resume", "-o", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()


def test_resuming_exports_svg_from_the_stored_blocks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Two different blocks with the same name.
    blocks = [tmp_path / folder / "block.svg" for folder in ("one", "two")]
    for source, copy in zip(BLOCKS, blocks):
        copy.parent.mkdir()
        copy.write_bytes(source.read_bytes())
    first, second = tmp_path / "a.svg", tmp_path / "b.svg"
    options = "--resolution 96 --block-count 80 --generations 300".split()
    assert main([str(LANDSCAPE), *map(str, blocks), "-o", str(first), *options]) == 0
    for block in blocks:
        block.unlink()
    assert main(["--resume", "-o", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()

    dot = tmp_path / "dot.png"
    Image.new("RGB", (8, 8), "white").save(dot)
    assert main([str(LANDSCAPE), str(dot), "-o", str(tmp_path / "c.png"), *options]) == 0
    assert main(["--resume", "-o", str(second)]) == 1
    assert f"block {dot} is not an SVG" in caplog.text


@pytest.mark.parametrize("suffix", [".png", ".svg"])
def test_resuming_keeps_each_blocks_setting(tmp_path: Path, suffix: str) -> None:
    first, second = tmp_path / f"a{suffix}", tmp_path / f"b{suffix}"
    options = "--resolution 96 --block-count 80 --generations 300 --keep-colors".split()
    # The landscape is a colorful block here.
    blocks = [str(LANDSCAPE), *map(str, BLOCKS)]
    assert main([str(LANDSCAPE), *blocks, "-o", str(first), *options, "landscape.svg"]) == 0
    assert checkpoint.load().renderer.blocks.own_colors.tolist() == [6, 0, 0, 0, 0, 0]
    assert main(["--resume", "-o", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()


def test_resume_problems_on_the_command_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    output = tmp_path / "a.png"
    assert main(["--resume", "-o", str(output)]) == 1
    assert "Error: There is no earlier run to resume." in caplog.text
    # The other settings come from the checkpoint, so giving one is a mistake.
    for extra in (["--generations", "5"], [str(LANDSCAPE)]):
        with pytest.raises(SystemExit):
            main(["--resume", "-o", str(output), *extra])
        assert "unrecognized arguments" in capsys.readouterr().err
    # A shortened option must not get past that check.
    with pytest.raises(SystemExit):
        main(["--resum", str(LANDSCAPE), str(BLOCKS[0]), "-o", str(output), "--seed", "5"])
    assert "unrecognized arguments: --resum" in capsys.readouterr().err
    assert not output.exists()


def test_the_folder_is_in_application_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMAGE_REGENERATION_DATA")
    assert checkpoint.checkpoint_path() == Path(
        os.path.expanduser("~/Library/Application Support/image-regeneration/last-run.npz")
    )

"""Tests for the state behind the window: updates, pictures, errors, export and closing."""

import os
import queue
import subprocess
import threading
import time
import tkinter as tk
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from image_regeneration import checkpoint, islands, memory, ui
from image_regeneration.__main__ import main
from image_regeneration.config import LABELS, Settings
from image_regeneration.engine import Island
from image_regeneration.export import save_svg
from image_regeneration.islands import HistoryPoint, Update
from image_regeneration.session import (
    SAMPLES,
    Phase,
    Session,
    Setup,
    bends,
    clock,
    fit,
    place_labels,
    readouts,
    ticks,
)

SETTINGS = Settings(block_count=80, resolution=96, islands=3, generations=2000)
ENDLESS = Settings(block_count=80, resolution=96, islands=3, generations=10**9)


@pytest.fixture(autouse=True)
def no_threads_left() -> Iterator[None]:
    """Check that every test ends all the threads it started."""
    before = set(threading.enumerate())
    yield
    assert set(threading.enumerate()) <= before


@pytest.fixture(autouse=True)
def no_double_clicks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let tests press one button after the other without waiting."""
    monkeypatch.setattr("image_regeneration.session.DOUBLE_CLICK", 0)


@pytest.fixture
def open_session() -> Iterator[Callable[..., Session]]:
    """Return a function that opens a session with its target shown, and close them all."""
    sessions = []

    def open_one(settings: Settings = SETTINGS) -> Session:
        sessions.append(session := Session(settings))
        session.view = (90, 90)
        wait(session, lambda: session.target_picture)
        return session

    yield open_one
    for session in sessions:
        session.close()


def wait(session: Session, condition: Callable[[], object]) -> None:
    """Poll like the window does until a condition holds."""
    deadline = time.perf_counter() + 60
    while not condition():
        assert time.perf_counter() < deadline, (session.phase, session.message)
        session.poll()
        time.sleep(0.005)


def ready(session: Session) -> Callable[[], bool]:
    """Return a condition that holds when the session has nothing left to do."""
    return lambda: session.phase is Phase.READY and not session._jobs


def update(generation: int, **changes: object) -> Update:
    """Return an update of a run that is still going on."""
    values = {
        "generation": generation,
        "size": 128,
        "similarity": 0.5,
        "elapsed": float(generation),
        "generations_per_second": 1.0,
        "island_genes": (),
        "genes": np.full((1, 9), generation, np.float32),
        "finished": False,
        "error": None,
    }
    return Update(**values | changes)


def test_samples_run_to_a_finished_picture_and_export(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    assert session.target.name == "landscape.svg" and len(session.blocks) == 5
    assert session.can_start and not session.can_stop and not session.can_export

    session.start()
    assert session.phase is Phase.PREPARING and not session.can_start
    wait(session, ready(session))
    assert session.finished and session.message.startswith("Finished after 0:")
    assert session.best_picture.size == session.target_picture.size == (90, 60)
    with Image.open(session.best_picture.path) as picture:
        assert picture.size == (180, 120)  # Retina

    session.export(tmp_path / "picture.png", 300)
    assert session.phase is Phase.SAVING and not session.can_start
    wait(session, ready(session))
    assert session.message == "Saved picture.png" and not session.failed
    with Image.open(tmp_path / "picture.png") as picture:
        assert picture.size == (300, 200)


def test_pictures_skip_to_the_newest_update(open_session: Callable[..., Session]) -> None:
    session = open_session()
    drawn, may_draw = [], threading.Event()

    def render(population: np.ndarray, width: int, height: int) -> np.ndarray:
        drawn.append(int(population[0, 0, 0]))
        assert may_draw.wait(10)
        return np.zeros((1, height, width, 3), np.float32)

    renderer = SimpleNamespace(render=render, target=np.empty((400, 640, 3)))
    session._next = Setup(session.settings, session.target, session.blocks, renderer)
    nothing = lambda: None  # noqa: E731
    session._run = SimpleNamespace(updates=queue.Queue(), history=(), stop=nothing, wait=nothing)
    session.phase = Phase.PREPARING
    session._run.updates.put(update(0))
    session.poll()
    assert session.phase is Phase.PREPARING  # nothing has evolved yet
    for generation in range(1, 6):
        session._run.updates.put(update(generation))
        if generation != 2:  # this one waits for the next
            session.poll()
    assert session.phase is Phase.RUNNING and session.update.generation == 5
    assert session.message == "Evolving, step 1 of 3"
    may_draw.set()
    wait(session, lambda: len(drawn) == 2 and not session._jobs)
    assert drawn == [0, 5]

    # Late in a run, updates that are close together are not worth a new picture.
    session._run.updates.put(update(6, elapsed=5.01))
    session.poll()
    assert not session._jobs
    session._run.updates.put(update(6, elapsed=5.01, finished=True))
    wait(session, ready(session))
    assert drawn == [0, 5, 6] and session.message == "Stopped after 0:05"


def test_looking_back_shows_the_nearest_moment_while_the_run_goes_on(
    open_session: Callable[..., Session],
) -> None:
    session = open_session(ENDLESS)
    session.look_at(5)
    assert session.moment is None  # there is no history yet
    session.start()
    wait(session, lambda: len(session.history) > 3 and session.best_picture)
    first, second, third = session.history[:3]
    middle = (first.generation + second.generation) / 2
    session.look_at(middle - 1)
    assert session.moment is first
    session.look_at(middle + 1)
    assert session.moment is second and session.shown is second
    session.look_at_neighbor(1)
    assert session.moment is third
    session.look_at_neighbor(-1)
    session.look_at_neighbor(-1)
    session.look_at_neighbor(-1)  # there is nothing before the first
    assert session.moment is first

    wait(session, lambda: session.best_picture.path.suffix == ".ppm")  # quick at first
    with Image.open(session.best_picture.path) as picture:
        assert picture.size == session.best_picture.size
    wait(session, lambda: session.best_picture.path.suffix == ".jpg")
    assert session._drawn_genes is first.genes
    generation = session.update.generation
    wait(session, lambda: session.update.generation > generation)
    assert session.phase is Phase.RUNNING and session.moment is first

    session.look_at(session.update.generation)
    assert session.moment is None
    session.look_at(0)
    session.look_at_newest()
    assert session.shown is session.update
    wait(session, lambda: session._drawn_genes is session.update.genes)


def test_export_saves_the_moment_that_is_shown(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session(ENDLESS)
    session.start()
    wait(session, lambda: len(session.history) > 2)
    session.stop()
    wait(session, ready(session))
    moment = session.history[0]
    session.look_at(moment.generation)
    session.export(tmp_path / "picture.png", 90)
    wait(session, ready(session))
    assert session.message == f"Saved generation {moment.generation:,} as picture.png"
    with Image.open(tmp_path / "picture.png") as picture:
        expected = session._shown.renderer.render(moment.genes[np.newaxis], 90, 60)[0]
        assert np.array_equal(np.asarray(picture), (expected * 255).round())

    session.start()
    wait(session, lambda: session.phase is Phase.RUNNING)
    assert session.moment is None  # a new run is shown live


def test_previews_show_as_many_islands_as_fit_and_the_best(
    open_session: Callable[..., Session],
) -> None:
    session = open_session()
    session.preview_room = (100, 20)
    assert session.preview_size == (30, 20) and session.preview_count == 1
    session.preview_room = (120, 20)
    assert session.preview_count == 2
    session.start()
    wait(session, ready(session))
    best = [genes is session.update.genes for genes in session.update.island_genes].index(True)
    wait(session, lambda: session.previews and session._previewed is session.update)
    wait(session, ready(session))
    assert session.previews.best == best
    assert session.previews.islands == ([0, 1] if best < 2 else [0, best])
    with Image.open(session.previews.picture.path) as picture:
        assert picture.size == (188, 40)  # 30 + 34 + 30 points on Retina
        for left, island in zip((0, 128), session.previews.islands):
            expected = session._shown.renderer.render(
                session.update.island_genes[island][np.newaxis], 60, 40
            )[0]
            shown = np.asarray(picture)[:, left : left + 60] / 255
            assert np.abs(shown - expected).mean() < 0.02

    session.preview_room = (0, 20)
    assert session.preview_count == 0


def test_steps_begin_where_the_resolution_changes(open_session: Callable[..., Session]) -> None:
    session = open_session()
    genes = np.zeros((1, 9), np.float32)
    session._shown = SimpleNamespace(
        renderer=SimpleNamespace(target=np.empty((400, 640, 3))), settings=SETTINGS
    )
    session.history = tuple(
        HistoryPoint(generation, size, 0.5, genes)
        for generation, size in ((0, 128), (10, 128), (20, 320), (30, 640), (40, 640))
    )
    assert {step: (point.generation, point.size) for step, point in session.steps.items()} == {
        1: (0, 128),
        2: (20, 320),
        3: (30, 640),
    }
    session._shown.renderer.target = np.empty((64, 96, 3))
    assert session.steps == {}  # a small run has only one step


def test_only_one_run_at_a_time_with_its_own_images(open_session: Callable[..., Session]) -> None:
    session = open_session(ENDLESS)
    session.start()
    session.start()
    wait(session, lambda: session.phase is Phase.RUNNING)
    assert sum(thread.name == "progress" for thread in threading.enumerate()) == 1
    session.choose_target(SAMPLES / "blocks" / "circle.svg")
    session.remove_all_blocks()
    session.export(Path("unused.png"), 100)
    assert session.phase is Phase.RUNNING


def test_stop_keeps_the_best_until_another_target(open_session: Callable[..., Session]) -> None:
    session = open_session(ENDLESS)
    session.start()
    wait(session, lambda: session.phase is Phase.RUNNING)
    started = time.perf_counter()
    session.stop()
    session.stop()
    assert time.perf_counter() - started < 0.1  # the window must not wait
    wait(session, ready(session))
    assert session.best_picture and session.can_export and not session.finished
    assert session.message.startswith("Stopped after")

    session.choose_target(SAMPLES / "blocks" / "circle.svg")
    wait(session, ready(session))
    assert session.target.name == "circle.svg" and session.target_picture.size == (90, 90)
    assert session.best_picture is None and not session.can_export


def test_stop_before_the_run_has_begun(open_session: Callable[..., Session]) -> None:
    session = open_session(ENDLESS)
    session.start()
    session.stop()
    wait(session, ready(session))
    assert session.message == "Stopped before the first picture" and session.can_start


@pytest.mark.parametrize("cause", ["stop at once", "stop while preparing", "error"])
def test_a_start_without_a_picture_keeps_the_earlier_one(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    session = open_session()
    session.start()
    wait(session, ready(session))
    picture, genes = session.best_picture, session.update.genes

    entered, leave = threading.Event(), threading.Event()

    def fail(island: Island, *_: object) -> None:
        entered.set()
        leave.wait(10)
        raise MemoryError

    monkeypatch.setattr(islands.Island, "__init__", fail)
    session.start()
    if cause == "stop while preparing":
        wait(session, entered.is_set)
    if cause != "error":
        session.stop()
    leave.set()
    wait(session, ready(session))
    assert session.can_export and session.finished
    assert session.best_picture is picture and session.update.genes is genes


def test_the_shown_target_evolves_even_if_its_file_changes(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    target = tmp_path / "target.png"
    Image.new("RGB", (30, 20), "red").save(target)
    session.choose_target(target)
    wait(session, ready(session))
    Image.new("RGB", (20, 40), "blue").save(target)
    session.start()
    wait(session, ready(session))
    assert session._shown.renderer.target.shape == (20, 30, 3)
    assert session._shown.renderer.background.tolist() == [1, 0, 0]


def test_a_picture_that_cannot_be_drawn_stops_nothing(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    session = open_session(ENDLESS)
    tries = []

    def fail(picture: np.ndarray, size: tuple[int, int]) -> None:
        tries.append(size)
        raise OSError("No space left on device")

    monkeypatch.setattr(session, "_save", fail)
    session.view = (60, 60)
    wait(session, lambda: session.failed)
    session.start()
    wait(session, lambda: session.phase is Phase.RUNNING and session.failed)
    generation = session.update.generation
    wait(session, lambda: session.update.generation > generation)
    assert session.phase is Phase.RUNNING and "No space left" in session.message
    for _ in range(100):
        session.poll()
        time.sleep(0.005)
    assert tries == [(60, 40)] * 2  # once more for the new run


def slow_svg(folder: Path) -> Path:
    """Return a drawing that takes resvg several seconds."""
    path = folder / "slow.svg"
    shape = '<path d="M100 100 L900 200 L500 900Z" opacity="0.5"/>'
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000">{shape * 600}</svg>'
    )
    return path


def children() -> str:
    """Return the processes that this one has started and that still exist."""
    return subprocess.run(
        ["pgrep", "-P", str(os.getpid())], capture_output=True, text=True, check=False
    ).stdout


def test_a_slow_drawing_blocks_nothing_and_can_be_stopped(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    slow = slow_svg(tmp_path)
    session.choose_target(slow)
    longest, last = 0.0, time.perf_counter()
    ends = last + 1
    while last < ends:
        session.poll()
        time.sleep(0.005)
        now = time.perf_counter()
        longest, last = max(longest, now - last), now
    assert longest < 0.5
    assert session.phase is Phase.LOADING and children()

    session.stop()
    wait(session, ready(session))
    assert time.perf_counter() - last < 0.5 and not children()
    assert session.message == "Stopped" and session.target.name == "landscape.svg"
    assert session.can_start

    session.add_blocks([slow])
    time.sleep(0.2)
    started = time.perf_counter()
    session.close()
    assert time.perf_counter() - started < 0.5 and not children()


def test_a_resumed_run_exports_the_shown_moment_as_an_svg_without_its_files(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session(ENDLESS)
    block = tmp_path / "own.SVG"
    block.write_bytes((SAMPLES / "blocks" / "circle.svg").read_bytes())
    session.add_blocks([block])
    wait(session, ready(session))
    assert not session.not_svg and not session.can_export_svg
    session.start()
    wait(session, lambda: len(session.history) > 2)
    session.stop()
    wait(session, ready(session))
    session.close()
    block.unlink()

    session = open_session()
    session.resume_last()
    wait(session, lambda: session.phase is Phase.RUNNING)
    assert not session.can_export_svg
    session.stop()
    wait(session, ready(session))
    moment = session.history[0]
    session.look_at(moment.generation)
    assert session.can_export_svg
    session.export(tmp_path / "picture.svg", 4096)
    assert session.phase is Phase.SAVING
    wait(session, ready(session))
    assert session.message == (
        f"Saved generation {moment.generation:,} as picture.svg. "
        "Large SVGs open fastest in Chrome."
    )
    # The same file as the command line makes from the saved run, for this moment.
    last = checkpoint.load()
    save_svg(
        last.renderer,
        checkpoint.svg_blocks(last.block_files),
        moment.genes,
        96,
        tmp_path / "expected.svg",
    )
    assert (tmp_path / "picture.svg").read_text() == (tmp_path / "expected.svg").read_text()


def test_the_blocks_of_the_shown_run_decide_about_an_svg(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    photo = tmp_path / "photo.png"
    Image.new("RGB", (8, 8), "red").save(photo)
    session.add_blocks([photo])
    wait(session, ready(session))
    assert session.not_svg == "photo.png"
    session.start()
    wait(session, ready(session))
    session.remove_block(5)
    assert session.can_export and not session.can_export_svg and session.not_svg == "photo.png"
    # Someone can still type such a name for a PNG.
    session.export(tmp_path / "picture.svg", 100)
    wait(session, ready(session))
    assert session.failed and "block photo.png is not an SVG" in session.message
    assert not (tmp_path / "picture.svg").exists()

    session.start()
    wait(session, ready(session))
    assert session.can_export_svg and not session.not_svg


def test_bad_files_are_explained_and_change_nothing(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    bad = tmp_path / "bad.png"
    bad.write_text("not a picture")
    before = session.target, session.blocks
    session.choose_target(bad)
    wait(session, ready(session))
    assert session.failed
    assert session.message == "Cannot read bad.png: it is not a PNG, JPG or SVG image"
    session.add_blocks([tmp_path / "gone.svg"])
    wait(session, ready(session))
    assert session.failed and "gone.svg: No such file" in session.message
    assert (session.target, session.blocks) == before and session.can_start


@pytest.mark.parametrize(
    "name", ["target.png", "picture.jpg", "missing/picture.png", "block.svg", "BLOCK.svg"]
)
def test_export_refuses_a_bad_place(
    open_session: Callable[..., Session], tmp_path: Path, name: str
) -> None:
    session = open_session()
    target = tmp_path / "target.png"
    Image.new("RGB", (30, 20), "red").save(target)
    block = tmp_path / "block.svg"
    block.write_bytes((SAMPLES / "blocks" / "circle.svg").read_bytes())
    originals = target.read_bytes(), block.read_bytes()
    session.choose_target(target)
    wait(session, ready(session))
    session.add_blocks([block])
    wait(session, ready(session))
    session.start()
    wait(session, ready(session))
    session.export(tmp_path / name, 100)
    wait(session, ready(session))
    assert session.failed and session.can_export
    assert (target.read_bytes(), block.read_bytes()) == originals
    assert not (tmp_path / "picture.jpg").exists()


def test_an_error_in_a_run_is_shown_and_keeps_the_best(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(island: Island, generations: int) -> None:
        raise MemoryError

    monkeypatch.setattr(islands.Island, "evolve", fail)
    session = open_session()
    session.start()
    wait(session, ready(session))
    assert session.failed and "MemoryError" in session.message
    assert session.can_start and session.can_export


@pytest.mark.parametrize("phase", [Phase.LOADING, Phase.PREPARING, Phase.RUNNING, Phase.STOPPING])
def test_closing_ends_everything(phase: Phase) -> None:
    session = Session(ENDLESS)
    if phase is not Phase.LOADING:
        wait(session, ready(session))
        session.start()
    if phase in (Phase.RUNNING, Phase.STOPPING):
        wait(session, lambda: session.phase is Phase.RUNNING)
    if phase is Phase.STOPPING:
        session.stop()
    assert session.phase is phase
    session.close()
    assert not Path(session._folder.name).exists()


def test_window_closes_during_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ui, "Session", lambda: Session(ENDLESS))
    try:
        window = ui.Window()
    except tk.TclError as error:
        pytest.skip(f"No display: {error}")
    window.root.withdraw()

    def step() -> None:
        if window.session.phase is Phase.RUNNING and window.session.best_picture:
            window.close()
            return
        window.start.invoke()  # does nothing while it is disabled
        window.root.after(20, step)

    window.root.after(0, step)
    window.run()


def test_labels_follow_the_line_of_their_step() -> None:
    assert place_labels([10, 460, 670], [90, 90, 90], 800) == [14, 464, 674]
    # A label that would reach the next line or the edge is left out.
    assert place_labels([10, 30, 50], [42, 42, 42], 100) == [None, None, 54]
    assert place_labels([10, 185, 270], [42, 42, 42], 283) == [14, 189, None]


def test_line_keeps_the_end_of_a_plateau_before_a_jump() -> None:
    plateau = [(0, 90), (1, 90), (2, 90), (3, 60), (4, 60), (5, 60)]
    assert bends(plateau) == [(0, 90), (2, 90), (3, 60), (5, 60)]
    slow_rise = [(0, 90), (1, 90), (2, 89), (3, 89), (4, 88), (5, 88)]
    assert bends(slow_rise) == [(0, 90), (2, 89), (4, 88), (5, 88)]
    assert bends([]) == [] and bends([(0, 1)]) == [(0, 1)]


def test_a_long_list_of_blocks_shows_and_changes_the_right_ones() -> None:
    try:
        window = ui.Window()
    except tk.TclError as error:
        pytest.skip(f"No display: {error}")
    session, blocks = window.session, window.blocks.list
    wait(session, ready(session))
    session.blocks = tuple(
        block._replace(path=Path(f"{number}.svg"))
        for number, block in enumerate(40 * session.blocks)
    )
    window._refresh()
    window.root.update()
    window.root.withdraw()
    assert len(blocks._rows) < 30
    blocks.scroll_to(10**6)
    last = max(blocks._rows, key=lambda row: row._number)
    assert last._number == 199 and last._name["text"] == "199"
    last._recoloring.invoke()
    assert not session.blocks[199].recolorable and session.recoloring is None
    assert window.blocks.recoloring.instate(["alternate"])
    last._remove.invoke()
    placed = {row._name["text"] for row in blocks._rows if row.winfo_manager()}
    assert len(session.blocks) == 199 and "198" in placed and "199" not in placed
    assert session.recoloring is True
    window.blocks.recoloring.invoke()
    assert session.recoloring is False
    name = "a-very-long-name-from-the-internet"
    short = ui.shorten(name, 100)
    assert short.startswith("a-ve") and short.endswith("net") and "…" in short
    assert ui.shorten("short", 100) == "short"
    window.close()


@pytest.fixture
def root() -> Iterator[tk.Tk]:
    """Return a hidden Tk window, or skip the test without a display."""
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"No display: {error}")
    root.withdraw()
    yield root
    root.destroy()


def test_chart_of_unusual_runs(root: tk.Tk) -> None:
    chart = ui.Chart(root)
    genes = np.zeros((1, 9), np.float32)
    for similarities in ((), (0.0,), (1.0, 1.0)):  # a plain target is matched at once
        history = tuple(HistoryPoint(16 + n, 128, s, genes) for n, s in enumerate(similarities))
        chart.show(history, {1: history[0]} if history else {}, None, 400)
        assert all(0 <= x <= 410 for item in chart.find_all() for x in chart.coords(item)[::2])


@pytest.mark.parametrize("width", [290, 325, 727, 1100])
@pytest.mark.parametrize("newest", [900, 28_500, 160_000, 599_999, 12_345_678])
def test_chart_labels_never_overlap(
    root: tk.Tk, monkeypatch: pytest.MonkeyPatch, width: int, newest: int
) -> None:
    chart = ui.Chart(root)
    # A hidden chart has no size. In the window it also spans the column of the button above.
    monkeypatch.setattr(chart, "winfo_width", lambda: width + 140)
    genes = np.zeros((1, 9), np.float32)
    points = [
        HistoryPoint(int(share * newest), size, 0.5, genes)
        for share, size in ((0, 128), (0.64, 320), (0.95, 640), (1, 640))
    ]
    chart.show(tuple(points), dict(enumerate(points[:3], 1)), None, width)
    texts = [item for item in chart.find_all() if chart.type(item) == "text"]
    steps = [text for item in texts if (text := chart.itemcget(item, "text")).startswith("Step")]
    assert len(steps) == 3 and all(text.endswith(" px") for text in steps) == (width > 400)
    lines = [chart.coords(item) for item in chart.find_all() if chart.type(item) == "line"]
    starts = [ui.PLOT_INSET, *(line[0] for line in lines if line[0] == line[2])]
    labels = [chart.bbox(i)[0] for i in texts if chart.itemcget(i, "text").startswith("Step")]
    assert all(start <= label <= start + 6 for start, label in zip(starts, labels, strict=True))
    for index, item in enumerate(texts):
        left, top, right, bottom = chart.bbox(item)
        for other in texts[index + 1 :]:
            other_left, other_top, other_right, other_bottom = chart.bbox(other)
            assert (
                right <= other_left
                or other_right <= left
                or bottom <= other_top + 2
                or other_bottom <= top + 2
            ), (chart.itemcget(item, "text"), chart.itemcget(other, "text"))


def test_a_low_window_draws_no_hidden_previews() -> None:
    try:
        window = ui.Window()
    except tk.TclError as error:
        pytest.skip(f"No display: {error}")
    window.root.withdraw()
    window.root.update_idletasks()
    window._make_room(ui.PREVIEWS_FROM)
    assert window.session.preview_room[1] == ui.PREVIEW_HEIGHT
    window._make_room(ui.PREVIEWS_FROM - 1)
    assert window.session.preview_room == (0, 0) and window.session.preview_count == 0
    window._make_room(ui.PREVIEWS_FROM)
    assert window.session.preview_room[1] == ui.PREVIEW_HEIGHT
    window.close()


def test_an_old_tk_is_explained(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tk, "TkVersion", 8.6)
    assert main([]) == 1
    assert "needs Tk 9, but this Python has Tk 8.6" in caplog.text


def test_no_arguments_open_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    opened = []
    monkeypatch.setattr(ui, "Window", lambda: SimpleNamespace(run=lambda: opened.append(True)))
    assert main([]) == 0
    assert opened


def buttons(session: Session) -> set[str]:
    """Return what can be done now."""
    return {
        name
        for name in (
            "can_edit",
            "can_start",
            "can_pause",
            "can_resume",
            "can_resume_last",
            "can_stop",
            "can_export",
        )
        if getattr(session, name)
    }


def test_buttons_in_every_phase_of_a_run_that_is_paused_and_resumed_later(
    open_session: Callable[..., Session],
) -> None:
    session = Session(ENDLESS)
    assert session.phase is Phase.LOADING and buttons(session) == {"can_stop"}
    session.close()

    session = open_session(ENDLESS)
    wait(session, ready(session))
    assert buttons(session) == {"can_edit", "can_start"}
    session.start()
    assert session.phase is Phase.PREPARING and buttons(session) == {"can_stop"}
    wait(session, lambda: session.phase is Phase.RUNNING)
    assert buttons(session) == {"can_pause", "can_stop"}
    session.pause()
    assert buttons(session) == {"can_resume", "can_stop"} and session.message == "Paused"

    time.sleep(1)  # the last update of what the islands were doing
    session.poll()
    generation = session.update.generation
    time.sleep(0.7)
    session.poll()
    assert session.update.generation == generation
    session.resume()
    assert buttons(session) == {"can_pause", "can_stop"} and session.message == "Evolving"
    wait(session, lambda: session.update.generation > generation)

    session.pause()
    session.stop()
    assert session.phase is Phase.STOPPING and not buttons(session)
    wait(session, ready(session))
    stopped = {"can_edit", "can_start", "can_export", "can_resume_last"}
    assert buttons(session) == stopped
    assert session.saved.generation == session.update.generation
    generation, picture = session.update.generation, session.best_picture
    session.resume_last()
    assert session.phase is Phase.LOADING and buttons(session) == {"can_stop"}
    wait(session, lambda: session.phase is Phase.PREPARING)
    # It is the same run, so its picture stays.
    assert session.best_picture is picture and not session.is_previous
    wait(session, lambda: session.phase is Phase.RUNNING)
    assert session.update.generation >= generation
    session.stop()
    wait(session, ready(session))
    assert buttons(session) == stopped and not session.loses_changes


def test_a_double_click_presses_one_button(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    session = open_session(ENDLESS)
    monkeypatch.setattr("image_regeneration.session.DOUBLE_CLICK", 2)

    def becomes_possible(name: str) -> None:
        """Check that a button works later, and that the window hears of it."""
        assert not getattr(session, name)
        heard = False
        while not getattr(session, name):
            heard = session.poll()
            time.sleep(0.005)
        assert heard or session.poll()

    session.start()
    wait(session, lambda: session.phase is Phase.RUNNING)
    session.pause()
    assert session.phase is Phase.RUNNING
    becomes_possible("can_pause")
    session.stop()
    wait(session, ready(session))
    session.resume_last()
    assert session.phase is Phase.READY
    becomes_possible("can_resume_last")
    session.resume_last()
    session.stop()
    assert session.phase is Phase.LOADING
    becomes_possible("can_stop")
    session.stop()


def test_a_saved_run_comes_back_with_its_images_settings_and_switches(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    target, block = tmp_path / "target.png", tmp_path / "block.png"
    Image.new("RGB", (300, 200), "teal").save(target)
    Image.new("RGB", (8, 8), "red").save(block)
    session.choose_target(target)
    wait(session, ready(session))
    session.add_blocks([block])
    wait(session, ready(session))
    session.allow_recoloring(False, 5)
    session.set_entry("seed", "7")
    session.start()
    wait(session, ready(session))
    genes = session.update.genes
    assert session.finished and not session.can_resume_last  # there is nothing left of it
    session.set_entry("seed", "8")
    assert session.is_previous and session.can_resume_last
    session.close()
    target.unlink()
    block.unlink()

    session = open_session()
    assert session.saved == ("target.png", 2000, 2000, pytest.approx(session.saved.elapsed))
    session.set_entry("islands", "nonsense")
    session.resume_last()
    wait(session, ready(session))
    assert session.target == target and session.target_picture.size == (90, 60)
    assert [block.recolorable for block in session.blocks] == [True] * 5 + [False]
    assert session.settings.seed == 7 and session.entries["seed"] == "7"
    assert session.entries["islands"] == "3" and not session.problems
    assert session.finished and np.array_equal(session.update.genes, genes)
    assert not session.is_previous

    # Its images can start a new run without their files.
    session.allow_recoloring(True, 5)
    session.start()
    wait(session, ready(session))
    assert session.finished and not session.failed


def test_a_resumed_target_is_as_sharp_as_its_file(open_session: Callable[..., Session]) -> None:
    session = open_session()
    sharp = session._target.picture
    session.start()
    wait(session, ready(session))
    session.remove_block(0)
    session.choose_target(SAMPLES / "blocks" / "circle.svg")
    wait(session, ready(session))
    session.resume_last()
    wait(session, ready(session))
    assert np.array_equal(session._target.picture, sharp) and len(session.blocks) == 5


def test_resuming_a_run_that_is_gone_or_stopped_while_opening(
    open_session: Callable[..., Session], data_folder: Path
) -> None:
    session = open_session()
    session.start()
    wait(session, ready(session))
    session.remove_block(0)
    session.resume_last()
    session.stop()
    wait(session, ready(session))
    assert session.message == "Stopped" and len(session.blocks) == 4

    (data_folder / "last-run.npz").unlink()
    session.resume_last()
    wait(session, ready(session))
    assert session.failed and session.message == "There is no earlier run to resume."
    assert len(session.blocks) == 4 and session.can_start and session.can_export


def test_a_stopped_run_ends_with_the_picture_of_an_uninterrupted_one(
    open_session: Callable[..., Session],
) -> None:
    session = open_session(Settings(block_count=80, resolution=96, islands=3, generations=30_000))
    session.allow_recoloring(False, 1)
    session.start()
    wait(session, ready(session))
    whole = session.update
    session.start()
    wait(session, lambda: session.phase is Phase.RUNNING)
    session.stop()
    wait(session, ready(session))
    assert not session.finished
    session.resume_last()
    wait(session, ready(session))
    assert session.finished and np.array_equal(session.update.island_genes, whole.island_genes)


def test_a_high_resolution_uses_all_pixels_of_the_target(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    photo = tmp_path / "photo.jpg"
    Image.effect_noise((3000, 60), 80).save(photo)
    few = Settings(block_count=5, islands=1, population=1, generations=1)
    session = open_session(few)
    at_default = session.notice
    session.set_entry("resolution", "4096")
    assert session.notice != at_default and not session.resolution_note
    session.start()
    wait(session, ready(session))
    assert session._shown.renderer.target.shape[1] == 4096  # a drawing has no limit

    session.choose_target(photo)
    wait(session, ready(session))
    assert session.resolution_note.startswith("The target has only 3,000 px")
    photo.unlink()
    session.start()
    wait(session, ready(session))
    assert session._shown.renderer.target.shape == (60, 3000, 3)
    session.set_entry("resolution", "3000")
    assert not session.resolution_note


@pytest.mark.parametrize("name", ["landscape.svg", "photo.jpg"])
def test_a_run_of_the_command_line_keeps_every_detail_of_its_target(
    open_session: Callable[..., Session], tmp_path: Path, name: str
) -> None:
    target = tmp_path / name
    if name == "photo.jpg":
        Image.effect_noise((3000, 60), 80).save(target)
    else:
        target.write_bytes((SAMPLES / name).read_bytes())
    blocks = [str(block) for block in sorted((SAMPLES / "blocks").glob("*.svg"))]
    options = "--generations 1 --block-count 5 --resolution 64 --islands 1 --population 1".split()
    assert main([str(target), *blocks, "-o", str(tmp_path / "a.png"), *options]) == 0
    target.unlink()

    session = open_session()
    session.resume_last()
    wait(session, ready(session))
    assert session.finished and session._shown.renderer.target.shape[1] == 64
    session.set_entry("resolution", "2500")
    session.start()
    wait(session, ready(session))
    assert session._shown.renderer.target.shape[1] == 2500


@pytest.mark.parametrize("trouble", ["stop", "broken samples"])
def test_the_saved_run_is_known_without_the_samples(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch, trouble: str
) -> None:
    session = open_session()
    session.start()
    wait(session, ready(session))
    session.close()

    if trouble == "stop":
        session = Session(SETTINGS)
        session.stop()
    else:
        monkeypatch.setattr("image_regeneration.session.SAMPLES", Path("missing"))
        session = Session(SETTINGS)
    try:
        wait(session, ready(session))
        assert session.target is None and session.saved.target == "landscape.svg"
        session.resume_last()
        wait(session, ready(session))
        assert session.finished
    finally:
        session.close()


def test_opening_the_saved_run_asks_only_when_changes_would_be_lost(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    session.start()
    wait(session, ready(session))
    assert not session.loses_changes
    session.set_entry("seed", "8")
    assert session.loses_changes
    session.set_entry("seed", "0")
    assert not session.loses_changes
    session.set_entry("seed", "")
    assert session.loses_changes
    session.resume_last()
    wait(session, ready(session))
    assert not session.loses_changes
    session.remove_block(0)
    assert session.loses_changes
    session.start()  # saves the change
    wait(session, ready(session))
    assert not session.loses_changes
    session.close()

    session = open_session()
    assert session.can_resume_last and not session.loses_changes  # nothing but the samples
    session.choose_target(SAMPLES / "blocks" / "circle.svg")
    wait(session, ready(session))
    assert session.loses_changes


def test_a_saved_run_that_cannot_be_read_is_mentioned_once(
    open_session: Callable[..., Session], data_folder: Path
) -> None:
    data_folder.mkdir()
    (data_folder / "last-run.npz").write_bytes(b"damaged")
    session = open_session()
    assert session.failed and "its file is damaged" in session.message
    assert session.can_start and not session.can_resume_last
    session.set_entry("seed", "1")
    assert not session.failed and session.message == ""


def test_old_errors_go_away_with_the_next_change(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    session.start()
    wait(session, ready(session))
    outcome = session.message
    bad = tmp_path / "bad.png"
    bad.write_text("not a picture")
    for change in (
        lambda: session.set_entry("seed", "1"),
        lambda: session.allow_recoloring(False, 0),
        lambda: session.remove_block(0),
        lambda: session.restore_defaults(),
    ):
        session.add_blocks([bad])
        wait(session, ready(session))
        assert session.failed
        assert session.message == "Cannot read bad.png: it is not a PNG, JPG or SVG image"
        change()
        assert not session.failed and session.message == outcome


def test_only_a_long_run_needs_a_warning_before_it_is_replaced(
    open_session: Callable[..., Session],
) -> None:
    session = open_session()
    assert not session.loses_long_run
    session.saved = checkpoint.Summary("target.png", 100, 2000, 60)
    assert not session.loses_long_run
    session.saved = checkpoint.Summary("target.png", 100, 2000, 3600)
    assert session.loses_long_run


def test_a_run_that_cannot_be_saved_goes_on_and_says_so(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(checkpoint, "save", fail)
    monkeypatch.setattr(islands, "SAVE_SECONDS", 0.05)
    session = open_session(ENDLESS)
    session.start()
    wait(session, lambda: session.failed)
    assert session.phase is Phase.RUNNING and "No space left" in session.message
    session.stop()
    wait(session, ready(session))
    assert session.message.startswith("Stopped after") and "No space left" in session.message
    assert session.failed and session.can_export and not session.can_resume_last


def test_a_save_that_works_again_ends_the_warning(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    save, full = checkpoint.save, threading.Event()
    full.set()

    def save_if_there_is_space(*parts: object) -> None:
        if full.is_set():
            raise OSError("No space left on device")
        save(*parts)

    monkeypatch.setattr(checkpoint, "save", save_if_there_is_space)
    monkeypatch.setattr(islands, "SAVE_SECONDS", 0.05)
    session = open_session(ENDLESS)
    session.start()
    wait(session, lambda: session.failed)
    full.clear()
    wait(session, lambda: not session.failed)
    assert session.phase is Phase.RUNNING and session.message == "Evolving"


def test_invalid_settings_are_marked_and_block_the_start(
    open_session: Callable[..., Session],
) -> None:
    session = open_session(Settings())
    for name, text, problem in (
        ("generations", "", "Enter a whole number, such as 160,000"),
        ("generations", "many", "Enter a whole number, such as 160,000"),
        ("generations", "1.5", "Enter a whole number, such as 160,000"),
        ("generations", "1,60", "Enter a whole number, such as 160,000"),
        ("generations", "0", "Must be from 1 to 1,000,000,000"),
        ("islands", "-1", "Must be from 1 to 100"),
        ("max_block_fraction", "120", "Must be above 0% and at most 100%"),
        ("max_block_fraction", "nan", "Must be above 0% and at most 100%"),
        ("min_block_px", "80", "Must be from 1 px to the largest block size (76.8 px)"),
        ("min_block_px", "1,000", "Must be from 1 px to the largest block size (76.8 px)"),
        ("mutated_genes", "2001", "Must be from 1 to the block count (2,000)"),
        ("seed", "-5", "Must be 0 or more"),
    ):
        session.set_entry(name, text)
        assert session.problems == {name: problem}
        assert not session.can_start and session.is_warning
        assert session.notice == f"Correct “{LABELS[name]}” to start"
        session.start()
        assert session.phase is Phase.READY
        session.restore_defaults()
        assert not session.problems and session.can_start and not session.is_warning

    # A value that makes others impossible is the only one to correct.
    session.set_entry("resolution", "5")
    session.set_entry("block_count", "0")
    assert set(session.problems) == {"resolution", "block_count"}
    assert session.notice == "Correct the 2 marked settings to start"


def test_settings_are_read_as_people_write_them(open_session: Callable[..., Session]) -> None:
    session = open_session(Settings())
    assert session.entries["generations"] == "160,000"
    assert session.entries["max_block_fraction"] == "12" and session.entries["min_block_px"] == "3"
    assert session.changed_settings == 0
    session.set_entry("generations", " 1,234,567 ")
    session.set_entry("resolution", "800 px")
    session.set_entry("max_block_fraction", "7,5%")
    session.set_entry("min_block_px", "2.5")
    session.set_entry("block_count", "3000")
    session.tidy_entry("block_count")
    session.start_with_target_colors(False)
    assert session.entries["block_count"] == "3,000"
    assert session.settings == Settings(
        generations=1_234_567,
        resolution=800,
        max_block_fraction=0.075,
        min_block_px=2.5,
        block_count=3000,
        colors_from_target=False,
    )
    assert session.changed_settings == 6
    session.restore_defaults()
    assert session.settings == Settings() and session.changed_settings == 0


def test_the_memory_estimate_warns_and_refuses(
    open_session: Callable[..., Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory, "total_memory", lambda: 32 * 2**30)
    monkeypatch.setattr(memory, "available_memory", lambda: 20 * 2**30)
    session = open_session(Settings())
    assert session.notice.startswith("Needs about ") and not session.is_warning
    session.set_entry("resolution", "2048")
    session.set_entry("population", "90")
    assert "more than half of this Mac" in session.notice and session.is_warning
    assert session.can_start
    session.set_entry("population", "200")
    assert "too much for a Mac with 32.0 GB" in session.notice and not session.can_start


def test_one_switch_for_all_blocks(open_session: Callable[..., Session]) -> None:
    session = open_session()
    assert session.recoloring is True
    session.allow_recoloring(False, 2)
    assert session.recoloring is None
    assert [block.recolorable for block in session.blocks] == [True, True, False, True, True]
    session.allow_recoloring(True)
    assert session.recoloring is True
    session.allow_recoloring(False)
    assert session.recoloring is False
    session.start()
    wait(session, ready(session))
    assert np.count_nonzero(session._shown.renderer.blocks.own_colors) == 5


def test_blocks_are_added_and_removed(
    open_session: Callable[..., Session], tmp_path: Path
) -> None:
    session = open_session()
    first, second, *others = session.blocks
    session.remove_block(0)
    assert session.blocks == (second, *others)
    session.remove_all_blocks()
    assert not session.can_start and session.is_warning
    assert session.notice == "Add at least one block to start"

    red, bad, gone = tmp_path / "red.png", tmp_path / "bad.png", tmp_path / "gone.svg"
    Image.new("RGB", (40, 20), "red").save(red)
    bad.write_text("not a picture")
    session.add_blocks([first.path, bad, red, gone, red])
    wait(session, ready(session))
    assert [block.path for block in session.blocks] == [first.path, red]
    assert session.failed and session.can_start
    assert session.message == (
        "Added 2 blocks. Cannot read bad.png: it is not a PNG, JPG or SVG image, "
        "and 1 more failed"
    )
    session.add_blocks([red])
    assert session.phase is Phase.READY and len(session.blocks) == 2

    block = session.blocks[1]
    assert block.recolorable
    colors = []
    for picture in (block.original, block.grey, block.unused):
        with Image.open(picture.path) as image:
            assert image.size == (72, 72)
            colors.append(image.getpixel((20, 30)))
    assert np.allclose(colors[0], (255, 0, 0), atol=6)
    assert np.allclose(colors[1], (255, 255, 255), atol=6)  # its lightest area becomes white
    assert max(colors[2]) < 200


def test_a_picture_is_not_shown_as_that_of_other_settings_or_blocks(
    open_session: Callable[..., Session],
) -> None:
    session = open_session()
    session.start()
    wait(session, ready(session))
    assert not session.is_previous and session.finished
    for change, undo in (
        (
            lambda: session.set_entry("generations", "9"),
            lambda: session.set_entry("generations", "2000"),
        ),
        (
            lambda: session.set_entry("islands", "x"),
            lambda: session.set_entry("islands", "3"),
        ),
        (
            lambda: session.allow_recoloring(False, 0),
            lambda: session.allow_recoloring(True, 0),
        ),
    ):
        change()
        assert session.is_previous and session.finished
        assert session.run_settings.generations == 2000 and session.run_settings.islands == 3
        undo()
        assert not session.is_previous

    session.start()
    assert session.is_previous  # until the first picture of the new run
    wait(session, lambda: not session.is_previous)
    assert session.update is not None


def test_formatting() -> None:
    assert [clock(seconds) for seconds in (0, 59.9, 65)] == ["0:00", "0:59", "1:05"]
    assert clock(3665) == "1:01:05"
    assert fit(300, 200, 100, 100) == (100, 67)
    assert fit(200, 300, 100, 60) == (40, 60)
    assert fit(5000, 1, 100, 100) == (100, 1)
    assert fit(300, 200, 100, -5) == (0, 0)
    assert ticks(3) == [0, 1, 2, 3]
    assert ticks(160_000) == [0, 50_000, 100_000, 150_000]
    assert ticks(9999) == [0, 2000, 4000, 6000, 8000]
    assert ticks(28_500, 4) == [0, 10_000, 20_000]
    assert ticks(599_999, 1) == [0]
    assert set(readouts(None, 100).values()) == {"–"}
    assert list(readouts(update(12345, similarity=0.98765), 160_000).values()) == [
        "98.8%",
        "12,345 of 160,000",
        "1",
        "3:25:45",
    ]

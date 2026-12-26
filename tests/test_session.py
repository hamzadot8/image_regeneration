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

from image_regeneration import islands, ui
from image_regeneration.__main__ import main
from image_regeneration.config import Settings
from image_regeneration.engine import Island
from image_regeneration.islands import HistoryPoint, Update
from image_regeneration.session import (
    SAMPLES,
    Phase,
    Session,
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

    session._next_renderer = SimpleNamespace(render=render, target=np.empty((400, 640, 3)))
    session._run = SimpleNamespace(updates=queue.Queue(), history=(), stop=lambda: None)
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
        expected = session._renderer.render(moment.genes[np.newaxis], 90, 60)[0]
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
            expected = session._renderer.render(
                session.update.island_genes[island][np.newaxis], 60, 40
            )[0]
            shown = np.asarray(picture)[:, left : left + 60] / 255
            assert np.abs(shown - expected).mean() < 0.02

    session.preview_room = (0, 20)
    assert session.preview_count == 0


def test_steps_begin_where_the_resolution_changes(open_session: Callable[..., Session]) -> None:
    session = open_session()
    genes = np.zeros((1, 9), np.float32)
    session._renderer = SimpleNamespace(target=np.empty((400, 640, 3)))
    session.history = tuple(
        HistoryPoint(generation, size, 0.5, genes)
        for generation, size in ((0, 128), (10, 128), (20, 320), (30, 640), (40, 640))
    )
    assert {step: (point.generation, point.size) for step, point in session.steps.items()} == {
        1: (0, 128),
        2: (20, 320),
        3: (30, 640),
    }
    session._renderer = SimpleNamespace(target=np.empty((64, 96, 3)))
    assert session.steps == {}  # a small run has only one step


def test_only_one_run_at_a_time_with_its_own_images(open_session: Callable[..., Session]) -> None:
    session = open_session(ENDLESS)
    session.start()
    session.start()
    wait(session, lambda: session.phase is Phase.RUNNING)
    assert sum(thread.name == "progress" for thread in threading.enumerate()) == 1
    session.choose_target(SAMPLES / "blocks" / "circle.svg")
    session.choose_blocks([SAMPLES / "blocks" / "circle.svg"])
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
    assert session._renderer.target.shape == (20, 30, 3)
    assert session._renderer.background.tolist() == [1, 0, 0]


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

    session.choose_blocks([slow])
    time.sleep(0.2)
    started = time.perf_counter()
    session.close()
    assert time.perf_counter() - started < 0.5 and not children()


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
    session.choose_blocks([session.blocks[0], tmp_path / "gone.svg"])
    wait(session, ready(session))
    assert session.message == "File not found: gone.svg"
    assert (session.target, session.blocks) == before and session.can_start


@pytest.mark.parametrize("name", ["target.png", "picture.jpg", "missing/picture.png"])
def test_export_refuses_a_bad_place(
    open_session: Callable[..., Session], tmp_path: Path, name: str
) -> None:
    session = open_session()
    target = tmp_path / "target.png"
    Image.new("RGB", (30, 20), "red").save(target)
    original = target.read_bytes()
    session.choose_target(target)
    wait(session, ready(session))
    session.start()
    wait(session, ready(session))
    session.export(tmp_path / name, 100)
    wait(session, ready(session))
    assert session.failed and session.can_export
    assert target.read_bytes() == original and not (tmp_path / "picture.jpg").exists()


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

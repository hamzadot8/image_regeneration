"""Tests for the state behind the window: updates, pictures, errors, export and closing."""

import queue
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
from image_regeneration.islands import Update
from image_regeneration.session import SAMPLES, Phase, Session, clock, fit, readouts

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

    session._renderer = SimpleNamespace(render=render)
    session._run = SimpleNamespace(updates=queue.Queue(), stop=lambda: None)
    session.phase = Phase.PREPARING
    session._run.updates.put(update(0))
    session.poll()
    assert session.phase is Phase.PREPARING  # nothing has evolved yet
    for generation in range(1, 6):
        session._run.updates.put(update(generation))
        if generation != 2:  # this one waits for the next
            session.poll()
    assert session.phase is Phase.RUNNING and session.update.generation == 5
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
    assert set(readouts(None, 100).values()) == {"–"}
    assert list(readouts(update(12345, similarity=0.98765), 160_000).values()) == [
        "98.8%",
        "12,345 of 160,000",
        "1",
        "3:25:45",
    ]

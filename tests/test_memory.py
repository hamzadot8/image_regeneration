"""Tests for the memory estimate and its warnings."""

import logging
from dataclasses import replace
from pathlib import Path

import pytest

from image_regeneration import __main__, memory
from image_regeneration.__main__ import main
from image_regeneration.config import InputError, Settings
from image_regeneration.images import load_blocks

SAMPLES = Path(__file__).parent.parent / "samples"
LANDSCAPE = SAMPLES / "landscape.svg"
BLOCKS = sorted((SAMPLES / "blocks").glob("*.svg"))
GB = 2**30


def set_memory(monkeypatch: pytest.MonkeyPatch, total: float, available: float) -> None:
    """Pretend to be on a Mac with this much memory, in GB."""
    monkeypatch.setattr(memory, "total_memory", lambda: int(total * GB))
    monkeypatch.setattr(memory, "available_memory", lambda: int(available * GB))


def test_the_defaults_fit_an_8_gb_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    set_memory(monkeypatch, 8, 1)
    # A square target takes the most memory.
    assert memory.check(Settings(), 2048, 2048, 5) is None
    # Even with almost nothing left they start.
    set_memory(monkeypatch, 8, 0.1)
    assert "only 102 MB is available" in memory.check(Settings(), 2048, 2048, 5)


def test_the_estimate_covers_what_a_run_keeps() -> None:
    settings = Settings()
    needs = memory.estimate(settings, 640, 480, len(BLOCKS))
    individuals = settings.islands * settings.population
    assert needs.pictures > individuals * 640 * 480 * 3 * 4
    assert needs.genes > individuals * settings.block_count * 9 * 4
    # Fails when textures change without the estimate.
    for keeping in ([], BLOCKS[:2], BLOCKS):
        blocks = load_blocks(BLOCKS, keep_colors=keeping)
        loaded = sum(level.nbytes for level in blocks.textures)
        counted = memory.estimate(settings, 640, 480, len(BLOCKS), None, len(keeping)).blocks
        assert 2 * loaded < counted < 3 * loaded
    assert str(needs).startswith(memory.readable(sum(needs)))


def test_only_the_size_that_evolves_counts() -> None:
    expected = memory.estimate(Settings(), 640, 480, 5)
    assert memory.estimate(Settings(), 2560, 1920, 5) == expected
    small = memory.estimate(Settings(), 100, 75, 5)
    assert small == memory.estimate(Settings(resolution=4096), 100, 75, 5)
    assert small.pictures < expected.pictures


@pytest.mark.parametrize(
    ("changes", "block_images", "advice"),
    [
        ({"population": 200}, 5, "lower the population setting (now 200)"),
        ({"islands": 100, "population": 8}, 5, "lower the islands setting (now 100)"),
        # With this much detail, a lower resolution alone would be invalid.
        ({"resolution": 4096, "min_block_px": 400}, 5, "lower the resolution setting (now 4096)"),
        ({"block_count": 90_000, "mutated_genes": 50_000}, 5, "lower the block count setting (now 90000)"),
        ({}, 900, "use fewer block images (now 900)"),
    ],
)
def test_heavy_and_refused_settings_name_what_to_lower(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, float], block_images: int, advice: str
) -> None:
    run = Settings(**changes), 4096, 4096, block_images
    needed = sum(memory.estimate(*run)) / GB
    set_memory(monkeypatch, 2.1 * needed, 1.1 * needed)
    assert memory.check(*run) is None
    set_memory(monkeypatch, 2.1 * needed, 0.9 * needed)  # other apps use the rest
    assert f"close other apps or {advice}" in memory.check(*run)
    set_memory(monkeypatch, 1.9 * needed, 1.9 * needed)
    warning = memory.check(*run)
    assert "more than half" in warning and advice in warning
    assert "close other apps" not in warning  # that would not help
    set_memory(monkeypatch, 1.3 * needed, 1.3 * needed)
    with pytest.raises(InputError, match="too much for a Mac") as refusal:
        memory.check(*run)
    assert advice in str(refusal.value)


def test_the_export_counts_when_it_is_larger_than_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Settings(), 640, 640, 5
    at_run_size = memory.estimate(*run)
    assert memory.estimate(*run, 300) == memory.estimate(*run, 640) == at_run_size
    large = memory.estimate(*run, 4096)
    # The picture and two copies, all as floats.
    assert large.pictures - at_run_size.pictures > 0.95 * 3 * 4096 * 4096 * 3 * 4
    set_memory(monkeypatch, 8, 0.7)
    assert memory.check(*run) is None
    assert "lower the output size (now 4096)" in memory.check(*run, 4096)


def test_a_resumed_run_gets_advice_it_can_follow(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Settings(population=200), 640, 640, 5
    needed = sum(memory.estimate(*run)) / GB
    with_export = sum(memory.estimate(*run, 4096)) / GB
    new_run = "start a new run with lower settings"
    # Only the export is too much.
    set_memory(monkeypatch, 64, (needed + with_export) / 2)
    assert "close other apps or lower the output size" in memory.check(*run, 4096, resumed=True)
    # The run is too much with any export.
    for output_size in (None, 4096):
        set_memory(monkeypatch, 64, needed / 2)
        advice = memory.check(*run, output_size, resumed=True)
        assert f"To avoid that, close other apps or {new_run}." in advice
        set_memory(monkeypatch, 1.9 * needed, 64)
        assert f"To avoid that, {new_run}." in memory.check(*run, output_size, resumed=True)
        set_memory(monkeypatch, 1.2 * needed, 64)
        with pytest.raises(InputError, match=f"To start it, {new_run}"):
            memory.check(*run, output_size, resumed=True)


def test_blocks_of_a_resumed_run_are_not_counted_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Settings(), 640, 640, 200
    needs = memory.estimate(*run)
    set_memory(monkeypatch, 64, (sum(needs) - needs.blocks / 2) / GB)
    assert "close other apps" in memory.check(*run)
    assert memory.check(*run, resumed=True) is None


def test_settings_at_their_minimum_are_not_advised(monkeypatch: pytest.MonkeyPatch) -> None:
    set_memory(monkeypatch, 8, 0.05)
    least = Settings(resolution=16, block_count=1, islands=1, population=1, max_block_fraction=1)
    warning = memory.check(least, 640, 640, 1)
    assert warning.endswith("To avoid that, close other apps.")
    # Everything but the islands is at its minimum, or does not matter for a tiny target.
    islands = replace(least, islands=2, resolution=4096)
    assert "or lower the islands setting (now 2)." in memory.check(islands, 16, 16, 1)


def test_this_mac_reports_its_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    assert 0 < memory.available_memory() < memory.total_memory()
    assert memory.total_memory() % GB == 0

    class OtherSystem:
        def sysctlbyname(self, *_: object) -> int:
            return -1

    monkeypatch.setattr(memory.ctypes, "CDLL", lambda _: OtherSystem())
    assert memory.available_memory() == memory.total_memory()


def test_command_line_warns_and_refuses_new_and_resumed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    output = tmp_path / "picture.png"
    new = [str(LANDSCAPE), *map(str, BLOCKS), "-o", str(output)]
    new += ["--resolution", "64", "--block-count", "50", "--generations", "20"]
    resumed = ["--resume", "-o", str(output)]

    for argv in (new, resumed):
        set_memory(monkeypatch, 64, 64)
        caplog.clear()
        assert main(argv) == 0
        assert caplog.messages[0].startswith("Estimated memory: ")
        assert "Warning" not in caplog.text

        set_memory(monkeypatch, 64, 0.1)
        caplog.clear()
        output.unlink()
        assert main(argv) == 0
        assert caplog.messages[1].startswith("Warning: This run is about to take ")
        assert output.exists()
        assert ("start a new run" in caplog.text) == (argv is resumed)

        # Enough for the run, but not for a large picture of it.
        set_memory(monkeypatch, 64, 0.5)
        caplog.clear()
        assert main([*argv, "--output-size", "4096"]) == 0
        assert "or lower the output size (now 4096)" in caplog.text
        caplog.clear()
        assert main([*argv, "--output-size", "5000"]) == 1
        assert caplog.messages == ["Error: Output size must be from 1 to 4096 px, got 5000."]

        set_memory(monkeypatch, 0.1, 0.1)
        caplog.clear()
        output.unlink()
        if argv is new:
            monkeypatch.setattr(__main__, "load_blocks", None)  # refused before loading them
        assert main(argv) == 1
        assert "too much for a Mac with 102 MB" in caplog.text
        assert not output.exists()

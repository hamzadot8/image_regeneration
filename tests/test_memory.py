"""Tests for the memory estimate and its warnings."""

import logging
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
    assert "102 MB available" in memory.check(Settings(), 2048, 2048, 5)


def test_the_estimate_covers_what_a_run_keeps() -> None:
    settings = Settings()
    needs = memory.estimate(settings, 640, 480, len(BLOCKS))
    individuals = settings.islands * settings.population
    assert needs.pictures > individuals * 640 * 480 * 3 * 4
    assert needs.genes > individuals * settings.block_count * 9 * 4
    # Fails when textures change without the estimate.
    loaded = sum(level.nbytes for level in load_blocks(BLOCKS))
    assert 2 * loaded < needs.blocks < 3 * loaded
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
    assert advice in memory.check(*run)
    set_memory(monkeypatch, 1.9 * needed, 1.9 * needed)  # more than half
    assert advice in memory.check(*run)
    set_memory(monkeypatch, 1.3 * needed, 1.3 * needed)
    with pytest.raises(InputError, match="too much for a Mac") as refusal:
        memory.check(*run)
    assert advice in str(refusal.value)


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
        assert caplog.messages[1].startswith("Warning: This run needs about ")
        assert output.exists()

        set_memory(monkeypatch, 0.1, 0.1)
        caplog.clear()
        output.unlink()
        if argv is new:
            monkeypatch.setattr(__main__, "load_blocks", None)  # refused before loading them
        assert main(argv) == 1
        assert "too much for a Mac with 102 MB" in caplog.text
        assert not output.exists()

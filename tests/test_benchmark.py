"""Test for the benchmark."""

import re

import pytest

from image_regeneration import benchmark


def test_benchmark_reports_every_size_and_the_machine(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    monkeypatch.setattr(benchmark, "WARM_UP", 50)
    monkeypatch.setattr(benchmark, "SECONDS", 2)
    benchmark.main()
    speeds = re.findall(r"(\d+) px, (\d+) islands?: (\d+) generations/s", caplog.text)
    assert [speed[:2] for speed in speeds] == [
        (size, islands) for size in ("128", "320", "640") for islands in ("1", "6")
    ]
    assert all(int(speed) >= 10 for *_, speed in speeds)
    assert "Apple" in caplog.text and "block_count=2000" in caplog.text

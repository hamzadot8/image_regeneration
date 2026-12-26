"""Setup shared by all tests."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def data_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep every test away from the user's own last run."""
    folder = tmp_path / "data"
    monkeypatch.setenv("IMAGE_REGENERATION_DATA", str(folder))
    return folder

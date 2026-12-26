"""Rebuild a picture out of tinted, rotated, overlapping block images."""

import hashlib
from pathlib import Path

import numba

_folder = Path(__file__).parent
_source = b"".join(path.read_bytes() for path in sorted(_folder.glob("*.py")))
# Numba does not notice changes in imported files, so an update could run stale compiled code.
# Each version of the source gets its own cache instead.
numba.config.CACHE_DIR = str(
    _folder / "__pycache__" / f"numba-{hashlib.sha256(_source).hexdigest()[:16]}"
)

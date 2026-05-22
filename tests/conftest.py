"""Shared pytest fixtures for the diff_generator test suite."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Three paths: an empty folder_a, an empty folder_b, and an out dir."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    out = tmp_path / "out"
    a.mkdir()
    b.mkdir()
    return a, b, out


@pytest.fixture
def write_file() -> Callable[[Path, str], None]:
    """Write text content to a path, creating parent dirs as needed."""
    def _write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return _write

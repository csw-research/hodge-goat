"""Sanity test so CI has something to run at scaffold time. Real tests follow."""

from __future__ import annotations

import src


def test_version_exposed() -> None:
    assert src.__version__ == "0.1.0"

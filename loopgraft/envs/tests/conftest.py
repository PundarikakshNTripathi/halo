"""Ensure repository root is importable when invoking pytest directly."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

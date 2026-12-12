"""Run the frontend render tests (node) as part of the pytest suite.

The flicker regression — the 2.5 s poll rebuilding every <model-viewer> and
resetting its camera — lives in showcase/index.html, which pytest cannot parse.
These tests extract the render functions from the page source and exercise them
against a DOM stub under node. Skipped when node is unavailable so the Python
suite stays runnable anywhere.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

TEST = Path(__file__).resolve().parent / "frontend" / "render_test.mjs"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_frontend_render_functions() -> None:
    """Identical polls must not rebuild the DOM; real changes must re-render."""
    result = subprocess.run(
        ["node", str(TEST)], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, f"frontend render tests failed:\n{result.stdout}\n{result.stderr}"
    assert "FAIL" not in result.stdout, result.stdout

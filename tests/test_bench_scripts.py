"""bench: every script loads with the names it imports at its top level."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", sorted((ROOT / "bench").rglob("*.py")), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_bench_script_loads(script):
    """Each script in its own process with its folder first on sys.path, as `python SCRIPT` runs it.

    runpy runs the script's top level, imports included, but not its main().
    """
    code = "import os, runpy, sys; sys.path[0] = os.path.dirname(sys.argv[1]); runpy.run_path(sys.argv[1])"
    r = subprocess.run([sys.executable, "-c", code, str(script)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]

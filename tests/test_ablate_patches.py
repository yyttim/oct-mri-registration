"""bench/ablate.py edits octreg.search as source text: its patterns must still match the code."""
import importlib.util
from pathlib import Path

import pytest


def test_ablation_source_patches_apply():
    """The variants with source patches start, and the check on exit stops them, as octreg is not run here."""
    spec = importlib.util.spec_from_file_location("ablate", Path(__file__).resolve().parents[1] / "bench" / "ablate.py")
    ablate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ablate)
    for name in ("outline_decides", "uncentred", "search_whole_mask"):
        with pytest.raises(RuntimeError, match="never called"), ablate.variant(name, "oct", "mri"):
            pass

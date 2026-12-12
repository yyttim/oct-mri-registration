"""Folders and I58 files of the bench scripts, moved by the OCTREG_* environment variables (bench/README.md, Data layout)."""
from __future__ import annotations

import os
import platform
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("OCTREG_PROJECT_ROOT") or REPO).resolve()
DATA_ROOT = Path(os.environ.get("OCTREG_DATA_ROOT") or REPO / "data")
BENCH_RUNS = PROJECT_ROOT / "bench_runs"
I58_DIR = Path(os.environ.get("OCTREG_I58_DIR") or DATA_ROOT / "I58")
OCT_I58 = I58_DIR / "I58_Brainstem_mus_Slice_full_20um_corr.nii.gz"
MRI_I58 = I58_DIR / "I58_brainstem_MRI_cropped_to_OCT.nii.gz"
DANDI000026_DIR = Path(os.environ.get("OCTREG_DANDI000026_DIR") or DATA_ROOT / "dandi-000026")
WSL = platform.system() == "Windows"                    # the Linux tools run in WSL


def shell_path(p: Path) -> str:
    """Absolute path with forward slashes, as the bash and freeview scripts of the bench hold it.

    A space or a quote breaks those scripts, so it raises ValueError.
    """
    s = Path(p).resolve().as_posix()
    if any(c.isspace() or c in "'\"" for c in s):
        raise ValueError(f"{s}: the bash and freeview scripts of the bench need a path without spaces or quotes")
    return s


def host_path(p: Path) -> str:
    """shell_path as the shell of the Linux tools sees it, /mnt/<drive>/... in WSL."""
    s = shell_path(p)
    return "/mnt/" + s[0].lower() + s[2:] if WSL and len(s) > 1 and s[1] == ":" else s

#!/usr/bin/env python3
"""Run directories of the baseline comparison, in the form octreg apply reads.

    python bench/baselines/rundir.py init RUN --T T.txt [--template RESULT.json]
    python bench/baselines/rundir.py check RUN --warped WARPED.nii.gz [--oct OCT.nii.gz] [--mri MRI.nii.gz]

init writes RUN/T_oct2mri.txt, moving world -> fixed world in NIfTI RAS mm, and a result.json with the inputs block of
the template octreg run (default <project root>/bench_runs/I58/octreg/result.json), so that octreg apply --run RUN
works. It refuses a mirrored T.

check resamples OCT through RUN/T_oct2mri.txt onto the grid of MRI with octreg, compares it with the tool's own image
WARPED and writes RUN/check.json. It passes when the Pearson correlation over the voxels where either image is positive
and the Dice of the two positive supports both exceed 0.95, and exits with 1 otherwise. OCT and MRI default to the
0.08 mm inputs in <project root>/baselines/inputs, and <project root> is that of bench/paths.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "bench")]
from octreg import geometry as G  # noqa: E402
from paths import BENCH_RUNS, PROJECT_ROOT as ROOT  # noqa: E402

INPUTS = ROOT / "baselines" / "inputs"


def init(run: Path, T, template: Path | None = None):
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"{run}: T is not a 4x4 affine")
    if np.linalg.det(T[:3, :3]) <= 0:
        raise ValueError(f"{run}: mirrored transform (det <= 0)")
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    np.savetxt(run / "T_oct2mri.txt", T, fmt="%.10f")
    src = json.loads(Path(template or BENCH_RUNS / "I58" / "octreg" / "result.json").read_text(encoding="utf-8"))
    res = {"octreg_version": src.get("octreg_version"), "inputs": src["inputs"], "baseline": run.name,
           "note": "run directory of a baseline transform: T_oct2mri.txt is the converted baseline affine, "
                   "the inputs block is copied from the octreg run so that octreg apply works"}
    (run / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{run}: T_oct2mri.txt written, det {np.linalg.det(T[:3, :3]):.4f}, translation {T[:3, 3].round(2).tolist()} mm")


def check(run: Path, warped: Path, oct_path: Path, mri_path: Path):
    """Check RUN/T_oct2mri.txt against the tool's image warped, write RUN/check.json and return whether it passes."""
    T = np.loadtxt(Path(run) / "T_oct2mri.txt")
    o, m = nib.load(str(oct_path)), nib.load(str(mri_path))
    ours = G.resample_to(np.asarray(o.dataobj, np.float32), o.affine, m.shape, m.affine, np.linalg.inv(T))
    w = nib.load(str(warped))
    if w.shape != m.shape or not np.allclose(w.affine, m.affine, atol=1e-3):
        raise ValueError(f"{warped}: not on the MRI grid ({w.shape} vs {m.shape})")
    theirs = np.asarray(w.dataobj, np.float32)
    a, b = ours > 0, theirs > 0
    both = a | b
    r = float(np.corrcoef(ours[both], theirs[both])[0, 1]) if both.any() else float("nan")
    dice = float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
    out = {"warped": str(warped), "correlation": r, "support_dice": dice, "n_voxels": int(both.sum()),
           "ok": bool(r > 0.95 and dice > 0.95)}
    (Path(run) / "check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{Path(run).name}: correlation {r:.4f}, support Dice {dice:.4f} -> {'ok' if out['ok'] else 'MISMATCH'}")
    return out["ok"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("run", type=Path)
    i.add_argument("--T", required=True, type=Path)
    i.add_argument("--template", type=Path, default=None)
    c = sub.add_parser("check")
    c.add_argument("run", type=Path)
    c.add_argument("--warped", required=True, type=Path)
    c.add_argument("--oct", type=Path, default=INPUTS / "oct_0.08mm.nii.gz")
    c.add_argument("--mri", type=Path, default=INPUTS / "mri_0.08mm.nii.gz")
    a = ap.parse_args()
    if a.cmd == "init":
        init(a.run, np.loadtxt(a.T, dtype=float), a.template)
    else:
        sys.exit(0 if check(a.run, a.warped, a.oct, a.mri) else 1)


if __name__ == "__main__":
    main()

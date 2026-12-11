#!/usr/bin/env python3
"""The I58 baseline table and the stored results of the I58 runs.

    python bench/baselines/summarise.py [--affine SUMMARY.json] [--notes NOTES.json] [--out DIR] [--ablation DIR]
                                        [--octreg-run DIR]

DIR/affine.md lists the runs of SUMMARY.json, the output of evaluate_runs.py, with the tool, setting and start of each
run from the key affine of NOTES.json. SUMMARY.json is copied to DIR/summary_affine.json.

When the runs exist, result.json in bench/results/I58 is the result.json of the octreg run, with the input paths cut
to file names. ablation.json there holds the pose and search candidates of every bench/ablate.py run under --ablation,
subfolders included. The octreg run must be of this octreg version, each ablation run complete and made by the current
octreg code (bench/code_id.py), and each variant must have a run, or the script stops.

Defaults: SUMMARY.json is <project root>/baselines/summary_affine.json, DIR is bench/results/I58/baselines, NOTES.json
is notes.json in bench/results/I58/baselines, and --octreg-run and --ablation are octreg and ablation in
<project root>/bench_runs/I58, with <project root> from bench/paths.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.ablate import VARIANTS  # noqa: E402
from bench.code_id import code_id, made_by  # noqa: E402
from bench.figures import AFFINE  # noqa: E402
from bench.paths import BENCH_RUNS, PROJECT_ROOT as ROOT, REPO  # noqa: E402
from octreg import __version__  # noqa: E402
from octreg.params import Params  # noqa: E402

DEFAULTS = json.loads(json.dumps(Params().to_dict()))      # as variant.json stores them

I58 = REPO / "bench" / "results" / "I58"
MAIN = ["octreg" if sub.startswith("RUN/") else "_".join(sub.split("/")[1:]) for _, sub in AFFINE]
HEAD = ["| method | run | setting | start |", "|---|---|---|---|"]
INTRO = ("The pair has no reference registration, and BASELINES.md shows the overlays of the main runs. "
         "summary_affine.json next to this table holds the row of each run from evaluate_runs.py, with its transform. "
         "FLIRT's main run has both headers scaled x10, because its schedule resamples the images to fixed voxel sizes "
         "in mm, and its run on the unscaled headers is flirt_search_native.")


def note(notes, run):
    n = notes.get(run)
    if n is None:
        raise KeyError(f"no entry for run {run} in the notes file")
    return n


def line(r, n):
    return f"| {n['tool']} | `{r['run']}` | {n['setting']} | {n['start']} |"


def table(rows, notes):
    missing = [run for run in MAIN if run not in rows]
    if missing:
        raise KeyError(f"main runs without a summary row: {missing}")
    rest = sorted(rows.values(), key=lambda r: (r["run"] != "start_centres", r["run"] != "octreg", r["tool"], r["run"]))
    intro = "\n".join(textwrap.wrap(INTRO, 124, break_on_hyphens=False, break_long_words=False))
    out = ["# I58 baselines", "", intro, "", *HEAD, *[line(r, note(notes, r["run"])) for r in rest]]
    return "\n".join(out) + "\n"


def ablation_rows(abl):
    """One row per bench/ablate.py run under abl, subfolders included, with its pose and search candidates."""
    code, rows = code_id(), []
    for run in sorted(p.parent for p in abl.glob("**/variant.json")):
        if made_by(run) != code:
            sys.exit(f"{run}: incomplete or not made by the octreg code {code}")
        res = json.loads((run / "result.json").read_text(encoding="utf-8"))
        v = json.loads((run / "variant.json").read_text(encoding="utf-8"))
        T, start = np.loadtxt(run / "T_oct2mri.txt"), run / "T_start.txt"
        over = {k: x for k, x in v["params"].items() if x != DEFAULTS[k]}
        rows.append({"run": run.relative_to(abl).as_posix(), "variant": v["variant"], "turn_deg": v["turn_deg"],
                     "params": over, "spacing_um": v.get("spacing_um"),
                     "version": res["octreg_version"], "code": code, "T_oct2mri": np.round(T, 10).tolist(),
                     **({"T_start": np.round(np.loadtxt(start), 10).tolist()} if start.is_file() else {}),
                     "scale_per_oct_axis": res["pose"]["scale_per_oct_axis"], "det": float(np.linalg.det(T[:3, :3])),
                     **{k: res["pose"][k] for k in ("search_rank", "search_F", "search_O", "L", "outline_used")},
                     "search_topk": res["params"]["topk"], "candidates": res["candidates"]})
    return rows


def cut_paths(res):
    """The result.json res with its input paths cut to file names, as stored in bench/results/I58."""
    for v in res["inputs"].values():
        if isinstance(v, dict):
            v["path"] = Path(v["path"]).name
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--affine", type=Path, default=ROOT / "baselines" / "summary_affine.json")
    ap.add_argument("--notes", type=Path, default=I58 / "baselines" / "notes.json")
    ap.add_argument("--out", type=Path, default=I58 / "baselines")
    ap.add_argument("--ablation", type=Path, default=BENCH_RUNS / "I58" / "ablation",
                    help="the bench/ablate.py runs of the I58 pair, for ablation.json")
    ap.add_argument("--octreg-run", type=Path, default=BENCH_RUNS / "I58" / "octreg",
                    help="the octreg run of the I58 pair, for result.json")
    a = ap.parse_args()
    res = None
    if (a.octreg_run / "result.json").is_file():
        res = cut_paths(json.loads((a.octreg_run / "result.json").read_text(encoding="utf-8")))
        if res["octreg_version"] != __version__:
            sys.exit(f"{a.octreg_run}: octreg {res['octreg_version']}, not {__version__}")
    a.out.mkdir(parents=True, exist_ok=True)
    notes = json.loads(a.notes.read_text(encoding="utf-8"))
    rows = json.loads(a.affine.read_text(encoding="utf-8"))
    (a.out / "affine.md").write_text(table(rows, notes["affine"]), encoding="utf-8", newline="\n")
    if a.affine.resolve() != (a.out / "summary_affine.json").resolve():
        shutil.copy(a.affine, a.out / "summary_affine.json")
    print(f"affine: {len(rows)} rows -> {a.out / 'affine.md'}")
    if res is not None:
        (I58 / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"result: -> {I58 / 'result.json'}")
    if a.ablation.is_dir():
        abl = ablation_rows(a.ablation)
        missing = sorted(set(VARIANTS) - {r["run"] for r in abl})
        if missing:
            sys.exit(f"{a.ablation}: no run of {missing}")
        (I58 / "ablation.json").write_text(json.dumps(abl, indent=1), encoding="utf-8")
        print(f"ablation: {len(abl)} runs -> {I58 / 'ablation.json'}")


if __name__ == "__main__":
    main()

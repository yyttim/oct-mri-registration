"""Command line: python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON]."""
import argparse
import os

ap = argparse.ArgumentParser(prog="python -m tilestack",
                             description="Registration of the slabs of a serial-sectioning OCT block to each other.")
ap.add_argument("block", metavar="BLOCK_JSON", help="JSON with the block's slabs and settings (see docs/TILESTACK.md)")
ap.add_argument("out", metavar="OUT_DIR", help="output folder")
ap.add_argument("--layout", metavar="LATTICE_JSON", help="JSON with the tile lattice from the acquisition metadata: X0, Y0, "
                "PX, PY, SX, SY, W, H in pixels of the slab files counted from 0, rows, cols")
a = ap.parse_args()
os.environ["TILESTACK_BLOCK"] = os.path.abspath(a.block)  # the modules read it when they are imported
from .run import run  # noqa: E402

run(a.out, layout=a.layout)

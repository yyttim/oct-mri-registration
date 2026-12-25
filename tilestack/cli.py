"""Command line: python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON] [--device cuda|cpu]."""
import argparse
import sys


def main(argv=None):
    """Run tilestack and return 0, or 2 for a refused input."""
    ap = argparse.ArgumentParser(prog="python -m tilestack",
                                 description="Registration of the slabs of a serial-sectioning OCT block to each other.")
    ap.add_argument("block", metavar="BLOCK_JSON", help="JSON with the block's slabs and settings (see docs/TILESTACK.md)")
    ap.add_argument("out", metavar="OUT_DIR", help="output folder")
    ap.add_argument("--layout", metavar="LATTICE_JSON", help="JSON with the tile lattice from the acquisition metadata: rows, "
                    "cols, and X0, Y0, PX, PY, SX, SY, W, H in pixels of the slab files counted from 0")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cuda (default) or cpu")
    a = ap.parse_args(argv)
    from .run import run
    try:
        run(a.block, a.out, layout=a.layout, device=a.device)
    except ValueError as e:
        print(f"tilestack: error: {e}", file=sys.stderr)
        return 2
    print(f"tilestack: wrote {a.out}")
    return 0

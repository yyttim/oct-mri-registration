"""tilestack: registration of the slabs of a serial-sectioning OCT block to each other (docs/TILESTACK.md).
Command line: python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON]. The modules read the block when they are
imported, from the JSON named by the environment variable TILESTACK_BLOCK (tilestack/data.py).
"""

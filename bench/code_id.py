"""The identity of the octreg code, and the code that made a run of the bench scripts (its code.txt)."""
from __future__ import annotations

import ast
import hashlib
import json
import tokenize
from io import StringIO
from pathlib import Path

import octreg


def _tokens(src):
    """Tokens of src with each f-string as one STRING token, as Python 3.11 and older give it."""
    off = [0]
    for line in StringIO(src):                         # offset of each line start, as tokenize counts lines
        off.append(off[-1] + len(line))
    depth, fs, fe = 0, getattr(tokenize, "FSTRING_START", None), getattr(tokenize, "FSTRING_END", None)
    for t in tokenize.generate_tokens(StringIO(src).readline):
        if fs is not None and t.type == fs:
            depth += 1
            if depth == 1:
                start, line = t.start, t.line
        elif depth:
            if t.type == fe:
                depth -= 1
                if not depth:
                    text = src[off[start[0] - 1] + start[1]:off[t.end[0] - 1] + t.end[1]]
                    yield tokenize.TokenInfo(tokenize.STRING, text, start, t.end, line)
        else:
            yield t


def code_id():
    """Identity of the imported octreg code: the sha256 of its tokens without comments and docstrings, 12 hex digits."""
    h = hashlib.sha256()
    for f in sorted(Path(octreg.__file__).parent.glob("*.py")):
        src = f.read_text(encoding="utf-8")
        docs = {(n.body[0].value.lineno, n.body[0].value.col_offset) for n in ast.walk(ast.parse(src))
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)
                and isinstance(n.body[0].value.value, str)}
        toks, skip = [], False
        for t in _tokens(src):
            if t.type == tokenize.STRING and (t.start[0], len(t.line[:t.start[1]].encode())) in docs:   # ast counts bytes
                skip = True             # the docstring and the NEWLINE ending it are left out, so adding one keeps the id
            elif not (t.type in (tokenize.COMMENT, tokenize.NL) or (skip and t.type == tokenize.NEWLINE)):
                toks.append(t.string)
                skip = False
        h.update(f.name.encode() + b"\0" + "\x1f".join(toks).encode() + b"\0")
    return h.hexdigest()[:12]


def made_by(out):
    """code_id in out/code.txt if out holds a complete result.json, else None."""
    try:
        res = json.loads((Path(out) / "result.json").read_text(encoding="utf-8"))
        return (Path(out) / "code.txt").read_text(encoding="utf-8").strip() if "seconds" in res else None
    except (OSError, ValueError):
        return None

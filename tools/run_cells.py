"""Run chosen cells of the `# %%` notebook script in one background process.

usage: python run_cells.py <notebook.py> <key> [<key> ...]

A key selects the code cell whose first non-empty line contains it. The setup cell
(first line starts with SETUP_KEY) always runs first. Use this on Colab to run long
stages (training, evaluation, the app) from the terminal, so they do not depend on the
notebook tab. The code that runs is the notebook code itself.
"""
import os
import re
import sys
import time

SETUP_KEY = "import os, re, gc, csv"
_CELL = re.compile(r"^# %%(.*)$")


def split_cells(text):
    """Split a jupytext percent script into cells: [{'kind': 'code'|'markdown', 'source': str}]."""
    cells, cur = [], None
    for line in text.splitlines(keepends=True):
        m = _CELL.match(line.rstrip("\r\n"))
        if m:
            if cur is not None:
                cells.append(cur)
            cur = {"kind": "markdown" if "[markdown]" in m.group(1) else "code", "source": ""}
        elif cur is not None:
            cur["source"] += line
    if cur is not None:
        cells.append(cur)
    return cells


def _first_line(cell):
    return next((l.strip() for l in cell["source"].splitlines() if l.strip()), "")


def select_cells(cells, keys):
    """Code cells in the order of `keys`; each key must match exactly one first line."""
    code = [c for c in cells if c["kind"] == "code"]
    out = []
    for k in keys:
        hits = [c for c in code if k in _first_line(c)]
        if len(hits) != 1:
            raise ValueError(f"key {k!r} matches {len(hits)} code cells (need exactly 1)")
        out.append(hits[0])
    return out


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("NEPALI_FULL_PIPELINE", "1")    # you name the cells here, so the stages may run
    path, keys = argv[0], argv[1:]
    with open(path, encoding="utf-8") as f:
        cells = split_cells(f.read())
    if SETUP_KEY not in keys:
        keys = [SETUP_KEY] + keys
    ns = {"__name__": "__main__"}
    for k, cell in zip(keys, select_cells(cells, keys)):
        t0 = time.time()
        print(f"\n===== cell: {_first_line(cell)[:70]}", flush=True)
        try:
            exec(compile(cell["source"], f"<cell {k}>", "exec"), ns)
        except Exception as e:
            if type(e).__name__ != "StopNotebook":        # defined in the setup cell
                raise
            raise SystemExit(str(e))
        print(f"===== done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

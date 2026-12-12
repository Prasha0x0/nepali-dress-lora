import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_cells import select_cells, split_cells  # noqa: E402

SAMPLE = """# %% [markdown]
# ## Title

# %%
# Stage 5b: captions v2
x = 1

# %%

# v2 helpers
y = 2
"""


def test_split_cells_counts():
    cells = split_cells(SAMPLE)
    assert [c["kind"] for c in cells] == ["markdown", "code", "code"]
    assert "x = 1" in cells[1]["source"]


def test_select_by_first_line():
    cells = split_cells(SAMPLE)
    sel = select_cells(cells, ["# Stage 5b"])
    assert len(sel) == 1 and "x = 1" in sel[0]["source"]
    sel = select_cells(cells, ["# v2 helpers", "# Stage 5b"])
    assert ["y = 2" in sel[0]["source"], "x = 1" in sel[1]["source"]] == [True, True]


def test_select_unknown_key_raises():
    with pytest.raises(ValueError):
        select_cells(split_cells(SAMPLE), ["# no such cell"])


def test_notebook_has_25_code_cells_before_v2():
    cells = split_cells((ROOT / "nepali_dress_lora.py").read_text(encoding="utf-8"))
    v1 = [c for c in cells if c["kind"] == "code"
          and not c["source"].lstrip().startswith(("# Stage 7", "# v2 ", "# Quick start"))]
    assert len(v1) == 25

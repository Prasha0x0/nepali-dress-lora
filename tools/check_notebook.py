"""Checks of the notebook that need no GPU.

usage:
  python tools/check_notebook.py sync      the .ipynb equals the .py (needs jupytext)
  python tools/check_notebook.py imports   every import of the notebook works with the installed packages
To rebuild the notebook: uvx jupytext --to ipynb nepali_dress_lora.py
"""
import ast
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT, NOTEBOOK = ROOT / "nepali_dress_lora.py", ROOT / "nepali_dress_lora.ipynb"
sys.path.insert(0, str(ROOT / "tools"))
from run_cells import split_cells  # noqa: E402

# only on Colab or on a TPU, or optional with a fallback in the notebook
SKIP = {"google", "torch_xla", "kagglehub", "tensorboard"}


def code_cells():
    cells = [c["source"] for c in split_cells(SCRIPT.read_text(encoding="utf-8")) if c["kind"] == "code"]
    return [c for c in cells if not c.lstrip().startswith("# %pip")]


def check_sync():
    import jupytext
    a, b = jupytext.read(SCRIPT), jupytext.read(NOTEBOOK)
    cells = [[(c.cell_type, c.source) for c in nb.cells] for nb in (a, b)]
    if cells[0] != cells[1]:
        n = next((i for i, (x, y) in enumerate(zip(*cells)) if x != y), min(map(len, cells)))
        sys.exit(f"The notebook differs from the script at cell {n}. Run: uvx jupytext --to ipynb {SCRIPT.name}")
    outputs = [c for c in b.cells if c.cell_type == "code" and c.get("outputs")]
    if outputs:
        sys.exit(f"{len(outputs)} notebook cells have saved outputs. Rebuild the notebook from the script.")
    print(f"The notebook equals the script ({len(cells[0])} cells).")


def check_imports():
    done, bad = set(), []
    for source in code_cells():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                wanted = [(a.name, None) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                wanted = [(node.module, a.name) for a in node.names]
            else:
                continue
            for module, name in wanted:
                if module.split(".")[0] in SKIP or (module, name) in done:
                    continue
                done.add((module, name))
                try:
                    m = importlib.import_module(module)
                    if name and not hasattr(m, name):
                        importlib.import_module(f"{module}.{name}")
                except Exception as e:
                    bad.append(f"{module} {name or ''}: {type(e).__name__}: {e}")
    if bad:
        sys.exit("These imports of the notebook fail:\n  " + "\n  ".join(bad))
    print(f"All {len(done)} imports of the notebook work.")


if __name__ == "__main__":
    {"sync": check_sync, "imports": check_imports}[sys.argv[1]]()

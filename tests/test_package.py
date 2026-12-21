"""Smoke tests for the copywrite package scaffold and Colab demo notebook."""

import ast
import json
from pathlib import Path
import sys

import copywrite

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_NOTEBOOK = REPO_ROOT / "notebooks" / "copywrite_demo.ipynb"


def test_package_exposes_version() -> None:
    """Package imports cleanly and defines a non-empty version string."""
    assert isinstance(copywrite.__version__, str)
    assert copywrite.__version__.strip() != ""


def test_package_import_is_cpu_only() -> None:
    """Importing copywrite must not eagerly load GPU or ML frameworks."""
    for forbidden_module in ("torch", "diffusers", "transformers"):
        assert forbidden_module not in sys.modules


def test_colab_demo_notebook_registers_editable_src_in_running_kernel() -> None:
    """Colab setup cell must refresh import paths after editable install so Cell 3 finds copywrite."""
    raw = DEMO_NOTEBOOK.read_text(encoding="utf-8")
    assert "D:\\" not in raw
    assert "C:\\" not in raw

    nb = json.loads(raw)
    code_cells = [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    assert len(code_cells) >= 3

    for cell_src in code_cells:
        python_lines = "\n".join(
            line
            for line in cell_src.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        )
        ast.parse(python_lines)

    setup_cell = code_cells[1]
    assert '!pip install -q -e ".[colab]"' in setup_cell
    assert "sys.path" in setup_cell
    assert "invalidate_caches()" in setup_cell
    assert "import copywrite" in setup_cell


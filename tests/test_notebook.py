"""The notebook must call the package instead of holding its own logic."""

import ast
import importlib
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


def code_cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            lines = "".join(cell["source"]).splitlines()
            # IPython magics are not Python syntax.
            yield "\n".join(line for line in lines if not line.lstrip().startswith(("!", "%")))


def test_a_notebook_exists():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_are_valid_python(path):
    for source in code_cells(path):
        ast.parse(source)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_defines_no_functions_or_classes(path):
    for source in code_cells(path):
        for node in ast.walk(ast.parse(source)):
            assert not isinstance(node, ast.FunctionDef | ast.ClassDef), node.name


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_package_import_exists(path):
    found = 0
    for source in code_cells(path):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("shorts_ft"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{node.module}.{alias.name}"
                    found += 1
    assert found


def test_training_notebook_starts_in_smoke_mode():
    path = next(p for p in NOTEBOOKS if p.name == "Gemma4_E2B_Colab_Training.ipynb")
    assert any('RUN_MODE = "smoke"' in source for source in code_cells(path))


def test_eval_notebook_starts_with_a_validation_smoke_test_and_guards_the_test_split():
    path = next(p for p in NOTEBOOKS if p.name == "Gemma4_E2B_Eval.ipynb")
    sources = "\n".join(code_cells(path))
    assert 'SPLIT = "validation"' in sources
    assert "N_PROMPTS = 10" in sources
    assert "The test split runs in full or not at all." in sources
    assert "The test split was already run." in sources
    assert "RUN_GROUNDING = False" in sources

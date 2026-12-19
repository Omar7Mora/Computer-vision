"""Validate packaging without downloading datasets or rerunning training."""

from pathlib import Path

import nbformat
import pytest

from tools.notebooks import LAB, ROOT, build

PROJECTS = sorted(LAB.glob("tier*/p*.py"))


def test_catalog_distribution():
    assert [
        sum(p.parent.name == f"tier{i}" for p in PROJECTS) for i in range(1, 5)
    ] == [4, 3, 3, 3]
    assert len(list((ROOT / "notebooks").glob("*.ipynb"))) == 13


@pytest.mark.parametrize("source", PROJECTS, ids=lambda p: p.stem)
def test_standalone_notebooks_match_source(source: Path):
    path = ROOT / "notebooks" / (source.stem[1:] + ".ipynb")
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    expected = build(source)
    assert [(c.cell_type, c.source) for c in book.cells] == [
        (c.cell_type, c.source) for c in expected.cells
    ]
    code = [c for c in book.cells if c.cell_type == "code"]
    assert all("from visionlab" not in c.source for c in code)
    assert all(o.output_type != "error" for c in code for o in c.outputs)

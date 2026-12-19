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


def test_colab_links_point_to_matching_notebooks():
    root = (
        "https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/"
    )
    rows = (ROOT / "README.md").read_text().splitlines()
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        relative = path.relative_to(ROOT).as_posix()
        link = f"]({root}{relative})"
        (row,) = [line for line in rows if f"]({relative}) |" in line]
        assert link in row
        assert link in nbformat.read(path, as_version=4).cells[0].source

"""Build standalone Colab notebooks directly from the Python source."""

import argparse
import ast
import re
from pathlib import Path
from textwrap import dedent

import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "visionlab"
HELPERS = {
    "common": "RGB images and figure export",
    "geometry": "Planar geometry",
    "calibration": "Chessboard calibration",
    "public": "Download and check public samples",
    "transfer": "Frozen SqueezeNet features and linear classification",
    "leaf_data": "PlantVillage sample paths and SHA-256 digests",
    "tile_data": "Magnetic tile sample paths and SHA-256 digests",
}
SOURCES = [
    (
        "scikit-image page",
        "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.page",
    ),
    (
        "OpenCV Extra, waterfront sequence",
        "https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching",
    ),
    (
        "OpenCV Hough circle transform",
        "https://docs.opencv.org/4.x/da/d53/tutorial_py_houghcircles.html",
    ),
    (
        "OpenCV contour features",
        "https://docs.opencv.org/4.x/dd/d49/tutorial_py_contour_features.html",
    ),
    (
        "OpenCV camera calibration",
        "https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html",
    ),
    (
        "OpenCV Extra, Memorial exposures",
        "https://github.com/opencv/opencv_extra/tree/4.x/testdata/cv/hdr/exposures",
    ),
    (
        "OpenCV ArUco detection",
        "https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html",
    ),
    (
        "PlantVillage, Mohanty et al.",
        "https://github.com/spMohanty/PlantVillage-Dataset",
    ),
    (
        "Arabic Handwritten Characters Dataset",
        "https://github.com/mloey/Arabic-Handwritten-Characters-Dataset",
    ),
    ("MedMNIST v2 and PneumoniaMNIST", "https://medmnist.com/"),
    (
        "Middlebury 2014, Scharstein et al.",
        "https://vision.middlebury.edu/stereo/data/scenes2014/",
    ),
    (
        "scikit-image coffee photograph",
        "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee",
    ),
    (
        "Magnetic Tile Surface Defects, Huang et al.",
        "https://github.com/abin24/Magnetic-tile-defect-datasets.",
    ),
]
QUESTIONS = [
    "Change the illumination gradient. Can the geometry still be correct when the text is unreadable?",
    "Compare the two inlier fractions. Which seam would you inspect first for misalignment?",
    "Try a different disk diameter. How much scale error moves a coin into the next size bin?",
    "Compare a blank mark with a double mark in the fill matrix. Why should both go to review?",
    "Change only the assumed board width by 5%. Which estimated dimension moves most?",
    "Compare areas around the windows and the darkest walls. Does the tone curve preserve detail in both?",
    "Move the virtual tag farther away. What happens to translation error as the projected square shrinks?",
    "With ten test leaves per class, how many predictions explain the accuracy difference?",
    "Inspect the confusion matrix for letters that differ only by dots. Which errors might originate in thresholding?",
    "Compare false positives with false negatives. How would the validation operating point change if missing a positive had a higher cost?",
    "Check the invalid border and shiny parts of the motorcycle. How would a wider disparity search affect coverage?",
    "Compare the path with a smoothing radius of 2 and 12. Look for lost pan motion and exposed borders.",
    "Compare the validation masks at two thresholds. How does increasing the cutoff affect clean-tile alarms and missed defects?",
]
SETUP = """%matplotlib inline
import sys
import cv2
import numpy as np

print("Python", sys.version.split()[0], "OpenCV", cv2.__version__, "NumPy", np.__version__)"""


def without_local_imports(source):
    return re.sub(r"^from visionlab\..*\n", "", source, flags=re.MULTILINE).strip()


def notebook_path(source):
    return source.parent / (source.parent.name[1:] + ".ipynb")


def colab_badge(path):
    filename = path.relative_to(ROOT).as_posix()
    base = "https://colab.research.google.com"
    notebook = f"{base}/github/Omar7Mora/Computer-vision/blob/main/{filename}"
    return f"[![Open in Colab]({base}/assets/colab-badge.svg)]({notebook})"


def build(path):
    number = int(path.parent.name[1:3])
    source = path.read_text()
    title, body = ast.get_docstring(ast.parse(source)).split("\n", 1)
    tier = path.parent.parent.name[-1]
    heading, kind = title.split(" | ")
    citation, url = SOURCES[number - 1]
    cells = []

    def md(text):
        cells.append(nb.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nb.v4.new_code_cell(text.strip()))

    badge = colab_badge(notebook_path(path))
    md(
        f"{badge}\n\n"
        f"**CSE381  /  TIER {tier}  /  PROJECT {number:02d}**  ·  {kind}\n# {heading}\n\n{body.strip()}"
    )
    instructions = (
        "## Run the experiment\n\nIn a standard Colab CPU runtime choose **Runtime → Run all**. "
        "All project code is included. Figures are saved under `outputs/`. "
        "For optional input, upload files in the Files sidebar and enter their paths in the indicated cell. "
        "Download anything you want to keep before the runtime closes."
    )
    if "visionlab.public" in source:
        instructions += " The first run needs Internet access to download checksum-verified data from GitHub."
    if tier == "3":
        instructions += (
            "\n\nAllow a few minutes on CPU. We freeze the ImageNet weights of "
            "[SqueezeNet 1.1](https://github.com/DeepScale/SqueezeNet) and train a new logistic head. "
            "Each confusion matrix has true labels on rows and predictions on columns. "
            "The example errors show truth → prediction."
        )
    md(instructions)
    code(SETUP)
    for module, label in HELPERS.items():
        if f"from visionlab.{module} import" in source:
            helper = (LAB / f"{module}.py").read_text()
            code(f"#@title {label}\n" + without_local_imports(helper))
    definitions, demo = source.split("def demo():")
    definitions = definitions.split('"""', 2)[-1]
    md("## Method")
    code(without_local_imports(definitions))
    parts = dedent(demo.split("if __name__")[0]).strip().split("# %% ")[1:]
    for i, part in enumerate(parts, 1):
        label, content = part.split("\n", 1)
        md(f"### {i}. {label}")
        code(content)
    md(
        f"## Inspect the result\n\n{QUESTIONS[number - 1]}\n\n**Reference** · [{citation}]({url})"
    )
    book = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        },
    )
    for i, cell in enumerate(cells):
        cell.id = f"cv-{number:02d}-{i:02d}"
    return book


def write(path, run):
    book = build(path)
    if run:
        NotebookClient(
            book, timeout=900, kernel_name="python3", record_timing=False
        ).execute(cwd=str(ROOT))
        outputs = [o for c in book.cells if c.cell_type == "code" for o in c.outputs]
        if not any("image/png" in o.get("data", {}) for o in outputs):
            raise RuntimeError(f"No inline plots for {path}")
    nb.validate(book)
    dest = notebook_path(path)
    nb.write(book, dest)
    print(dest.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Execute and retain plots and metrics"
    )
    parser.add_argument(
        "projects", nargs="*", type=int, help="Project numbers, default all"
    )
    args = parser.parse_args()
    for p in sorted(ROOT.glob("tier*/p*/main.py")):
        if not args.projects or int(p.parent.name[1:3]) in args.projects:
            write(p, args.run)

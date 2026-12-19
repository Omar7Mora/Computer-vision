"""All color arrays in this portfolio are RGB. Coordinates are (x, y)."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt

cv2.setNumThreads(2)


def read_rgb(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot open image {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def present(fig, name):
    Path("outputs").mkdir(exist_ok=True)
    fig.savefig(f"outputs/{name}.png", dpi=110, bbox_inches="tight")
    if "inline" in plt.get_backend().lower():
        plt.show()
    plt.close(fig)


def panel(name, *views, cols=3):
    """A view is a (caption, image) pair or a triple with a colormap."""
    cols = min(cols, len(views))
    rows = (len(views) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4.5 * cols, 3.5 * rows),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (caption, image, *options) in zip(axes.flat, views):
        ax.imshow(image, cmap=options[0] if options else "gray")
        ax.set_title(caption, loc="left", fontsize=11, color="#12435c", weight="bold")
    present(fig, name)

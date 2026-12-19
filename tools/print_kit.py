"""Build a dimensioned A4 kit. Run with python -m tools.print_kit."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Rectangle

from tier1.p04_bubble_sheet_grader.main import template
from tier2.p07_ar_exhibit_guide.main import DICTIONARY, TAGS


def page(landscape=False):
    w, h = (297, 210) if landscape else (210, 297)
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, text, size=11):
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        weight="bold",
        color="#133850",
        ha="center",
        va="center",
    )


def generate(path):
    with PdfPages(
        path,
        metadata={"Title": "CSE381   /   Camera experiment kit", "CreationDate": None},
    ) as pdf:
        fig, ax = page()
        label(ax, 105, 20, "03     /     Coin sizing", 16)
        label(ax, 105, 36, "Cut out the disk. Check that its diameter is 30 mm.")
        ax.add_patch(Circle((105, 65), 15, fc="#1964ef"))
        label(ax, 105, 103, "07     /     Exhibit guide", 16)
        label(ax, 105, 117, "Keep the white margins. Each black square is 80 mm wide.")
        for x, idx in zip([15, 115], TAGS):
            code = cv2.aruco.generateImageMarker(DICTIONARY, idx, 480)
            ax.imshow(
                code, cmap="gray", interpolation="none", extent=(x, x + 80, 220, 140)
            )
            label(ax, x + 40, 234, f"ID {idx}    /    {TAGS[idx]}", 9)
        label(
            ax,
            105,
            274,
            "A4    •    Print at actual size (100%)    •    Verify with a ruler",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = page()
        ax.imshow(template(), extent=(12, 198, 272, 24), interpolation="none")
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = page(True)
        label(
            ax,
            148.5,
            16,
            "05     /     Produce sizing     •     Outer blue dimensions 200 × 140 mm",
        )
        ax.add_patch(Rectangle((48.5, 35), 200, 140, fc="#1447e0"))
        ax.add_patch(Rectangle((51.5, 38), 194, 134, fc="white"))
        label(
            ax,
            148.5,
            192,
            "Place items inside the frame. Keep all four corners visible.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = page(True)
        for y in range(7):
            for x in range(10):
                if (x + y) % 2 == 0:
                    ax.add_patch(
                        Rectangle((28.5 + 24 * x, 21 + 24 * y), 24, 24, fc="black")
                    )
        label(
            ax,
            148.5,
            200,
            "05 + 07     /     Camera calibration     •     9 × 6 internal corners     •     24 mm squares",
            9,
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    generate(Path("resources/print-kit.pdf"))

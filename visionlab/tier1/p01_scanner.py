"""Document scanner | Catalog 1

Recover a flat page from a perspective photograph. The example projects scikit-image's
printed page onto a dark surface under uneven illumination. Known projected corners
let us measure geometric error independently of the thresholded scan.

Use an upright, fully visible, flat document on a contrasting background. A four-point
homography cannot unbend a curved book or resolve which way up text should be read.
Pass the true page aspect ratio via size if it is known. Avoid uploading sensitive IDs.
"""

import cv2
import numpy as np
from skimage import data

from visionlab.common import gray, panel, read_rgb
from visionlab.geometry import ordered, photograph, rectify


def scan(photo, size=None):
    mono = cv2.GaussianBlur(gray(photo), (5, 5), 0)
    edges = cv2.Canny(mono, 45, 125)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    points = None
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 0.15 * mono.size:
            break
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            points = ordered(approx)
            break
    if points is None:
        raise ValueError(
            "No clear page boundary. Include all four corners and more contrast."
        )
    if size is None:
        lengths = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
        size = (int(max(lengths[1::2])), int(max(lengths[::2])))
    flat = rectify(gray(photo), points, size)
    clean = cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
    )
    return edges, points, flat, clean


def demo():
    # %% Create a controlled photograph with known ground truth.
    sheet = cv2.copyMakeBorder(
        data.page(), 32, 32, 30, 30, cv2.BORDER_CONSTANT, value=240
    )
    sheet = cv2.resize(sheet, None, fx=2, fy=2)
    truth = np.float32([[122, 75], [878, 137], [924, 629], [54, 547]])
    photo = photograph(sheet, truth, (1000, 700))
    photo = (photo * np.linspace(0.65, 1, 1000)).astype(np.uint8)
    photo = cv2.cvtColor(photo, cv2.COLOR_GRAY2RGB)
    # %% Find the page, undo its perspective and compare recovered corners with the known ones.
    edges, points, flat, clean = scan(photo, sheet.shape[::-1])
    overlay = cv2.polylines(photo.copy(), [points.astype(int)], True, (0, 220, 162), 5)
    panel(
        "01_scan",
        ("Oblique capture", photo),
        ("Canny edges", edges),
        ("Page boundary", overlay),
        ("Rectified grayscale", flat),
        ("Adaptive scan", clean),
        ("Original reference", sheet),
    )
    print(f"Mean corner error {np.linalg.norm(truth - points, axis=1).mean():.2f} px")
    # %% Optional experiment — set a photo path to save your own scan.
    path = ""
    if path:
        result = scan(read_rgb(path))[-1]
        cv2.imwrite("outputs/scan.png", result)
        panel("01_upload", ("Your scan", result))


if __name__ == "__main__":
    demo()

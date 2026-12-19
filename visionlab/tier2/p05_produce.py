"""Planar produce sizing | Catalog 8

Photograph colored produce on a white board with a rectangular blue frame.
Use the outer dimensions of the frame in millimeters. Undistort the image,
locate the frame, map it to a metric plane, then fit ellipses to segmented items.
The controlled scene assumes an ideal lens and a 200 × 140 mm frame.

For real measurements calibrate the lens first. Place the frame at the height of
the widest section of the fruit and keep the camera high and near perpendicular.
Height above the reference plane biases results. The outputs are projected axes,
not 3D volume. Separate the items and keep them away from the frame.
"""

import cv2
import numpy as np

from visionlab.calibration import calibrate
from visionlab.common import panel, read_rgb
from visionlab.geometry import photograph, rectify


def measure(photo, K, dist, dimensions=(200, 140), ppm=4):
    image = cv2.undistort(photo, K, dist)
    blue = cv2.inRange(
        cv2.cvtColor(image, cv2.COLOR_RGB2HSV), (95, 120, 50), (130, 255, 255)
    )
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Missing blue frame")
    frame = max(contours, key=cv2.contourArea)
    corners = cv2.approxPolyDP(frame, 0.015 * cv2.arcLength(frame, True), True)
    if len(corners) != 4:
        raise ValueError("The complete blue reference rectangle must be visible")
    flat = rectify(image, corners, tuple(round(d * ppm) + 1 for d in dimensions))
    saturation = cv2.cvtColor(flat, cv2.COLOR_RGB2HSV)[:, :, 1]
    _, mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    margin = round(6 * ppm)
    mask[:margin] = mask[-margin:] = 0
    mask[:, :margin] = mask[:, -margin:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    blobs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    measured = []
    for c in blobs:
        if cv2.contourArea(c) < 100 * ppm**2 or len(c) < 5:
            continue
        fit = cv2.fitEllipse(c)
        (x, y), axes, _ = fit
        major, minor = sorted(np.array(axes) / ppm, reverse=True)
        measured.append((x, major, minor))
        cv2.ellipse(flat, fit, (0, 30, 25), 3)
        cv2.putText(
            flat,
            f"{major:.1f} x {minor:.1f}",
            (int(x) - 70, int(y)),
            0,
            0.65,
            (255, 255, 255),
            2,
        )
    return flat, mask, np.array([a[1:] for a in sorted(measured)]).reshape(-1, 2)


def demo():
    # %% Make a controlled oblique view of two elliptical silhouettes with known axes.
    board = np.full((561, 801, 3), 238, np.uint8)
    cv2.rectangle(board, (0, 0), (800, 560), (20, 75, 230), 24)
    cv2.ellipse(board, (210, 245), (146, 100), 27, 0, 360, (186, 40, 22), -1)
    cv2.ellipse(board, (574, 310), (130, 116), -35, 0, 360, (110, 155, 20), -1)
    photo = photograph(
        board, [[150, 76], [920, 155], [940, 706], [62, 635]], (1050, 770)
    )
    K = np.float64([[940, 0, 525], [0, 940, 385], [0, 0, 1]])
    # %% Inspect the Otsu mask and measure axis error against the known millimeters.
    flat, mask, axes = measure(photo, K, np.zeros(5))
    panel(
        "05_sizing",
        ("Known blue frame", photo),
        ("Saturation mask", mask),
        ("Major × minor (mm)", flat),
    )
    truth = np.array([[73, 50], [65, 58]])
    print("Measured axes (mm)", axes.round(2))
    if axes.shape == truth.shape:
        print(f"Mean absolute axis error {np.abs(axes - truth).mean():.2f} mm")
    else:
        print("Object count mismatch")
    # %% Optional experiment — supply chessboard photos and a photo taken with the same settings.
    calibration_paths = []
    path = ""
    if path:
        K, dist, rms = calibrate(map(read_rgb, calibration_paths))
        print(f"Calibration RMS {rms:.2f} px")
        marked, _, sizes = measure(read_rgb(path), K, dist, dimensions=(200, 140))
        panel("05_upload", ("Estimated dimensions", marked))
        print(sizes)


if __name__ == "__main__":
    demo()

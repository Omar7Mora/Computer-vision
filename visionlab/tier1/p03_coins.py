"""Egyptian coin counter | Catalog 4

Estimate diameters from an overhead image using a separate blue calibration disk.
The example uses illustrative 21, 23 and 25 mm sizes for 25, 50 and 100 piastres.
Measure your own issues and edit the dictionary before counting real currency.
Overlapping coins, worn edges, multiple mint series and perspective make
diameter alone ambiguous. Low-confidence detections are excluded from the total.
"""

import cv2
import numpy as np

from visionlab.common import gray, panel, read_rgb

SIZES = {25: 21.0, 50: 23.0, 100: 25.0}


def tabletop(scale=4):
    image = np.full((420, 740, 3), 45, np.uint8)
    cv2.circle(image, (95, 95), round(15 * scale), (25, 100, 245), -1, cv2.LINE_AA)
    coins = [25, 50, 100, 100, 25, 50, 100]
    for (x, y), value in zip(
        [
            (277, 90),
            (488, 83),
            (635, 160),
            (114, 290),
            (260, 235),
            (411, 304),
            (577, 320),
        ],
        coins,
    ):
        r = round(SIZES[value] * scale / 2)
        cv2.circle(image, (x, y), r, (205, 190, 140), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), r - 8, (167, 165, 139), 2, cv2.LINE_AA)
        cv2.putText(image, str(value), (x - 24, y + 6), 0, 0.65, (80, 75, 60), 2)
    noise = np.random.default_rng(381).normal(0, 3, image.shape)
    return (image + noise).clip(0, 255).astype(np.uint8), coins


def count_coins(image, diameters=SIZES, reference_mm=30):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (95, 110, 80), (130, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or reference_mm <= 0:
        raise ValueError("Include a blue disk of known positive diameter")
    marker = max(contours, key=cv2.contourArea)
    center, radius = cv2.minEnclosingCircle(marker)
    if cv2.contourArea(marker) < 0.86 * np.pi * radius**2:
        raise ValueError("Reference is not circular. Check camera angle.")
    scale = 2 * np.sqrt(cv2.contourArea(marker) / np.pi) / reference_mm
    smooth = cv2.GaussianBlur(gray(image), (7, 7), 1.5)
    low, high = min(diameters.values()) * scale / 2, max(diameters.values()) * scale / 2
    circles = cv2.HoughCircles(
        smooth,
        cv2.HOUGH_GRADIENT,
        1,
        1.75 * low,
        param1=90,
        param2=28,
        minRadius=int(low * 0.91),
        maxRadius=int(high * 1.09),
    )
    overlay = image.copy()
    result = []
    for x, y, r in [] if circles is None else circles[0]:
        if np.linalg.norm(np.array(center) - [x, y]) < radius:
            continue
        mm = float(2 * r / scale)
        value = min(diameters, key=lambda k: abs(mm - diameters[k]))
        if abs(mm - diameters[value]) > 0.85:
            value = None
        result.append((mm, value))
        color = (255, 95, 70) if value is None else (0, 255, 145)
        cv2.circle(overlay, (round(x), round(y)), round(r), color, 3)
        cv2.putText(
            overlay, str(value or "?"), (int(x) - 23, int(y - r) - 6), 0, 0.7, color, 2
        )
    return mask, overlay, result


def demo():
    # %% Estimate pixels per millimeter from a 30 mm blue disk and detect circular rims.
    image, truth = tabletop()
    mask, overlay, coins = count_coins(image)
    panel(
        "03_coins",
        ("Simulated coins", image),
        ("Reference disk", mask),
        ("Piastres per coin", overlay),
    )
    # %% Check each denomination separately because the right total can hide compensating mistakes.
    values = [v for _, v in coins]
    for value in SIZES:
        print(
            f"{value} piastres   found {values.count(value)}   expected {truth.count(value)}"
        )
    print(
        f"Review {values.count(None)}   total EGP {sum(v or 0 for v in values) / 100:.2f}   expected {sum(truth) / 100:.2f}"
    )
    # %% Optional experiment — replace the path, reference diameter and mint measurements.
    path = ""
    if path:
        _, marked, items = count_coins(read_rgb(path), SIZES, 30)
        panel("03_upload", ("Detected diameters and labels", marked))
        print(items)


if __name__ == "__main__":
    demo()

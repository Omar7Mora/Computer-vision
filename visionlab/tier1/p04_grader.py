"""Bubble sheet grader | Catalog 5

Print the generated template and mark one choice per row. Four square registration
marks locate the sheet. The algorithm checks the printed rings, then measures ink in
their centers. Blanks and ambiguous rows require review. Scores count only confident
correct marks. Item facility is the fraction correct among valid single marks, with the denominator reported.

Keep the page upright and all markers visible. The controlled batch simulates 12
photographs. Test on real scans before relying on scores for any assessment.
"""

from pathlib import Path

import cv2
import numpy as np

from visionlab.common import gray, panel, read_rgb
from visionlab.geometry import ordered, photograph

MARKS = np.float32([[40, 40], [560, 40], [560, 760], [40, 760]])
KEY = "CADBBACDAB"


def template(responses=None):
    sheet = np.full((800, 600, 3), 255, np.uint8)
    for x, y in MARKS.astype(int):
        cv2.rectangle(sheet, (x - 15, y - 15), (x + 15, y + 15), (0, 0, 0), -1)
    cv2.putText(sheet, "CSE381   /   QUIZ", (132, 79), 0, 1.1, (0, 0, 0), 2)
    for j, letter in enumerate("ABCD"):
        cv2.putText(sheet, letter, (162 + j * 95, 134), 0, 0.8, (0, 0, 0), 2)
    for i in range(10):
        y = 175 + 58 * i
        cv2.putText(sheet, str(i + 1), (63, y + 8), 0, 0.75, (0, 0, 0), 2)
        for j, letter in enumerate("ABCD"):
            pos = (170 + j * 95, y)
            cv2.circle(sheet, pos, 16, (0, 0, 0), 2)
            if responses and letter in responses[i]:
                cv2.circle(sheet, pos, 12, (35, 35, 35), -1)
    return sheet


def grade(photo, key=KEY):
    if len(key) != 10 or set(key) - set("ABCD"):
        raise ValueError("Use ten A-D answers")
    mono = gray(photo)
    _, binary = cv2.threshold(mono, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    marks = []
    for c in contours:
        area = cv2.contourArea(c)
        if not 0.00045 * mono.size < area < 0.004 * mono.size:
            continue
        poly = cv2.approxPolyDP(c, 0.035 * cv2.arcLength(c, True), True)
        if (
            len(poly) == 4
            and cv2.isContourConvex(poly)
            and area > 0.82 * cv2.contourArea(cv2.boxPoints(cv2.minAreaRect(c)))
        ):
            marks.append(poly.reshape(4, 2).mean(axis=0))
    if len(marks) != 4:
        raise ValueError(f"Expected four square markers, found {len(marks)}")
    matrix = cv2.getPerspectiveTransform(ordered(marks), MARKS)
    flat = cv2.warpPerspective(mono, matrix, (600, 800))
    ink = cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10
    )
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rings = [
        cv2.minEnclosingCircle(c)[0]
        for c in contours
        if 700 < cv2.contourArea(c) < 1050
    ]
    view = cv2.cvtColor(flat, cv2.COLOR_GRAY2RGB)
    decisions = []
    ratios = []
    yy, xx = np.ogrid[-10:11, -10:11]
    for i, answer in enumerate(key):
        row = []
        for j in range(4):
            x, y = 170 + 95 * j, 175 + 58 * i
            if not rings or np.linalg.norm(np.array(rings) - [x, y], axis=1).min() > 6:
                raise ValueError(f"Missing ring in question {i + 1}. Check alignment.")
            patch = ink[y - 10 : y + 11, x - 10 : x + 11]
            row.append(np.mean(patch[xx**2 + yy**2 <= 100] > 0))
        ratios.append(row)
        best = np.argmax(row)
        decision = "ABCD"[best] if row[best] > 0.55 and sorted(row)[-2] < 0.2 else "?"
        decisions.append(decision)
        color = (
            (240, 155, 0)
            if decision == "?"
            else ((0, 150, 80) if decision == answer else (220, 40, 55))
        )
        cv2.putText(view, decision, (500, y + 7), 0, 0.8, color, 2)
    return np.array(decisions), np.array(ratios), view


def demo():
    # %% Export a clean printable sheet and simulate a batch with blank and double marks.
    Path("outputs").mkdir(exist_ok=True)
    cv2.imwrite("outputs/blank_sheet.png", template())
    rng = np.random.default_rng(381)
    records, expected = [], []
    for i in range(12):
        marks = list(KEY)
        marks[i % 10] = "B" if KEY[i % 10] != "B" else "D"
        marks[(i + 1) % 10] = "" if i % 2 else "AD"
        corners = np.float32(
            [[110, 65], [660, 102], [698, 855], [56, 825]]
        ) + rng.uniform(-24, 24, (4, 2))
        photo = photograph(template(marks), corners, (760, 930))
        decisions, fill, view = grade(photo)
        records.append(decisions)
        expected.append([m if len(m) == 1 else "?" for m in marks])
    panel(
        "04_grades",
        ("Photograph", photo),
        ("Fill ratios", fill, "Blues"),
        ("Review in orange", view),
    )
    # %% Compare all decisions with known marks and compute facility among valid responses.
    results = np.array(records)
    valid = (results != "?").sum(axis=0)
    correct = results == np.array(list(KEY))
    print(
        f"Decision accuracy {np.mean(results == expected):.1%}   manual reviews {(results == '?').sum()}"
    )
    print("Confirmed scores out of 10", correct.sum(axis=1))
    print("Valid per item", valid)
    print("Facility", np.round(correct.sum(axis=0) / np.where(valid, valid, np.nan), 2))
    # %% Optional experiment — grade a real photo of the template with a custom answer key.
    path = ""
    if path:
        choices, _, marked = grade(read_rgb(path), KEY)
        print(choices)
        panel("04_upload", ("Verify before recording", marked))


if __name__ == "__main__":
    demo()

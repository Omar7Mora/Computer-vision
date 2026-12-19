"""Augmented reality exhibit labels | Catalog 12

A square ArUco tag identifies an exhibit. The four ordered corners and known
side length determine the pose through solvePnP. Project an anchor above the
marker and attach a short exhibit description to it. The synthetic camera
sequence has known translation and lens parameters, enabling a pose check.

Print the markers with a white margin. Measure the black square in millimeters.
Calibration, blur and small or nearly front-facing tags affect pose stability.
Call annotate on individual RGB photos or on consecutive RGB video frames.
"""

from pathlib import Path

import cv2
import numpy as np

from visionlab.calibration import calibrate
from visionlab.common import gray, panel, read_rgb
from visionlab.geometry import rectangle

TAGS = {7: "Rosetta Stone | 196 BCE", 18: "Giza | Old Kingdom"}
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def tag_points(mm):
    h = mm / 2
    return np.float32([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def annotate(frame, K, dist, mm):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(DICTIONARY, params)
    quads, ids, _ = detector.detectMarkers(gray(frame))
    overlay = frame.copy()
    poses = {}
    if ids is None:
        return overlay, poses
    obj = tag_points(mm)
    for quad, idx in zip(quads, ids.ravel()):
        if idx not in TAGS:
            continue
        ok, r, t = cv2.solvePnP(
            obj, quad.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok or t[2, 0] <= 0:
            continue
        points = np.vstack([obj, [0, 0, 0], [0, mm * 0.85, mm * 0.3]])
        projection = cv2.projectPoints(points, r, t, K, dist)[0].reshape(-1, 2)
        residual = np.linalg.norm(projection[:4] - quad[0], axis=1).mean()
        poses[int(idx)] = (r, t, float(residual))
        base, anchor = projection[4:].round().astype(int)
        x, y = anchor
        color = (10, 89, 111)
        cv2.polylines(overlay, [quad.astype(int)], True, (5, 169, 142), 3)
        cv2.line(overlay, base, anchor, color, 3)
        label = TAGS[idx]
        width = cv2.getTextSize(label, 0, 0.6, 2)[0][0] + 20
        left = max(0, min(x - width // 2, frame.shape[1] - width))
        y = max(38, y)
        cv2.rectangle(overlay, (left, y - 36), (left + width, y), color, -1)
        cv2.putText(
            overlay, label, (left + 10, y - 11), 0, 0.6, (255, 255, 255), 2, cv2.LINE_AA
        )
    return overlay, poses


def demo():
    # %% Export printable tags and define the calibrated virtual camera.
    Path("outputs").mkdir(exist_ok=True)
    K = np.float64([[800, 0, 360], [0, 800, 240], [0, 0, 1]])
    dist = np.zeros(5)
    for index in TAGS:
        code = cv2.aruco.generateImageMarker(DICTIONARY, index, 400)
        cv2.imwrite(f"outputs/tag_{index}.png", np.pad(code, 60, constant_values=255))
    # %% Project two exhibits through twelve camera poses and check translation error.
    errors, views = [], []
    for i in range(12):
        index = 7 if i < 6 else 18
        pattern = cv2.aruco.generateImageMarker(DICTIONARY, index, 400)
        rotation = np.float64([2.85, 0.1, 0.05 * i])
        translation = np.float64([10 * i - 60, 25, 380 + 8 * i])
        corners = cv2.projectPoints(tag_points(80), rotation, translation, K, dist)[0]
        transform = cv2.getPerspectiveTransform(rectangle(400, 400), corners)
        image = cv2.warpPerspective(pattern, transform, (720, 480), borderValue=245)
        view, poses = annotate(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), K, dist, 80)
        if index in poses:
            errors.append(np.linalg.norm(poses[index][1].ravel() - translation))
        if i in (0, 5, 11):
            views.append((f"Frame {i}", view))
    panel("07_poses", *views)
    print(f"Detections {len(errors)}/12")
    if errors:
        print(f"Median translation error {np.median(errors):.2f} mm")
    # %% Optional experiment — calibrate with chessboard views and annotate a real photo.
    calibration_paths = []
    path = ""
    if path:
        K, dist, rms = calibrate(map(read_rgb, calibration_paths))
        print(f"Calibration RMS {rms:.2f} px")
        view, poses = annotate(read_rgb(path), K, dist, 80)
        panel("07_upload", ("Anchored labels", view))
        print(poses)


if __name__ == "__main__":
    demo()

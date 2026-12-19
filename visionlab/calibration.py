"""Calibrate once at the same resolution, zoom and focus as your experiment."""

import cv2
import numpy as np

from visionlab.common import gray


def calibrate(photos, pattern=(9, 6), square_mm=24.0):
    """Use varied views of a flat chessboard. Pattern counts inside corners."""
    points = np.zeros((np.prod(pattern), 3), np.float32)
    points[:, :2] = np.mgrid[: pattern[0], : pattern[1]].T.reshape(-1, 2) * square_mm
    detections = []
    size = None
    for photo in photos:
        if size and size != photo.shape[1::-1]:
            raise ValueError("All calibration photos must have the same resolution")
        size = photo.shape[1::-1]
        found, corners = cv2.findChessboardCornersSB(gray(photo), pattern)
        if found:
            detections.append(corners)
    if len(detections) < 6:
        raise ValueError(
            "Use at least six successful views, preferably 15 or more varied poses"
        )
    rms, K, dist, _, _ = cv2.calibrateCamera(
        [points] * len(detections), detections, size, None, None
    )
    return K, dist, rms

"""Pixel coordinates start at the top left. Quadrilaterals go clockwise."""

import cv2
import numpy as np


def rectangle(width, height):
    return np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )


def ordered(points):
    p = np.float32(points).reshape(4, 2)
    dx, dy = (p - p.mean(axis=0)).T
    q = p[np.argsort(np.arctan2(dy, dx))]
    q = np.roll(q, -q.sum(axis=1).argmin(), axis=0)
    if not cv2.isContourConvex(q) or cv2.contourArea(q) < 10:
        raise ValueError("Degenerate quadrilateral")
    return q


def photograph(sheet, corners, size):
    h, w = sheet.shape[:2]
    transform = cv2.getPerspectiveTransform(rectangle(w, h), np.float32(corners))
    return cv2.warpPerspective(sheet, transform, size, borderValue=(45, 53, 64))


def rectify(image, corners, size):
    transform = cv2.getPerspectiveTransform(ordered(corners), rectangle(*size))
    return cv2.warpPerspective(image, transform, size)

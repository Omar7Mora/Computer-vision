"""Landmark panorama | Catalog 3

Register an ordered sequence of at least three photos in the coordinate system
of its middle frame. SIFT descriptors and a ratio test filter ambiguous matches.
RANSAC fits each projective transform, and distance-to-edge weights feather seams.

The waterfront sequence comes from OpenCV Extra. For your campus photos, rotate
around the lens with exposure locked and keep about 40% overlap. Moving subjects
and a translating camera can cause double edges. A small inlier residual only tests
the accepted correspondences, so inspect the seams too.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np

from visionlab.common import gray, panel, present, read_rgb
from visionlab.geometry import rectangle
from visionlab.public import load_samples


def align(a, b):
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(gray(a), None)
    kb, db = sift.detectAndCompute(gray(b), None)
    if da is None or db is None or min(len(da), len(db)) < 8:
        raise ValueError("Too little texture")
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.74 * n.distance]
    if len(good) < 8:
        raise ValueError("Insufficient overlap")
    axy = np.float32([ka[m.queryIdx].pt for m in good])
    bxy = np.float32([kb[m.trainIdx].pt for m in good])
    matrix, mask = cv2.findHomography(axy, bxy, cv2.RANSAC, 3)
    if matrix is None or mask.sum() < 8:
        raise ValueError("No coherent homography")
    ok = mask.ravel().astype(bool)
    mapped = cv2.perspectiveTransform(axy[None], matrix)[0]
    err = np.linalg.norm(mapped[ok] - bxy[ok], axis=1)
    return matrix, (int(ok.sum()), len(good), float(np.median(err)))


def stitch(photos):
    if len(photos) < 3:
        raise ValueError("Supply at least three ordered photos")
    cv2.setRNGSeed(381)
    mid = len(photos) // 2
    transforms = [np.eye(3) for _ in photos]
    quality = []
    for direction in (-1, 1):
        for i in range(
            mid + direction, len(photos) if direction > 0 else -1, direction
        ):
            j = i - direction
            matrix, stats = align(photos[i], photos[j])
            transforms[i] = transforms[j] @ matrix
            quality.append((i, j, *stats))
    bounds = np.vstack(
        [
            cv2.perspectiveTransform(rectangle(*im.shape[1::-1])[None], m)[0]
            for im, m in zip(photos, transforms)
        ]
    )
    lo, hi = np.floor(bounds.min(axis=0)), np.ceil(bounds.max(axis=0))
    width, height = (hi - lo + 1).astype(int)
    if width <= 0 or height <= 0 or int(width) * int(height) > 25_000_000:
        raise ValueError(
            "Unstable or oversized panorama. Try smaller, better overlapping photos."
        )
    offset = np.eye(3)
    offset[:2, 2] = -lo
    canvas = np.zeros((height, width, 3), np.float32)
    weights = np.zeros((height, width), np.float32)
    for im, m in zip(photos, transforms):
        y, x = np.indices(im.shape[:2])
        weight = np.minimum.reduce(
            [x + 1, y + 1, im.shape[1] - x, im.shape[0] - y]
        ).astype(np.float32)
        canvas += cv2.warpPerspective(
            im * weight[..., None], offset @ m, (width, height)
        )
        weights += cv2.warpPerspective(weight, offset @ m, (width, height))
    result = canvas / np.maximum(weights[..., None], 1e-6)
    return np.clip(result, 0, 255).astype(np.uint8), quality


def demo():
    # %% Inspect the ordered views. Replace paths with your own sequence to repeat the experiment.
    paths = []
    if paths:
        photos = [read_rgb(p) for p in paths]
    else:
        photos = load_samples(
            "opencv/opencv_extra/10e19c33c276d7a5f551120ff3e27e158eb22bea/testdata/stitching/",
            "c084dab5e87d0c7a018fc6ab75e847621f0809b20a968c42bfb5d58b81303f2e boat1.jpg\n"
            "3bb4e222a5879d2555c3f1109e6b77284b418f378db02e6e86cc414f46fb33ad boat2.jpg\n"
            "dd3c5c15bff43782039aeeff19361251ab9d60b3fb6d1195df6b7dc357e33e65 boat3.jpg",
        )
    photos = [
        cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for im in photos
        for s in [min(1, 900 / max(im.shape))]
    ]
    panel("02_views", *[(f"View {i}", im) for i, im in enumerate(photos)])
    # %% Check the inlier counts and reprojection residuals before inspecting the blend.
    panorama, stats = stitch(photos)
    for a, b, n, total, error in stats:
        print(f"View {a} → {b}   {n}/{total} inliers   median residual {error:.2f} px")
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    ax.imshow(panorama)
    ax.axis("off")
    ax.set_title("Registered panorama  /  feather blend", loc="left")
    present(fig, "02_result")
    cv2.imwrite("outputs/panorama.jpg", cv2.cvtColor(panorama, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    demo()

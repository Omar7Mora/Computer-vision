"""Depth from stereo vision | Original Tier 4

Recover dense 3D distance from a rectified left/right image pair. StereoSGBM
matches horizontal patches and regularizes disparity along multiple paths.
For positive baseline B and offset cx_right − cx_left, depth is
f × B / (disparity + offset). Use the calibration for the actual image resolution.

The Middlebury 2014 Motorcycle pair ships with scikit-image. Its reference
disparity allows a pixel-level check. Report coverage alongside error because
occlusion, textureless areas and the left border can produce missing matches.
"""

import cv2
import numpy as np
from skimage import data

from visionlab.common import gray, panel, read_rgb


def disparity(left, right, search=96):
    if left.shape != right.shape or search % 16 or not 0 < search < left.shape[1] - 5:
        raise ValueError(
            "Rectify to equal sizes and use a search width divisible by 16"
        )
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=search,
        blockSize=5,
        P1=8 * 25,
        P2=32 * 25,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=80,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    result = matcher.compute(gray(left), gray(right)).astype(np.float32) / 16
    result[result < 0] = np.nan
    return result


def depth_m(d, focal_px, baseline_mm, offset_px):
    if focal_px <= 0 or baseline_mm <= 0:
        raise ValueError("Use positive focal length and baseline")
    denom = d + offset_px
    return np.divide(
        focal_px * baseline_mm / 1000,
        denom,
        out=np.full(d.shape, np.nan, dtype=float),
        where=denom > 0,
    )


def demo():
    # %% Compute disparity from the rectified images without using reference values.
    left, right, reference = data.stereo_motorcycle()
    d = disparity(left, right)
    depth = depth_m(d, 994.978, 193.001, 31.086)
    panel(
        "11_geometry",
        ("Left view", left),
        ("Right view", right),
        ("Depth (m), near is bright", depth, "magma_r"),
    )
    # %% Score only finite correspondences and report coverage of the labeled region.
    labeled = np.isfinite(reference)
    valid = labeled & np.isfinite(d)
    error = np.where(valid, np.abs(d - reference), np.nan)
    panel(
        "11_matching",
        ("Reference disparity", np.where(labeled, reference, np.nan), "viridis"),
        ("Estimated disparity", d, "viridis"),
        ("Error clipped at 5 px", np.minimum(error, 5), "inferno"),
    )
    print(
        f"Coverage {valid.sum() / labeled.sum():.1%}   MAE {error[valid].mean():.2f} px   over 2 px {(error[valid] > 2).mean():.1%}"
    )
    print(f"Median depth {np.nanmedian(depth):.2f} m")
    np.save("outputs/depth_m.npy", depth)
    # %% Optional experiment — use a rectified stereo pair and your own camera parameters.
    paths = []
    calibration = None
    if paths and calibration:
        result = depth_m(disparity(*map(read_rgb, paths)), *calibration)
        panel("11_upload", ("Depth in meters", result, "magma_r"))


if __name__ == "__main__":
    demo()

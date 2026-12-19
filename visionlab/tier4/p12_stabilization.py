"""Optical flow video stabilization | Original Tier 4

Track Shi–Tomasi corners with pyramidal Lucas–Kanade flow, estimate a robust
camera transform and smooth the cumulative trajectory. Each frame is warped
by the difference between its original and smoothed path. A fixed crop removes
small borders at the expense of field of view.

The test clip adds known shake and a deliberate pan to a real photograph from
scikit-image. We score the center trajectory using the injected motion and actual
correction. A static scene does not test parallax, rolling shutter or independently
moving objects. Use short clips with a textured background and no cuts.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from visionlab.common import gray, panel, present


def motion(previous, current):
    start = cv2.goodFeaturesToTrack(previous, 400, 0.01, 9)
    if start is None or len(start) < 8:
        return np.eye(3), 0
    end, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, start, None)
    valid = status.ravel() == 1
    if valid.sum() < 8:
        return np.eye(3), 0
    transform, inliers = cv2.estimateAffinePartial2D(
        start[valid], end[valid], method=cv2.RANSAC, ransacReprojThreshold=2
    )
    if transform is None or inliers.sum() < 8:
        return np.eye(3), 0
    return np.vstack([transform, [0, 0, 1]]), int(inliers.sum())


def stabilize(frames, radius=6, crop=0.06):
    if len(frames) < 3 or radius < 1 or not 0 <= crop < 0.5:
        raise ValueError(
            "Supply at least three frames, a positive radius and crop in [0,0.5)"
        )
    h, w = frames[0].shape[:2]
    path = [np.eye(3)]
    support = []
    prev = gray(frames[0])
    for frame in frames[1:]:
        current = gray(frame)
        step, count = motion(prev, current)
        path.append(step @ path[-1])
        support.append(count)
        prev = current
    path = np.stack(path)
    # Smooth translation, angle and log scale instead of averaging rotation matrices.
    z = path[:, 0, 0] + 1j * path[:, 1, 0]
    params = np.column_stack(
        [path[:, :2, 2], np.unwrap(np.angle(z)), np.log(np.abs(z))]
    )
    window = np.ones(2 * radius + 1) / (2 * radius + 1)
    padded = np.pad(params, ((radius, radius), (0, 0)), mode="edge")
    smooth = np.column_stack([np.convolve(col, window, "valid") for col in padded.T])
    output, corrections = [], []
    u, v = int(crop * w), int(crop * h)
    for frame, raw, (x, y, angle, logscale) in zip(frames, path, smooth):
        c, s = np.exp(logscale) * np.array([np.cos(angle), np.sin(angle)])
        desired = np.array([[c, -s, x], [s, c, y], [0, 0, 1]])
        correction = desired @ np.linalg.inv(raw)
        corrections.append(correction)
        warped = cv2.warpAffine(frame, correction[:2], (w, h))
        output.append(cv2.resize(warped[v : h - v, u : w - u], (w, h)))
    return output, np.stack(corrections), np.array(support)


def clip(path, limit=180):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames = []
    try:
        for _ in range(limit):
            ok, frame = cap.read()
            if not ok:
                break
            scale = min(1, 800 / max(frame.shape[:2]))
            size = tuple(int(n * scale) // 2 * 2 for n in frame.shape[1::-1])
            frames.append(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames, fps


def write_video(path, frames, fps):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frames[0].shape[1::-1]
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV needs MPEG-4 video support")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def demo():
    # %% Inject repeatable camera shake into a photograph with a slow intentional pan.
    rng = np.random.default_rng(381)
    photo = data.coffee()
    frames, truth = [], []
    for i in range(72):
        matrix = cv2.getRotationMatrix2D((300, 200), rng.normal(0, 0.7), 1)
        matrix[:, 2] += rng.normal(0, 5, 2) + [0.38 * i, 0]
        truth.append(np.vstack([matrix, [0, 0, 1]]))
        frames.append(
            cv2.warpAffine(photo, matrix, (600, 400), borderMode=cv2.BORDER_REFLECT)
        )
    # %% Stabilize the sequence and save a side-by-side MPEG-4 comparison.
    result, corrections, counts = stabilize(frames)
    panel("12_views", ("Input", frames[35]), ("Corrected with 6% crop", result[35]))
    write_video(
        "outputs/comparison.mp4", [np.hstack(pair) for pair in zip(frames, result)], 24
    )
    print("Frames with no reliable motion estimate", np.sum(counts == 0))
    # %% Measure high-frequency jitter by RMS second difference before the display crop.
    fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
    for label, transforms in [
        ("Input", np.stack(truth)),
        ("Stabilized", corrections @ truth),
    ]:
        xy = (transforms @ np.array([300, 200, 1]))[:, :2]
        acceleration = np.diff(xy, n=2, axis=0)
        rms = np.sqrt(np.mean(np.sum(acceleration**2, axis=1)))
        print(f"{label} RMS jitter {rms:.2f} px/frame²")
        ax.plot(xy[:, 0] - 300, label=label)
    ax.set(xlabel="Frame", ylabel="Horizontal displacement (px)")
    ax.legend()
    present(fig, "12_trajectory")
    # %% Optional experiment — export up to 180 frames of a short uploaded clip without audio.
    path = ""
    if path:
        video, fps = clip(path)
        fixed, _, support = stabilize(video)
        Path("outputs").mkdir(exist_ok=True)
        write_video("outputs/stabilized.mp4", fixed, fps)
        print("Skipped motion updates", np.sum(support == 0))


if __name__ == "__main__":
    demo()

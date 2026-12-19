"""Magnetic tile defect localization | Original Tier 4

Locate small cavities called blowholes on manufactured surfaces. Learn a pixel
classifier from multiscale intensity residuals, morphological black hats and
local texture. Fit on whole training images, choose the probability cutoff on
validation masks and score a separate set of tiles. Pixel accuracy would
be misleading because almost all pixels are background.

This is a small experiment on 31 defective and 31 clean images from Huang et al.
The labels cover blowholes only. Separate images need not be from independent
production batches. Validate on new batches before considering factory use.
"""

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from visionlab.common import gray, panel, read_rgb
from visionlab.public import load_samples
from visionlab.tile_data import MANIFEST, ROOT


def pixel_features(image):
    mono = gray(image).astype(np.float32)
    features = []
    for size in (5, 11, 23):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        blackhat = cv2.morphologyEx(mono, cv2.MORPH_BLACKHAT, kernel)
        mean = cv2.blur(mono, (size, size))
        std = np.sqrt(np.maximum(cv2.blur(mono * mono, (size, size)) - mean**2, 0))
        features.extend(
            [
                blackhat,
                mean - mono,
                (mean - mono) / (std + 1),
                std,
                cv2.blur(blackhat, (5, 5)),
            ]
        )
    # A cavity tends to be darker in multiple directions. A scratch or border
    # is usually dark along its length too. Inspect opposite pairs of neighbors.
    for radius in (4, 8, 14):
        smooth = cv2.GaussianBlur(mono, (0, 0), radius / 4)
        contrasts = []
        for dx, dy in [(radius, 0), (0, radius), (radius, radius), (-radius, radius)]:
            kernel = np.zeros((radius * 2 + 1, radius * 2 + 1), np.float32)
            kernel[radius + dy, radius + dx] = kernel[radius - dy, radius - dx] = 0.5
            contrasts.append(cv2.filter2D(smooth, -1, kernel) - smooth)
        features.extend(
            [
                np.min(contrasts, axis=0),
                np.mean(contrasts, axis=0),
                np.std(contrasts, axis=0),
            ]
        )
    return np.stack(features, axis=-1)


def fit_pixels(samples):
    rng = np.random.default_rng(381)
    x, y = [], []
    for image, mask in samples:
        features = pixel_features(image)
        # Include rare positives, random background and difficult dark texture.
        negatives = np.flatnonzero(~mask)
        hard = negatives[np.argsort(features[:, :, 5].ravel()[negatives])[-400:]]
        choice = np.unique(
            np.r_[
                np.flatnonzero(mask), hard, rng.choice(negatives, 1200, replace=False)
            ]
        )
        x.append(features.reshape(-1, features.shape[-1])[choice])
        y.append(mask.ravel()[choice])
    forest = RandomForestClassifier(
        n_estimators=50, min_samples_leaf=3, max_depth=14, random_state=381, n_jobs=2
    )
    return forest.fit(np.vstack(x), np.concatenate(y))


def heatmap(model, image):
    x = pixel_features(image)
    scores = model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2])
    return cv2.GaussianBlur(scores, (5, 5), 1)


def segment(scores, threshold):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (scores >= threshold).astype(np.uint8)
    )
    keep = stats[:, cv2.CC_STAT_AREA] >= 16
    keep[0] = False
    return keep[labels]


def metrics(samples, maps, threshold):
    hits, union, fp, miss = 0, 0, 0, 0
    for (_, mask), scores in zip(samples, maps):
        prediction = segment(scores, threshold)
        overlap = (prediction & mask).sum()
        hits += overlap
        union += (prediction | mask).sum()
        fp += int(prediction.any() and not mask.any())
        miss += int(mask.any() and not overlap)
    return hits / max(union, 1), fp, miss


def demo():
    # %% Split fixed image pairs into training, validation and test groups before pixel sampling.
    files = load_samples(ROOT, MANIFEST)
    samples = [(im, gray(mask) > 127) for im, mask in zip(files[::2], files[1::2])]
    # Keep nearby frame numbers together. The final 14 were reserved after
    # model development and are separated by >250 frame IDs from earlier data.
    val_ids = [3, 4, 10, 15, 16, 18, 21, 22, *range(40, 48)]
    train = [sample for i, sample in enumerate(samples[:48]) if i not in val_ids]
    val = [samples[i] for i in val_ids]
    test = samples[48:]
    panel(
        "13_training",
        ("Defective surface", train[0][0]),
        ("Annotation", train[0][1]),
        ("Clean surface", train[-1][0]),
    )
    # %% Train the forest and select a threshold that balances mask overlap and false alarms.
    model = fit_pixels(train)
    validation = [heatmap(model, image) for image, _ in val]

    def quality(t):
        overlap, alarms, _ = metrics(val, validation, t)
        return overlap - 0.25 * alarms / 8

    threshold = max(np.arange(0.15, 0.91, 0.05), key=quality)
    print(f"Selected threshold {threshold:.2f}")
    # %% Evaluate on unseen tiles. A missed tile has no overlap with its annotated cavity.
    maps = [heatmap(model, image) for image, _ in test]
    iou, false_alarms, missed = metrics(test, maps, threshold)
    print(
        f"Pixel IoU {iou:.3f}   Dice {2 * iou / (1 + iou):.3f}   clean tiles flagged {false_alarms}/7   missed defects {missed}/7"
    )
    views = []
    for i in [0, 1, 7]:
        image, mask = test[i]
        marked = image.copy()
        marked[segment(maps[i], threshold)] = (255, 65, 45)
        views.extend(
            [
                ("Source", image),
                ("Ground truth", mask),
                ("Score", maps[i], "inferno"),
                ("Prediction", marked),
            ]
        )
    panel("13_test", *views, cols=4)
    # %% Optional experiment — inspect a new tile at a comparable magnification.
    path = ""
    if path:
        image = read_rgb(path)
        scores = heatmap(model, image)
        panel(
            "13_upload",
            ("Input", image),
            ("Score", scores, "inferno"),
            ("Mask", segment(scores, threshold)),
        )


if __name__ == "__main__":
    demo()

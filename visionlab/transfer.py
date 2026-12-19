"""Transfer learning with a frozen ImageNet feature extractor and a trained linear head."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from visionlab.common import panel, present
from visionlab.public import fetch


def backbone():
    base = (
        "DeepScale/SqueezeNet/51147dc0681638c28aad593b9e923f3500117125/SqueezeNet_v1.1/"
    )
    proto = fetch(
        base + "deploy.prototxt",
        "d041bfb2ab4b32fda4ff6c6966684132f2924e329916aa5bfe9285c6b23e3d1c",
    )
    model = fetch(
        base + "squeezenet_v1.1.caffemodel",
        "72b912ace512e8621f8ff168a7d72af55910d3c7c9445af8dfbff4c2ee960142",
    )
    return cv2.dnn.readNetFromCaffe(str(proto), str(model))


def encode(net, images, spatial=1):
    features = []
    for start in range(0, len(images), 32):
        # SqueezeNet Caffe expects mean-subtracted BGR at the input.
        batch = [
            cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) if im.ndim == 2 else im
            for im in images[start : start + 32]
        ]
        net.setInput(
            cv2.dnn.blobFromImages(
                batch, size=(128, 128), mean=(104, 117, 123), swapRB=True
            )
        )
        maps = net.forward("fire9/concat")
        if spatial == 1:
            features.extend(maps.mean(axis=(2, 3)))
        else:
            # Keep approximate stroke positions for handwritten characters.
            bins = [
                tile.mean(axis=(2, 3))
                for row in np.array_split(maps, spatial, axis=2)
                for tile in np.array_split(row, spatial, axis=3)
            ]
            features.extend(np.concatenate(bins, axis=1))
    return np.asarray(features)


def train_head(features, labels):
    head = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.02, class_weight="balanced", max_iter=600, random_state=381
        ),
    )
    with threadpool_limits(limits=1, user_api="blas"):
        return head.fit(features, labels)


def evaluate(name, images, target, predictions, labels):
    print(
        classification_report(
            target, predictions, target_names=labels, zero_division=0, digits=3
        )
    )
    large = len(labels) > 6
    fig, ax = plt.subplots(figsize=(10, 9) if large else (5, 4), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        target,
        predictions,
        display_labels=labels,
        ax=ax,
        cmap="Blues",
        colorbar=False,
        include_values=not large,
        xticks_rotation=90 if large else 0,
    )
    ax.set_title(f"Test set  /  {accuracy_score(target, predictions):.1%} correct")
    present(fig, name + "_matrix")
    errors = np.flatnonzero(target != predictions)
    if len(errors):
        panel(
            name + "_errors",
            *[
                (f"{labels[target[i]]} → {labels[predictions[i]]}", images[i])
                for i in errors[:6]
            ],
        )
    return accuracy_score(target, predictions)

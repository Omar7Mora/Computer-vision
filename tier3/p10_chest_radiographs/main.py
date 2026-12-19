"""Chest radiograph screening benchmark | Catalog 18

This is an educational comparison on PneumoniaMNIST (MedMNIST v2, Yang et al.,
based on Kermany et al.). It uses 28 × 28 pediatric X-rays. No clinical use,
diagnostic decisions or identifiable patient uploads. The small images and
source-specific acquisition conditions severely limit generalization.

The published validation partition selects the operating point. Report both
sensitivity and specificity on the untouched test set because prevalence differs
across partitions. The threshold has no clinical interpretation.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from visionlab.common import panel
from visionlab.public import fetch
from visionlab.transfer import backbone, encode, evaluate, train_head


def radiographs():
    # Mirror matches the MedMNIST published MD5 28209eda62fecd6e6a2d98b1501bb15f.
    path = fetch(
        "Longer430/medaudit-pneumoniamnist/894ebdc938c1239243fc46be1959186c035e7df9/data/raw/pneumoniamnist.npz",
        "e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8",
    )
    with np.load(path, allow_pickle=False) as data:
        return [
            (data[p + "_images"], data[p + "_labels"].ravel())
            for p in ("train", "val", "test")
        ]


def demo():
    # %% Check class balance and image resolution before fitting the head.
    (train, y), (val, v), (test, target) = radiographs()
    names = ["Normal", "Pneumonia"]
    for part, labels in zip(("train", "validation", "test"), (y, v, target)):
        print(part, dict(zip(names, np.bincount(labels).tolist())))
    panel("10_xrays", *[(names[k], train[y == k][0]) for k in range(2)])
    # %% Freeze SqueezeNet and fit a class-balanced logistic head on training images.
    net = backbone()
    head = train_head(encode(net, train), y)
    scores = head.predict_proba(encode(net, val))[:, 1]
    fpr, tpr, thresholds = roc_curve(v, scores)
    cutoff = thresholds[np.argmax(tpr - fpr)]
    print(
        f"Validation threshold maximizing sensitivity + specificity − 1 = {cutoff:.3f}"
    )
    # %% Lock the threshold and measure errors on the official test split.
    scores = head.predict_proba(encode(net, test))[:, 1]
    predicted = (scores >= cutoff).astype(int)
    evaluate("10_xrays", test, target, predicted, names)
    tn, fp, fn, tp = confusion_matrix(target, predicted).ravel()
    print(
        f"ROC AUC {roc_auc_score(target, scores):.3f}   Sensitivity {tp / (tp + fn):.3f}   Specificity {tn / (tn + fp):.3f}"
    )
    print(f"Missed positives {fn}   False positives {fp}")


if __name__ == "__main__":
    demo()

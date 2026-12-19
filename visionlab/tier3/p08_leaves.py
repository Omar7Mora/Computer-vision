"""Potato leaf disease | Catalog 13

Can a frozen CNN distinguish early blight from late blight better than color and texture?
This small PlantVillage experiment uses 30 distinct leaf IDs per class, one image per
ID from the source leaf-map. Field backgrounds, cultivars and local Egyptian conditions
may differ. This exercise does not establish field accuracy.

Try your own close-up with a single leaf on a neutral background. The model always
selects one of three labels, even for crops outside its training distribution.
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from visionlab.common import gray, panel, read_rgb
from visionlab.leaf_data import MANIFEST, ROOT
from visionlab.public import load_samples
from visionlab.transfer import backbone, encode, evaluate, train_head


def descriptor(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    color = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    texture = local_binary_pattern(gray(image), 8, 1, "uniform")
    counts = np.bincount(texture.ravel().astype(int), minlength=10)
    return np.r_[color / color.sum(), counts / counts.sum()]


def demo():
    # %% Inspect the three classes and reserve ten distinct leaves per class.
    names = ["Healthy", "Early blight", "Late blight"]
    images = np.stack(load_samples(ROOT, MANIFEST))
    labels = np.repeat(np.arange(3), 30)
    train, test = train_test_split(
        np.arange(len(images)), test_size=30, stratify=labels, random_state=381
    )
    panel("08_leaves", *[(names[k], images[30 * k]) for k in range(3)])
    # %% Establish a baseline with hue, saturation and uniform local binary patterns.
    x = np.stack([descriptor(im) for im in images])
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    knn.fit(x[train], labels[train])
    baseline = knn.score(x[test], labels[test])
    print(f"5-NN test accuracy {baseline:.1%}")
    # %% Fit a linear classifier on frozen features and compare on exactly the same leaves.
    net = backbone()
    z = encode(net, images)
    head = train_head(z[train], labels[train])
    score = evaluate(
        "08_leaves", images[test], labels[test], head.predict(z[test]), names
    )
    print(f"CNN minus baseline {100 * (score - baseline):+.1f} percentage points")
    # %% Optional experiment — set the path to an uploaded leaf photo.
    path = ""
    if path:
        leaf = read_rgb(path)
        label = head.predict(encode(net, [leaf]))[0]
        panel("08_upload", (names[label], leaf))


if __name__ == "__main__":
    demo()

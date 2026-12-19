"""Handwritten Arabic characters | Catalog 14

Recognize all 28 isolated letters in the Arabic Handwritten Characters Dataset
(AHCD, El-Sawy, Loey and El-Bakry). Keep disconnected dots when cropping each
glyph. A bounding box around just the largest component can change the letter.

The evaluation uses the published train/test partition. Latin transliterations keep
the plots readable without a special font. The input is one character per image.
Joining strokes and word segmentation would require a different model.
"""

from zipfile import ZipFile

import cv2
import numpy as np

from visionlab.common import gray, panel, read_rgb
from visionlab.public import fetch
from visionlab.transfer import backbone, encode, evaluate, train_head

LETTERS = [
    "alif",
    "ba",
    "ta",
    "tha",
    "jim",
    "ha",
    "kha",
    "dal",
    "dhal",
    "ra",
    "zay",
    "sin",
    "shin",
    "sad",
    "dad",
    "taa",
    "zaa",
    "ayn",
    "ghayn",
    "fa",
    "qaf",
    "kaf",
    "lam",
    "mim",
    "nun",
    "haa",
    "waw",
    "ya",
]
GLYPHS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def ahcd():
    path = fetch(
        "mloey/Arabic-Handwritten-Characters-Dataset/13dd6509a70442d5cb81a687c4dbb28d5de78882/Arabic Handwritten Characters Dataset CSV.zip",
        "3dcf2ed8f57a5914078929a53a6302aeb1b065ffec5f0dd92b3b463a121d0161",
    )
    with ZipFile(path) as z:

        def read(prefix):
            name = next(n for n in z.namelist() if n.startswith(prefix))
            with z.open(name) as file:
                return np.loadtxt(file, dtype=np.uint8, delimiter=",")

        def split(part):
            # CSV pixels were flattened in column-major order.
            return read(f"csv{part}Images").reshape(-1, 32, 32).transpose(
                0, 2, 1
            ), read(f"csv{part}Label").astype(int) - 1

        return split("Train"), split("Test")


def glyph(image):
    _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.median(mask) == 255:
        mask = 255 - mask
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if not len(areas):
        raise ValueError("No ink detected")
    keep = np.flatnonzero(areas >= max(1, 0.01 * areas.max())) + 1
    ink = (np.isin(ids, keep) * 255).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(ink)
    side = max(w, h) + 4
    box = np.zeros((side, side), np.uint8)
    a, b = (side - w) // 2, (side - h) // 2
    box[b : b + h, a : a + w] = ink[y : y + h, x : x + w]
    return cv2.resize(box, (48, 48))


def demo():
    # %% Load AHCD and inspect raw samples alongside their normalized glyphs.
    (train, y), (test, target) = ahcd()
    usable = np.ptp(train, axis=(1, 2)) > 0
    print("Blank training rows excluded", np.flatnonzero(~usable))
    train, y = train[usable], y[usable]
    print("Train and test sizes", len(train), len(test))
    panel(
        "09_glyphs",
        *[
            (LETTERS[y[i]], f(train[i]))
            for f in (lambda a: a, glyph)
            for i in [1, 2, 3, 6]
        ],
        cols=4,
    )
    # %% Pool the feature maps in four quadrants so that dots above and below remain distinct.
    net = backbone()
    x = encode(net, [glyph(im) for im in train], spatial=2)
    head = train_head(x, y)
    # %% Evaluate on the official test partition. Error captions read truth → prediction.
    predictions = head.predict(encode(net, [glyph(im) for im in test], spatial=2))
    evaluate("09_arabic", test, target, predictions, LETTERS)
    # %% Optional experiment — set a path to one tightly cropped isolated character.
    path = ""
    if path:
        sample = glyph(gray(read_rgb(path)))
        k = head.predict(encode(net, [sample], spatial=2))[0]
        print(GLYPHS[k], LETTERS[k])
        panel("09_upload", (LETTERS[k], sample))


if __name__ == "__main__":
    demo()

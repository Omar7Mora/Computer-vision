"""High dynamic range fusion | Catalog 10

Recover scene detail from a tripod exposure bracket. The example uses five frames
from Paul Debevec's Memorial Church sequence distributed by OpenCV Extra. The
source list gives reciprocal exposure times. We approximate the response as a
power law, prefer midtones, and use a global Reinhard curve on luminance.

Use fixed ISO, aperture, white balance and alignment. Camera processing, clipping
at every exposure and moving subjects can cause color shifts or ghosts. The
coverage check measures usable observations, not perceived tone-map quality.
"""

import numpy as np

from visionlab.common import panel, read_rgb
from visionlab.public import load_samples


def fuse(images, seconds, gamma=2.2):
    t = np.asarray(seconds, np.float32)
    if (
        len(images) < 3
        or len(images) != len(t)
        or not np.all(np.isfinite(t) & (t > 0))
        or gamma <= 0
    ):
        raise ValueError(
            "Provide at least three images with positive exposure times and gamma"
        )
    z = np.stack(images).astype(np.float32) / 255
    weights = 1 - abs(2 * z - 1)
    linear = z**gamma / t[:, None, None, None]
    total = weights.sum(axis=0)
    hdr = np.divide(
        (linear * weights).sum(axis=0),
        total,
        out=linear[t.argmin()].copy(),
        where=total > 0,
    )
    usable = ((z > 0.04) & (z < 0.96)).all(axis=3)
    return hdr, usable


def tone_map(hdr, key=0.18):
    light = hdr @ np.float32([0.2126, 0.7152, 0.0722])
    scale = key / np.exp(np.log(light + 1e-7).mean())
    mapped = hdr * scale / (1 + scale * light[..., None])
    return np.round(255 * np.clip(mapped, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def demo():
    # %% Read the aligned sequence. To use a new bracket, replace paths and seconds together.
    paths = []
    seconds = [16, 2, 0.25, 1 / 32, 1 / 256]
    if paths:
        images = [read_rgb(p) for p in paths]
    else:
        images = load_samples(
            "opencv/opencv_extra/10e19c33c276d7a5f551120ff3e27e158eb22bea/testdata/cv/hdr/exposures/",
            "f322820c5a592e35e9e54c2c3fa6db702e64deab731046774fdf5791c85b7668 memorial01.png\n"
            "326384a5efbddd0c38708f3bd93fe319d1c9c164251fd3f4ca102a0e931bbfdb memorial04.png\n"
            "9778b4b0dae9a76eb94ff3aace256edf53d911db1d666e29d46106f6d4dc84fd memorial07.png\n"
            "568c1794c787a543134764f4edf23bd04ff88cee63ffec7e776c6f78083d0755 memorial10.png\n"
            "b8fd60155c4f721d49406d184aa7212c45e8681f321d813d33c1bb9fd703eff3 memorial13.png",
        )
    panel(
        "06_bracket",
        *[(f"{sec:g} seconds", im) for im, sec in zip(images, seconds)],
        cols=5,
    )
    # %% Compare shadow and highlight coverage against the middle exposure.
    hdr, usable = fuse(images, seconds)
    mid = len(images) // 2
    panel(
        "06_fusion",
        ("Middle exposure", images[mid]),
        ("Usable frame count", usable.sum(axis=0), "viridis"),
        ("Reinhard tone map", tone_map(hdr)),
    )
    print(
        f"Pixels with usable RGB   middle {usable[mid].mean():.1%}   bracket {usable.any(axis=0).mean():.1%}"
    )
    np.save("outputs/radiance.npy", hdr)


if __name__ == "__main__":
    demo()

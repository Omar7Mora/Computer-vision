"""Offline regression checks, including failure modes that a final picture can hide."""

import cv2
import numpy as np
import pytest
from skimage import data

from tier1.p01_document_scanner.main import scan
from tier1.p02_panorama_stitcher.main import stitch
from tier1.p03_egyptian_coin_counter.main import count_coins, tabletop
from tier1.p04_bubble_sheet_grader.main import KEY, grade, template
from tier2.p05_produce_sizing.main import measure
from tier2.p06_hdr_fusion.main import fuse, tone_map
from tier2.p07_ar_exhibit_guide.main import DICTIONARY, annotate
from tier3.p08_potato_leaf_disease.main import descriptor
from tier3.p09_arabic_ocr.main import glyph
from tier4.p11_stereo_depth.main import depth_m, disparity
from tier4.p12_video_stabilization.main import clip, stabilize, write_video
from tier4.p13_industrial_defects.main import metrics, segment
from visionlab.calibration import calibrate
from visionlab.geometry import photograph, rectangle
from visionlab.transfer import train_head


def test_scanner_finds_perspective_corners():
    corners = np.float32([[95, 25], [416, 49], [456, 321], [36, 292]])
    photo = photograph(np.full((280, 390, 3), 230, np.uint8), corners, (500, 360))
    _, points, _, result = scan(photo, (390, 280))
    assert np.max(np.linalg.norm(points - corners, axis=1)) < 4
    assert result.shape == (280, 390)
    assert set(np.unique(result)) <= {0, 255}


def test_scanner_rejects_blank():
    with pytest.raises(ValueError, match="page boundary"):
        scan(np.zeros((200, 300, 3), np.uint8))


def test_stitch_three_overlapping_crops():
    photo = data.coffee()
    output, quality = stitch([photo[:, i : i + 320] for i in (0, 140, 280)])
    assert abs(output.shape[1] - 600) < 6
    assert all(n >= 10 and error < 1 for _, _, n, _, error in quality)


def test_coin_values_and_reference():
    image, expected = tabletop()
    _, _, found = count_coins(image)
    assert sorted(v for _, v in found) == sorted(expected)
    with pytest.raises(ValueError, match="disk"):
        count_coins(np.full_like(image, 120))


def test_grader_flags_blanks_and_double_marks():
    responses = list(KEY)
    responses[:2] = ["", "AD"]
    photo = photograph(
        template(responses), [[80, 75], [668, 103], [706, 908], [47, 872]], (790, 970)
    )
    decisions, ratios, _ = grade(photo)
    assert "".join(decisions) == "??" + KEY[2:]
    assert (ratios[1] > 0.55).sum() == 2


def test_calibration_recovers_synthetic_camera():
    board = (np.indices((7, 10)).sum(axis=0) % 2 * 255).astype(np.uint8)
    board = cv2.resize(board, (600, 420), interpolation=cv2.INTER_NEAREST)
    board = cv2.cvtColor(board, cv2.COLOR_GRAY2RGB)
    K = np.float64([[700, 0, 320], [0, 700, 240], [0, 0, 1]])
    points = np.float32([[-120, -84, 0], [120, -84, 0], [120, 84, 0], [-120, 84, 0]])
    views = []
    for i in range(9):
        r = np.float64([0.24 * np.sin(i), 0.35 * np.cos(i), 0.03 * i])
        t = np.float64([0, 0, 440 + 10 * i])
        corners = cv2.projectPoints(points, r, t, K, None)[0]
        H = cv2.getPerspectiveTransform(rectangle(600, 420), corners)
        views.append(
            cv2.warpPerspective(board, H, (640, 480), borderValue=(220, 220, 220))
        )
    fit, _, rms = calibrate(views)
    assert rms < 1 and abs(fit[0, 0] - 700) < 30


def test_fruit_scale():
    board = np.full((561, 801, 3), 255, np.uint8)
    cv2.rectangle(board, (0, 0), (800, 560), (20, 75, 230), 24)
    cv2.circle(board, (400, 280), 100, (195, 45, 30), -1)
    K = np.float64([[900, 0, 400], [0, 900, 280], [0, 0, 1]])
    _, _, sizes = measure(board, K, np.zeros(5))
    np.testing.assert_allclose(sizes, [[50, 50]], atol=0.5)


def test_hdr_radiometry_and_invalid_time():
    times = [0.25, 1, 4]
    rgb = np.array([0.01, 0.2, 0.45])
    exposures = [
        np.uint8(np.round(255 * np.minimum(1, rgb * t) ** (1 / 2.2)))[None, None, :]
        for t in times
    ]
    hdr, _ = fuse(exposures, times)
    np.testing.assert_allclose(hdr[0, 0], rgb, atol=0.005)
    assert tone_map(hdr).dtype == np.uint8
    with pytest.raises(ValueError):
        fuse(exposures, [1, 0, 2])


def test_ar_translation_and_no_marker():
    tag = cv2.aruco.generateImageMarker(DICTIONARY, 7, 160)
    K = np.float64([[800, 0, 160], [0, 800, 160], [0, 0, 1]])
    view = np.full((320, 320, 3), 255, np.uint8)
    assert not annotate(view, K, None, 80)[1]
    view[80:240, 80:240] = tag[:, :, None]
    _, poses = annotate(view, K, None, 80)
    assert abs(poses[7][1][2, 0] - 400) < 4


def test_leaf_feature_normalization():
    x = descriptor(data.coffee())
    assert x.shape == (58,)
    np.testing.assert_allclose([x[:48].sum(), x[48:].sum()], [1, 1])


def test_ocr_keeps_detached_dot_and_rejects_empty():
    char = np.zeros((40, 40), np.uint8)
    char[25:29, 5:35] = 255
    char[9:13, 15:19] = 255
    assert cv2.connectedComponents((glyph(char) > 128).astype(np.uint8))[0] == 3
    np.testing.assert_array_equal(glyph(char), glyph(255 - char))
    with pytest.raises(ValueError):
        glyph(np.zeros_like(char))


def test_class_balanced_head_learns_separable_labels():
    head = train_head(np.array([[-2], [-1], [1], [1], [2], [3]]), [0, 0, 1, 1, 1, 1])
    assert head.predict([[-3], [3]]).tolist() == [0, 1]


def test_stereo_translation_and_units():
    left = np.random.default_rng(42).integers(0, 256, (120, 240, 3), np.uint8)
    right = np.roll(left, -12, axis=1)
    d = disparity(left, right, 32)
    assert abs(np.nanmedian(d) - 12) < 0.15
    z = depth_m(np.array([12, np.nan]), 800, 100, 4)
    assert z[0] == 5 and np.isnan(z[1])


def test_stabilization_and_video_roundtrip(tmp_path):
    photo = cv2.resize(data.coffee(), (320, 200))
    shake = np.array([0, 5, -4, 6, -3, 3, 0])
    frames = [np.roll(photo, i, axis=1) for i in shake]
    fixed, correction, support = stabilize(frames, radius=2)
    assert np.all(support > 8)
    assert np.std(shake + correction[:, 0, 2]) < np.std(shake) * 0.5
    path = tmp_path / "test.mp4"
    write_video(path, fixed, 20)
    read, fps = clip(path)
    assert len(read) == 7 and fps == pytest.approx(20)


def test_mask_metrics_ignore_speckles_and_report_misses():
    scores = np.zeros((20, 20))
    scores[3:8, 4:9] = 0.8
    scores[0, 0] = 1
    mask = segment(scores, 0.6)
    assert mask.sum() == 25
    blank = np.zeros_like(mask)
    assert metrics([(None, mask), (None, blank)], [scores, scores], 0.6) == (0.5, 1, 0)
    assert metrics([(None, mask)], [scores], 0.95) == (0, 0, 1)

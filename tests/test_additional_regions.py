"""Two panels that share two regions placed differently: the pair matcher
keeps one transform, and `_additional_regions` reports the other region.

Known positive: `10.1073--pnas.2509165123` Fig 7 F vs G (two strips of one
micrograph, the upper 15 px out of step with the lower); reproduced here in
synthetic pixels."""
import cv2
import numpy as np
import pytest

from metascience_observatory_image_analysis.image_forensics import image_analysis as IA


def _texture(seed, shape=(320, 520)):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, shape, dtype=np.uint8), (0, 0), 1.6)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _fit(a, b):
    sift = cv2.SIFT_create()
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    pa = np.float32([k.pt for k in ka])
    pb = np.float32([k.pt for k in kb])
    good = IA._good_matches(da, db, cv2.NORM_L2, cv2, IA.KEYPOINT_MODE_PLAIN)
    cv2.setRNGSeed(0)
    M, _mask = cv2.estimateAffinePartial2D(
        np.float32([pa[m.queryIdx] for m in good]).reshape(-1, 1, 2),
        np.float32([pb[m.trainIdx] for m in good]).reshape(-1, 1, 2),
        method=cv2.RANSAC, ransacReprojThreshold=IA._RANSAC_REPROJ_PX)
    return pa, pb, good, M


def _two_strips(second_dy):
    """b = unrelated texture carrying two strips of a: the lower one moved
    by (40, 0), the upper one by (40, second_dy)."""
    a, b = _texture(1), _texture(2)
    b[180:310, 60:500] = a[180:310, 20:460]
    b[20 + second_dy:150 + second_dy, 60:500] = a[20:150, 20:460]
    return a, b


def test_second_strip_at_another_offset_is_reported():
    a, b = _two_strips(second_dy=15)
    pa, pb, good, M = _fit(a, b)
    extra = IA._additional_regions(pa, pb, good, M, a.shape[::-1], b.shape[::-1], cv2,
                                   gray_a=a, gray_b=b)
    assert len(extra) == 1
    region = extra[0]
    assert region["n_inliers"] >= IA._MIN_INLIERS
    assert region["offset_from_first_px"] == pytest.approx(15, abs=2)
    # The two transforms are the two strips, whichever won the first fit.
    shifts = sorted([round(float(M[1, 2])), round(region["affine"][1][2])])
    assert shifts == [0, 15]
    x0, y0, x1, y1 = region["inlier_box_b"]
    assert x1 - x0 > 300 and y1 - y0 < 140
    assert region["grain_residual_r"] is not None and region["grain_residual_r"] > 0.5


def test_one_region_reports_nothing_further():
    a, b = _two_strips(second_dy=0)          # both strips under one transform
    pa, pb, good, M = _fit(a, b)
    assert IA._additional_regions(pa, pb, good, M, a.shape[::-1], b.shape[::-1], cv2) == []


def test_unrelated_leftovers_report_nothing():
    a, b = _texture(1), _texture(2)
    b[180:310, 60:500] = a[180:310, 20:460]
    pa, pb, good, M = _fit(a, b)
    assert IA._additional_regions(pa, pb, good, M, a.shape[::-1], b.shape[::-1], cv2) == []


def test_no_first_fit_reports_nothing():
    assert IA._additional_regions(np.zeros((0, 2)), np.zeros((0, 2)), [], None,
                                  (10, 10), (10, 10), cv2) == []

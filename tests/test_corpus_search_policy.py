"""The corpus search policy: which classes are matched fuzzily, and the exact /
near-exact route that exact-only classes (Blots) keep."""
import hashlib

import cv2
import numpy as np

from metascience_observatory_image_analysis.image_forensics import corpus_search_policy as P

CLASS_NAMES = ["Blots", "Graphs", "Microscopy", "Body Imaging", "Flow Cytometry"]


def blot(layout_seed: int, grain_seed: int, shape=(220, 360)) -> np.ndarray:
    """A blot-like panel: dark bands in lanes on a light film, plus film grain.
    `layout_seed` fixes where the bands are; `grain_seed` the grain."""
    h, w = shape
    layout, grain = np.random.default_rng(layout_seed), np.random.default_rng(grain_seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    image = np.full((h, w), 205.0)
    for row in (0.3, 0.62):
        for lane in range(7):
            cx, cy = (lane + 0.7) * w / 7.6, row * h + layout.normal(0, 2)
            strength = layout.uniform(40, 150)
            image -= strength * np.exp(-((xx - cx) ** 2 / (2 * 14.0 ** 2) + (yy - cy) ** 2 / (2 * 5.0 ** 2)))
    image += cv2.GaussianBlur(grain.normal(0, 1, (h, w)), (0, 0), 6) * 25      # uneven film background
    image += grain.normal(0, 7.0, (h, w))                                       # pixel-scale grain
    return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def resave(bgr: np.ndarray, quality: int = 85) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def sha(bgr: np.ndarray) -> np.ndarray:
    return np.frombuffer(hashlib.sha256(repr(bgr.shape).encode() + bgr.tobytes()).digest(), np.uint8)


def test_policy_names_blots_and_treats_a_mixed_pair_as_blot():
    assert P.EXACT_ONLY_CLASSES == frozenset({"Blots"})
    assert not P.fuzzy_searchable("Blots")
    for name in ("Microscopy", "Body Imaging", "Flow Cytometry", "Graphs", "untyped", "", None):
        assert P.fuzzy_searchable(name)
    assert P.pair_fuzzy_searchable("Microscopy", "Body Imaging")
    assert not P.pair_fuzzy_searchable("Blots", "Microscopy") and not P.pair_fuzzy_searchable(None, "Blots")
    mask = P.fuzzy_mask(np.asarray([-1, 0, 1, 2, 3, 4, 0], np.int8), CLASS_NAMES)
    assert mask.tolist() == [True, False, True, True, True, True, False]
    assert P.FUZZY_REASON == "blot_fuzzy_match" and P.EXACT_ROUTES == ("exact_pixels", "near_exact")


def test_grain_floor_is_the_detectors_own():
    from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
    assert P.grain_floor() == IA._GRAIN_SAME_SOURCE_MIN


def test_identical_pixels_pair_only_across_papers_and_only_with_an_exact_only_panel():
    a, b, c = blot(1, 1), blot(2, 2), blot(3, 3)
    #            0     1     2     3     4     5      6
    panels = [a,    a,    a,    b,    b,    c,     c]
    paper = np.asarray([10, 10, 11, 20, 21, 30, 31])      # 0 and 1: one article (two versions)
    eligible = np.asarray([True, True, True, True, False, False, False])
    pairs, n_papers = P.identical_pixel_pairs(np.stack([sha(p) for p in panels]), paper, eligible)
    # same paper never pairs; a mixed pair (3 Blots, 4 not) pairs; two non-blot panels do not
    assert pairs.tolist() == [[0, 2], [1, 2], [3, 4]]
    assert n_papers.tolist() == [2, 2, 2, 2, 2, 2, 2]


def test_near_exact_candidates_are_exact_and_cross_paper():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(6, 32)).astype(np.float32)
    d[1] = d[0] + 0.01 * rng.normal(size=32)          # near-identical, another paper
    d[2] = d[0]                                       # identical, SAME paper as 0
    d[5] = np.nan                                     # a broken row matches nothing
    paper = np.asarray([1, 2, 1, 3, 4, 5])
    i, j, s = P.near_exact_candidates(d.astype(np.float16), paper, floor=0.98, block=2)
    assert list(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 2)] and (s >= 0.98).all()


def test_exact_copy_and_recompressed_copy_pass_and_a_lookalike_fails():
    original = blot(layout_seed=5, grain_seed=11)
    # (a) an exact copy is the hash route
    pairs, _ = P.identical_pixel_pairs(np.stack([sha(original), sha(original.copy())]),
                                       np.asarray([1, 2]), np.asarray([True, True]))
    assert pairs.tolist() == [[0, 1]]
    # (b) the same picture saved again as JPEG: near-exact
    saved = P.confirm_near_exact(original, resave(original, 85))
    assert saved["near_exact"], saved
    assert saved["grain_residual_r"] >= P.grain_floor() and saved["matched_frac"] >= P.NEAR_EXACT["matched_frac"]
    # (c) the same band layout on another film: shares layout, not grain
    lookalike = P.confirm_near_exact(original, blot(layout_seed=5, grain_seed=12))
    assert not lookalike["near_exact"], lookalike
    # ...and it is the GRAIN rule that refuses it: the perceptual hash calls the two the same picture
    assert lookalike["tier"] == 3 and lookalike["reason"] == "grain_not_shared"
    assert lookalike["grain_residual_r"] < P.grain_floor()


def test_an_enlarged_or_partial_or_blank_panel_is_not_near_exact():
    original = blot(layout_seed=6, grain_seed=21)
    enlarged = cv2.resize(original, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    assert not P.confirm_near_exact(original, enlarged)["near_exact"]
    half = np.ascontiguousarray(original[:, :original.shape[1] // 2])
    assert not P.confirm_near_exact(original, half)["near_exact"]
    blank = np.full_like(original, 240)
    assert P.confirm_near_exact(blank, blank.copy()) == {
        "near_exact": False, "reason": "near_constant_panel", "grain_floor": P.grain_floor()}


def test_a_supplied_match_is_read_not_recomputed():
    a = blot(7, 31)
    tier4 = {"tier": 4, "kind": "transformed_match", "scale": 1.0, "rotation_deg": 180.0, "flip": True,
             "matched_frac": 0.9, "matched_frac_a": 0.85, "grain_residual_r": 0.6, "n_inliers": 80}

    def verdict(**change):
        return P.confirm_near_exact(a, a, {"outcome": "hit_tier4", "independent": {"tier3": [], "tier4": [{**tier4, **change}]}})

    assert verdict()["near_exact"]                                   # a pure flip / half turn is allowed
    assert verdict(rotation_deg=34.0)["reason"] == "rotated"
    assert verdict(scale=1.5)["reason"] == "scale_outside_near_identity"
    assert verdict(matched_frac_a=0.5)["reason"] == "match_covers_part_of_a_panel"
    assert verdict(grain_residual_r=0.1)["reason"] == "grain_not_shared"
    assert verdict(grain_residual_r=None)["reason"] == "grain_unmeasured"
    # the detector's furniture name for a static elongated match does not veto an exact copy
    assert verdict(kind="chart_furniture")["near_exact"]
    assert P.confirm_near_exact(a, a, {"outcome": "miss", "independent": {}})["reason"] == "no_tier3_or_tier4_match"


def test_a_panel_cluster_in_three_papers_is_furniture():
    paper = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 5}
    # 0-1-2 chain spans three papers; 3-4 spans two; 4-5 are one paper
    dropped = P.furniture_panels([(0, 1), (1, 2), (3, 4), (4, 5)], paper.__getitem__)
    assert dropped == {0, 1, 2}
    assert P.FURNITURE_PAPERS == 3

"""Image-pair features for the review signal, read from the pixels (Phase C).

`review_signal.features` reads only the detector's numbers. This adds what two
PRETRAINED networks say about the same panels, without training either:

* the copy descriptor (SSCD, `copy_descriptor.py`): cosine between the two
  INLIER CROPS and between the two whole panels. SSCD is not rotation
  invariant, so B is also asked mirrored and at quarter turns and the best
  view counts (`*_sim`); the unturned cosine is kept beside it.
* the copy descriptor's non-photograph probe: "is this a chart or diagram",
  per side.
* the panel-type classifier (`panel_types/model.py`): the highest
  acquired-image and chart scores per side, and `compound`.

Every value is NaN when it cannot be measured (no archived pixels, no inlier
box, a group of more than two panels, no model); NaN is never "dissimilar" or
"not a chart". Nothing here is fingerprinted or changes a detector answer: it
is read only by the review-signal model, which ranks and hides nothing.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

IMAGE_FEATURE_VERSION = 1
IMAGE_FEATURE_NAMES = (
    "img_crop_sim", "img_crop_sim_upright", "img_panel_sim", "img_panel_sim_upright",
    "img_crop_minus_panel", "img_nonphoto_max", "img_nonphoto_min",
    "img_acquired_min", "img_acquired_max", "img_chart_max", "img_compound_max",
)
#: The crop must have at least this many pixels a side to be described.
MIN_SIDE = 16


def blank() -> dict:
    return {name: float("nan") for name in IMAGE_FEATURE_NAMES}


def as_bgr(image: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """uint8 BGR, or None for anything that is not an image."""
    if image is None or not getattr(image, "size", 0):
        return None
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def crop(image: Optional[np.ndarray], box: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    """`box` is `[x0, y0, x1, y1]` in the panel's own pixels (the detector's
    `inlier_box_a/b`). A box outside the image, or smaller than `MIN_SIDE`, is
    None: unmeasured, not empty."""
    if image is None or not box or len(box) != 4:
        return None
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        return None
    return image[y0:y1, x0:x1]


def best_view_cosine(descriptor, a: Optional[np.ndarray], b: Optional[np.ndarray]) -> tuple[float, float]:
    """(best cosine over B's views, cosine of B upright); NaN when either is absent."""
    from .copy_descriptor import VIEWS, view
    if a is None or b is None:
        return float("nan"), float("nan")
    e = descriptor([a] + [view(b, v) for v in VIEWS]).astype(np.float32)
    if not e[0].any():
        return float("nan"), float("nan")
    cos = e[1:] @ e[0]
    return float(cos.max()), float(cos[0])


def type_scores(classifier, images: list[np.ndarray]) -> Optional[np.ndarray]:
    """[n, classes] classifier scores for BGR images, or None without a model."""
    if classifier is None or not images:
        return None
    from PIL import Image
    return np.asarray(classifier.scores([Image.fromarray(im[:, :, ::-1]) for im in images]), np.float32)


def pair_features(panels: list[Optional[np.ndarray]], boxes: tuple, *, descriptor=None, probe=None,
                  classifier=None) -> dict:
    """The features for one group. `panels` are the members' pixels in record
    order (None where unavailable); `boxes` is (`inlier_box_a`, `inlier_box_b`)
    for a two-member group, else (None, None)."""
    out = blank()
    panels = [as_bgr(p) for p in panels]
    present = [p for p in panels if p is not None]
    two = len(panels) == 2 and all(p is not None for p in panels)
    if descriptor is not None and two:
        a, b = panels
        out["img_panel_sim"], out["img_panel_sim_upright"] = best_view_cosine(descriptor, a, b)
        out["img_crop_sim"], out["img_crop_sim_upright"] = best_view_cosine(
            descriptor, crop(a, boxes[0]), crop(b, boxes[1]))
        if np.isfinite(out["img_crop_sim"]) and np.isfinite(out["img_panel_sim"]):
            out["img_crop_minus_panel"] = out["img_crop_sim"] - out["img_panel_sim"]
    # Per-side answers need every side: a missing member could be the chart.
    if present and len(present) == len(panels):
        if descriptor is not None and probe is not None:
            s = probe.scores(descriptor(present))
            out["img_nonphoto_max"], out["img_nonphoto_min"] = float(s.max()), float(s.min())
        scores = type_scores(classifier, present)
        if scores is not None:
            from .panel_types.gate import ACQUIRED, CHART
            idx = {c: i for i, c in enumerate(classifier.classes)}
            acquired = scores[:, [idx[c] for c in ACQUIRED if c in idx]].max(axis=1)
            chart = scores[:, [idx[c] for c in CHART if c in idx]].max(axis=1)
            out["img_acquired_min"], out["img_acquired_max"] = float(acquired.min()), float(acquired.max())
            out["img_chart_max"] = float(chart.max())
            if "compound" in idx:
                out["img_compound_max"] = float(scores[:, idx["compound"]].max())
    return out

"""Synthetic manipulations and publisher-style degradation, for the benchmark.

We hold no labelled erasure or splice ground truth (nn.3070, jcs.113191 and
the Masliah labels are all reuse pairs), so recall is measured by editing
real, screened-clean panels the way an author would, then degrading them
the way a publisher does: downscale, then re-encode as JPEG.

    erase        fill a rectangle with the median of the pixels around it
    smudge       replace a rectangle with a Gaussian blur (sigma 4) of itself
    paste_same   copy a rectangle from elsewhere in the same panel
    paste_other  copy a rectangle from a different panel

Rectangles are kept `margin` px clear of the panel edge, and the detector
refuses anything touching the border. That is a stated limit of the
measurement, not a property of real edits.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

KINDS = ("erase", "smudge", "paste_same", "paste_other")


def _rect(shape, frac: float, rng: np.random.Generator, margin: int):
    h, w = shape[:2]
    area = frac * h * w
    for _ in range(20):
        aspect = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        rh = int(round(np.sqrt(area / aspect)))
        rw = int(round(rh * aspect))
        if rh < 4 or rw < 4 or rh > h - 2 * margin or rw > w - 2 * margin:
            continue
        y = int(rng.integers(margin, h - margin - rh + 1))
        x = int(rng.integers(margin, w - margin - rw + 1))
        return x, y, x + rw, y + rh
    return None


def _overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def inject(gray: np.ndarray, kind: str, frac: float, rng: np.random.Generator, *,
           donor: Optional[np.ndarray] = None, margin: int = 8):
    """Edit a copy of `gray` (uint8). Returns (edited, [x0, y0, x1, y1]) or None
    when the panel has no room for this edit."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    g = np.asarray(gray, dtype=np.uint8)
    box = _rect(g.shape, frac, rng, margin)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    out = g.copy()
    if kind == "erase":
        ring = np.zeros(g.shape, bool)
        ring[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = True
        ring[y0:y1, x0:x1] = False
        out[y0:y1, x0:x1] = np.uint8(np.median(g[ring]))
    elif kind == "smudge":
        blur = cv2.GaussianBlur(g, (0, 0), 4.0)
        out[y0:y1, x0:x1] = blur[y0:y1, x0:x1]
    elif kind == "paste_same":
        h, w = g.shape[:2]
        rh, rw = y1 - y0, x1 - x0
        for _ in range(20):
            sy = int(rng.integers(0, h - rh + 1))
            sx = int(rng.integers(0, w - rw + 1))
            if not _overlap((sx, sy, sx + rw, sy + rh), box):
                out[y0:y1, x0:x1] = g[sy:sy + rh, sx:sx + rw]
                break
        else:
            return None
    else:
        if donor is None:
            raise ValueError("paste_other needs a donor panel")
        d = np.asarray(donor, dtype=np.uint8)
        rh, rw = y1 - y0, x1 - x0
        if d.shape[0] < rh or d.shape[1] < rw:
            f = max(rh / d.shape[0], rw / d.shape[1])
            d = cv2.resize(d, (int(np.ceil(d.shape[1] * f)), int(np.ceil(d.shape[0] * f))),
                           interpolation=cv2.INTER_CUBIC)
        sy = int(rng.integers(0, d.shape[0] - rh + 1))
        sx = int(rng.integers(0, d.shape[1] - rw + 1))
        out[y0:y1, x0:x1] = d[sy:sy + rh, sx:sx + rw]
    return out, [x0, y0, x1, y1]


def degrade(gray: np.ndarray, *, scale: float = 1.0, quality: Optional[int] = None,
            box=None):
    """Downscale (INTER_AREA), then JPEG re-encode. Returns (image, box scaled)."""
    g = np.asarray(gray, dtype=np.uint8)
    if scale != 1.0:
        h, w = g.shape[:2]
        g = cv2.resize(g, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                       interpolation=cv2.INTER_AREA)
        if box is not None:
            box = [int(round(v * scale)) for v in box]
    if quality is not None:
        ok, buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return g, box


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

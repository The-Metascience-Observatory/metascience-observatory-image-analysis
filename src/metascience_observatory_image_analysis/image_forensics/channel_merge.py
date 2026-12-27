"""Measure grayscale-to-RGB component agreement; never infer legitimate reuse.

RGB inputs and an A-to-B affine use the detector's coordinate convention.
Thresholds select cases for contextual review, not scientific verdicts.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def measure(a, b, affine, *, flip=False, valid_a=None, valid_b=None) -> dict:
    """Return measured/ not_measured explicitly, including flat/missing inputs.

    Exclude warp borders, dark background and saturated colourless annotations.
    Require textured content and broad overlap. Correlation only establishes a
    possible shared component; recoloring another specimen passes this check too.
    """
    out = {"status": "not_measured", "reason": "", "code_sha": code_sha(),
           "possible_channel_merge": None, "correlations": {}, "gray_candidate": None}
    try:
        import cv2
        from .text_regions import require_spatial_eligibility
        require_spatial_eligibility('channels', valid_a, valid_b)
        if a is None or b is None or affine is None:
            out["reason"] = "Missing original RGB panels or alignment"
            return out
        a, b = np.asarray(a), np.asarray(b)
        matrix = np.asarray(affine, dtype=float)
        if (a.ndim != 3 or b.ndim != 3 or a.shape[2] != 3 or b.shape[2] != 3
                or matrix.shape != (2, 3) or not np.isfinite(matrix).all()):
            out["reason"] = "Invalid RGB image or affine shape"
            return out
        if flip:
            b = np.ascontiguousarray(np.fliplr(b))
        target = (b.shape[1], b.shape[0])
        aligned = cv2.warpAffine(a, matrix, target)
        valid = cv2.warpAffine(np.ones(a.shape[:2], np.uint8), matrix, target,
                               flags=cv2.INTER_NEAREST).astype(bool)
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if valid_a is not None or valid_b is not None:
            from .sample_validity import aligned as align_valid, neighborhood
            valid &= align_valid(neighborhood(valid_a, 1), neighborhood(valid_b, 1),
                                 matrix, a.shape[:2], b.shape[:2], flip=flip)
        if valid.sum() < 1024 or valid.mean() < .5:
            out["reason"] = "Insufficient aligned overlap"
            return out
        def chromatic_fraction(im):
            bright = valid & (im.max(axis=2) > 25)
            if bright.sum() < 256:
                return None
            spread = im.max(axis=2).astype(float) - im.min(axis=2)
            return float((spread[bright] > 15).mean())
        ca, cb = chromatic_fraction(aligned), chromatic_fraction(b)
        out["chromatic_fraction_a"], out["chromatic_fraction_b"] = ca, cb
        if ca is None or cb is None:
            out["reason"] = "Insufficient foreground"
            return out
        if ca <= .02 and cb >= .15:
            gray, color, side = aligned.mean(axis=2), b, "A"
        elif cb <= .02 and ca >= .15:
            gray, color, side = b.mean(axis=2), aligned, "B"
        else:
            def active_channels(im):
                chromatic = valid & ((im.max(axis=2).astype(float) - im.min(axis=2)) > 15)
                energy = np.maximum(im.astype(float) - 15, 0)[chromatic].sum(axis=0)
                return np.flatnonzero(energy > max(energy.max() * .08, 1))
            aa, bb = active_channels(aligned), active_channels(b)
            if len(aa) == 1 and len(bb) > 1:
                channel = int(aa[0]); gray, color, side = aligned[:, :, channel], b, "A"
            elif len(bb) == 1 and len(aa) > 1:
                channel = int(bb[0]); gray, color, side = b[:, :, channel], aligned, "B"
            else:
                out.update(status="measured", possible_channel_merge=False,
                           reason="No isolated grayscale or color component; labels still require review")
                return out
            out["source_component"] = ("red", "green", "blue")[channel]
        if ca <= .02 or cb <= .02:
            out["gray_candidate"] = side
        out["component_candidate"] = side
        # Bright achromatic labels must not supply the apparent component.
        mask = valid & (gray > 15) & (gray < 245)
        if mask.sum() < 512 or np.std(gray[mask]) < 8:
            out["reason"] = "Insufficient textured grayscale foreground"
            return out
        for i, name in enumerate(("red", "green", "blue")):
            x, y = gray[mask], color[:, :, i][mask].astype(float)
            out["correlations"][name] = (round(float(np.corrcoef(x, y)[0, 1]), 4)
                                         if np.std(y) >= 8 else None)
        values = [v for v in out["correlations"].values() if v is not None]
        if not values:
            out["reason"] = "Color components have insufficient variance"
            return out
        out.update(status="measured", possible_channel_merge=max(values) >= .85,
                   foreground_pixels=int(mask.sum()), reason=
                   "Component agreement requires labels/caption review; it does not establish legitimate reuse")
        return out
    except Exception as exc:  # Includes OpenCV decode/warp errors; never a negative measurement.
        out["reason"] = f"Channel comparison unavailable: {type(exc).__name__}: {exc}"
        return out

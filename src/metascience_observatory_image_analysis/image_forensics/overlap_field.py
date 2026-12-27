"""Tier 6: the same field, photographed once, shown twice with a shift.

The commonest reuse in the Bik taxonomy is two "different" micrographs that
are one field of view cropped twice -- the panels overlap by a strip or a
corner. Keypoints cannot see it when the field is dark and sparse (a few
fluorescent neurites on black): `10.1038--nn.3070` Figure 1a carries three
such pairs the PubPeer commenter boxed, and no SIFT setting reaches 30
candidate correspondences on any of them (6-24 measured, 2026-09-14).

What does see it is normalised cross-correlation over EVERY translation with
the overlap normalised at each one -- Padfield's masked NCC (IEEE TIP 2012),
computed with five FFTs -- taken on the dominant colour channel (a red
fluorescence field is dark in luminance) after a light blur. On that figure's
105 sibling pairs the labelled overlaps rank first and second (0.91, 0.81)
and nothing unrelated exceeds 0.65.

THREE THINGS HAVE TO HOLD, and each answers a measured false-positive class.

1. THE PEAK'S SHAPE. Striped or periodic content -- a retina section's
   layers, a lane of blot bands -- correlates highly at MANY shifts, so a
   high peak alone is not evidence. The sidelobe is the best correlation
   outside a small radius of the peak; a shared field decorrelates within a
   few pixels (grain), a stripe does not. The three `nn.3070` retina pairs
   sit at peak 0.86-0.93 with margins of 0.001-0.008 and are refused here;
   the keypoint tier owns them.
2. THE OVERLAP IS A PROPER PART OF BOTH PANELS (`OVERLAP_MAX_FRAC`). Two
   panels of one figure at the SAME framing -- same stain, same
   magnification, same background -- correlate at zero shift over their
   whole area, and there the margin means nothing: any fine-grained image
   decorrelates a few pixels off its own alignment, so the control is high
   for free. That pair is not a shifted field, and tiers 3-4 already own it
   with grain, the chrome mask and the unaligned control. MEASURED
   2026-09-14 across 203 Masliah papers: 145 of 208 fires of this tier were
   exactly that -- overlap 0.98-1.00 at a shift of ~0 px.
3. THE OVERLAP IS A REGION, NOT A STRIP (`OVERLAP_MIN_SIDE_PX`). The rest of
   those fires pinned the overlap at the search's own minimum as a 20-52 px
   band down one edge: a shared label row or scale-bar strip, the class
   `chart_furniture` names for keypoints. The same scale as the keypoint
   tier's `_BAND_MIN_PX`. The real `nn.3070` Figure 1a overlap is 107 x 181
   px. With both rules the Masliah fires fall from 208 in 24 papers to 5 in
   3, and the labelled Figure 1a pair still fires.
4. BOTH SIDES OF THE OVERLAP CARRY CONTENT (`ENTROPY_MIN_BITS`,
   `TOP_BIN_MAX` -- the keypoint tier's own texture gate, applied to the
   agreeing region). Two nearly-empty regions correlate: the surviving fire
   on `10.1182--blood-2008-07-168575` Figure 2 was a blank quadrant of one
   flow-cytometry plot against a sparse corner of another, peak 0.88. A
   VARIANCE floor does not catch it -- that pair's overlap has std 30.7,
   the real `nn.3070` overlap std 30.4 -- because a near-binary plot has
   high variance and almost no information. By entropy they are 1.1 and
   2.4 bits against 4.9 and 4.9. This is the "both blank" suppressor the
   recall-first policy asks for, and the exhibit's own control agreed: the
   largest coherently agreeing region covered 12% of that overlap.
5. THE CROP'S OWN EDGE IS NOT SEARCHED (`EDGE_RING_PX`, 2026-12-02). A
   splitter crop keeps the frame line the authors drew round the panel, and
   two framed siblings of different aspect agree on that L of dark pixels at
   ~zero shift. Inside flat fields the frame is most of the variance:
   `10.1016--j.canlet.2025.217964` Figure 6, a scratch-wound image against
   two transwell fields, read peak 0.86 / 0.85, margin 0.22 / 0.21 at
   (-3, 0) and (-2, -1) px, and -0.04 / -0.09 with the frame left out. The
   portrait-vs-landscape overlap was 74%, so reason 2 could not see it.
   A ring of that width at every crop edge is ineligible, like text; the
   blur's tail past it is < 1% of the line. And `overlap_frac` is the
   GEOMETRIC overlap of the two frames at the translation (before, the
   eligible-pixel count): a mask -- this ring, or a text region -- must not
   make one framing look like a proper part of the panel.

Scope: crops of ONE parent (siblings), which is where the class lives and
what keeps the cost to one FFT set per pair. Translation only: a rotated or
rescaled re-use is the keypoint tier's.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

#: The overlap must cover at least this share of the smaller panel ...
OVERLAP_MIN_FRAC = 0.15
#: ... and at MOST this share: a pair that agrees over its whole area at
#: zero shift is the same framing, not a shifted field (reason 2 above).
OVERLAP_MAX_FRAC = 0.85
#: ... and be at least this wide AND tall: below it the agreeing area is a
#: strip of furniture, not a field (reason 3 above).
OVERLAP_MIN_SIDE_PX = 100
#: A cheap per-translation floor so the search never PICKS a flat-on-flat
#: shift (variance of the blurred channel over the overlap). Real content is
#: judged after the peak is chosen, by entropy -- see below.
TEXTURE_MIN_VAR = 25.0
#: The chosen overlap must clear the detector's own texture gate on BOTH
#: sides: `image_analysis._ENTROPY_MIN_BITS` / `_TOP_BIN_MAX`, repeated here
#: as constants so this module stays importable on its own.
ENTROPY_MIN_BITS = 3.5
TOP_BIN_MAX = 0.90
#: The peak, and how far it must stand above the best correlation outside
#: `SIDELOBE_RADIUS` px of it.
PEAK_MIN = 0.75
MARGIN_MIN = 0.20
SIDELOBE_RADIUS = 8
BLUR_SIGMA = 1.5
#: Smaller crops than this on either side are labels and scale bars.
MIN_SIDE_PX = 40
#: Pixels this close to a crop's edge are never searched: a drawn frame line
#: lives there (reason 5 above). The same 8 px as the eligibility erosion.
EDGE_RING_PX = 8


def without_edge_ring(safe, shape, ring: int = EDGE_RING_PX) -> np.ndarray:
    """`safe` (None = every pixel) with a `ring`-pixel band at each edge of
    the frame made ineligible."""
    out = np.ones(shape, bool) if safe is None else np.array(safe, bool, copy=True)
    if ring > 0:
        out[:ring, :] = False
        out[-ring:, :] = False
        out[:, :ring] = False
        out[:, -ring:] = False
    return out


def dominant_channel(bgr: np.ndarray, valid=None) -> np.ndarray:
    """The channel carrying the most signal, as float64 -- a red fluorescence
    field is one third as bright in luminance as in its own channel."""
    if bgr is None:
        return None
    if bgr.ndim == 2:
        return bgr.astype(np.float64)
    population = bgr.reshape(-1, bgr.shape[2]) if valid is None else bgr[valid]
    if not len(population):
        return None
    ch = int(np.argmax(population.mean(axis=0)))
    return bgr[:, :, ch].astype(np.float64)


def _blur(x: np.ndarray, cv2) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), BLUR_SIGMA) if BLUR_SIGMA > 0 else x


def masked_ncc_map(a: np.ndarray, b: np.ndarray, valid_a=None, valid_b=None) -> tuple[np.ndarray, np.ndarray]:
    """(ncc, overlap_frac) over every translation of `b` against `a`.

    Index (i, j) of the map places b's top-left corner at row i - (hb - 1),
    column j - (wb - 1) of a's frame. Translations whose overlap is under
    `OVERLAP_MIN_FRAC` of the smaller panel, or whose overlap is flat on
    either side, read -1."""
    from numpy.fft import fft2, ifft2
    ha, wa = a.shape
    hb, wb = b.shape
    H, W = ha + hb - 1, wa + wb - 1

    def F(x):
        return fft2(x, s=(H, W))

    def flip(x):
        return np.flipud(np.fliplr(x))

    ma = np.ones_like(a) if valid_a is None else np.asarray(valid_a, dtype=float)
    mb = np.ones_like(b) if valid_b is None else np.asarray(valid_b, dtype=float)
    if ma.shape != a.shape or mb.shape != b.shape:
        raise ValueError('Eligibility dimensions differ from overlap pixels')
    a, b = a*ma, b*mb
    Fa, Fb = F(a), F(flip(b))
    Fma, Fmb = F(ma), F(flip(mb))
    population = np.real(ifft2(Fma * Fmb))
    masked = valid_a is not None or valid_b is not None
    # An overlap is a COUNT of pixels, so it is rounded whether or not a mask
    # was given. Unrounded (the unmasked branch before 2026-10-01), FFT noise
    # decided `n >= OVERLAP_MIN_FRAC * smaller` at an overlap of exactly that
    # size: 0.14999999999999992 refused a translation that 0.15000000000000016
    # admitted, and the two FFT libraries disagreed on which (one pair of 200
    # on the 5090 qualification, peak 0.70 vs 0.75).
    population = np.maximum(np.rint(population), 0.0)
    n = np.maximum(population, 1.0)
    sab = np.real(ifft2(Fa * Fb))
    sa = np.real(ifft2(Fa * Fmb))
    sb = np.real(ifft2(Fma * Fb))
    saa = np.real(ifft2(F(a * a) * Fmb))
    sbb = np.real(ifft2(Fma * F(flip(b * b))))
    va = saa - sa * sa / n
    vb = sbb - sb * sb / n
    ncc = (sab - sa * sb / n) / np.sqrt(np.maximum(va, 1e-9) * np.maximum(vb, 1e-9))
    smaller = float(min(a.size, b.size))
    ok = ((n >= OVERLAP_MIN_FRAC * smaller)
          & (va / n >= TEXTURE_MIN_VAR) & (vb / n >= TEXTURE_MIN_VAR))
    ncc = np.where(ok, ncc, -1.0)
    return ncc, (population if masked else n) / smaller


def reduce_map(ncc: np.ndarray, frac: np.ndarray, radius: int = SIDELOBE_RADIUS):
    """(i, j, peak, sidelobe, overlap_frac) read off a masked NCC map: the
    first maximum, and the best value outside `radius` px of it."""
    i, j = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    peak = float(ncc[i, j])
    side = ncc.copy()
    side[max(0, i - radius):i + radius + 1, max(0, j - radius):j + radius + 1] = -1.0
    return int(i), int(j), peak, float(side.max()), float(frac[i, j])


def peak_on(device: str, a, b, valid_a=None, valid_b=None):
    """`reduce_map` of the masked NCC map, computed where `device` says. The
    CPU branch IS the canonical path (numpy), wherever it runs."""
    if device == "cpu":
        return reduce_map(*masked_ncc_map(a, b, valid_a, valid_b))
    from ..compute.overlap import peak
    out = peak(a, b, valid_a, valid_b, device=device)
    return out["i"], out["j"], out["peak"], out["sidelobe"], out["frac"]


def _count(telemetry, device, reason=None):
    if telemetry is None:
        return
    by = telemetry.setdefault("pairs_by_device", {})
    by[device] = by.get(device, 0) + 1
    if reason:
        reasons = telemetry.setdefault("fallback_reasons", {})
        reasons[reason[:160]] = reasons.get(reason[:160], 0) + 1


def merge_telemetry(into: dict, part: dict) -> None:
    """Add one pair's device counts (`_count`) into a paper's."""
    for key in ("pairs_by_device", "fallback_reasons"):
        for name, n in (part.get(key) or {}).items():
            bucket = into.setdefault(key, {})
            bucket[name] = bucket.get(name, 0) + n


def _peak(a, b, safe_a, safe_b, execution, telemetry, local=None):
    device = getattr(execution, "device", "cpu")
    if local is not None and local.fits(a.shape, b.shape):
        try:
            out = local.peak(a, b, safe_a, safe_b)
            _count(telemetry, local.device)
            return out["i"], out["j"], out["peak"], out["sidelobe"], out["frac"]
        except Exception as exc:  # noqa: BLE001 -- the CPU map below, and said so
            out = peak_on("cpu", a, b, safe_a, safe_b)
            _count(telemetry, "cpu", f"{type(exc).__name__}: {exc}")
            return out
    if device != "cpu":
        try:
            from ..compute.execution import in_worker, run
            if in_worker():
                out = peak_on(device, a, b, safe_a, safe_b)
                _count(telemetry, device)
                return out
            import os
            import tempfile
            from pathlib import Path
            from ..compute.overlap import peak_bytes
            arrays = {"a": a, "b": b}
            if safe_a is not None:
                arrays["valid_a"] = np.asarray(safe_a, bool)
            if safe_b is not None:
                arrays["valid_b"] = np.asarray(safe_b, bool)
            # tmpfs where there is one: the arrays exist only to cross to the
            # broker's model process, and a pair's are tens of megabytes.
            shm = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
            with tempfile.TemporaryDirectory(prefix="overlap-", dir=shm) as directory:
                path = Path(directory) / "pair.npz"
                np.savez(path, **arrays)
                payload = run("overlap", {"path": str(path),
                                          "device_peak_bytes": peak_bytes(a.shape, b.shape)},
                              execution=execution)
            used = payload["compute"].get("execution", {}).get("device", device)
            _count(telemetry, used, payload["compute"].get("fallback_reason"))
            return tuple(payload["result"])
        except Exception as exc:  # noqa: BLE001 -- the CPU map below, and said so
            reason = f"{type(exc).__name__}: {exc}"
            out = peak_on("cpu", a, b, safe_a, safe_b)
            _count(telemetry, "cpu", reason)
            return out
    out = peak_on("cpu", a, b, safe_a, safe_b)
    _count(telemetry, "cpu")
    return out


def prepare(bgr: np.ndarray, cv2, valid=None):
    """One side of a pair as `measure` reads it: the blurred dominant channel
    and the eligibility mask eroded by the filter radius, less the edge ring
    (`EDGE_RING_PX`), or None when the panel is too small. Depends on the
    panel alone, so a caller comparing one panel with many prepares it once."""
    channel = dominant_channel(bgr, valid)
    if channel is None or min(channel.shape) < MIN_SIDE_PX:
        return None
    from .sample_validity import neighborhood
    return _blur(channel, cv2), without_edge_ring(neighborhood(valid, 8), channel.shape)


def measure(a_bgr: np.ndarray, b_bgr: np.ndarray, cv2, valid_a=None, valid_b=None, *, audit=None,
            execution=None, telemetry=None) -> Optional[dict]:
    """The best translation of b over a, with its control, or None when the
    pair is too small to say anything. Never decides: the caller applies
    `PEAK_MIN` and `MARGIN_MIN` and says so in the record.

    `execution` (a `compute` Execution for the `overlap` workload) moves the
    map onto an accelerator (`compute/overlap.py`); a device that fails falls
    back to the CPU map here, and `telemetry` counts both, with the reason."""
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('overlap', valid_a, valid_b)
    pa, pb = prepare(a_bgr, cv2, valid_a), prepare(b_bgr, cv2, valid_b)
    if pa is None or pb is None:
        return None
    if audit is not None:
        audit(pa[1], pb[1])
    return measure_prepared(pa, pb, execution=execution, telemetry=telemetry)


def measure_prepared(pa, pb, *, execution=None, telemetry=None, local=None) -> Optional[dict]:
    """`measure` on two `prepare`d sides. `local` is an in-process device
    (`compute.overlap.LocalDevice`) for a paper with many pairs."""
    (a, safe_a), (b, safe_b) = pa, pb
    i, j, peak, sidelobe, _frac_ij = _peak(a, b, safe_a, safe_b, execution, telemetry, local)
    if peak <= -1.0:
        return None
    hb, wb = b.shape
    ty, tx = int(i) - (hb - 1), int(j) - (wb - 1)     # b's corner in a's frame
    box_a, box_b = overlap_boxes(a.shape, b.shape, ty, tx)
    slice_a = np.s_[box_a[1]:box_a[3], box_a[0]:box_a[2]]
    slice_b = np.s_[box_b[1]:box_b[3], box_b[0]:box_b[2]]
    region_a,region_b = a[slice_a],b[slice_b]
    if safe_a is not None or safe_b is not None:
        joint = (np.ones(region_a.shape,bool) if safe_a is None else safe_a[slice_a]) & (np.ones(region_b.shape,bool) if safe_b is None else safe_b[slice_b])
        region_a,region_b = region_a[joint],region_b[joint]
    ent_a, top_a = _texture(region_a)
    ent_b, top_b = _texture(region_b)
    # Reason 5: the share of the smaller FRAME the translation overlaps --
    # geometry, so no mask (edge ring, text) can turn one framing into a part.
    # `_frac_ij`, the eligible-pixel count the map admitted it on, is not it.
    geometric = ((box_a[2] - box_a[0]) * (box_a[3] - box_a[1])) / float(min(a.size, b.size))
    return {**(dict(valid_overlap_pixels=int(region_a.size),
                   eligible_pixels_a=int(safe_a.sum()) if safe_a is not None else int(a.size),
                   eligible_pixels_b=int(safe_b.sum()) if safe_b is not None else int(b.size),
                   coverage_denominator='smaller original panel area')
                if safe_a is not None or safe_b is not None else {}),
            "peak": round(peak, 4), "sidelobe": round(sidelobe, 4),
            "margin": round(peak - sidelobe, 4),
            "overlap_frac": round(geometric, 4),
            "edge_ring_px": EDGE_RING_PX,
            "overlap_w": int(box_a[2] - box_a[0]), "overlap_h": int(box_a[3] - box_a[1]),
            "entropy_bits": [ent_a, ent_b], "top_bin": [top_a, top_b],
            # b(y, x) = a(y + ty, x + tx); as a warp of a INTO b's frame the
            # translation is (-tx, -ty) -- the detector's affine convention.
            "b_origin_in_a": [ty, tx],
            "affine": [[1.0, 0.0, float(-tx)], [0.0, 1.0, float(-ty)]]}


def _texture(region: np.ndarray) -> tuple[float, float]:
    """(Shannon entropy in bits, largest histogram share) of one region --
    the detector's texture statistics, on the 256-level histogram."""
    if region is None or region.size == 0:
        return 0.0, 1.0
    hist = np.bincount(np.clip(region, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(float)
    total = hist.sum()
    if total <= 0:
        return 0.0, 1.0
    p = hist / total
    nz = p[p > 0]
    return round(float(-(nz * np.log2(nz)).sum()), 3), round(float(p.max()), 3)


def overlap_boxes(shape_a: tuple[int, int], shape_b: tuple[int, int],
                  ty: int, tx: int) -> tuple[list[int], list[int]]:
    """The overlapping rectangles as `[x0, y0, x1, y1]` in each panel's frame."""
    ha, wa = shape_a
    hb, wb = shape_b
    ay0, ax0 = max(0, ty), max(0, tx)
    ay1, ax1 = min(ha, ty + hb), min(wa, tx + wb)
    by0, bx0 = ay0 - ty, ax0 - tx
    by1, bx1 = ay1 - ty, ax1 - tx
    return [ax0, ay0, ax1, ay1], [bx0, by0, bx1, by1]


def passes(block: Optional[dict]) -> bool:
    """All three tests of the module docstring. Each refusal is a different
    fact about the pair, and `refusal(block)` names which."""
    return bool(block) and refusal(block) is None


def refusal(block: Optional[dict]) -> Optional[str]:
    """Why this pair is not a shifted field, or None when it is."""
    if not block:
        return "not measured"
    if block["peak"] < PEAK_MIN:
        return (f"the best translation correlates at only {block['peak']:.2f} "
                f"(floor {PEAK_MIN})")
    if block["margin"] < MARGIN_MIN:
        return (f"the correlation is not specific to one alignment: "
                f"{block['peak']:.2f} at the peak against {block['sidelobe']:.2f} "
                f"elsewhere (margin {block['margin']:.2f}, floor {MARGIN_MIN}) -- "
                "repeating or striped content")
    if block["overlap_frac"] > OVERLAP_MAX_FRAC:
        return (f"the panels agree over {block['overlap_frac']:.0%} of their area "
                f"at a shift of ({block['b_origin_in_a'][1]}, "
                f"{block['b_origin_in_a'][0]}) px: that is the same framing, not a "
                "shifted field, and the keypoint and hash tiers own it")
    if min(block["overlap_w"], block["overlap_h"]) < OVERLAP_MIN_SIDE_PX:
        return (f"the agreeing area is a {block['overlap_w']} x {block['overlap_h']} px "
                f"strip (needs {OVERLAP_MIN_SIDE_PX} px on both sides): a shared "
                "label row or scale bar, not a field")
    ent = block.get("entropy_bits") or [0.0, 0.0]
    top = block.get("top_bin") or [1.0, 1.0]
    if min(ent) < ENTROPY_MIN_BITS or max(top) > TOP_BIN_MAX:
        return (f"the agreeing area carries almost no content: {ent[0]:.1f} and "
                f"{ent[1]:.1f} bits of entropy (floor {ENTROPY_MIN_BITS}), largest "
                f"tone {max(top):.0%} of it -- two nearly-empty regions, not a "
                "shared field")
    return None

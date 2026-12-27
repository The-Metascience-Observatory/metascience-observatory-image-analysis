"""The control a duplication match never had: the same two panels, unaligned.

WHAT THIS ANSWERS. `match_stats` records how well two panels agree ONCE THE
RECOVERED TRANSFORM IS APPLIED -- inliers, inlier ratio, grain residual,
coverage. Every one of those describes the aligned comparison. None of them
asks the question that separates a duplication from a coincidence: **would
these two panels have agreed anyway?**

The confound is already written down in this repo, in prose, at
`examples/animate_panel_match.py:700-708` -- "r is inflated when both panels
share a layout ... measured r = 0.82 between two 4x2 blocks of entirely
different micrographs" -- and `estimate_match` already computes the aligned
overlap r and then throws it away after using it as a 0.5 floor. This module
turns that paragraph into numbers a consumer can read, and into ONE gate.

THE GATE HAS TWO PARTS, AND EACH EXISTS BECAUSE THE OTHER ALONE LEAKS.
Measured 2026-09-08 on `image_discovery_2026-09`, on the panels AS THE
DETECTOR RECORDED THEM (no sub-panel narrowing; that was 21% reliable when
tried and is not available here):

  1. `agree_share` -- the largest CONNECTED region agreeing at local
     NCC > 0.80, as a share of the overlap. It says WHERE agreement is
     coherent, and it survives a panel coarser than the duplication inside
     it. The eye-verified real case (`10.3390--ijms13078514` IMGDUP-3: the
     same field of nuclei printed in two treatment rows, source segment a
     whole 3-channel row strip) scores 0.46; the verified `chart_furniture`
     reject (`10.1186--s12941-022-00531-5` IMGDUP-3) scores 0.04.
     ALONE IT LEAKS: a shared grid template is one connected blob. Synthetic
     grids over two INDEPENDENT fields score 0.95-1.00.
  2. `lift_in_blob` -- inside that agreeing region, the aligned Pearson r
     minus the r of the SAME two panels UNALIGNED at that position. It says
     whether the alignment bought anything WHERE it agrees. Every synthetic
     grid: +0.000 (aligned 0.88, unaligned 0.88). The real case: +0.85.
     ALONE IT LEAKS THE OTHER WAY: measured over the whole overlap it is
     diluted to +0.011 on the real case, and measured inside the detector's
     keypoint hull the furniture reject gets +0.70 while two panels that look
     alike everywhere still pass on hull geometry. The plan's original gate
     (`agree_frac >= 0.50 AND lift >= 0.25`, "6 of 88") was this measurement
     on sub-panel-narrowed pairs; on the recorded panels it demotes 3 of the
     6 cases it had accepted, including the eye-verified one.

Together, on 89 random same-parent groups: **10 pass**, all
`transformed_match`; `chart_furniture` 0 of 7, `shared_plot_template` 0 of 5,
`same_field_independent_capture` 0 of 14. The seven anchor cases:

    case                                      label       share  lift_in_blob
    10.3390--ijms13078514          IMGDUP-3   REAL (eye)  0.458   +0.850  PASS
    10.1186--s12941-022-00531-5    IMGDUP-3   FURNITURE   0.040   +0.172  fail: share
    10.1016--j.gene.2015.06.067    IMGDUP-4   unverified  0.903   +0.526  PASS
    10.1016--j.gene.2015.06.067    IMGDUP-19  unverified  0.855   +1.037  PASS
    10.1007--s00262-014-1519-x     IMGDUP-1   unverified  0.920   +0.779  PASS
    10.1080--10495398.2019.1671435 IMGDUP-3   unverified  0.935   +0.028  fail: lift (ctrl 0.92)
    10.1038--s41420-022-00900-1    IMGDUP-3   unverified  0.205   +0.047  fail: lift (ctrl 0.95)

The last two fail with an UNALIGNED r of 0.92 and 0.95: panels that agree
almost perfectly without any transform. That is the lookalike signature the
control exists to name, whatever the detector called them. They were never
eye-verified and are not claimed as real here.

WHAT THIS IS NOT. Not a verdict, and it does not touch `kind` or
`duplication_evidence`. It annotates and it re-orders; the detector's
classification and the fire rate are unchanged. A failing gate does not
remove the inlier box from an exhibit either: that box is a true statement
about keypoint geometry, and replacing it with "not verified" would be a
different falsehood.

ABSENCE IS NOT EVIDENCE (LESSONS.md #1). Three states, and consumers must
keep them apart:

  * the `control` key is **absent**      -> never measured (no affine, an old
                                            manifest, a cross-paper item)
  * a block whose `note` is `""`         -> measured; the numbers mean what
                                            they say
  * a block with a `note` and `None`s    -> could not be measured, and the
                                            note says why

`gate_reason` says "not measured" for the third and never "failed". No
consumer may award or deduct on the first.

WHY ITS OWN KERNEL. `copy_move._match_mask` has a local-NCC kernel already,
but it is in `retain.FINGERPRINT_FILES` -- editing it would re-stamp every
paper in every corpus as stale and force a re-sweep. It is also a different
measurement: window 11 at NCC 0.75, on a high-pass image, at an integer
offset. This module owns its own kernel at window 15 on the raw grey, which
is what every number above was measured on. `tests/test_match_control.py`
pins that the two agree on a synthetic translated patch so they cannot drift
apart unnoticed.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

#: Window for the local normalised cross-correlation, in pixels. Larger than
#: `copy_move`'s 11 because this runs on the RAW grey rather than a high-pass
#: image, where a small window is dominated by low-frequency illumination.
NCC_WINDOW = 15
#: A pixel neighbourhood "agrees" above this, for the reported `agree_frac`.
AGREE_NCC = 0.90
#: The looser threshold that traces the SHAPE of the agreeing region. Looser
#: on purpose: `agree_frac` asks how strongly the overlap agrees, this asks
#: how much of it hangs together.
BLOB_NCC = 0.80
#: GATE PART 1: largest connected agreeing region as a share of the overlap.
#: Worst true anchor 0.205 (a case that then fails on lift), eye-verified real
#: 0.458, verified furniture 0.040.
AGREE_SHARE_MIN = 0.20
#: GATE PART 2: aligned r minus unaligned r, INSIDE that region. Synthetic
#: grids +0.000; eye-verified real +0.850; the plan's original figure, kept.
LIFT_MIN = 0.25
#: Recorded and reported, NOT gated: the pixelwise agreeing share of the
#: overlap interior. Kept because the plan's calibration and the workbench
#: both read it; see the module docstring for why it is not a threshold.
AGREE_FRAC_MIN = 0.50
#: Below this many overlapping pixels the correlation is noise. Same floor as
#: `image_analysis._grain_residual_r`.
MIN_OVERLAP_PX = 2000
#: A blob smaller than this cannot carry a correlation worth gating on.
MIN_BLOB_PX = 400

_NUMERIC_KEYS = ("overlap_r", "control_r", "lift", "agree_frac", "agree_px",
                 "agree_share", "n_overlap_px", "agree_box_a", "agree_box_b",
                 "overlap_r_blob", "control_r_blob", "lift_in_blob")


def code_sha() -> str:
    """sha256 of this module's source.

    Stored on every block so a re-render knows whether the number it is
    holding was produced by the code now on disk. A measurement inside a
    stamped artefact that carries no identity of its own is the defect
    LESSONS.md #10 is about.
    """
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        return "unknown"


def stale(block: Any) -> bool:
    """Was this block produced by code other than what is on disk now?
    An absent block is stale (there is nothing to carry forward)."""
    return not (isinstance(block, dict) and block.get("code_sha") == code_sha())


def _blank(note: str, region: str = "overlap") -> dict[str, Any]:
    """A block that says, in a named way, that nothing could be measured."""
    block: dict[str, Any] = {k: None for k in _NUMERIC_KEYS}
    block.update(region=region, control_region=None, flip=None,
                 window=NCC_WINDOW, ncc_min=AGREE_NCC, blob_ncc=BLOB_NCC,
                 note=note, code_sha=code_sha(),
                 measured_at=datetime.now(timezone.utc).isoformat(
                     timespec="seconds"))
    return block


def _pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Pearson r, or None when either side is constant (r is undefined, not 0)."""
    if x.size < 2 or y.size < 2:
        return None
    xf = np.asarray(x, np.float64).ravel()
    yf = np.asarray(y, np.float64).ravel()
    if not np.isfinite(xf).all() or not np.isfinite(yf).all():
        return None
    sx, sy = xf.std(), yf.std()
    if sx <= 1e-9 or sy <= 1e-9:
        return None
    return float(((xf - xf.mean()) * (yf - yf.mean())).mean() / (sx * sy))


def _local_ncc(a: np.ndarray, b: np.ndarray, window: int) -> np.ndarray:
    """Local normalised cross-correlation, one value per pixel.

    Same uniform-filter identity as `copy_move._match_mask`, on the raw grey
    and at this module's own window. A flat neighbourhood has zero variance
    and no defined correlation; it yields 0 here, which the caller must read
    as "did not agree" and not as "disagreed".
    """
    from scipy.ndimage import uniform_filter

    k = int(window)
    af = np.asarray(a, np.float64)
    bf = np.asarray(b, np.float64)
    ma, mb = uniform_filter(af, k), uniform_filter(bf, k)
    va = uniform_filter(af * af, k) - ma * ma
    vb = uniform_filter(bf * bf, k) - mb * mb
    cov = uniform_filter(af * bf, k) - ma * mb
    den = np.sqrt(np.clip(va, 0.0, None) * np.clip(vb, 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        ncc = np.where(den > 1e-9, cov / den, 0.0)
    return np.nan_to_num(ncc, nan=0.0, posinf=0.0, neginf=0.0)


def _largest_blob(mask: np.ndarray, valid=None) -> tuple[Optional[list[float]], int]:
    """Bounding box and pixel count of the biggest connected True region."""
    import cv2

    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((9, 9), np.uint8))
    if valid is not None:
        m &= np.asarray(valid, np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None, 0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[i])
    return [float(x), float(y), float(x + w), float(y + h)], int(area)


def _box_through(inv: np.ndarray, box: list[float],
                 shape: tuple[int, int]) -> list[float]:
    """A box in b's frame, mapped back into a's and clamped to a's extent."""
    x0, y0, x1, y1 = box
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    back = (inv[:, :2] @ pts.T).T + inv[:, 2]
    h, w = shape
    return [float(max(0.0, back[:, 0].min())), float(max(0.0, back[:, 1].min())),
            float(min(float(w), back[:, 0].max())),
            float(min(float(h), back[:, 1].max()))]


def _clamped_box(box, w: int, h: int) -> Optional[tuple[int, int, int, int]]:
    """Integer box clipped to a (w, h) frame, or None if nothing is left."""
    try:
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    except (TypeError, ValueError):
        return None
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _control_in(af: np.ndarray, bf: np.ndarray, box, valid_a=None, valid_b=None) -> tuple[Optional[float], str]:
    """The UNALIGNED correlation to stand against an aligned one.

    Preferred: the SAME box position in both panels (`same_position`) -- if a
    pair correlates there without any transform, it is because the panels
    look alike wherever you put them, which is exactly the confound being
    tested. When the box does not fit inside a, the common top-left window of
    the two panels (`common_window`) stands in, and the block says which.
    """
    ha, wa = af.shape
    hb, wb = bf.shape
    def correlation(y0, y1, x0, x1):
        if valid_a is None and valid_b is None:
            return _pearson(af[y0:y1,x0:x1], bf[y0:y1,x0:x1])
        selected = np.ones((y1-y0,x1-x0),bool)
        if valid_a is not None: selected &= valid_a[y0:y1,x0:x1]
        if valid_b is not None: selected &= valid_b[y0:y1,x0:x1]
        if int(selected.sum()) < MIN_OVERLAP_PX: return None
        return _pearson(af[y0:y1,x0:x1][selected], bf[y0:y1,x0:x1][selected])
    if box is not None:
        x0, y0, x1, y1 = box
        ax1, ay1 = min(wa, x1), min(ha, y1)
        if ax1 - x0 > 10 and ay1 - y0 > 10:
            r = correlation(y0, ay1, x0, ax1)
            if r is not None:
                return r, "same_position"
    h, w = min(ha, hb), min(wa, wb)
    if h < 2 or w < 2:
        return None, "common_window"
    return correlation(0, h, 0, w), "common_window"


def measure_control(gray_a, gray_b, affine, inlier_box_b=None,
                    flip: bool = False, valid_a=None, valid_b=None) -> dict[str, Any]:
    """Compare panel a to panel b aligned, and the same pair unaligned.

    `affine` is the detector's own recorded 2x3 (a-pixels -> b-pixels); it is
    never re-derived here, so this measurement cannot disagree with the
    geometry the exhibit draws.

    `flip` MUST be `match_stats["flip"]`. When the detector matched a
    mirrored copy it ran features on `np.fliplr(gray_b)` and recorded the
    affine INTO THAT FRAME without composing the flip back
    (`image_analysis.py:1574-1579`, `:1313`) -- and `inlier_box_b` is in that
    frame too. MEASURED on three real flip=True groups: r of the warp against
    the real panel b = -0.34 / +0.39 / -0.01; against fliplr(b) = +0.58 /
    +0.89 / +0.69. A consumer that forgets the flip reads every mirrored
    duplication as a lookalike and demotes exactly the class triage scores +2
    for. So with `flip=True` the aligned comparison is made against
    `fliplr(gray_b)`, the inlier box is used as recorded, and `agree_box_b` is
    mapped BACK into b's own frame (x -> wb - x) so anything drawing on the
    real panel gets the right rectangle. The unaligned control is taken
    against the real, unflipped b: "no transform" means no flip either.

    `inlier_box_b`, when given and large enough, restricts the whole-region
    numbers (`overlap_r`, `control_r`, `lift`, `agree_frac`) to the detector's
    inlier box in b's frame and sets `region = "inlier_box"`; otherwise they
    cover the warp overlap and `region = "overlap"`. The gate does not depend
    on that choice: `agree_share` is always taken over the whole overlap, and
    `lift_in_blob` is always measured inside the agreeing region it finds.

    Always returns a block. On any failure the numeric keys are `None` and
    `note` says what stopped it -- never an exception, and never a silently
    plausible zero.
    """
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('match_control', valid_a, valid_b)
    if affine is None:
        return _blank("no affine was recorded for this group, so there is no "
                      "alignment to test against")
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001 -- named, never silent
        return _blank(f"OpenCV is not importable here ({type(exc).__name__}), "
                      "so no control could be measured")
    try:
        M = np.asarray(affine, np.float64).reshape(2, 3)
    except Exception:  # noqa: BLE001
        return _blank("the recorded affine is not a 2x3 matrix, so it could "
                      "not be applied")
    a = np.asarray(gray_a)
    b = np.asarray(gray_b)
    if a.ndim != 2 or b.ndim != 2 or a.size == 0 or b.size == 0:
        return _blank("a panel image was missing or not single-channel, so "
                      "the pair could not be compared")

    try:
        hb, wb = b.shape
        af = a.astype(np.float32)
        # `bf` is the frame the affine lives in; `b_own` is the real panel.
        b_own = b.astype(np.float32)
        bf = np.ascontiguousarray(np.fliplr(b_own)) if flip else b_own
        warped = cv2.warpAffine(af, M, (wb, hb), flags=cv2.INTER_LINEAR)
        cover = cv2.warpAffine(np.ones(a.shape, np.uint8), M, (wb, hb),
                               flags=cv2.INTER_NEAREST) > 0
        if valid_a is not None or valid_b is not None:
            from .sample_validity import aligned, neighborhood
            cover &= aligned(valid_a, valid_b, M, a.shape, b.shape, flip=flip)
        n_overlap = int(cover.sum())
        if n_overlap < MIN_OVERLAP_PX:
            return _blank(
                f"the two panels overlap over only {n_overlap} px under the "
                f"recorded transform (need {MIN_OVERLAP_PX}), too little for "
                f"a correlation to mean anything")

        # The REGION for the whole-region numbers: the inlier box when one
        # was given and enough of it is covered, else the overlap. A box too
        # small to measure is not an error -- the overlap answers instead,
        # and `region` says which one did.
        region_mask, region = cover, "overlap"
        ib = _clamped_box(inlier_box_b, wb, hb) if inlier_box_b is not None else None
        if ib is not None:
            x0, y0, x1, y1 = ib
            m = np.zeros_like(cover)
            m[y0:y1, x0:x1] = True
            m &= cover
            if int(m.sum()) >= MIN_OVERLAP_PX:
                region_mask, region = m, "inlier_box"
            else:
                ib = None

        overlap_r = _pearson(warped[region_mask], bf[region_mask])
        ib_own = (wb - ib[2], ib[1], wb - ib[0], ib[3]) if (flip and ib is not None) else ib
        control_r, control_region = _control_in(af, b_own, ib_own, valid_a, valid_b)
        if overlap_r is None or control_r is None:
            return _blank("one of the panels has no pixel variance in the "
                          "compared region, so a correlation is undefined",
                          region)

        ncc = _local_ncc(warped, bf, NCC_WINDOW)
        # Only the interior: a window straddling the edge of the region
        # averages in pixels the transform never covered.
        erode = np.ones((NCC_WINDOW, NCC_WINDOW), np.uint8)
        interior = cv2.erode(region_mask.astype(np.uint8), erode) > 0
        if not interior.any():
            return _blank("the compared region is narrower than the "
                          f"{NCC_WINDOW}px correlation window, so no interior "
                          "pixel could be measured", region)
        agree_frac = float((ncc[interior] > AGREE_NCC).mean())

        # THE GATE'S TWO NUMBERS, always over the whole overlap: where the
        # agreement is coherent, and whether alignment mattered there.
        if valid_a is not None or valid_b is not None:
            clean = neighborhood(cover, NCC_WINDOW//2)
            box_b, agree_px = _largest_blob((ncc > BLOB_NCC) & clean, clean)
        else:
            box_b, agree_px = _largest_blob((ncc > BLOB_NCC) & cover)
        box_a = None
        r_blob = c_blob = None
        if box_b is not None:
            box_a = _box_through(cv2.invertAffineTransform(M), box_b, a.shape)
            bb = _clamped_box(box_b, wb, hb)
            if bb is not None:
                x0, y0, x1, y1 = bb
                m = np.zeros_like(cover)
                m[y0:y1, x0:x1] = True
                m &= cover
                if int(m.sum()) >= MIN_BLOB_PX:
                    r_blob = _pearson(warped[m], bf[m])
                    bb_own = (wb - bb[2], bb[1], wb - bb[0], bb[3]) if flip else bb
                    c_blob, _how = _control_in(af, b_own, bb_own, valid_a, valid_b)
            if flip:
                # Back into b's OWN frame: mirror x. Anything drawing on the
                # real panel needs this box, not the one the detector saw.
                x0, y0, x1, y1 = box_b
                box_b = [float(wb) - x1, y0, float(wb) - x0, y1]
    except Exception as exc:  # noqa: BLE001 -- named, never silent
        return _blank(f"the control could not be measured "
                      f"({type(exc).__name__}: {exc})")

    r4 = lambda v: None if v is None else round(float(v), 4)  # noqa: E731
    return {
        "region": region,
        "control_region": control_region,
        # The frame the affine and inlier_box_b were recorded in. agree_box_b
        # is ALWAYS reported in b's own frame; when this is true the recorded
        # inlier_box_b is not, and a consumer drawing it must mirror x.
        "flip": bool(flip),
        "overlap_r": r4(overlap_r),
        "control_r": r4(control_r),
        "lift": r4(float(overlap_r) - float(control_r)),
        "agree_frac": round(agree_frac, 4),
        "agree_px": int(agree_px),
        "agree_share": round(agree_px / float(n_overlap), 4),
        "agree_box_a": None if box_a is None else [round(v, 1) for v in box_a],
        "agree_box_b": None if box_b is None else [round(v, 1) for v in box_b],
        "overlap_r_blob": r4(r_blob),
        "control_r_blob": r4(c_blob),
        "lift_in_blob": (None if r_blob is None or c_blob is None
                         else r4(float(r_blob) - float(c_blob))),
        "n_overlap_px": n_overlap,
        "window": NCC_WINDOW,
        "ncc_min": AGREE_NCC,
        "blob_ncc": BLOB_NCC,
        "note": "",
        "code_sha": code_sha(),
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _measured(block: Any) -> bool:
    """A block the gate can DECIDE. Not merely one with numbers in it.

    Both parts of the gate must be answerable: `agree_share` always, and
    `lift_in_blob` whenever the share clears its threshold -- because that is
    the case the second part decides. A block whose share passes but whose
    blob correlation is missing (zero variance inside the region, or a
    fixture built without it) is an INCOMPLETE measurement, and reading it as
    a failure would demote the group as a lookalike on our own silence
    (LESSONS.md #1). Below the share threshold the blob lift is moot, so the
    block is decided without it.
    """
    if not isinstance(block, dict) or block.get("note"):
        return False
    if not (_num(block.get("agree_share")) and _num(block.get("lift"))):
        return False
    if block["agree_share"] >= AGREE_SHARE_MIN and not _num(block.get("lift_in_blob")):
        return False
    return True


def gate_reason(block: Any) -> Optional[str]:
    """Why this match should not be read as a duplication, or None to pass.

    THREE OUTCOMES, and the middle one is the reason this returns a sentence
    rather than a bool: a missing or unmeasurable block yields a "not
    measured" sentence, never a "failed" one. A caller that collapses the two
    turns our own silence into a finding about the paper.
    """
    if not isinstance(block, dict):
        return ("this pair has not been compared against an unaligned "
                "control")
    note = block.get("note")
    if note:
        return f"not measured: {note}"
    if not _measured(block):
        if (_num(block.get("agree_share")) and _num(block.get("lift"))
                and not _num(block.get("lift_in_blob"))):
            return ("not measured: the agreeing region carried no "
                    "correlation, so the alignment could not be tested "
                    "against its control there")
        return ("this pair has not been compared against an unaligned "
                "control")
    share = block["agree_share"]
    if share < AGREE_SHARE_MIN:
        return (f"the largest region that actually agrees covers only "
                f"{share:.0%} of the overlap (needs {AGREE_SHARE_MIN:.0%}): "
                f"the panels meet under the transform but nothing coherent "
                f"inside them is the same")
    lift = block["lift_in_blob"]          # guaranteed numeric by _measured
    if lift < LIFT_MIN:
        c = block.get("control_r_blob")
        return (f"inside the agreeing region, aligning raises r by only "
                f"{lift:+.2f} over the unaligned control"
                + (f" (r = {c:.2f} with no transform at all)"
                   if isinstance(c, (int, float)) else "")
                + f" (needs {LIFT_MIN:+.2f}): these panels resemble each "
                f"other there whether or not they are aligned")
    return None


def gate_state(block: Any) -> str:
    """`"passed" | "failed" | "not_measured"` -- the manifest's own word."""
    if not _measured(block):
        return "not_measured"
    return "failed" if gate_reason(block) else "passed"


def control_sentence(block: Any) -> str:
    """One line for an exhibit caption. Empty when there is nothing to say.

    Both parts of the gate appear with the correlation that explains them,
    because a reader needs the WHERE and the WHETHER together: how much of
    the overlap agrees coherently, and the aligned r against the unaligned r
    inside that region.
    """
    state = gate_state(block)
    if state == "not_measured":
        return ""
    share = block["agree_share"]
    r, c, lift = block.get("overlap_r_blob"), block.get("control_r_blob"), block.get("lift_in_blob")
    if r is None or c is None or lift is None:
        r, c, lift = block["overlap_r"], block["control_r"], block["lift"]
        where = "over the overlap"
    else:
        where = "inside that region"
    tail = (f"Aligned r = {r:.2f} against r = {c:.2f} for the same two panels "
            f"UNALIGNED {where} (lift {lift:+.2f}).")
    if state == "passed":
        return (f"Control: the largest region that agrees covers "
                f"{share:.0%} of the overlap. {tail} The agreement is "
                f"specific to this alignment.")
    return f"Control: {gate_reason(block)}. {tail}"

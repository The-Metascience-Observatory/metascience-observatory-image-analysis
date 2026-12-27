"""Withhold the panel's CHROME from keypoint detection.

THE PROBLEM IS UPSTREAM OF THE GATES. SIFT fires on high-contrast corners, and
in a figure panel the highest-contrast corners are not the data: they are tick
marks, axis corners, legend boxes, the glyph edges of tick labels, the panel
letter, the scale bar, the instrument footer. Two panels built from one
template therefore share hundreds of PIXEL-IDENTICAL keypoints, laid out
identically, which satisfy a rigid transform trivially. The match is real. The
evidence is made of the wrong pixels.

That single fact explains three things the post-hoc gates could not:

  * why segmenting montages made `transformed_match` fire on 27.6% of the
    Masliah corpus and trip the format alarm;
  * why the grain residual runs BACKWARDS as a discriminator (0.802 median on
    unflagged papers against 0.705 on PubPeer-flagged ones) -- identical
    rendered text really is identical pixels, so chrome scores HIGHER grain
    than tissue does;
  * why no scalar summary of the match separates true from false. Every gate
    tried on 2026-08-17 -- clique degree (69% vs 63%), `same_registration`
    (38% vs 59%), the near-identity transform (4% vs 5%) -- measures the match
    rather than what the match is made of.

So this module does not score a match. It removes the chrome BEFORE
`detectAndCompute` ever sees it, which is a one-argument change at the call
site: OpenCV's detector already takes a mask.

MEASURED 2026-08-17, inliers unmasked -> masked:

  TEM instrument overlay, 6 pairs (10.21608--mjfmct.2023.217551.1065,
      the corpus's largest false-positive cluster)      57-85 -> 0
  Plot-template cliques, 3 pairs (10.1093--hmg--ddw124,
      10.1038--s41541-021-00424-2)                      31, 58, 73 -> 0
  Fig. 3 h/i, a REAL duplication (10.1007--s004010051012)   280 -> 158
  Fig. 3 e/f, a REAL duplication (same paper)               144 -> 66

Nine false positives from two unrelated causes went to zero; both real
duplications survived well clear of `_MIN_INLIERS` (30). The mask is surgical
rather than blunt -- it withheld about 11% of keypoints on the TEM panels.

WHAT THIS COSTS, STATED HERE BECAUSE IT IS EASY TO DISCOVER TOO LATE. A chart
is chrome almost everywhere; strip the ink and there is little left to match.
That is why the clique pairs went to EXACTLY zero rather than merely below
threshold, and it means a genuinely re-used bar chart becomes near-invisible to
the masked pass -- a duplication class sleuths do report. The caller must
therefore keep the unmasked pass and treat the masked one as a SECOND opinion
(`content_match_ratio` in `match_stats`), demoting a chrome-only match to the
`chart_furniture` context kind rather than dropping it. A demotion a human can
overturn is recoverable; a deletion is not.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .constants import OVERLAY_SAT_MIN

#: A row or column this dominated by pure ink / pure paper is a band, not
#: content: an instrument footer, a caption strip, a running header. Measured
#: on the TEM panels, whose white footer band runs >0.9 extreme while the
#: micrograph rows above it sit under 0.05.
#:
#: SET AT 0.60 FIRST, WHICH WAS A COSTLY MIDPOINT. The measurement above
#: supports 0.90 comfortably; 0.60 was chosen as "nowhere near either", and
#: that reasoning ignored the case neither number was measured on -- a
#: specimen on a WHITE SLIDE. A brain section is 56% near-white background,
#: so rows straight through the tissue run 60-70% extreme and were masked
#: wholesale. MEASURED on `10.1093--hmg--ddw124` xref203: 314 of 1124 rows and
#: 482 of 1002 columns tripped the rule and the panel came back 26% KEPT.
#: Three groups there carry grain 0.905-0.929 -- literally the same pixels, a
#: 1.30x magnification of a brain section -- and scored `content_match_ratio`
#: 0.0, because the mask had claimed the evidence. The synthetic fixture could
#: not catch it: `_field()` is Gaussian noise with no white background at all,
#: so the tests exercised a panel type the corpus barely contains.
_BAND_EXTREME_FRAC = 0.90

#: ...AND the band must run in from an EDGE. This is the load-bearing half.
#: Raising the fraction alone only took that panel from 26% to 32% kept,
#: because a section on a slide still has near-white rows scattered through
#: it; requiring a contiguous run from a margin took it to 75% while leaving
#: the TEM footer 100% withheld. Furniture is mounted at the frame: a footer,
#: a header, a caption strip, a margin rule. A blank row through the MIDDLE of
#: a panel is the specimen's own background, and masking it takes the
#: specimen with it.
_BAND_EDGE_ONLY = True

#: "Extreme" means the very ends of the histogram. Rendered chrome is pure ink
#: on pure paper; photographic tone, even a blown highlight, is not both.
_INK_MAX = 10
_PAPER_MIN = 245

#: A component no bigger than this share of a side is glyph-sized: a tick
#: label, a panel letter, an axis annotation.
_GLYPH_MAX_SIDE_FRAC = 0.06

#: ...OR this many pixels, whichever is larger. A GLYPH HAS AN ABSOLUTE SIZE
#: and a fraction alone gets it wrong at both ends of the panel-size range.
#: MEASURED on `10.1074--jbc.m109.081950` xref88-seg1, a 238px-wide montage
#: crop: 6% of the width is 14px while the label letters measure 16px, so
#: every one of them escaped by two pixels. The same rule works on a 1000px
#: panel and fails on a narrow crop OF THE SAME FIGURE, which is exactly the
#: shape segmentation produces.
#:
#: Named `_COMPONENT_` because `image_analysis._GLYPH_MAX_SIDE_PX` (128) asks a
#: DIFFERENT question in an adjacent file -- whether a WHOLE PANEL is a
#: rendered letter rather than data. One name for two subjects invites reading
#: the wrong constant's rationale and believing it.
_GLYPH_COMPONENT_MAX_PX = 24

#: Saturated paint above this share of the panel is the DATA, not annotation.
#: See the guard in signal 1: without it the rule inverts on fluorescence.
_OVERLAY_MAX_AREA_FRAC = 0.15

#: A SOLID, elongated component is a rule: a scale bar, an axis, a box edge.
#: Both conditions are required -- elongated-but-sparse is a row of tissue,
#: and solid-but-square is a blot.
_BAR_MIN_FILL = 0.75
_BAR_MIN_ASPECT = 4.0
_BAR_MIN_AREA = 20

#: Keypoints are computed over a neighbourhood, so a mask flush to the glyph
#: still admits descriptors that straddle its edge. Grow it slightly.
_DILATE_PX = 5


def _edge_run(hit: np.ndarray) -> np.ndarray:
    """Indices of the contiguous runs of `hit` that touch either end.

    A furniture band is mounted at the frame, so it reaches a margin. Anything
    `hit` marks in the interior is the specimen's own background and is left
    alone -- with `_BAND_EDGE_ONLY` False this degrades to the old
    mask-every-hit-row behaviour, which is recorded rather than deleted
    because it is what the constant is calibrated against.
    """
    n = int(hit.size)
    if not n:
        return np.empty(0, dtype=int)
    if not _BAND_EDGE_ONLY:
        return np.where(hit)[0]
    out: list[int] = []
    i = 0
    while i < n and hit[i]:
        out.append(i)
        i += 1
    j = n - 1
    while j >= 0 and hit[j]:
        out.append(j)
        j -= 1
    return np.asarray(sorted(set(out)), dtype=int)


#: A panel needs this share of genuinely chromatic pixels before its COLOUR
#: means anything. A count is not enough and using one was a real error:
#: `10.1523--jneurosci.0775-16.2016` xref138-seg4 is 95% grey with a 4.6%
#: warm annotation, and a 200-pixel floor let those 23,623 pixels speak for
#: the whole panel -- reporting a 42 deg difference from its own sibling.
#: With a FRACTION it abstains, which is the honest answer. Found by
#: implementing this independently of session 0b319aa2 and disagreeing with
#: its measurement on exactly one of four cases; the disagreement was mine.
_COLOUR_MIN_CHROMA_FRAC = 0.10


def colour_direction(bgr: np.ndarray, cv2: Any, valid=None) -> Optional[np.ndarray]:
    """Mean unit BGR direction over the panel's chromatic pixels, or None.

    None means ABSTAIN -- there is not enough colour here to compare -- and it
    is the load-bearing state, not a failure path. 34 of 193 groups on the
    Masliah review queue are near-grey, and BOTH of the strongest true
    positives in the project are among them: `10.1007--s004010051012` Fig. 3
    is a brown immunostain at saturation 0.00. A version of this that read
    "no colour" as "the colours agree" would clear the finding the whole
    project was built on. Same shape as `ocr_unavailable` vs `no_text_layer`
    and `package_missing` vs `r_absent`: the absence of a measurement is not
    a measurement.
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] != 3:
        return None
    sat = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))[1]
    sel = sat > _sat_min()
    population = sel.size if valid is None else int(np.count_nonzero(valid))
    if valid is not None:
        sel &= valid
    if not population or float(sel.sum()) / population < _COLOUR_MIN_CHROMA_FRAC:
        return None
    px = bgr[sel].astype(np.float64)
    norm = np.linalg.norm(px, axis=1)
    px = px[norm > 1e-6] / norm[norm > 1e-6, None]
    if not len(px):
        return None
    v = px.mean(axis=0)
    n = float(np.linalg.norm(v))
    return None if n < 1e-9 else v / n


def kept_fraction(mask: Optional[np.ndarray]) -> float:
    """Share of the panel the mask KEEPS. 1.0 when there is no mask.

    Reported next to `content_match_ratio` so the ratio can be diagnosed from
    outside: a ratio without its denominator's provenance cannot be told apart
    from an over-aggressive mask, which is exactly the confusion that cost a
    corpus measurement. Requested by session 0b319aa2, and it was the right
    thing to ask for -- 26% kept on a tissue panel is the whole explanation
    for a 0.0 ratio on a 0.92-grain duplication.
    """
    if mask is None:
        return 1.0
    return round(float((mask > 0).mean()), 3)


def _sat_min() -> int:
    """The overlay-saturation cut, from its one definition (`constants`).
    Used to be a lazy import of `image_analysis._OVERLAY_SAT_MIN` wrapped in
    a broad except, which was a cycle with a silent fallback."""
    return int(OVERLAY_SAT_MIN)


def chrome_mask(bgr: np.ndarray, cv2: Any) -> Optional[np.ndarray]:
    """A uint8 mask for `detectAndCompute`: 255 = keep, 0 = withhold.

    Args:
        bgr: the panel as a 3-channel BGR image. A single-channel array is
            accepted and simply loses signal 1 (there is no colour in it).
        cv2: the already-imported OpenCV module. REQUIRED, and required on
            purpose: the only caller is `_tier4_transformed`, which cannot
            reach this point without an engine, and the tests hold one too.
            An optional parameter here meant a bare `except ImportError:
            return None` -- and `None` is a real answer in this function
            ("nothing to mask"), so an absent OpenCV would have been reported
            as a clean panel. That is the substitution this codebase keeps
            having to unlearn; deleting the branch is cheaper than
            distinguishing the two Nones.

    Returns None when there is nothing to withhold, or when withholding it
    would blind the detector -- `None` is exactly what OpenCV means by "no
    mask", so either degrades to today's unmasked behaviour.
    """
    if bgr is None or not getattr(bgr, "size", 0):
        return None

    if bgr.ndim == 3 and bgr.shape[2] == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        colour = bgr
    else:
        gray = bgr if bgr.ndim == 2 else bgr[:, :, 0]
        colour = None
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return None

    chrome = np.zeros((h, w), np.uint8)

    # 1. PAINTED OVERLAY. Saturated colour on an image whose data is
    #    photographic is annotation: the red `m`/`r`/`R` letters scattered over
    #    a grayscale TEM field, an arrow, a coloured bracket. A statistical map
    #    laid over an atlas is also saturated, and withholding it is correct
    #    too -- `_overlay_split` exists precisely because the SHARED thing
    #    there is the backdrop, not the paint.
    #
    #    GUARDED BY AREA, and the guard is the whole difference between a
    #    scalpel and an inverted mask. This rule was calibrated on red letters
    #    scattered over a GRAYSCALE TEM field, where the saturated pixels are
    #    annotation by construction. On a fluorescence panel the SPECIMEN is
    #    the saturated thing. MEASURED on `10.1074--jbc.m109.081950`
    #    xref88-seg1, a green-channel montage: this rule alone claimed 81.3%
    #    of the specimen pixels, and the finished mask kept 79% of the bright
    #    label margin while withholding 97% of the dark tiles -- the precise
    #    opposite of its job, on a panel type nobody had pointed it at.
    #    Annotation is a small minority of a panel; a channel is most of a
    #    tile. Above the cut the colour is the data and nothing is withheld
    #    for being coloured.
    if colour is not None:
        sat = cv2.split(cv2.cvtColor(colour, cv2.COLOR_BGR2HSV))[1]
        hot = sat > _sat_min()
        if hot.any() and float(hot.mean()) < _OVERLAY_MAX_AREA_FRAC:
            chrome[hot] = 255

    extreme = ((gray >= _PAPER_MIN) | (gray <= _INK_MAX)).astype(np.uint8)

    # 2. BANDS AT THE EDGES. A run of pure ink/paper rows coming in from a
    #    margin is the frame the panel is mounted in, whatever it contains --
    #    the instrument footer carrying "HV=100.0kV / Direct Mag: 4000x", a
    #    caption strip, a header rule. Masked wholesale, because its TEXT is
    #    what matches, not its extent. Interior blank rows are NOT furniture:
    #    they are the slide the specimen sits on. See `_BAND_EDGE_ONLY`.
    if extreme.size:
        chrome[_edge_run(extreme.mean(axis=1) > _BAND_EXTREME_FRAC), :] = 255
        chrome[:, _edge_run(extreme.mean(axis=0) > _BAND_EXTREME_FRAC)] = 255

    # 3. GLYPHS AND RULES. What survives the band test is loose chrome sitting
    #    on the data: tick labels along an axis, a panel letter, and the scale
    #    bar -- which is a SOLID elongated component and nothing else in a
    #    micrograph is.
    #
    #    PER POLARITY, not on the union, and this is not a detail. `extreme`
    #    is white-ink OR black-ink in one array, so black text sitting on a
    #    white page background is 8-CONNECTED TO IT and the two fuse into a
    #    single component. MEASURED on `10.1172--jci118478` xref36: 100% of
    #    the "Control" glyph pixels landed inside one component covering 24.7%
    #    of the panel, which is never glyph-sized and so was never withheld.
    #    All 62 inliers of that paper's finding were on label strips and none
    #    were inside a tile. Ink is ink of ONE polarity against its own ground.
    max_side_w = max(_GLYPH_MAX_SIDE_FRAC * w, _GLYPH_COMPONENT_MAX_PX)
    max_side_h = max(_GLYPH_MAX_SIDE_FRAC * h, _GLYPH_COMPONENT_MAX_PX)
    for layer in ((gray >= _PAPER_MIN).astype(np.uint8),
                  (gray <= _INK_MAX).astype(np.uint8)):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(layer, 8)
        selected = np.zeros(n, dtype=bool)
        for i in range(1, n):
            x, y, cw, ch, area = (int(v) for v in stats[i][:5])
            if cw <= 0 or ch <= 0:
                continue
            fill = area / float(cw * ch)
            aspect = max(cw, ch) / float(max(1, min(cw, ch)))
            glyph = cw <= max_side_w and ch <= max_side_h
            bar = (fill > _BAR_MIN_FILL and aspect >= _BAR_MIN_ASPECT
                   and area > _BAR_MIN_AREA)
            if glyph or bar:
                selected[i] = True
        # Label zero is background. One gather preserves the exact union of
        # selected components without rescanning all pixels for every glyph.
        chrome[selected[labels]] = 255

    if not chrome.any():
        return None                      # nothing withheld: say so as None
    chrome = cv2.dilate(chrome, np.ones((_DILATE_PX, _DILATE_PX), np.uint8))

    keep = cv2.bitwise_not(chrome)
    # A mask that withholds nearly everything is not a mask, it is a refusal to
    # look. Better to run unmasked and let the ratio show the match was chrome
    # than to report zero inliers from a panel we blinded ourselves to.
    if float((keep > 0).mean()) < 0.05:
        return None
    return keep

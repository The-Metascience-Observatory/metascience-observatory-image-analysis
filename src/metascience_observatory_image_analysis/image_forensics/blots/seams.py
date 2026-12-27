"""Straight-seam discontinuity search for one blot panel, field KEPT.

WHY A SECOND REFERENCE-FREE INSTRUMENT. `blots.frequency` describes the
periodic lattice that GENERATIVE upsamplers leave behind. That is the right
instrument for "was this membrane synthesised" and the WRONG one for the
manipulation actually catalogued on real published blots: a lane cut out, a
strip pasted in, a background spliced from a second exposure. MEASURED on
BioFors CSTD (181 annotated positives, 1,534 task negatives, the only genuine
published-blot manipulation ground truth we hold), the frequency field scores
image-level AUC 0.498 at patch 32 and 0.573 at patch 24, and localises the
annotated region with its most anomalous patch 20.1% of the time against an
18.5% random-patch null -- a 1.09x lift, which is nothing. The mechanism and
the class do not match, and the WIFS 2024 authors measured the same asymmetry
from the other side: their diffusion-artefact detector LOSES to TruFor on the
one arm edited by hand in GIMP.

WHAT THIS COMPUTES. CSTD's own geometry says what to look for. Its 595
annotated boxes are median 10 x 30 px with a median MIN side of 8 px -- 100%
of them are smaller than one `blots.frequency` patch -- and 70% are taller than
wide, on host strips of median 348 x 58. Those are not textured regions. They
are thin, straight, largely full-height discontinuities. So this scans candidate
seam LINES rather than patches, and asks three questions at each one:

    intensity_step  the background level jumps across the line
    noise_step      the local noise level jumps across it (two exposures, two
                    scanners, or one region resampled and the other not)
    coherence       the jump has the SAME SIGN down the whole line

`coherence` is what separates a splice from biology, and it is the load-bearing
term. A real band edge is a large intensity step too, but it is confined to the
rows the band occupies; a scalpel cut runs the full height. Without it this
would fire on every lane boundary in the corpus.

THE PANEL IS ITS OWN CONTROL, as in `blots.frequency.anomaly_map`: each line's
raw measurements are converted to a robust z against the distribution over all
the OTHER candidate lines in the same panel, using median and MAD. No
cross-corpus calibration, so a differently compressed journal figure does not
invalidate it, and a panel that is uniformly seamy does not flatter itself.

NOTHING HERE IS CALIBRATED. No threshold, no verdict, no severity, and
`score`'s particular weighting is a DECLARED combination to be evaluated, not a
tuned one -- which is why the three components are returned separately and the
measurement scores each on its own. Read
`docs/datasets/blot-seam-*.md` before wiring any consumer.

THE COMPRESSION CONFOUND, AND WHY IT TURNED OUT SMALLER THAN EXPECTED. JPEG's
8 px transform grid leaves real, straight discontinuities at columns divisible
by 8, and any panel out of a lossy source has them; this module was written
expecting them to dominate. MEASURED, they do not, and `coherence` is the
reason: JPEG quantises each 8x8 block INDEPENDENTLY, so the sign of the step at
a column boundary changes from one block ROW to the next, and the sign
agreement collapses over a strip spanning several block rows. Across heights
24-128 px and qualities 10-75 the grid-aligned share of the top ten lines sits
at or near the 1/8 chance rate, rising only in the harshest corner (quality 10
on a 32 px strip), and a real cut still ranks first on a blocked panel.
`grid_aligned_fraction` is therefore kept as a CHECK that a given result is not
blocking -- not as a correction, and not as a threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import Refusal, robust_z

#: A line needs this many pixels along it before "the step has a consistent
#: sign down the whole line" means anything. At 16 px a single band edge spans
#: the lot and coherence becomes 1.0 by default rather than by evidence.
MIN_LINE_PX = 24

#: Pixels sampled either side of a candidate line. Four is the largest window
#: that still resolves the 8 px median annotated box width: a wider one
#: straddles two seams in the lane-splice case and averages both away.
DEFAULT_HALF_WIDTH = 4

#: JPEG's transform grid. Not a tunable -- it is the DCT block size.
_JPEG_BLOCK = 8

#: Candidate lines this close to the panel border are not scanned. A panel is a
#: CROP, so its outermost columns are the cut the harvester made, not one the
#: authors made -- a white margin or a page-background transition beside a blot
#: is a genuine, straight, perfectly coherent discontinuity and has nothing to
#: do with the figure's integrity. MEASURED before this existed: 56% of top
#: seams on BioFors CSTD landed within 5% of the border while the annotated
#: boxes sit mid-strip (median relative x 0.48), so the strongest line was
#: usually furniture. The sweep (localised vs its OWN uniform null at each
#: margin, since a narrower search space raises the chance rate too):
#:
#:     margin   0     4     8    16    24    32
#:     hit   .324  .324  .419  .447  .469  .464
#:     null  .145  .145  .173  .156  .134  .140
#:     lift  2.23  2.23  2.42  2.86  3.50  3.32
#:     edge%   56%   56%   14%    4%    2%    1%
#:
#: 24 px both maximises lift and takes the edge artefact to 2%, at no coverage
#: cost (refusals were 2 of 181 at every margin).
#:
#: HELD OUT, so this is not a constant fitted on its own report: re-chosen on
#: half the CSTD papers and scored on the other half (split by PAPER -- an
#: image split leaks, since one figure contributes several strips), eight
#: splits, top-1 seam -> held-out lift median 3.01x, range 1.18-7.40x. The
#: effect survives; the fitted 4.0x was optimistic by about a quarter.
#:
#: The value is NOT load-bearing, which is the useful part: the fit halves
#: chose 16, 24 and 32 on different splits and the full-data curve is flat
#: across them (2.86 / 3.50 / 3.32). The margin only has to be big enough to
#: clear the crop edge. Full numbers in
#: `docs/datasets/blot-seam-cstd-2026-09-13.md`.
DEFAULT_MARGIN_PX = 24


@dataclass(frozen=True)
class SeamField:
    """Per-line seam measurements over one panel, with their positions.

    `axis` is the axis the seams run ALONG: "vertical" means the candidate
    seams are columns (a vertical cut, the 70% majority in CSTD), "horizontal"
    means rows. `positions` holds each candidate line's coordinate on the other
    axis, so a finding can be located.

    `reason` is non-empty exactly when the arrays are empty -- a panel too
    small or too narrow to scan is a NAMED refusal, never an all-zero field
    that would read as "scanned, and seamless". `code` is the same refusal
    as a `common.REFUSAL_CODES` member, for counting.
    """

    axis: str
    positions: np.ndarray
    intensity_step: np.ndarray
    noise_step: np.ndarray
    coherence: np.ndarray
    score: np.ndarray
    half_width: int
    reason: str = ""
    #: `common.REFUSAL_CODES` member when refused, "" otherwise.
    code: str = ""

    @property
    def ok(self) -> bool:
        return self.positions.size > 0

    def component_z(self) -> dict[str, np.ndarray]:
        """Each raw component converted to the same within-panel robust z.

        Comparing RAW `intensity_step` across panels is a confound, not a
        measurement: it carries the panel's own contrast, so a busy strip with
        many bands has larger steps than a faint one whatever was done to it.
        The first scoring run here read component AUCs of 0.42-0.48 -- below
        chance -- off exactly that mistake, while the z-normalised `score` read
        above it. Anything comparing components ACROSS panels uses these.
        """
        return {"intensity_step": robust_z(self.intensity_step),
                "noise_step": robust_z(self.noise_step),
                "coherence": self.coherence}

    def grid_aligned_fraction(self, top_n: int = 10) -> float:
        """Share of this panel's `top_n` highest-scoring lines on the JPEG grid.

        High values mean the field is reading block artefacts. Reported rather
        than silently corrected, because a panel whose strongest lines are all
        multiples of 8 has told you its compression history, not its integrity.
        """
        if not self.ok or not np.any(self.score > 0):
            # No line scored above the panel's own baseline, so there is no
            # result to BE grid-aligned. Ranking an all-tied field would hand
            # back whatever order argsort happened to produce and read as a
            # measurement -- which it is not.
            return 0.0
        n = min(int(top_n), self.positions.size)
        order = np.argsort(self.score)[::-1][:n]
        return float(np.mean(self.positions[order] % _JPEG_BLOCK == 0))


def _refusal(axis: str, half_width: int, code: str, reason: str) -> SeamField:
    empty = np.empty(0, dtype=float)
    return SeamField(axis, np.empty(0, dtype=int), empty, empty, empty, empty,
                     half_width, reason=reason, code=Refusal(code, reason).code)


def seam_field(gray: np.ndarray, *, axis: str = "vertical",
               half_width: int = DEFAULT_HALF_WIDTH,
               margin_px: int = DEFAULT_MARGIN_PX, valid=None) -> SeamField:
    """Seam measurements for every candidate line across one panel.

    Refuses BY NAME rather than degrading. `axis="vertical"` scans columns.
    `margin_px` excludes candidate lines that close to the panel border --
    see `DEFAULT_MARGIN_PX` for the measurement that put it there.
    """
    from ..text_regions import require_spatial_eligibility
    require_spatial_eligibility('seams', valid)
    if axis not in ("vertical", "horizontal"):
        raise ValueError(f"axis must be 'vertical' or 'horizontal', got {axis!r}")
    if half_width < 1:
        raise ValueError(f"half_width must be >= 1, got {half_width}")

    img = np.asarray(gray, dtype=np.float64)
    if img.ndim != 2:
        return _refusal(axis, half_width, "not_2d", "not a 2-D greyscale panel")
    if img.max() > 1.0:
        img = img / 255.0
    # Scanning rows is scanning columns of the transpose. One implementation,
    # so the two axes cannot drift apart.
    work = img if axis == "vertical" else img.T
    along, across = work.shape        # along = pixels down each candidate line

    if along < MIN_LINE_PX:
        return _refusal(axis, half_width, "too_short_along",
                        f"panel is {along} px along the {axis} seam axis, under the "
                        f"{MIN_LINE_PX} px floor -- too short to test coherence, NOT clean")
    if across < 2 * half_width + 1:
        return _refusal(axis, half_width, "too_narrow",
                        f"panel is {across} px across, under the {2 * half_width + 1} px "
                        f"needed for a +/-{half_width} px window -- NOT clean")

    # A local-noise estimate that needs no kernel: the first difference along
    # the line. Band structure is smooth along a lane, so this is dominated by
    # grain, and it is immune to the content the intensity term is measuring.
    grain = np.abs(np.diff(work, axis=0))

    lo = max(half_width, int(margin_px))
    hi = across - max(half_width, int(margin_px)) + 1
    if hi <= lo:
        return _refusal(axis, half_width, "no_room_inside_margin",
                        f"panel is {across} px across, leaving no candidate line outside a "
                        f"{margin_px} px border margin -- NOT clean")
    positions = np.arange(lo, hi, dtype=int)
    safe = None if valid is None else (valid if axis == 'vertical' else valid.T)
    if safe is not None:
        # Both adjacent rows participate in the noise difference.
        from ..sample_validity import neighborhood
        safe = neighborhood(safe, 1)
        supported = []
        for x in positions:
            selected = safe[:,x-half_width:x+half_width].all(axis=1)
            # Intensity samples alone cannot establish the adjacent-row noise
            # population. Isolated remaining rows otherwise produce NaN scores.
            if selected.sum() >= MIN_LINE_PX and (selected[:-1] & selected[1:]).sum() >= MIN_LINE_PX-1:
                supported.append(x)
        positions = np.asarray(supported, dtype=int)
        if not positions.size:
            return _refusal(axis, half_width, 'insufficient_nontext_support', 'insufficient_nontext_support')
    intensity_step = np.empty(positions.size, dtype=float)
    noise_step = np.empty(positions.size, dtype=float)
    coherence = np.empty(positions.size, dtype=float)

    for i, x in enumerate(positions):
        left = work[:, x - half_width:x]
        right = work[:, x:x + half_width]
        # Per-row difference, then a MEDIAN over rows: a handful of rows
        # crossing a band must not carry the line.
        selected = np.ones(along, bool) if safe is None else safe[:,x-half_width:x+half_width].all(axis=1)
        d_row = right[selected].mean(axis=1) - left[selected].mean(axis=1)
        intensity_step[i] = abs(float(np.median(d_row)))
        # Sign agreement down the line. A full-height cut approaches 1; a band
        # edge, which reverses above and below the band, approaches 0.
        signs = np.sign(d_row)
        coherence[i] = abs(float(np.mean(signs))) if signs.size else 0.0

        gl = grain[:, x - half_width:x]
        gr = grain[:, x:x + half_width]
        noise_selected = selected[:-1] & selected[1:]
        noise_step[i] = abs(float(np.median(gr[noise_selected].mean(axis=1)) - np.median(gl[noise_selected].mean(axis=1))))

    # DECLARED combination, not a fitted one: either channel may carry a real
    # seam alone, so take the stronger of the two z's, and require the sign
    # agreement that distinguishes a cut from biology. The components are
    # returned so this weighting can be re-decided from the measurement instead
    # of from taste.
    score = coherence * np.maximum(robust_z(intensity_step), robust_z(noise_step))
    return SeamField(axis, positions, intensity_step, noise_step, coherence,
                     score, half_width)


def seam_boxes(field: SeamField, panel_shape: tuple[int, int], *, top_n: int = 3,
               min_separation: int = 8) -> list[list[int]]:
    """The `top_n` highest-scoring seams as xyxy boxes, non-maximum suppressed.

    Boxes are the full extent of the panel along the seam and `half_width`
    either side across it, because that is the region the measurement actually
    describes -- reporting a 1 px line would claim a precision the window does
    not have. `min_separation` keeps two boxes from naming the same seam twice.
    """
    if not field.ok:
        return []
    h, w = panel_shape
    chosen: list[int] = []
    for i in np.argsort(field.score)[::-1]:
        x = int(field.positions[i])
        if any(abs(x - c) < min_separation for c in chosen):
            continue
        chosen.append(x)
        if len(chosen) >= top_n:
            break
    boxes = []
    for x in chosen:
        lo, hi = x - field.half_width, x + field.half_width
        if field.axis == "vertical":
            boxes.append([max(0, lo), 0, min(w, hi), h])
        else:
            boxes.append([0, max(0, lo), w, min(h, hi)])
    return boxes


# ---------------------------------------------------------------------------
# The review-only channel: which panels, and when a seam is worth showing
# ---------------------------------------------------------------------------

#: BLOT-LIKE, for a panel the learned typer did not type. MEASURED 2026-10-01
#: on every image of the BioFors papers carrying an IDD or CSTD annotation
#: (one image per BioFors class label, sub-panel crops): aspect >= 1.5, mean
#: chroma <= 8 grey levels and under 55% paper-white admits 75.6% of 2,145
#: Blot/Gel images, 0.6% of 1,362 Microscopy, 2.2% of 93 Macroscopy and 0 of
#: 50 FACS. Aspect is what a blot strip is (CSTD hosts median 348 x 58);
#: chroma is what a fluorescence micrograph is not. The 24.4% of blots it
#: misses are mostly near-square gels, which the typer, not this, must catch.
BLOT_LIKE_MIN_ASPECT = 1.5
BLOT_LIKE_MAX_CHROMA = 8.0
BLOT_LIKE_MAX_PAPER_WHITE = 0.55
_PAPER_WHITE = 245


def blot_like(pixels: np.ndarray) -> tuple[bool, str]:
    """(admitted, why) for one untyped panel, RGB or greyscale uint8."""
    arr = np.asarray(pixels)
    if arr.ndim not in (2, 3) or arr.size == 0:
        return False, "not an image array"
    h, w = arr.shape[:2]
    if w < BLOT_LIKE_MIN_ASPECT * h:
        return False, f"aspect {w / max(h, 1):.2f} < {BLOT_LIKE_MIN_ASPECT}: not a strip"
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.int16)
        chroma = float((rgb.max(axis=2) - rgb.min(axis=2)).mean())
        grey = rgb.mean(axis=2)
    else:
        chroma, grey = 0.0, arr.astype(np.float64)
    if chroma > BLOT_LIKE_MAX_CHROMA:
        return False, f"mean chroma {chroma:.1f} > {BLOT_LIKE_MAX_CHROMA}: a colour image"
    white = float((grey >= _PAPER_WHITE).mean())
    if white >= BLOT_LIKE_MAX_PAPER_WHITE:
        return False, f"{white:.0%} paper-white: a chart or schematic"
    return True, "blot_like"


#: ISOLATION, the only per-panel statistic that changed anything. The top
#: seam's `score` over the best line at least `min_separation` px away.
#: MEASURED 2026-10-01 on BioFors CSTD (179 positives, 1,477 task negatives),
#: and it is NOT a screen -- image-level AUC 0.53, and the raw peak score is no
#: better (0.61-0.64 at any MAD floor, 12% TPR at 10% FPR) -- but an isolated
#: top seam LOCALISES the annotated cut far more often than a crowded one
#: (held-out numbers in `docs/datasets/clone-tier-2026-10-01.md`).
#: The threshold is the 80th percentile of the task negatives: a DECLARED
#: target of one panel in five, chosen on fit halves and checked held out.
ISOLATION_MIN = 1.7


def seam_candidate(gray: np.ndarray, *, valid=None, min_separation: int = 8,
                   isolation_min: float | None = None) -> dict:
    """The top vertical seam of one blot panel, and whether it is isolated.

    Always says what happened: `searched` False with the named refusal, or
    the top seam's box, position, score, isolation and within-panel component
    z's with `found` = isolation >= `isolation_min`. A refusal is not a clean
    panel and a non-isolated seam is not one either: this is a LOCALISER for
    a reviewer, licensed by its localisation lift, never a verdict."""
    isolation_min = ISOLATION_MIN if isolation_min is None else float(isolation_min)
    field = seam_field(gray, axis="vertical", valid=valid)
    if not field.ok:
        return {"searched": False, "found": False, "reason": field.reason,
                "code": field.code}
    if not np.any(field.score > 0):
        return {"searched": True, "found": False,
                "reason": "no line stands above the panel's own baseline"}
    order = np.argsort(field.score)[::-1]
    top = int(order[0])
    x = int(field.positions[top])
    runner = next((int(k) for k in order[1:]
                   if abs(int(field.positions[k]) - x) >= min_separation), None)
    second = float(field.score[runner]) if runner is not None else 0.0
    isolation = float(field.score[top] / second) if second > 0 else float("inf")
    z = field.component_z()
    box = seam_boxes(field, np.asarray(gray).shape[:2], top_n=1, min_separation=min_separation)[0]
    found = bool(isolation >= isolation_min)
    return {
        "searched": True, "found": found,
        "reason": "" if found else (f"top seam isolation {isolation:.2f} < {isolation_min}: "
                                    "a crowded field, where the top line localises at chance"),
        "axis": "vertical", "position": x, "box": [int(v) for v in box],
        "score": float(field.score[top]),
        "isolation": isolation if np.isfinite(isolation) else None,
        "isolation_min": isolation_min,
        "coherence": float(field.coherence[top]),
        "intensity_z": float(z["intensity_step"][top]),
        "noise_z": float(z["noise_step"][top]),
        "grid_aligned_fraction": field.grid_aligned_fraction(),
        "n_lines": int(field.positions.size),
    }

"""Blot strips: find single band rows anywhere in a figure, match strip to strip.

WHY A STRIP IS THE UNIT. MEASURED 2026-09-28 on the Berrio 2025 set (rodent
depression models, 112 papers flagged by the review's authors): on the dev
half, the pairwise tiers named ZERO of 25 alleged blot figures while finding
11 of 22 micrograph ones. Reading the misses, the allegation is almost always
one protein ROW reused as another -- "copied row of blots", "duplicated
loading controls", "copied and mirrored" -- and it fails in two places:

  * the row is never a panel. The learned splitter boxes a whole blot STACK
    (or, for the insets above bar charts, nothing but the chart), so a strip
    is only ever compared as part of a larger picture it shares nothing else
    with. Feng 2012 Fig 7: panel A's ERK blot was not boxed at all.
  * when strips ARE separate panels, the copy is partial and shifted: lanes
    2-3 of one strip are lanes 1-2 of another, mirrored or turned 180 degrees.
    Keypoints find almost nothing on smooth bands, and pHash compares whole
    panels.

So this module looks for band rows directly in the parent image, independent
of any splitter, and compares every strip with every other one over every
horizontal offset, identity / mirror / 180-degree rotation.

WHAT MAKES A MATCH EVIDENCE. Two loading-control rows of five even beta-actin
bands look alike whether or not one was copied, so band SHAPE agreement
(`shape_r`) is necessary and not sufficient. The discriminator is `grain_r`:
the correlation of the high-pass residual (film grain, dust, compression
noise) over the aligned overlap. Two exposures of two membranes do not share
their noise; two copies of one scan do. Both are reported; the thresholds
that turn them into a verdict are CALIBRATED ON THE DEV HALF of the Berrio
set and on its screened-clean papers, and recorded where they are declared.

Pure numpy/OpenCV; no model, no network.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .common import STRIP_CONSUMER, Refusal, require_valid

#: Band blob geometry, in parent-image pixels. A band is short and wider than
#: tall; letters are mostly taller than wide, bars and axes are long or thin.
BAND_MIN_H, BAND_MAX_H = 3, 60
BAND_MIN_W = 5
BAND_MIN_ASPECT = 1.1
BAND_MIN_FILL = 0.30
#: Dark enough against the LOCAL background to be a band at all.
BAND_MIN_DARKNESS = 22
#: A band is soft-edged; a glyph, a bar or an axis is crisp. The share of a
#: blob's pixels at intermediate darkness (between 25% and 75% of its peak).
BAND_MIN_SOFTNESS = 0.0
#: A row of lanes: at least this many blobs whose vertical extents overlap.
ROW_MIN_BLOBS = 2
#: ...or one smear this many times wider than tall.
ROW_SINGLE_BLOB_MIN_ASPECT = 4.0
#: Bands in one row share a thickness to within this factor.
ROW_HEIGHT_RATIO = 2.5
#: Neighbouring lanes are no further apart than this many median band widths.
ROW_MAX_GAP_WIDTHS = 3.0

#: Matching.
MIN_OVERLAP_FRAC = 0.35        # of the shorter strip's width
MIN_OVERLAP_PX = 24
MAX_DY_FRAC = 0.5              # of the band thickness
SCALE_SNAP = 0.06              # band-height ratios within this are the same scale
#: A thickness ratio beyond this is two band rows read against one (44 vs
#: 12 px on 10.1002/hup.1177 Fig 4), not a resized copy: trying it upsampled
#: strips 4x and bought nothing.
MAX_SCALE = 1.75
SHAPE_SIGMA = 1.0
#: Grain is measured on FLAT pixels only: a pixel is structure (an edge of a
#: band, a rule, a glyph) when the gradient of the lightly smoothed darkness
#: exceeds this many grey levels per pixel, dilated by one pixel.
GRAIN_EDGE_GRAD = 4.0
#: ...and needs this many flat pixels, each side carrying at least this much
#: residual, or the strip has no grain to compare. MEASURED 2026-09-28 on the
#: Berrio dev half: over the whole overlap, rendered chart furniture (error-
#: bar caps, brackets, axis rules, typeset words) scored grain 0.8-1.0 in 15 of
#: 21 screened-clean papers, because a vector graphic's residual is its
#: antialiased EDGES, which are identical in every copy of the glyph. A
#: rendered graphic has no noise on its flat pixels; a scanned film does.
GRAIN_MIN_FLAT_PX = 150
GRAIN_MIN_NOISE = 0.5

TRANSFORMS = ("identity", "mirror", "rot180")


@dataclass
class Strip:
    box: tuple[int, int, int, int]          # top, left, bottom, right
    band_h: float
    band_w: float
    n_blobs: int
    softness: float
    source: str = "band_row"
    meta: dict = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def height(self) -> int:
        return self.box[2] - self.box[0]


#: Height of the vertical closing line. A dark vertical run shorter than this
#: is filled from above and below: a band inside a taller film becomes its own
#: blob against the FILM's grey, a film strip thinner than this becomes one
#: smear against the paper, and a chart bar taller than this is left alone.
BACKGROUND_LINE_H = 41


def background(gray: np.ndarray, cv2, line_h: int = BACKGROUND_LINE_H) -> np.ndarray:
    """Local background by grey closing with a VERTICAL line: bands are
    horizontal, so the surround that defines them is above and below."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, line_h | 1))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def _softness(dark: np.ndarray) -> float:
    peak = float(dark.max())
    if peak <= 0:
        return 0.0
    on = dark > 0.1 * peak
    if not on.any():
        return 0.0
    mid = (dark > 0.25 * peak) & (dark < 0.75 * peak)
    return float(mid.sum()) / float(on.sum())


#: Rendered glyphs, bars and rules change from background to full darkness in
#: a pixel or two; a band on film falls off over several. The 90th percentile
#: of the vertical step, as a share of the blob's peak darkness.
BAND_MAX_SHARPNESS = 0.30
#: ...measurable only on a blob with an interior: a 5 px band has ~3 inner
#: rows, and one pixel step from its centre to its edge reads as crisp
#: (Abelaira 2013 Fig 3B bands scored 0.46). Thinner blobs rely on the drawn-
#: line mask and the text mask instead.
SHARPNESS_MIN_H = 8


def _interior_sharpness(gray: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    """How crisp the INSIDE of a blob is. A cropped film strip has a crisp
    border and soft bands, so the border is excluded: the vertical steps of
    the box shrunk by a fifth of its height and 2 px, relative to the box's
    contrast range. Glyph strokes and hatching are crisp inside; bands are
    not."""
    box = gray[y:y + h, x:x + w].astype(np.float32)
    dy, dx = max(1, h // 5), 2
    inner = box[dy:h - dy, dx:w - dx]
    if inner.shape[0] < 2 or inner.shape[1] < 2:
        inner = box
    rng = float(np.percentile(box, 95) - np.percentile(box, 5))
    if inner.shape[0] < 2:
        return 1.0
    step = np.abs(np.diff(inner, axis=0))
    return float(np.percentile(step, 90)) / max(rng, 8.0)


#: Rendered lines. A vertical dark run this long and no thicker than
#: LINE_MAX_THICK is a stem, tick, frame side or bar edge: no band is both.
LINE_MIN_LEN = 15
LINE_MAX_THICK = 4
#: A horizontal element whose top AND bottom edges both sit within this many
#: pixels (median absolute residual, sub-pixel) of a straight line is drawn,
#: not photographed. MEASURED 2026-09-28 on eye-labelled Berrio strips: caps,
#: underlines, axes and brackets 0.0002-0.071 px on the worse edge; blot
#: strips 0.42-11.3 px, a saturated GAPDH band the lowest (top 0.08, bottom
#: 0.42) -- which is why it is the WORSE edge, never either edge.
LINE_MAX_EDGE_RESID = 0.2
LINE_MIN_COLS = 8
#: ...AND uniformly dark along its length: coefficient of variation of the
#: per-column peak darkness at most this. A row of faint 2-3 px lanes is as
#: straight as a rule (Abelaira 2013 Fig 3B: every strip was masked as a
#: line), but it alternates dark lane centres with pale gaps; a rule does not.
LINE_MAX_ALONG_CV = 0.15


def edge_residuals(dark: np.ndarray) -> Optional[tuple[float, float, int]]:
    """(top, bottom, n_columns): median absolute residual of the sub-pixel
    half-maximum top and bottom edges of the dark structure about a straight
    line, over the columns carrying at least half its peak darkness."""
    colmax = dark.max(axis=0)
    peak = float(colmax.max()) if colmax.size else 0.0
    if peak <= 0:
        return None
    xs, tops, bots = [], [], []
    for x in np.nonzero(colmax >= 0.5 * peak)[0]:
        col = dark[:, x].astype(np.float64)
        k = int(np.argmax(col))
        half = 0.5 * col[k]
        i = k
        while i > 0 and col[i - 1] >= half:
            i -= 1
        j = k
        while j < len(col) - 1 and col[j + 1] >= half:
            j += 1
        top = i - (col[i] - half) / max(col[i] - col[i - 1], 1e-6) if i > 0 else float(i)
        bot = j + (col[j] - half) / max(col[j] - col[j + 1], 1e-6) if j < len(col) - 1 else float(j)
        xs.append(x); tops.append(top); bots.append(bot)
    if len(xs) < LINE_MIN_COLS:
        return None
    A = np.vstack([np.asarray(xs, float), np.ones(len(xs))]).T
    res = []
    for e in (np.asarray(tops), np.asarray(bots)):
        coef, *_ = np.linalg.lstsq(A, e, rcond=None)
        res.append(float(np.median(np.abs(e - A @ coef))))
    return res[0], res[1], len(xs)


def rendered_lines(gray: np.ndarray, cv2, dark: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels of drawn lines: thin vertical runs (stems, ticks, frame sides,
    bar edges) and horizontal elements straight on BOTH edges (caps, rules,
    underlines, axes, frame tops). MEASURED 2026-09-28: with these in, error
    caps, underlines and axes were the top-scoring 'strip' pairs in 15 of 21
    screened-clean Berrio papers, and frames drawn round each blot strip
    dominated the alignment of the real ones (Abelaira 2013 Fig 3)."""
    if dark is None:
        bg = background(gray, cv2)
        dark = np.clip(bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    m = (dark >= BAND_MIN_DARKNESS).astype(np.uint8)
    tall = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((LINE_MIN_LEN, 1), np.uint8))
    wide = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, LINE_MAX_THICK + 1), np.uint8))
    thin_v = (tall > 0) & (wide == 0)
    near_v = cv2.dilate(thin_v.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rest = m.copy()
    rest[near_v] = 0
    dark_h = dark.copy()
    dark_h[near_v] = 0      # a stem must not make its cap look non-uniform
    horiz = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((1, LINE_MIN_COLS), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
    out = thin_v.copy()
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        if h > BAND_MAX_H:
            continue
        y0, y1 = max(0, y - 2), min(dark.shape[0], y + h + 2)
        comp = labels[y0:y1, x:x + w] == i
        grown = cv2.dilate(comp.astype(np.uint8), np.ones((5, 1), np.uint8)) > 0
        # grown (+-2 rows) only MEASURES the antialiased edges; the mask marks
        # the component itself, or a frame 2-3 px from a strip's bands would
        # swallow them (Abelaira 2013 Fig 3B).
        sub = dark_h[y0:y1, x:x + w] * grown
        # columns a stem was removed from are gaps WE made (bars standing on
        # an axis punched it into dashes that read as lanes); they say
        # nothing about the element's uniformity
        cols = grown.any(axis=0) & ~near_v[y0:y1, x:x + w].any(axis=0)
        if w >= LINE_MIN_COLS + 4:
            # the antialiased END columns of a short cap fall off; they are
            # not evidence about its edges or its uniformity
            sub, cols = sub[:, 2:-2], cols[2:-2]
        er = edge_residuals(sub)
        colmax = sub.max(axis=0)[cols].astype(np.float64)
        along_cv = float(colmax.std() / max(colmax.mean(), 1e-6)) if colmax.size else 1.0
        if er is not None and max(er[0], er[1]) < LINE_MAX_EDGE_RESID and along_cv <= LINE_MAX_ALONG_CV:
            out[y0:y1, x:x + w] |= comp
    return cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def band_blobs(gray: np.ndarray, cv2, text_mask: Optional[np.ndarray] = None,
               lines: Optional[np.ndarray] = None, *,
               dark: Optional[np.ndarray] = None) -> tuple[list[dict], np.ndarray]:
    if dark is None:
        bg = background(gray, cv2)
        dark = np.clip(bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    else:
        dark = dark.copy()
    dark[rendered_lines(gray, cv2, dark) if lines is None else lines] = 0
    if text_mask is not None and text_mask.shape == dark.shape:
        # Text is the localised CRAFT text of THESE pixels, shared with every
        # spatial consumer; a label row must never become a strip.
        grown = cv2.dilate(text_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        dark[grown > 0] = 0
    mask = (dark >= BAND_MIN_DARKNESS).astype(np.uint8)
    # Frames, axes and table rules are lines under 3 px; they join a row of
    # bands into one hollow outline (an inset's black border did exactly that
    # in Abelaira 2013 Fig 3). Opening removes them and keeps any band >= 3 px.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (BAND_MIN_H <= h <= BAND_MAX_H) or w < BAND_MIN_W:
            continue
        if w / h < BAND_MIN_ASPECT or area / float(w * h) < BAND_MIN_FILL:
            continue
        sub = dark[y:y + h, x:x + w] * (labels[y:y + h, x:x + w] == i)
        soft = _softness(sub)
        if soft < BAND_MIN_SOFTNESS:
            continue
        sharp = _interior_sharpness(gray, x, y, w, h)
        if h >= SHARPNESS_MIN_H and sharp > BAND_MAX_SHARPNESS:
            continue
        blobs.append({"x": x, "y": y, "w": w, "h": h, "yc": y + h / 2.0,
                      "soft": soft, "sharp": sharp, "dark": float(sub.max())})
    return blobs, dark


def _rows(blobs: list[dict]) -> list[list[dict]]:
    rows: list[list[dict]] = []
    for b in sorted(blobs, key=lambda b: (b["yc"], b["x"])):
        placed = False
        for row in rows:
            # Against the row's MEDIAN centre, not its growing extent: an
            # extent-based rule let a double-band row absorb the next row.
            med_h = float(np.median([r["h"] for r in row]))
            med_yc = float(np.median([r["yc"] for r in row]))
            if abs(b["yc"] - med_yc) <= 0.5 * min(b["h"], med_h) and \
                    1 / ROW_HEIGHT_RATIO <= b["h"] / med_h <= ROW_HEIGHT_RATIO:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    return rows


def _split_on_gaps(row: list[dict]) -> list[list[dict]]:
    """Lanes of one strip sit side by side; a big horizontal gap is two
    strips that happen to share a baseline (two blots side by side)."""
    row = sorted(row, key=lambda b: b["x"])
    med_w = float(np.median([b["w"] for b in row]))
    out, cur = [], [row[0]]
    for b in row[1:]:
        gap = b["x"] - (cur[-1]["x"] + cur[-1]["w"])
        if gap > ROW_MAX_GAP_WIDTHS * med_w:
            out.append(cur)
            cur = [b]
        else:
            cur.append(b)
    out.append(cur)
    return out


def _split_columns(gray: np.ndarray, box: tuple[int, int, int, int], min_w: int, *,
                   white_p99: Optional[float] = None) -> list[tuple[int, int]]:
    """Column ranges of `box` separated by a paper-white column or a dark
    rule running down the whole strip: two insets side by side share a
    baseline and a lane pitch, and only their frames tell them apart."""
    t, l, b, r = box
    crop = gray[t:b, l:r].astype(np.int16)
    if crop.size == 0:
        return []
    white = np.percentile(gray, 99) if white_p99 is None else white_p99
    col_white = (crop >= white - 6).mean(axis=0) >= 0.9
    # A frame rule is a thin column much darker than the strip it cuts, all
    # the way down -- RELATIVE to this crop: a dark film's own background is
    # dark in absolute terms everywhere (Dong 2016 Fig 1 was cut to nothing).
    ref = float(np.median(crop))
    col_rule = (crop <= ref - 60).mean(axis=0) >= 0.85
    cut = col_white | col_rule
    out, start = [], None
    for x, c in enumerate(cut):
        if not c and start is None:
            start = x
        elif c and start is not None:
            out.append((start, x))
            start = None
    if start is not None:
        out.append((start, len(cut)))
    return [(l + a, l + z) for a, z in out if z - a >= min_w]


def band_profile(gray: np.ndarray, box: tuple[int, int, int, int], *,
                 white_p99: Optional[float] = None) -> tuple[float, float]:
    """(thickness, centre row within the box) of the band row in `box`,
    MEASURED: the FWHM of the vertical darkness profile against the film's
    own background. Blob geometry cannot supply it -- a thin film strip is one
    blob as tall as the film, a taller one splits into its bands, and a
    ratio of the two read a 1.2x copy as a 0.35x one on a synthetic test."""
    t, l, b, r = box
    crop = gray[t:b, l:r].astype(np.float32)
    if crop.size == 0:
        return 1.0, 0.0
    p99 = float(np.percentile(gray, 99)) if white_p99 is None else float(white_p99)
    white = max(p99 - 6.0, 1.0)
    film = crop < white
    if film.mean() < 0.05:
        film = np.ones_like(film)
    bg = float(np.percentile(crop[film], 85))
    dark = np.clip(bg - crop, 0, None) * film
    prof = dark.mean(axis=1)
    if prof.max() <= 0:
        return 1.0, crop.shape[0] / 2.0
    k = int(np.argmax(prof))
    half = 0.5 * prof[k]
    lo = k
    while lo > 0 and prof[lo - 1] >= half:
        lo -= 1
    hi = k
    while hi < len(prof) - 1 and prof[hi + 1] >= half:
        hi += 1
    weights = prof[lo:hi + 1]
    centre = float((np.arange(lo, hi + 1) * weights).sum() / max(weights.sum(), 1e-6))
    return float(max(2, hi - lo + 1)), centre


#: Under this many pixels on a side there is no band row to find. A parent
#: this small is REFUSED by `scan_strips` (`too_small`), never "no strips".
MIN_SIDE_PX = 8


@dataclass
class StripScan:
    """`find_strips` with its refusal said: `refusal` is set exactly when the
    image was not scanned, so an empty `strips` with no refusal means
    "scanned, and no band row found" and nothing else."""
    strips: list[Strip]
    refusal: Optional[Refusal] = None

    @property
    def ok(self) -> bool:
        return self.refusal is None


def scan_strips(gray: np.ndarray, cv2, valid: Optional[np.ndarray] = None) -> StripScan:
    """Band rows in one parent image, or a NAMED refusal.

    `valid` is the parent's text eligibility (True = may be read), as
    `common.eligibility(record, STRIP_CONSUMER).valid(shape=gray.shape)`
    returns it; under an enforced policy it is required."""
    gray = np.asarray(gray)
    if gray.ndim != 2:
        return StripScan([], Refusal("not_2d", f"image has shape {gray.shape}, not H x W"))
    if min(gray.shape) < MIN_SIDE_PX:
        return StripScan([], Refusal("too_small", f"image is {gray.shape[1]}x{gray.shape[0]} px, under the "
                                     f"{MIN_SIDE_PX} px side floor -- NOT scanned, NOT clean"))
    if valid is not None and not np.asarray(valid, bool).any():
        return StripScan([], Refusal("insufficient_nontext_support",
                                     "every pixel is localised text; nothing left to scan"))
    return StripScan(find_strips(gray, cv2, valid=valid))


def find_strips(gray: np.ndarray, cv2, text_mask: Optional[np.ndarray] = None, *,
                valid: Optional[np.ndarray] = None) -> list[Strip]:
    """Single band rows in a parent image, as boxes padded around the bands.

    Deliberately splitter-independent: it reads the pixels of the whole
    embedded image, so a blot inset above a bar chart is found even when the
    learned splitter typed the region `Graphs`.

    Text comes in as `valid` (True = may be read, the `text_regions`
    convention) or, from older callers, as `text_mask` (True = text). Under
    an enforced text policy one of them is required. Returns [] without
    saying why for an image too small to scan; `scan_strips` says why."""
    if valid is not None:
        valid = np.asarray(valid, bool)
        if valid.shape != np.shape(gray):
            raise ValueError(f"eligibility {valid.shape} does not match the image {np.shape(gray)}")
        text_mask = ~valid
    require_valid(STRIP_CONSUMER, text_mask)
    if gray.ndim != 2 or min(gray.shape) < MIN_SIDE_PX:
        return []
    bg = background(gray, cv2)
    dark = np.clip(bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    lines = rendered_lines(gray, cv2, dark)
    blobs, _ = band_blobs(gray, cv2, text_mask, lines, dark=dark)
    strips: list[Strip] = []
    H, W = gray.shape
    rows = _rows(blobs)
    white_p99 = float(np.percentile(gray, 99)) if rows else None
    for row in rows:
        for part in _split_on_gaps(row):
            bh = float(np.median([b["h"] for b in part]))
            bw = float(np.median([b["w"] for b in part]))
            top = min(b["y"] for b in part)
            bot = max(b["y"] + b["h"] for b in part)
            left = min(b["x"] for b in part)
            right = max(b["x"] + b["w"] for b in part)
            if len(part) < ROW_MIN_BLOBS and (right - left) < ROW_SINGLE_BLOB_MIN_ASPECT * (bot - top):
                continue
            # Padding and the minimum segment width scale with band HEIGHT: when
            # a whole film strip is one blob its "band width" is the strip's
            # width, and a width-scaled floor dropped every such strip.
            pad_v = int(round(0.6 * bh)) + 1
            pad_h = int(round(min(0.25 * bw, bh))) + 1
            box = (max(0, top - pad_v), max(0, left - pad_h),
                   min(H, bot + pad_v), min(W, right + pad_h))
            for cl, cr in _split_columns(gray, box, max(12, int(1.5 * min(bw, 2 * bh))), white_p99=white_p99):
                inner = [b for b in part if b["x"] + b["w"] / 2.0 >= cl and b["x"] + b["w"] / 2.0 < cr]
                if not inner:
                    continue
                if len(inner) < ROW_MIN_BLOBS and (cr - cl) < ROW_SINGLE_BLOB_MIN_ASPECT * (bot - top):
                    continue
                sbox = (box[0], cl, box[2], cr)
                thick, centre = band_profile(gray, sbox, white_p99=white_p99)
                strips.append(Strip(box=sbox, band_h=thick, band_w=bw,
                                    n_blobs=len(inner),
                                    softness=float(np.mean([b["soft"] for b in inner])),
                                    meta={"centre": centre, "blob_h": bh,
                                          "lines": lines[sbox[0]:sbox[2], sbox[1]:sbox[3]].copy()}))
    return strips


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _valid_crop(valid: Optional[np.ndarray], strip: Strip) -> Optional[np.ndarray]:
    """The text eligibility of `strip`'s box, eroded by one pixel: the 3x3
    median residual at a pixel reads its neighbours, so a pixel beside text
    is not flat film either. None when no eligibility was given."""
    if valid is None:
        return None
    from ..sample_validity import neighborhood
    t, l, b, r = strip.box
    H, W = valid.shape
    t0, l0, b0, r0 = max(0, t - 1), max(0, l - 1), min(H, b + 1), min(W, r + 1)
    v = neighborhood(np.asarray(valid[t0:b0, l0:r0], bool), 1)
    return v[t - t0:t - t0 + (b - t), l - l0:l - l0 + (r - l)]


def _darkness_crop(gray: np.ndarray, strip: Strip, cv2,
                   ok: Optional[np.ndarray] = None) -> np.ndarray:
    t, l, b, r = strip.box
    crop = gray[t:b, l:r].astype(np.float32)
    bg = cv2.morphologyEx(crop, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT,
                                                    (max(3, int(strip.band_w * 1.5) | 1),
                                                     max(3, int(strip.band_h * 1.5) | 1))))
    dark = np.maximum(bg - crop, 0.0)  # darkness, bands positive
    lines = strip.meta.get("lines")
    if lines is not None and lines.shape == dark.shape:
        # Drawn lines inside the box (a frame round the strip, an underline
        # above it) are not the film: they would align with any other framed
        # strip and share their antialiasing exactly.
        dark[lines] = 0.0
    if ok is not None:
        # Localised text inside the box (a lane label, a kDa marker) is not
        # the film either, for the same reason.
        dark[~ok] = 0.0
    return dark


def _transform(x: np.ndarray, how: str) -> np.ndarray:
    if how == "mirror":
        return x[:, ::-1]
    if how == "rot180":
        return x[::-1, ::-1]
    return x


def _window_sums(x: np.ndarray, r0, r1, c0, c1) -> np.ndarray:
    """Sum of x over rows [r0, r1) x columns [c0, c1), by integral image;
    the bounds broadcast (r as a column vector, c as a row vector)."""
    ii = np.zeros((x.shape[0] + 1, x.shape[1] + 1))
    ii[1:, 1:] = np.cumsum(np.cumsum(x, axis=0), axis=1)
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def _masked_ncc(a: np.ndarray, b: np.ndarray, min_overlap: int, max_dy: int,
                centre_a: float, centre_b: float) -> tuple[float, int, int, int]:
    """Best NCC of `b` placed over `a` at integer offsets, overlap-normalised
    at every offset. Offsets whose overlap is narrower than `min_overlap`
    columns or that shift the band centres vertically by more than `max_dy`
    rows are not candidates. Returns (r, dy, dx, overlap_w).

    The cross term is ONE real FFT correlation padded to fast lengths; the
    per-offset sums, sums of squares and counts come from integral images.
    Twelve complex FFTs at sizes like 90 x 725 (5^2 * 29) cost 0.3 s a pair."""
    from scipy.fft import irfft2, next_fast_len, rfft2
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ha, wa = a.shape
    hb, wb = b.shape
    Hs, Ws = ha + hb - 1, wa + wb - 1
    shape = (next_fast_len(Hs, real=True), next_fast_len(Ws, real=True))
    sab = irfft2(rfft2(a, s=shape, workers=1) * rfft2(b[::-1, ::-1], s=shape, workers=1),
                 s=shape, workers=1)[:Hs, :Ws]
    # index (i, j): b's top-left at row i-(hb-1), column j-(wb-1) of a.
    # Only the few vertical offsets that keep the band centres within max_dy
    # are candidates, so only those rows are evaluated.
    ii = np.arange(Hs)[:, None] - (hb - 1)
    keep = (np.abs(ii[:, 0] + centre_b - centre_a) <= max_dy) & \
        ((np.minimum(ha, ii[:, 0] + hb) - np.maximum(0, ii[:, 0])) >= 0.6 * min(ha, hb))
    if not keep.any():
        return -1.0, 0, 0, 0
    ii, sab = ii[keep], sab[keep]
    Hs = int(keep.sum())
    jj = np.arange(Ws)[None, :] - (wb - 1)
    ra0, ra1 = np.maximum(0, ii), np.minimum(ha, ii + hb)
    ca0, ca1 = np.maximum(0, jj), np.minimum(wa, jj + wb)
    ov_h = np.broadcast_to(ra1 - ra0, (Hs, Ws))
    ov_w = np.broadcast_to(ca1 - ca0, (Hs, Ws))
    n = np.maximum(ov_h * ov_w, 1).astype(np.float64)
    sa = _window_sums(a, ra0, ra1, ca0, ca1)
    saa = _window_sums(a * a, ra0, ra1, ca0, ca1)
    sb = _window_sums(b, ra0 - ii, ra1 - ii, ca0 - jj, ca1 - jj)
    sbb = _window_sums(b * b, ra0 - ii, ra1 - ii, ca0 - jj, ca1 - jj)
    va = saa - sa * sa / n
    vb = sbb - sb * sb / n
    ncc = (sab - sa * sb / n) / np.sqrt(np.maximum(va, 1e-6) * np.maximum(vb, 1e-6))
    dy_c = ii + centre_b - centre_a      # vertical offset of the BAND centres
    ok = (ov_w >= min_overlap) & (np.abs(dy_c) <= max_dy) & (ov_h >= 0.6 * min(ha, hb)) \
        & (va / n > 1.0) & (vb / n > 1.0)
    ncc = np.where(ok, ncc, -1.0)
    k = int(np.argmax(ncc))
    i, j = divmod(k, Ws)
    return float(ncc[i, j]), int(ii[i, 0]), int(jj[0, j]), int(ov_w[i, j]) if ncc[i, j] > -1 else 0


def _highpass(x: np.ndarray, cv2) -> np.ndarray:
    """Pixel-scale residual: noise, grain and dust, not band structure.
    A Gaussian high-pass (sigma 1.2) kept the curvature of similar bands and
    scored two INDEPENDENT look-alike membranes at grain 0.57 on a synthetic
    test; the residual from a 3x3 median does not follow smooth structure."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    return x32 - cv2.medianBlur(x32, 3)


def _grain(pa: np.ndarray, pb: np.ndarray, cv2, ok: Optional[np.ndarray] = None) -> dict:
    """Correlation of the pixel-scale residual of two aligned darkness crops,
    over the pixels that are flat in BOTH (no band edge, rule or glyph) and,
    when `ok` is given, eligible (not localised text) in both."""
    out = {"grain_r": None, "grain_flat_r": None, "grain_px": 0, "noise_a": None, "noise_b": None,
           "grain_whole": None}
    if pa.size < 64 or pa.shape != pb.shape:
        return out
    # Over the whole overlap too, reported beside it: on strips a few pixels
    # tall there are no flat pixels, and this is the only grain there is. It
    # is NOT evidence on drawn structure, which the strip finder removes.
    hpa, hpb = _highpass(pa, cv2), _highpass(pb, cv2)
    wa, wb = hpa, hpb
    if ok is not None:
        out["text_px_excluded"] = int((~ok).sum())
        wa, wb = hpa[ok], hpb[ok]
    if wa.size >= 64 and float(wa.std()) > 0.3 and float(wb.std()) > 0.3:
        out["grain_whole"] = float(((wa - wa.mean()) * (wb - wb.mean())).mean() / (wa.std() * wb.std()))
    edge = np.zeros(pa.shape, bool)
    for x in (pa, pb):
        sm = cv2.GaussianBlur(np.ascontiguousarray(x, dtype=np.float32), (0, 0), 1.0)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        edge |= np.hypot(gx, gy) > GRAIN_EDGE_GRAD
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    flat = ~edge if ok is None else ~edge & ok
    flat[:1, :] = flat[-1:, :] = False          # the median residual is undefined at the border
    flat[:, :1] = flat[:, -1:] = False
    n = int(flat.sum())
    out["grain_px"] = n
    if n < GRAIN_MIN_FLAT_PX:
        return out
    ha_, hb_ = hpa[flat], hpb[flat]
    na, nb = float(ha_.std()), float(hb_.std())
    out["noise_a"], out["noise_b"] = round(na, 3), round(nb, 3)
    if na <= 0 or nb <= 0:
        return out
    r = float(((ha_ - ha_.mean()) * (hb_ - hb_.mean())).mean() / (na * nb))
    # `grain_flat_r` is the same correlation with NO noise floor, so the floor
    # is chosen by measurement (blots/score.py) instead of baked into the
    # measurement. MEASURED 2026-10-01: an EXACT mirrored copy of
    # 10.1038/srep08415 Fig 2's published beta-actin row scored grain_r None
    # -- its flat-pixel noise is 0.467, under GRAIN_MIN_NOISE -- so the floor
    # that keeps vector graphics out also kept a real published blot out.
    # `grain_r` keeps its 2026-09-28 meaning for comparison with that run.
    out["grain_flat_r"] = r
    if na >= GRAIN_MIN_NOISE and nb >= GRAIN_MIN_NOISE:
        out["grain_r"] = r
    return out


def _prepared_b(gray_b: np.ndarray, sb: Strip, cv2, scale_b_to_a: float, how: str,
                ok: Optional[np.ndarray] = None) -> np.ndarray:
    db = _darkness_crop(gray_b, sb, cv2, ok)
    if scale_b_to_a != 1.0:
        nb = (max(2, int(round(db.shape[1] * scale_b_to_a))), max(2, int(round(db.shape[0] * scale_b_to_a))))
        db = cv2.resize(db, nb, interpolation=cv2.INTER_AREA if scale_b_to_a < 1 else cv2.INTER_CUBIC)
    return _transform(db, how)


def _prepared_b_valid(ok: Optional[np.ndarray], shape: tuple[int, int], how: str) -> Optional[np.ndarray]:
    """`ok` carried into `_prepared_b`'s frame: resampled so that a pixel is
    eligible only if every source pixel contributing to it was, then
    transformed."""
    if ok is None:
        return None
    from ..sample_validity import resize_valid
    if ok.shape != tuple(shape):
        ok = resize_valid(ok, shape)
    return _transform(ok, how)


def _overlap_valid(oka: Optional[np.ndarray], okb: Optional[np.ndarray],
                   da_shape: tuple[int, int], tb_shape: tuple[int, int],
                   dy: int, dx: int) -> Optional[np.ndarray]:
    """Eligible-in-both over the overlap `_overlap` returns; None when
    neither side carried an eligibility."""
    if oka is None and okb is None:
        return None
    a = np.ones(da_shape, bool) if oka is None else oka
    b = np.ones(tb_shape, bool) if okb is None else okb
    _, ma, mb = _overlap(a, b, dy, dx)
    return ma & mb


def _overlap(da: np.ndarray, tb: np.ndarray, dy: int, dx: int):
    ya0, xa0 = max(0, dy), max(0, dx)
    ya1 = min(da.shape[0], dy + tb.shape[0])
    xa1 = min(da.shape[1], dx + tb.shape[1])
    return (ya0, xa0, ya1, xa1), da[ya0:ya1, xa0:xa1], tb[ya0 - dy:ya1 - dy, xa0 - dx:xa1 - dx]


def grain_at(gray_a: np.ndarray, sa: Strip, gray_b: np.ndarray, sb: Strip, cv2,
             transform: str, scale: float, dy: int, dx: int,
             valid_a: Optional[np.ndarray] = None, valid_b: Optional[np.ndarray] = None) -> dict:
    """Grain at an alignment `compare` already found (its `transform`,
    `scale`, `dy`, `dx`), without searching again."""
    oka, okb = _valid_crop(valid_a, sa), _valid_crop(valid_b, sb)
    da = _darkness_crop(gray_a, sa, cv2, oka)
    ratio = sa.band_h / max(sb.band_h, 1e-6)
    sc = 1.0 if scale == 1.0 else (ratio if round(1.0 / ratio, 3) == round(scale, 3) else 1.0 / scale)
    tb = _prepared_b(gray_b, sb, cv2, sc, transform, okb)
    _, pa, pb = _overlap(da, tb, dy, dx)
    tok = _prepared_b_valid(okb, tb.shape, transform)
    return _grain(pa, pb, cv2, _overlap_valid(oka, tok, da.shape, tb.shape, dy, dx))


@dataclass
class _PreparedA:
    """Strip A as every alignment against it reads it: computed once."""
    da: np.ndarray
    oka: Optional[np.ndarray]
    sa_s: np.ndarray
    ca: float
    max_dy: int


@dataclass
class _Candidate:
    """One (scale, transform) of strip B, ready for the alignment search."""
    sc: float
    how: str
    tb: np.ndarray
    okb: Optional[np.ndarray]
    tb_s: np.ndarray
    min_ov: int
    cbt: float
    tok: Optional[np.ndarray] = None


def _prepare_a(gray_a: np.ndarray, sa: Strip, cv2, valid_a: Optional[np.ndarray]) -> _PreparedA:
    oka = _valid_crop(valid_a, sa)
    da = _darkness_crop(gray_a, sa, cv2, oka)
    return _PreparedA(da=da, oka=oka, sa_s=cv2.GaussianBlur(da, (0, 0), SHAPE_SIGMA),
                      ca=float(sa.meta.get("centre", da.shape[0] / 2.0)),
                      max_dy=max(3, int(round(MAX_DY_FRAC * sa.band_h)) + 1))


def _candidates(A: _PreparedA, sa: Strip, gray_b: np.ndarray, sb: Strip, cv2,
                valid_b: Optional[np.ndarray], cache: Optional[dict] = None) -> list[_Candidate]:
    """Every (scale, transform) of B that can overlap A by `MIN_OVERLAP_*`.

    Scale 1 is ALWAYS tried: copies inside one paper are usually the same
    size, and a band thickness measured to the pixel (7 vs 8 px on identical
    bands) would otherwise resample an exact copy and destroy its grain. The
    measured thickness ratio is a second candidate when it is off 1.

    `cache` (a dict the caller keeps for one parent set) holds B's
    transformed, blurred crops across the A's it is compared with: they
    depend on B, the scale and the transform only, so reusing them changes
    no number."""
    okb_key = ("okb", id(valid_b), tuple(sb.box))
    if cache is not None and okb_key in cache:
        okb = cache[okb_key]
    else:
        okb = _valid_crop(valid_b, sb)
        if cache is not None:
            cache[okb_key] = okb
    ratio = sa.band_h / max(sb.band_h, 1e-6)
    scales = [1.0] + ([ratio] if SCALE_SNAP < abs(ratio - 1.0) and
                      1.0 / MAX_SCALE <= ratio <= MAX_SCALE else [])
    out = []
    for sc in scales:
        for how in TRANSFORMS:
            key = (id(gray_b), id(valid_b), tuple(sb.box), sc, how)
            hit = cache.get(key) if cache is not None else None
            if hit is None:
                tb = _prepared_b(gray_b, sb, cv2, sc, how, okb)
                tb_s = cv2.GaussianBlur(np.ascontiguousarray(tb), (0, 0), SHAPE_SIGMA)
                tok = _prepared_b_valid(okb, tb.shape, how)
                hit = (tb, tb_s, tok)
                if cache is not None:
                    cache[key] = hit
            tb, tb_s, tok = hit
            min_ov = max(MIN_OVERLAP_PX, int(MIN_OVERLAP_FRAC * min(A.da.shape[1], tb.shape[1])))
            if min_ov > min(A.da.shape[1], tb.shape[1]):
                continue
            cb = float(sb.meta.get("centre", tb.shape[0] / sc / 2.0)) * sc
            cbt = (tb.shape[0] - 1 - cb) if how == "rot180" else cb
            out.append(_Candidate(sc=sc, how=how, tb=tb, okb=okb, tb_s=tb_s, min_ov=min_ov, cbt=cbt, tok=tok))
    return out


def _finish(A: _PreparedA, sa: Strip, cands: list[_Candidate], found: list, cv2) -> dict:
    """The best candidate (scaled ones must beat scale 1 by 0.01) and the
    grain at its alignment."""
    best: Optional[dict] = None
    for c, (r, dy, dx, ow) in zip(cands, found):
        if ow > 0 and (best is None or r > best["shape_r"] + (0.0 if c.sc == 1.0 else 0.01)):
            best = {"transform": c.how, "shape_r": r, "dy": dy, "dx": dx, "overlap_w": ow,
                    "scale": round(1.0 / c.sc, 3), "scaled": c.sc != 1.0, "_c": c}
    if best is None:
        return {"shape_r": None, "grain_r": None, "transform": None, "scaled": None}
    c = best.pop("_c")
    tb = c.tb
    tok = c.tok if c.tok is not None else _prepared_b_valid(c.okb, c.tb.shape, c.how)
    (ya0, xa0, ya1, xa1), pa, pb = _overlap(A.da, tb, best["dy"], best["dx"])
    best.update(_grain(pa, pb, cv2, _overlap_valid(A.oka, tok, A.da.shape, tb.shape, best["dy"], best["dx"])))
    best.update({
        "overlap_frac": round(best["overlap_w"] / min(A.da.shape[1], tb.shape[1]), 3),
        "box_a": [int(sa.box[0] + ya0), int(sa.box[1] + xa0), int(sa.box[0] + ya1), int(sa.box[1] + xa1)],
    })
    return best


def search_cpu(items: list) -> list[tuple[float, int, int, int]]:
    """The reference alignment search: `_masked_ncc` per
    (a, b, min_overlap, max_dy, centre_a, centre_b) item.
    `compute.blot_ncc.pairs_on` is the batched device form of exactly this,
    qualified against it (`compute-calibrate-blot`)."""
    return [_masked_ncc(a, b, min_ov, max_dy, ca, cb) for a, b, min_ov, max_dy, ca, cb in items]


def compare(gray_a: np.ndarray, sa: Strip, gray_b: np.ndarray, sb: Strip, cv2,
            valid_a: Optional[np.ndarray] = None, valid_b: Optional[np.ndarray] = None) -> dict:
    """Best alignment of strip b onto strip a over every horizontal offset,
    the three transforms and the candidate scales, with shape and grain
    correlation at it (`_candidates` says which scales and why).

    `valid_a` / `valid_b` are each PARENT's text eligibility (True = may be
    read). Text pixels are zeroed in the darkness the shape search reads and
    excluded from both grain measurements; `text_px_excluded` counts them.
    Without them the result is exactly what it was before they existed."""
    return compare_pairs([(gray_a, sa, valid_a, gray_b, sb, valid_b)], cv2)[0]


def compare_many(gray_a: np.ndarray, sa: Strip, others: list, cv2,
                 valid_a: Optional[np.ndarray] = None, search=None) -> list[dict]:
    """`compare(gray_a, sa, gray_b, sb, ...)` for every `(gray_b, sb, valid_b)`."""
    return compare_pairs([(gray_a, sa, valid_a, gb, sb, vb) for gb, sb, vb in others], cv2, search=search)


def compare_pairs(pairs: list, cv2, search=None, cache: Optional[dict] = None) -> list[dict]:
    """`compare` for every `(gray_a, sa, valid_a, gray_b, sb, valid_b)`, with
    every pair's alignment searches in ONE call to `search(items)` --
    `search_cpu` by default, the batched device search
    (`compute.blot_ncc.pairs_on`) when the caller has one. Each A is prepared
    once and each B's crops are reused across A's (`cache`). The choice of
    search changes nothing else: candidates, selection and grain are this
    module's, on the CPU."""
    cache = {} if cache is None else cache
    per_pair = []
    for gray_a, sa, valid_a, gray_b, sb, valid_b in pairs:
        key = ("A", id(gray_a), id(valid_a), tuple(sa.box))
        if key not in cache:
            cache[key] = _prepare_a(gray_a, sa, cv2, valid_a)
        A = cache[key]
        per_pair.append((A, sa, _candidates(A, sa, gray_b, sb, cv2, valid_b, cache)))
    items = [(A.sa_s, c.tb_s, c.min_ov, A.max_dy, A.ca, c.cbt) for A, _, cs in per_pair for c in cs]
    found = (search or search_cpu)(items)
    out, k = [], 0
    for A, sa, cs in per_pair:
        out.append(_finish(A, sa, cs, found[k:k + len(cs)], cv2))
        k += len(cs)
    return out

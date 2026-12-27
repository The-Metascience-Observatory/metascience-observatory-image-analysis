"""
Copy-move detection WITHIN one image: is a region of this panel pasted from
another region of the same panel?

Every tier in `tools/image_analysis.py` compares DISTINCT panels -- it iterates
combinations over the panel pool, so no image is ever compared with itself.
That leaves the canonical western-blot manipulation uncovered: a band cloned
from one lane into another on a single membrane. Acuna et al. measured 29% of
image reuse as occurring inside a single figure, so this is not a corner case.

WHY BLOCK MATCHING AND NOT KEYPOINTS. Measured on a synthetic blot built for
this module (six lanes on a continuous membrane, band 5 an exact copy of band 2
at +330 px): SIFT matched against itself produced FOUR candidate
correspondences and voted for the wrong offset (-552 px). Blot bands are smooth
blobs on near-uniform membrane -- the plain-texture regime BioFors (ICCV 2021)
showed defeats keypoint detectors on biomedical images. Block matching is the
classical answer for exactly those smooth regions: tile the image, describe
each tile coarsely, sort, and look for many tile pairs that agree on ONE
translation.

THE SHAPE OF THE EVIDENCE. A copy-move is not "two similar tiles" -- textured
images are full of those. It is MANY tiles agreeing on a SINGLE offset, and
those tiles forming a contiguous region rather than confetti. Both are required
here, and the offset itself is reported so a human can re-check the claim.

THE CHART GUARD, WHICH IS THE SAME IDEA AS THE GRAIN TEST. Rendered graphics
duplicate constantly and innocently: a bar chart repeats identical bars, a plot
repeats gridlines. Those matches are real at the pixel level, so no similarity
threshold can exclude them. What separates them from a pasted photographic
region is GRAIN: a photograph carries sensor noise and scan texture that
travels with a copied region, while a vector-rendered bar carries none. The
final gate therefore correlates the HIGH-FREQUENCY residual of the two regions,
and refuses when there is no high-frequency content to correlate. A measured
instance of this false-positive class already exists in the corpus
(10.1007--s12031-022-02078-8: three bar-chart bars matched by perceptual hash).

WIRED AS TIER 5 (`intra_panel_clone`) SINCE v1.28.0, OPT-IN, AND HERE IS THE
MEASUREMENT THAT KEEPS THE DEFAULT OFF.
On synthetic ground truth this module is exact: it recovers the planted paste
at offset (330, 0) with an area of 3,235 px against a true 4,160, and it
correctly refuses a clean blot, a bar chart, a uniform field and pure noise.
It also survives JPEG q95, though NOT q85 -- below that the block-phase noise
swamps the correlation, which is a real coverage limit on re-compressed
figures.

THE CORPUS SAYS NO, TWICE. Run over every harvested panel in the cerebrolysin
corpus (2,372 panels of >=100 px, 414 s at 175 ms/panel):

    369 panels fired -- 15.6% -- across 131 of the 227 papers (58%).

A detector firing on more than half a corpus is describing the file format,
not the data (`tools/raw_duplication.py` states the same rule; the calibration
harness hard-stops above 20-30%). The offsets clustered at 104-190 px with
areas up to 371,542 px: MONTAGE PITCH. Adjacent sub-panels of one specimen,
imaged in different channels or timepoints, genuinely repeat structure, and
finding that is finding the figure's layout.

The obvious fix was tried and DID NOT WORK, which is worth more than the
attempt: segment the image first (`extraction.panels.segment_gray`), search
each sub-panel alone, reject offsets at the panel pitch, and cap the matched
area at a quarter of the frame. Re-measured over the same corpus:

    139 papers fired -- 61.2% -- SLIGHTLY WORSE than before.

The reason is structural. A corpus panel is a single embedded raster whose
sub-panels are flush to its edges, and `segment_gray` estimates background
from the border ring, so it correctly refuses to split exactly the images that
need splitting ("a missed split is safe, an invented one is not"). The search
therefore falls back to whole-image mode, where the pitch still dominates --
and the widened candidate list from the circular-offset fix found slightly
more of it. Segmentation cannot rescue this without a way to find panel
boundaries in edge-flush montages.

A third gate was measured 2026-08-20 and also failed, and looking at
the pictures showed the failure was not what the offsets suggested.
Restricting the search to `low_texture_blot_channel_uncalibrated`
`crop_segment`s still fired on 38 of 50 PubPeer papers (76%). Offsets
clustered at 64-165 px, which was read as blot lane pitch. Drawn boxes
on 15 of those fires: **14 were bar charts, line graphs, plasmid maps,
domain cartoons, electropherograms or title text**; the 15th was a real
western matching a β-arrestin *row across adjacent lanes*. The texture
gate is entropy/white-fill, so it selects charts.

`classify_panel_kind` refuses a panel that is >= `_RENDERED_PAPER_FRAC`
paper-white. Shape gates then drop thin strips (titles, MW rows, axes)
and overlapping sliding boxes (fluorescence grids). Re-measured on the
same 90 papers: PubPeer 18/50 (36%), other 1/40 (2.5%). Remaining hits
looked at: plasmid-map backbones, FITC-vs-merge rows, similar colony
photos, Control-vs-AD lanes of one blot (the one class a human/VLM
should see). A small blot inset on a white field (`jbc.m306083200`
Fig 3A) is a known miss of the paper-white cut.

A FIFTH PASS, 2026-09-05, ON AN UN-COMBED CORPUS (`image_discovery_2026-09`,
every coverage flag on, segmentation included). Wired as tier 5 and run on
the first 85 papers: 38.8% fired, format alarm, and every one of 103 hits
was classed `photographic` by `classify_panel_kind` -- because that gate
judges the WHOLE composite while the repeat lands in a rendered sub-region
of it. Eleven overlays read: a journal logo's two letter C's, a Venn cell,
a colour bar's ends, heat-map cells, a gel's kDa labels, a blot gap, two
petri dishes at the figure's row pitch. So `image_analysis._tier5_region_gate`
now judges the REPEATED REGION with eight rules, each an existing test
pointed at the region and each refusal in the result's `excluded` ledger:
sub-panel by area or span, JPEG'd flat fill, glyph, periodic scaffold
(self-match at half the offset), low signal, no grain, annotation marker,
straight-edge grid; plus a per-figure template demotion (a logo yielded
eight). Same papers, 354 by then: 10.7%, 268 refusals by reason. Read
survivors: two genuine candidates of the target class (one blot row, lanes
1 and 4 alike) against dish geometry at a figure's pitch and shaded
artwork, which is the adjudicator's residue.

The leftover class is for `copy_move_adjudicate.py`: Haiku on the
red/green overlay, downgrade only, via OpenRouter or `claude -p`.

So `analyze_paper_images` calls this ONLY under `copy_move=True`
(`image_analysis._tier5_copy_move`; `--copy-move` on `image-sweep` and
`image-analysis`), and when it is off the result carries a `tiers_not_run`
entry naming the tier. The gates above are the record of what has been ruled
out rather than a suggestion that they suffice: the algorithm is exact on
ground truth and the remaining work is a boundary problem, not a matching
problem. What changed in v1.28.0 is that the residual false-positive classes
-- plasmid backbones, FITC-vs-merge rows, colony photos -- are visual and
caption-resolvable, so every hit now reaches the image adjudicator with the
red/green overlay and the figure's captions, downgrade-only. The default
flips to on only when the ADJUDICATED fire rate on the same 50 PubPeer / 40
other split stays in the low single digits on the non-PubPeer arm without
clearing the Control-vs-AD case; unadjudicated, this would still put a false
accusation on better than one paper in three.

Pure numpy + scipy, both hard dependencies, so this runs wherever the pHash
tier runs -- no OpenCV required.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Tunables. Deliberately conservative: this tier accuses, and the blot channel
# it serves is the one the release criteria defer for separate calibration.
# ---------------------------------------------------------------------------

#: Work at or below this long side. The search is O(n log n) in pixels.
_MAX_SIDE = 900

#: High-pass scale. Removes the slow shading a membrane or a gradient carries,
#: leaving the structure a paste actually copies.
_HIPASS_SIGMA = 2.0

#: Candidate offsets taken from the autocorrelation, and how far from zero lag
#: a peak must sit (a paste is not its own neighbour).
_N_CANDIDATES = 6

#: How far a copy must have MOVED. Raised from 24 after measurement: a smooth
#: image correlates with itself at short shifts no matter what it shows, and
#: two real micrographs fired at offsets of 24 and 40 px on nothing but their
#: own gradients. A paste that matters has travelled -- lane to lane on a blot
#: is a hundred pixels or more. The cost is stated rather than hidden: a clone
#: moved less than this is invisible here.
_MIN_OFFSET_PX = 64

#: The matched region must correlate almost perfectly. Measured: a true paste
#: sits at 0.98 (PNG) and 0.89 (JPEG q95).
_MIN_MEAN_NCC = 0.85

#: Matching is by LOCAL CORRELATION of the high-pass image, not by pixel
#: difference. A pasted region carries its source's fine texture, so the two
#: correlate near 1 while unrelated areas sit near 0 -- and correlation is
#: scale-free, which is what survives JPEG. MEASURED: a raw-difference test
#: with a 3-level tolerance found the synthetic paste exactly at PNG quality
#: and missed it at JPEG q95, because a paste at an offset that is not a
#: multiple of 8 lands on a different JPEG block phase and its quantisation
#: noise no longer cancels. Real PDFs store JPEG, so that version would have
#: found nothing in the wild.
_NCC_WINDOW = 11
_NCC_MIN = 0.75

#: A pixel only counts where there is texture to correlate: correlation of
#: two featureless patches is noise amplified by a near-zero denominator.
_MIN_LOCAL_STD = 2.5

#: Speckle removal. Random pixels pass the tolerance by chance; a paste is
#: solid, so opening keeps it and drops the confetti.
_OPEN_RADIUS = 2

#: The matched region must be a real, contiguous area -- confetti is chance.
_MIN_REGION_PX = 35 * 35

#: PHOTOGRAPHIC GATE, and the reason this module has one. Rendered graphics
#: duplicate by design: a bar chart repeats identical bars, a plot repeats
#: gridlines, and those matches are EXACT, so no similarity threshold can
#: exclude them -- an earlier version of this module passed a synthetic bar
#: chart outright. What separates them from a photographic paste is not
#: sharpness but FLATNESS: rendered interiors are perfectly uniform, while a
#: micrograph or a blot membrane carries continuous tone everywhere. A region
#: more than this fraction flat is treated as rendered art, not evidence.
_MAX_FLAT_FRACTION = 0.55
_FLAT_STD = 1.5

#: And the region must carry enough texture for the match to mean anything.
#: A featureless patch of membrane matching another featureless patch says
#: only that both are featureless.
_MIN_REGION_STD = 4.0

#: AREA CEILING. A cloned band is a modest region; a match covering a quarter
#: of the image is a repeated SUB-PANEL, which is the figure's own layout.
#: MEASURED on the full corpus before this gate existed: matches ran as large
#: as 371,542 px, and the offsets clustered at montage pitch.
_MAX_AREA_FRACTION = 0.25

#: Offsets within this many pixels of the sub-panel pitch (or a multiple of
#: it) are the grid of the figure, not a paste.
_PITCH_TOL_PX = 12

#: CONTENT CLASS. Measured 2026-08-20 on 15 copy-move fires drawn with
#: source/copy boxes: every bar chart, axis, cartoon and trace had
#: paper-white fraction 0.66-0.87; the synthetic blot fixture is 0.10; the
#: one real membrane crop (`pone.0014020` Fig 4A after `segment_gray`) is
#: 0.35. 0.55 sits between those clusters. Same paper threshold as
#: `chrome_mask._PAPER_MIN` (245).
_PAPER_WHITE = 245
_RENDERED_PAPER_FRAC = 0.55

#: SHAPE OF THE MATCHED BOX, after looking at the remaining photographic
#: fires. A cloned band is a compact blob (synthetic paste 80x52, aspect
#: 1.5). What still fired after the paper-white gate:
#:   * panel titles 268x37 (aspect 7.2) and y-axes 36x216 (aspect 6);
#:   * a β-arrestin MW *row* 161x40 (aspect 4.0) whose source/copy boxes
#:     overlapped 50%;
#:   * a fluorescence grid (`s41423` Fig 1b) whose boxes overlapped 66%
#:     -- a sliding window on adjacent tiles, not a paste.
#: A true paste of a band into another lane does not overlap itself
#: (fixture: x=154-234 copied to x=484-564).
_MAX_BOX_ASPECT = 4.5
_MAX_BOX_OVERLAP = 0.30


def _downscale(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Area-sample down to `_MAX_SIDE`, returning the scale applied."""
    h, w = gray.shape
    long_side = max(h, w)
    if long_side <= _MAX_SIDE:
        return gray.astype(np.float64), 1.0
    k = _MAX_SIDE / long_side
    nh, nw = max(1, int(h * k)), max(1, int(w * k))
    ys = (np.arange(nh) * (h / nh)).astype(int)
    xs = (np.arange(nw) * (w / nw)).astype(int)
    return gray[np.ix_(ys, xs)].astype(np.float64), k


def _candidate_offsets(hi: np.ndarray, valid=None) -> list:
    """Offsets at which the image correlates with itself, strongest first.

    The autocorrelation via FFT finds ANY translation exactly, which is the
    property a block grid cannot give: a real paste offset is arbitrary, and a
    fixed grid only ever aligns on multiples of its own stride. (Measured: a
    +330 px paste was invisible to a 16/8 block search for exactly that
    reason.)
    """
    from scipy.fft import fft2, ifft2

    if valid is not None:
        from .overlap_field import masked_ncc_map
        correlation, _ = masked_ncc_map(hi, hi, valid, valid)
        h, w = hi.shape
        result = []
        for index in np.argsort(correlation.ravel())[::-1]:
            iy, ix = np.unravel_index(index, correlation.shape)
            if correlation[iy, ix] <= -1: break
            dy, dx = int(iy-h+1), int(ix-w+1)
            if dy*dy+dx*dx < _MIN_OFFSET_PX**2: continue
            offset = (-dy,-dx) if dy < 0 or (dy == 0 and dx < 0) else (dy,dx)
            if offset not in result: result.append(offset)
            if len(result) >= _N_CANDIDATES*2: break
        return result
    F = fft2(hi)
    ac = np.real(ifft2(F * np.conj(F)))
    ac[0, 0] = 0.0
    h, w = ac.shape
    r = _MIN_OFFSET_PX
    ac[:r, :r] = 0.0            # zero lag and its neighbourhood, all corners
    ac[:r, -r:] = 0.0
    ac[-r:, :r] = 0.0
    ac[-r:, -r:] = 0.0
    flat = ac.ravel()
    out = []
    for idx in np.argsort(flat)[::-1][:_N_CANDIDATES * 8]:
        iy, ix = divmod(int(idx), w)
        # THE AUTOCORRELATION IS CIRCULAR; THE MATCHER IS NOT. A peak at raw
        # index ix means "shifted by ix" OR, equivalently on a wrapped
        # transform, "shifted by ix - w". Those are the same fact to the FFT
        # and DIFFERENT slices to a linear comparison, so both are offered
        # and the matcher decides. Converting to the signed form alone lost
        # the true offset outright: a +110 px paste in a 200 px panel came
        # back as -90 and matched nothing.
        for dy in {iy, iy - h}:
            for dx in {ix, ix - w}:
                if dy * dy + dx * dx < r * r:
                    continue
                if abs(dy) >= h or abs(dx) >= w:
                    continue
                ody, odx = (-dy, -dx) if (dy < 0 or (dy == 0 and dx < 0)) \
                    else (dy, dx)
                if (ody, odx) not in out:
                    out.append((ody, odx))
        if len(out) >= _N_CANDIDATES * 2:
            break
    return out


def _match_mask(hi: np.ndarray, dy: int, dx: int, valid=None) -> np.ndarray:
    """Pixels whose local texture correlates with the texture one offset away.

    Local normalised cross-correlation on the high-pass image: robust to the
    brightness and contrast differences a paste may carry, and -- the reason
    it replaced a difference test -- robust to JPEG, where the copy and its
    source sit on different block phases.
    """
    from scipy.ndimage import binary_opening, uniform_filter

    h, w = hi.shape
    mask = np.zeros((h, w), bool)
    ncc_full = np.zeros((h, w))
    ys0, ys1 = max(0, dy), min(h, h + dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    if ys1 - ys0 < _NCC_WINDOW or xs1 - xs0 < _NCC_WINDOW:
        return mask, ncc_full      # same arity on every path
    a = hi[ys0:ys1, xs0:xs1]
    b = hi[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    k = _NCC_WINDOW
    ma, mb = uniform_filter(a, k), uniform_filter(b, k)
    va = uniform_filter(a * a, k) - ma * ma
    vb = uniform_filter(b * b, k) - mb * mb
    cov = uniform_filter(a * b, k) - ma * mb
    den = np.sqrt(np.clip(va, 0, None) * np.clip(vb, 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        ncc = np.where(den > 1e-6, cov / np.maximum(den, 1e-6), 0.0)
    textured = (np.sqrt(np.clip(va, 0, None)) > _MIN_LOCAL_STD) & \
               (np.sqrt(np.clip(vb, 0, None)) > _MIN_LOCAL_STD)
    hit = (ncc > _NCC_MIN) & textured
    # Opening: isolated chance hits vanish, a solid pasted block survives.
    hit = binary_opening(hit, structure=np.ones((_OPEN_RADIUS * 2 + 1,) * 2))
    if valid is not None:
        from .sample_validity import neighborhood
        safe = neighborhood(valid, k//2)
        from .eligibility_audit import grid
        grid('legacy_clone_patch_centers', safe, {'radius':k//2,'units':'grid pixels'})
        hit &= safe[ys0:ys1,xs0:xs1] & safe[ys0-dy:ys1-dy,xs0-dx:xs1-dx]
    mask[ys0:ys1, xs0:xs1] = hit
    ncc_full[ys0:ys1, xs0:xs1] = ncc
    return mask, ncc_full


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the biggest contiguous run: a paste is contiguous, chance is not."""
    from scipy.ndimage import label

    lab, n = label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def _flat_fraction(img: np.ndarray, mask: np.ndarray) -> float:
    """Share of the region that is perfectly uniform -- the rendered-art tell."""
    from scipy.ndimage import uniform_filter

    m = img.astype(np.float64)
    loc = uniform_filter(m * m, 3) - uniform_filter(m, 3) ** 2
    std = np.sqrt(np.clip(loc, 0, None))
    vals = std[mask]
    return float((vals < _FLAT_STD).mean()) if vals.size else 1.0


def _search_region(gray: np.ndarray, pitches=(), valid=None) -> dict[str, Any]:
    """Find a region of `gray` pasted from elsewhere in `gray`.

    Always says what happened: `found` with the offset, region boxes and
    supporting numbers, or `found: False` with the `reason` it declined. A
    refusal is never silent -- a caller must be able to tell "no copy-move
    here" from "this image could not be examined".
    """
    from scipy.ndimage import gaussian_filter

    out: dict[str, Any] = {"found": False, "reason": "", "offset": None,
                           "area_px": 0, "regions": [], "flat_fraction": None,
                           "region_std": None, "mean_ncc": None}
    if gray is None or getattr(gray, "ndim", 0) != 2 or min(gray.shape) < 64:
        out["reason"] = "image too small to search"
        return out

    img, scale = _downscale(gray)
    from .sample_validity import resize_valid, neighborhood
    valid = neighborhood(resize_valid(valid, img.shape), int(np.ceil(4*_HIPASS_SIGMA)))
    from .eligibility_audit import grid
    grid('legacy_clone_highpass_centers', valid, {'radius':int(np.ceil(4*_HIPASS_SIGMA)),'units':'grid pixels'})
    if valid is not None and valid.sum() < _MIN_REGION_PX:
        out.update(reason='insufficient_nontext_support', searched=False, complete=False)
        return out
    pitch_scaled = [(abs(int(round(p[0] * scale))), abs(int(round(p[1] * scale))))
                    for p in pitches]
    if img.std() < _MIN_REGION_STD:
        out["reason"] = ("the image is too flat to search: a uniform field "
                         "matches itself everywhere, which is not evidence")
        return out
    hi = img - gaussian_filter(img, _HIPASS_SIGMA)

    best = None
    rejected_pitch = False
    rejected_strip = False
    rejected_overlap = False
    rejected_paper = False
    for dy, dx in (_candidate_offsets(hi) if valid is None else _candidate_offsets(hi, valid)):
        if _is_layout_pitch(dy, dx, pitch_scaled):
            rejected_pitch = True
            continue
        mask_raw, ncc_full = _match_mask(hi, dy, dx) if valid is None else _match_mask(hi, dy, dx, valid)
        mask = _largest_component(mask_raw)
        area = int(mask.sum())
        if area < _MIN_REGION_PX:
            continue
        if area > _MAX_AREA_FRACTION * img.size:
            continue
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            continue
        copy_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        src_box = [copy_box[0] - int(dx), copy_box[1] - int(dy),
                   copy_box[2] - int(dx), copy_box[3] - int(dy)]
        if _bbox_aspect(*copy_box) >= _MAX_BOX_ASPECT:
            rejected_strip = True
            continue
        if _bbox_overlap_frac(src_box, copy_box) > _MAX_BOX_OVERLAP:
            rejected_overlap = True
            continue
        # Mixed figures pass the PANEL paper-white gate (photos pull
        # the fraction down) then match whitespace, axes or plasmid
        # backbones. MEASURED: `jbc.m115` boxed empty paper above a
        # construct map; `jneurosci.6159` boxed a y-axis.
        if float((img[mask] >= _PAPER_WHITE).mean()) >= _RENDERED_PAPER_FRAC:
            rejected_paper = True
            continue
        region_std = float(img[mask].std())
        flat = _flat_fraction(img, mask)
        mean_ncc = float(ncc_full[mask].mean()) if area else 0.0
        cand = (area, dy, dx, mask, region_std, flat, mean_ncc)
        if best is None or area > best[0]:
            best = cand
    if best is None:
        if rejected_overlap:
            out["reason"] = (
                "the only repeats in this image are a sliding window on "
                "overlapping tiles (fluorescence grid, blot lane row) -- "
                "the source and copy boxes overlap, which a paste into "
                "another lane does not"
            )
        elif rejected_paper:
            out["reason"] = (
                "the only repeats in this image are paper-white pixels "
                "(empty margin, axis gap or schematic whitespace), not "
                "a photographic paste"
            )
        elif rejected_strip:
            out["reason"] = (
                "the only repeats in this image are a long thin strip "
                f"(aspect >= {_MAX_BOX_ASPECT:.0f}:1) -- a title, axis, "
                "MW row or divider, not a cloned band"
            )
        elif rejected_pitch:
            out["reason"] = (
                "the only repeats in this image sit at the figure's own "
                "panel pitch -- that is the layout repeating, not a "
                "region pasted within a panel"
            )
        else:
            out["reason"] = (
                "no contiguous region of this image repeats elsewhere in it"
            )
        return out

    area, dy, dx, mask, region_std, flat, mean_ncc = best
    out["mean_ncc"] = round(mean_ncc, 3)
    inv = 1.0 / scale
    out["area_px"] = int(area * inv * inv)
    out["region_std"] = round(region_std, 2)
    out["flat_fraction"] = round(flat, 3)
    out["offset"] = [int(dx * inv), int(dy * inv)]

    if region_std < _MIN_REGION_STD:
        out["reason"] = (f"the repeated region carries almost no texture "
                         f"(std {region_std:.1f}); matching blank against "
                         "blank is not evidence")
        return out
    if mean_ncc < _MIN_MEAN_NCC:
        out["reason"] = (f"the repeated region correlates at only "
                         f"{mean_ncc:.2f} (floor {_MIN_MEAN_NCC}); that is "
                         "similarity, not a copy")
        return out
    if area > _MAX_AREA_FRACTION * img.size:
        out["reason"] = (
            f"the repeated region covers {area / img.size:.0%} of the image; "
            "a match that large is a repeated sub-panel -- the figure's own "
            "layout -- rather than a region cloned inside one panel")
        return out
    if flat > _MAX_FLAT_FRACTION:
        out["reason"] = (
            f"{flat:.0%} of the repeated region is perfectly uniform, which "
            "is rendered artwork rather than a photograph -- chart bars, "
            "gridlines and flat fills repeat by design and this is not "
            "evidence of a paste")
        return out

    ys, xs = np.nonzero(mask)
    box = [int(xs.min() * inv), int(ys.min() * inv),
           int(xs.max() * inv), int(ys.max() * inv)]
    src = [int((xs.min() - dx) * inv), int((ys.min() - dy) * inv),
           int((xs.max() - dx) * inv), int((ys.max() - dy) * inv)]
    out.update({
        "found": True,
        "duplication_evidence": True,
        "kind": "copy_move",
        "regions": [{"role": "source", "bbox": src},
                    {"role": "copy", "bbox": box}],
        "scale_searched": round(scale, 3),
        "sentence": (
            f"A region of about {int(area * inv * inv)} px repeats within "
            f"this single image, offset by ({int(dx * inv)}, {int(dy * inv)}) "
            f"px. The repeated area carries continuous photographic tone "
            f"(only {flat:.0%} of it is uniform), so it is not a rendered "
            f"element duplicated by design."),
    })
    return out


def classify_panel_kind(gray: np.ndarray, valid=None) -> dict[str, Any]:
    """Is this a rendered figure (chart, cartoon, trace) or a photograph?

    Copy-move's job is many tiles agreeing on one offset. Bar-chart axes,
    plasmid-map boxes, chromatogram periods and lane grids all do that
    honestly, so the search must not run on them. The discriminator is
    paper-white fill, not entropy: `low_texture_blot_channel_uncalibrated`
    is the same number on a pale gel and on a bar chart.

    `kind` is `chart_or_plot` (rendered, not searched) or `photographic`
    (blot, gel, or micrograph -- searched). Micrographs are not blots; they
    pass this gate because they fail the paper-white test. A later gel-vs-
    micrograph split is a different question.
    """
    if gray is None or getattr(gray, "ndim", 0) != 2 or min(gray.shape) < 8:
        return {"kind": "other", "searchable": False, "paper_frac": None,
                "mid_frac": None, "reason": "image too small to classify"}
    samples = gray if valid is None else gray[valid]
    if not samples.size:
        return dict(kind='unmeasured', searchable=False, reason='insufficient_nontext_support')
    paper = float((samples >= _PAPER_WHITE).mean())
    mid = float(((samples > 15) & (samples < _PAPER_WHITE)).mean())
    if paper >= _RENDERED_PAPER_FRAC:
        return {
            "kind": "chart_or_plot",
            "searchable": False,
            "paper_frac": round(paper, 3),
            "mid_frac": round(mid, 3),
            "reason": (
                f"{paper:.0%} of pixels are paper-white (floor "
                f"{_RENDERED_PAPER_FRAC:.0%}); that is a rendered chart, "
                "cartoon, axis or trace, not a blot membrane"
            ),
        }
    return {
        "kind": "photographic",
        "searchable": True,
        "paper_frac": round(paper, 3),
        "mid_frac": round(mid, 3),
        "reason": "",
    }


def _empty_miss(reason: str, kind: Optional[dict] = None,
                uncertain: Optional[bool] = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "found": False, "reason": reason, "offset": None, "area_px": 0,
        "regions": [], "flat_fraction": None, "region_std": None,
        "mean_ncc": None, "sub_panel": None,
    }
    if kind is not None:
        out["panel_kind"] = kind
    if uncertain is not None:
        out["segmentation_uncertain"] = uncertain
    return out


def render_overlay(gray: np.ndarray, regions: list[dict] | None
                   ) -> np.ndarray:
    """RGB copy of `gray` with source=red and copy=green boxes.

    This is the image the Haiku overlay adjudicator sees. The detector
    already knows the boxes; the model must not invent them.
    """
    if gray is None or getattr(gray, "ndim", 0) not in (2, 3):
        raise ValueError("render_overlay needs a 2-D gray or 3-D RGB array")
    if gray.ndim == 2:
        rgb = np.stack([gray, gray, gray], axis=-1).copy()
    else:
        rgb = np.ascontiguousarray(gray[..., :3]).copy()
    h, w = rgb.shape[:2]
    colors = ((255, 40, 40), (40, 220, 40))
    for i, reg in enumerate(regions or []):
        polygon = reg.get("polygon")
        if polygon:
            import cv2
            points = np.asarray(polygon, dtype=float)
            if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3 and np.isfinite(points).all():
                points = np.rint(points).astype(np.int32)
                color = colors[i % 2]
                cv2.polylines(rgb, [points], True, color, 3 if min(h, w) > 80 else 1)
                position = (max(0, int(points[:, 0].min())), max(14, int(points[:, 1].min()) - 4))
                cv2.putText(rgb, "A" if i == 0 else "B", position, cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
                continue
        box = reg.get("bbox") or []
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, x1 = max(0, min(x0, x1)), min(w - 1, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(h - 1, max(y0, y1))
        if x1 <= x0 or y1 <= y0:
            continue
        c = colors[i % 2]
        t = 3 if min(h, w) > 80 else 1
        rgb[y0:y0 + t, x0:x1 + 1] = c
        rgb[max(y0, y1 - t + 1):y1 + 1, x0:x1 + 1] = c
        rgb[y0:y1 + 1, x0:x0 + t] = c
        rgb[y0:y1 + 1, max(x0, x1 - t + 1):x1 + 1] = c
    return rgb


def _bbox_aspect(x0: int, y0: int, x1: int, y1: int) -> float:
    w = max(1, abs(x1 - x0))
    h = max(1, abs(y1 - y0))
    return max(w, h) / min(w, h)


def _bbox_overlap_frac(a: list[int], b: list[int]) -> float:
    """Intersection over the smaller box. 0 if they do not overlap."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / min(area_a, area_b)


def _is_layout_pitch(dy: int, dx: int, pitches) -> bool:
    """Is this offset the figure's own panel grid rather than a paste?

    Sub-panels of one specimen imaged in different channels repeat structure
    by construction, so an offset equal to the panel pitch (or a multiple of
    it) rediscovers the layout. MEASURED before this check existed: the corpus
    fired on 131 papers with offsets clustered at 110-190 px -- montage pitch.
    """
    for py, px in pitches:
        for m in (1, 2, 3):
            if (abs(abs(dy) - py * m) <= _PITCH_TOL_PX
                    and abs(abs(dx) - px * m) <= _PITCH_TOL_PX):
                return True
    return False


#: UNIFORM BORDER LINES are trimmed before the search. A border row or column
#: whose standard deviation is at or below this carries nothing to correlate,
#: and leaving it in costs the clone: the step from a white margin into the
#: picture is a straight edge, its high-pass response correlates with itself
#: at EVERY horizontal (or vertical) shift, and those peaks crowd the real
#: offset out of the candidate list. MEASURED 2026-10-01: a 300x260 textured
#: panel with a clone at (+150, +120) is found bare and MISSED with 20 px of
#: white above and below -- all twelve candidates were (0, dx). `segment_gray`
#: boxes keep their gutters, so every sub-panel search met the same edges.
_MARGIN_STD = 2.5


def _trim_uniform_margins(gray: np.ndarray) -> tuple[int, int, int, int]:
    """(r0, c0, r1, c1) of `gray` without its featureless border lines.

    Trims from the outside in and stops at the first line carrying any tone,
    so an interior uniform band is never removed. Returns the whole frame
    when everything is uniform: refusing a flat image is `_search_region`'s
    job, with its own named reason.
    """
    g = np.asarray(gray, dtype=np.float64)
    rows = g.std(axis=1) > _MARGIN_STD
    cols = g.std(axis=0) > _MARGIN_STD
    if not rows.any() or not cols.any():
        return 0, 0, g.shape[0], g.shape[1]
    r = np.flatnonzero(rows)
    c = np.flatnonzero(cols)
    return int(r[0]), int(c[0]), int(r[-1]) + 1, int(c[-1]) + 1


def _search_box(gray: np.ndarray, box, pitches, valid=None) -> dict[str, Any]:
    """`_search_region` on `gray[box]` without its uniform border lines,
    answered in `gray`'s own frame.

    Region boxes and the eligibility audit are translated back by the crop
    origin, so every consumer -- the region gate, overlays, screening crops --
    reads them on the panel it was handed. Before 2026-10-01 a sub-panel hit
    came back relative to its sub-panel and nothing added the offset back: a
    clone in sub-panel 2 was drawn, gated and cropped on sub-panel 1.
    """
    r0, c0, r1, c1 = box
    sub = gray[r0:r1, c0:c1]
    t0, u0, t1, u1 = _trim_uniform_margins(sub)
    r0, c0, r1, c1 = r0 + t0, c0 + u0, r0 + t1, c0 + u1
    from .eligibility_audit import crop_frame
    with crop_frame((r0, c0, r1, c1)):
        crop = gray[r0:r1, c0:c1]
        if valid is None:
            out = _search_region(crop, pitches=pitches)
        else:
            out = _search_region(crop, pitches=pitches, valid=valid[r0:r1, c0:c1])
    if (t0, u0, t1, u1) != (0, 0, sub.shape[0], sub.shape[1]):
        out["margins_trimmed"] = {"searched_bbox": [int(c0), int(r0), int(c1), int(r1)]}
    for region in out.get("regions") or []:
        x0, y0, x1, y1 = region["bbox"]
        region["bbox"] = [x0 + int(c0), y0 + int(r0), x1 + int(c0), y1 + int(r0)]
    return out


def detect_copy_move(gray: np.ndarray, *, valid=None) -> dict[str, Any]:
    """Find a region pasted from elsewhere in the SAME image.

    SEGMENT FIRST. A clone that matters is hidden inside one panel; a repeat
    that spans two panels of a montage is the figure's layout. So the image is
    split on its gutters (`extraction.panels.segment_gray`, already calibrated
    to prefer a missed split over an invented one) and each sub-panel is
    searched on its own, with the panel pitch supplied so the grid itself
    cannot be reported as a finding.

    Returns the first sub-panel hit, carrying `sub_panel` (its index and box)
    and `segmentation_uncertain` -- a hit found without knowing where the
    panel boundaries are is weaker evidence and must not be presented as if
    they were known.
    """
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('clones', valid)
    if gray is None or getattr(gray, "ndim", 0) != 2 or min(gray.shape) < 64:
        return _empty_miss("image too small to search")

    try:
        from .panels import segment_gray
        seg = segment_gray(gray)
    except Exception as exc:  # noqa: BLE001 -- named, never silent
        seg = {"boxes": [], "segmentation_uncertain": True,
               "reason": f"segmentation unavailable ({type(exc).__name__})"}

    boxes = [b for b in (seg.get("boxes") or [])]
    uncertain = bool(seg.get("segmentation_uncertain"))
    origins = [(b[0], b[1]) for b in boxes]
    pitches = []
    for i in range(len(origins)):
        for j in range(i + 1, len(origins)):
            dy = abs(origins[i][0] - origins[j][0])
            dx = abs(origins[i][1] - origins[j][1])
            if dy + dx > 0:
                pitches.append((dy, dx))

    if len(boxes) < 2:
        kind = classify_panel_kind(gray) if valid is None else classify_panel_kind(gray, valid)
        if not kind["searchable"]:
            return _empty_miss(kind["reason"], kind=kind, uncertain=uncertain)
        out = _search_box(gray, (0, 0, gray.shape[0], gray.shape[1]), (), valid)
        out["sub_panel"] = None
        out["segmentation_uncertain"] = uncertain
        out["panel_kind"] = kind
        if uncertain and out.get("found"):
            out["sentence"] = out.get("sentence", "") + (
                " NOTE: this image could not be resolved into panels "
                f"({seg.get('reason', '')}), so whether the repeat crosses a "
                "panel boundary is unknown.")
        return out

    first_reason = ""
    n_skipped_rendered = 0
    n_searched = 0
    for i, (r0, c0, r1, c1) in enumerate(boxes):
        sub = gray[r0:r1, c0:c1]
        if min(sub.shape) < 64:
            continue
        kind = classify_panel_kind(sub) if valid is None else classify_panel_kind(sub, valid[r0:r1,c0:c1])
        if not kind["searchable"]:
            n_skipped_rendered += 1
            first_reason = first_reason or kind["reason"]
            continue
        n_searched += 1
        out = _search_box(gray, (r0, c0, r1, c1), pitches, valid)
        if out.get("found"):
            # `regions` are already in the full panel's frame; the sub-panel
            # box is where the search ran, kept as metadata.
            out["sub_panel"] = {"index": i, "bbox": [int(c0), int(r0),
                                                     int(c1), int(r1)]}
            out["segmentation_uncertain"] = uncertain
            out["panel_kind"] = kind
            out["sentence"] = out.get("sentence", "") + (
                f" The repeat lies INSIDE sub-panel {i + 1} of "
                f"{len(boxes)}, not across the figure's panel grid.")
            return out
        first_reason = first_reason or out.get("reason", "")
    if n_searched == 0:
        return _empty_miss(
            (f"all {n_skipped_rendered} sub-panel(s) are rendered "
             f"charts/cartoons/traces, not photographic blot/gel content"
             + (f" ({first_reason})" if first_reason else "")),
            uncertain=uncertain)
    return _empty_miss(
        (f"searched {n_searched} photographic sub-panel(s); "
         f"none contains an internal repeat"
         + (f" ({first_reason})" if first_reason else "")
         + (f"; skipped {n_skipped_rendered} rendered sub-panel(s)"
            if n_skipped_rendered else "")),
        uncertain=uncertain)

"""
Image-panel duplication detector: does this paper show the same picture twice?

Operates on the panel harvest from `extraction/panels.py` (main PDF, SI PDFs,
supplement containers) and matches ELIGIBLE panels in four tiers, strongest
evidence first. The tiers are ordered by how much of the claim the DOCUMENT
itself makes versus how much we infer:

  1. `same_xref_reused`  -- one embedded stream placed 2+ times in different
     captioned figures (or twice in one figure at different positions). The
     PDF asserts the identity; zero image processing on our side. Placements
     no captioned figure claims go to `outside_figures` instead, capped
     `indeterminate` -- watermarks and page decorations live there.
  2. `identical_stream`  -- two separately embedded streams with equal
     content sha256. Byte identity survives DCTDecode passthrough and holds
     across documents (main vs SI).
  3. `near_duplicate_phash` -- 64-bit DCT perceptual hash within Hamming
     distance 4: one image re-encoded, resaved, or rescaled. (An honest
     rescale preserves block-mean energy by construction, so a rescaled copy
     is caught HERE, not in tier 4.)
  4. `transformed_match` -- keypoint matching (SIFT primary, ORB fallback)
     with a 2-NN ratio test (`_SIFT_RATIO`, 0.7 since 2026-09-14; Acuna et
     al.'s published 0.6 before) and a RANSAC partial-affine fit, after
     Acuna et al. (patent US10997232): rotated,
     mirrored, rescaled or cropped copies. Requires cv2; when cv2 is absent
     the result CARRIES a `tiers_not_run` entry naming this tier -- engine
     absence is a property of the installation, never silence.
  5. `intra_panel_clone` -- OPT-IN (`copy_move=True`). Block matching
     INSIDE one panel for a region pasted from elsewhere in the same panel
     (`copy_move.py`): the within-blot manipulation every pairwise tier is
     blind to. A group here names ONE panel and two boxed regions. When not
     requested the result carries a `tiers_not_run` entry saying so.

PROVENANCE GATE (in code, not prose): only panels from channels carrying the
authors' original bytes (`panels.ORIGINAL_BYTES`: embedded_stream,
supplement_media) may enter tiers 1-2. A rendered/cropped panel entering a
byte-identity tier would let OUR re-render testify about THEIR bytes -- the
`printed_table`/`ocr_table` discipline ported to pixels. The mirror of that
rule: a `crop_segment` record (a sub-panel of a montage) is barred from tiers
1-2 by contract, so tiers 3-4 are the ONLY tiers it can reach and it must
actually reach them -- its pHash comes from the harvest and its pixels are
re-cropped from the parent's saved PNG for tier 4.

FALSE-POSITIVE GUARDS, each self-naming in `excluded` when it acts:
  * texture gate -- entropy >= 3.5 bits AND top-bin fraction < 0.90 for
    tiers 3-4. Two blank panels matching proves only that both are blank
    (the BioFors lesson: plain textures flood matchers). Low-texture blot
    panels are excluded as `low_texture_blot_channel_uncalibrated`; the blot
    channel is deferred to its own, stricter calibration.
  * text-glyph trap -- a panel under 128 px in either dimension whose two
    most common intensity bins hold > 0.85 of its pixels is a rendered
    letter or symbol, excluded as `probable_text_or_glyph`.
  * stated-reuse refusal -- `stated_reuse=True` caps the whole result at
    `indeterminate`: re-showing a stated representative image is not
    duplication evidence. Caption text (passed in, plus captions found
    during figure mapping) is scanned for reuse language and drops one
    severity tier even unflagged.

SEVERITY is hard-capped at `highly_suspicious` (rulebook rules 3, 9, 11):
duplication is improbable, never mathematically impossible. The ladder is a
local mirror of `tools/duplication.py:_severity_for_k`.

THE RESULT SHIPS QUARANTINED (`tools/quarantine.py`): computed statistics
visible, accusation withheld, `severity_before_quarantine` preserved.
Release criteria, from the approved plan -- release is a one-line deletion of
the `quarantine(...)` call plus updating its test, and requires ALL of:
  * tiers 1-2: ZERO false positives on hand-checked fired groups over the
    calibration corpus;
  * near_duplicate_phash: precision >= 90% on hand-checked fired groups;
  * transformed_match: precision >= 80%, with recall demonstrated on
    synthetic rotated / flipped / rescaled / cropped transforms;
  * corpus fire rate within the order of magnitude of Bik 2016's 3.8%
    problematic-figure base rate;
  * HARD STOP if any tier fires on more than 20-30% of the corpus -- a
    detector firing that often is describing the file format, not the data
    (the `raw_duplication` corpus-sweep lesson).

Counting keys are DISTINCT and must not be interchanged (the raw-duplication
"39% of rows" misreading is the precedent): `n_duplicate_groups` counts match
groups, `n_duplicate_pairs` counts pairwise identity claims inside groups,
`n_panels_implicated` counts distinct panel streams appearing in any group.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from ..extraction.figures import extract_figures
from .panels import (
    CHART_PANEL_TYPES,
    CROP_SEGMENT,
    EMBEDDED_STREAM,
    ORIGINAL_BYTES,
    SUPPLEMENT_MEDIA,
    extract_panels,
    extract_panels_pdfplumber,
    hamming64,
    harvest_pmc_figures,
    harvest_publisher_figures,
    harvest_supplement_media,
    panel_engine_status,
    shannon_entropy_bits,
    top_bin_fraction,
    GUTTER, LEARNED,
)
from .chrome_mask import chrome_mask as _chrome_mask
from .chrome_mask import colour_direction as _colour_direction
from .chrome_mask import kept_fraction as _mask_kept_fraction
from . import channel_overlay as _channel_overlay
from . import document_role as _document_role
from . import overlap_field as _overlap_field
from .constants import OVERLAY_SAT_MIN
from ..tools.quarantine import quarantine
from ..tools.severity import (
    CONSISTENT,
    HIGHLY_SUSPICIOUS,
    INDETERMINATE,
    SUSPICIOUS,
)

# ---------------------------------------------------------------------------
# Tunables. The keypoint-tier thresholds are Acuna et al.'s published
# parameters (patent US10997232); the perceptual thresholds were verified on
# the synthetic textures the suites build (JPEG q80 and 0.5x rescale both land
# at Hamming 0). Separation, re-measured 2026-08-17 on the two negative
# controls: 28 bits between seeds 11/12 of `tests/test_image_analysis.py`
# and 38 between seeds 13/14 of `tests/test_panels.py`. Those tests pin the
# floors they depend on (<= 4 for a re-encode, > 16 for independence), not
# these values, so treat them as observations rather than guarantees.
# ---------------------------------------------------------------------------

_PHASH_MAX_HAMMING = 4

#: Texture gate for tiers 3-4.
_ENTROPY_MIN_BITS = 3.5
_TOP_BIN_MAX = 0.90
_LOW_TEXTURE_REASON = "low_texture_blot_channel_uncalibrated"
_CHART_PANEL_TYPES = CHART_PANEL_TYPES

#: A panel the learned detector typed as a chart is not searched for
#: within-panel clones (Dan, 2026-09-25). Repeated markers, error-bar caps,
#: ticks and legend glyphs match each other under flips and rotations:
#: MEASURED on changhwan_yoon_rw20260922 (hybrid_core), 5,401 of 7,930 clone
#: candidates were on Graphs-typed panels. Only the explicit type gates it --
#: an untyped panel (gutter splitter, or a whole-figure parent) is searched.
#: Withheld under its own name, so "not searched" never reads as "clean".
_CHART_CLONE_REASON = "chart_panel_not_clone_searched"
# Dan, 2026-10-02: skip typed charts before expensive visual processing.
# Typing measurements and limitations: docs/datasets/panels600.md in the host.
_CHART_VISUAL_REASON = "chart_panel_not_visual_searched"


def _withhold_charts_from_visual_matching(panels, excluded, indexed):
    """Exclude typed charts before decoding, OCR, or spatial search.

    Exact stream identity and the panel index keep their original population.
    Reapply after fallback harvesting: those paths can introduce new charts.
    Untyped children prevent a whole parent from being treated as all-chart.
    """
    chart_parents = _all_chart_parents(indexed)
    recorded = {e["panel"] for e in excluded
                if e.get("reason") == _CHART_VISUAL_REASON}
    kept = []
    seen_kept: set[str] = set()
    for panel in panels:
        if (panel.p.get("panel_type") not in _CHART_PANEL_TYPES
                and panel.uid not in chart_parents):
            if panel.uid not in seen_kept:
                seen_kept.add(panel.uid)
                kept.append(panel)
            continue
        if panel.uid in recorded:
            continue
        recorded.add(panel.uid)
        confidence = panel.p.get("panel_type_confidence")
        basis = ("every sub-panel is typed Graphs" if panel.uid in chart_parents
                 else "the panel detector typed it Graphs"
                 + (f" (confidence {confidence:.2f})"
                    if isinstance(confidence, (int, float)) else ""))
        excluded.append({
            "panel": panel.uid, "scope": "visual_matching", "searched": False,
            "reason": _CHART_VISUAL_REASON,
            "detail": basis + ": not searched by perceptual, transformed, clone, "
                      "overlap, or shared-inventory cross-paper matching; skipped "
                      "before text localization. Exact stream identity remains eligible.",
        })
    return kept


def _chart_boxes_by_parent(indexed):
    """Chart-typed sub-panel boxes per parent uid, in the parent's searched
    pixels (row0, col0, row1, col1). Every indexed panel counts, including
    ones another gate withheld: the parent search must still not read them."""
    import math
    by_uid = {panel.uid: panel for panel in indexed}
    boxes: dict[str, list] = {}
    for child in indexed:
        if str(child.p.get("panel_type")) not in _CHART_PANEL_TYPES:
            continue
        parent_id, box = child.p.get("parent_panel_id"), child.p.get("crop_box")
        parent = by_uid.get(f"{child.doc}:{parent_id}") if parent_id else None
        if parent is None or not box or len(box) != 4:
            continue
        source = parent._hires() or {}
        sx, sy = float(source.get("scale_x") or 1.0), float(source.get("scale_y") or 1.0)
        r0, c0, r1, c1 = (float(v) for v in box)
        boxes.setdefault(parent.uid, []).append(
            (math.floor(r0 * sy), math.floor(c0 * sx), math.ceil(r1 * sy), math.ceil(c1 * sx)))
    return {uid: tuple(sorted(set(v))) for uid, v in boxes.items()}


def _all_chart_parents(indexed):
    """Parents whose sub-panels are all typed charts: a chart figure. Masking
    would leave nothing to search, which must not read as incomplete work."""
    types: dict[str, set] = {}
    for child in indexed:
        parent_id, kind = child.p.get("parent_panel_id"), child.p.get("panel_type")
        if parent_id:
            types.setdefault(f"{child.doc}:{parent_id}", set()).add(str(kind or "unknown"))
    return {uid for uid, kinds in types.items() if kinds and kinds <= _CHART_PANEL_TYPES}


def _withhold_charts_from_clones(panels, excluded, chart_parents=frozenset()):
    kept, withheld = [], set()
    for panel in panels:
        if panel.uid in chart_parents and panel.uid not in withheld:
            withheld.add(panel.uid)
            excluded.append({
                "panel": panel.uid, "scope": "intra_panel_clone", "searched": False,
                "reason": _CHART_CLONE_REASON,
                "detail": "every typed sub-panel of this figure is a chart; "
                          "charts are not searched for within-panel clones"})
            continue
        if panel.uid in withheld:
            continue
        if str(panel.p.get("panel_type")) not in _CHART_PANEL_TYPES:
            kept.append(panel)
            continue
        withheld.add(panel.uid)
        conf = panel.p.get("panel_type_confidence")
        excluded.append({
            "panel": panel.uid, "scope": "intra_panel_clone", "searched": False,
            "reason": _CHART_CLONE_REASON,
            "detail": (f"the panel detector typed it {panel.p.get('panel_type')}"
                       + (f" (confidence {conf:.2f})" if isinstance(conf, (int, float)) else "")
                       + ": charts are not searched for within-panel clones; "
                       "repeated markers and glyphs match each other"),
        })
    return kept

#: Text-glyph trap: applies only to small panels.
_GLYPH_MAX_SIDE_PX = 128
_GLYPH_TOP2_MIN = 0.85
_GLYPH_REASON = "probable_text_or_glyph"

#: Keypoint tier (Acuna): NN ratio, inlier floor, inlier share, minimum
#: matched-cluster extent in BOTH panels, admissible recovered scale, shear
#: bound, and how spread the inliers must be (a tight knot of inliers is a
#: shared arrowhead or scale bar, not a shared micrograph).
#: 2-NN ratio for a candidate correspondence. Acuna's published value is
#: 0.6 and Lowe's original 0.8; 0.7 since 2026-09-14, MEASURED on
#: `10.1038--nn.3070` Supp. Fig. 9 b/NoZymosan vs b/Zymosan7d (one section
#: shown twice, per PubPeer): 35 candidates and 20 inliers at 0.6, 66 and
#: 39 at 0.7 -- the same fit, under the inlier floor at one setting and
#: over it at the other. Every gate after the ratio test (RANSAC, the
#: inlier floor and share, cluster extent, spread, grain, chrome) is
#: unchanged, and the regression gate measures the fire rate.
_SIFT_RATIO = 0.7
_MIN_INLIERS = 30
_MIN_INLIER_RATIO = 0.25
#: The inlier-ratio gate refuses a match whose consistent core is a small
#: share of many candidate matches -- a texture that matches itself
#: everywhere. It is a SHARE, and a large absolute core is evidence in its
#: own right: `10.1038--nn.3070` Supp. Fig. 9 a/NoZymosan vs c/NoZymosan
#: (one retina section shown under two probes, per PubPeer) carries 56
#: geometrically consistent keypoints out of 234 candidates -- ratio 0.24,
#: refused by one hundredth. With at least this many inliers the ratio floor
#: relaxes to `_MIN_INLIER_RATIO_LARGE_CORE`.
_LARGE_CORE_INLIERS = 40
_MIN_INLIER_RATIO_LARGE_CORE = 0.20
#: A match with FEWER inliers than `_MIN_INLIERS` is admitted only when the
#: PIXELS inside the matched region independently confirm the fit: grain at
#: or above `_GRAIN_SAME_SOURCE_MIN`, the threshold this detector already
#: uses to separate "the same pixels" from "the same field photographed
#: again". Two signals, one thin and one strong, rather than a blanket
#: loosening of the count.
#:
#: WHY THE COUNT ALONE CANNOT CARRY IT. 30 is Acuna's published floor,
#: calibrated on textured photographic panels. Keypoints scale with FEATURES,
#: not with truth: a sparse immunofluorescence field -- white neurites on
#: black, mean level 51 of 255 -- yields so few per unit area that an honest
#: shared patch cannot reach 30 by construction. MEASURED 2026-09-14 on
#: `10.1242/jcs.113191`, three duplications PubPeer documents and this
#: detector found none of:
#:   * Fig. S7 +CSPG -RAP against +RAP (ImageTwin's own find): 17-26 inliers
#:     at scale 1.00 and rotation 0.0 over a 272 x 98 px extent, grain
#:     0.83-0.84, aligned correlation beating the unaligned control by +0.45
#:     to +0.66 (r 0.95 inside the agreeing region).
#:   * Fig. S6 A/-myelin/-RAP against B/-myelin/NTC, two negative controls of
#:     DIFFERENT experiments: 18-31 inliers, grain 0.55-0.72, control lift
#:     +1.02 to +1.07.
#: Both were refused by the count while their photometry was emphatic.
_MIN_INLIERS_CORROBORATED = 15
#: The share of a match's inliers that must survive the chrome mask when the
#: match was admitted on corroboration. The chrome test asks "did this rest
#: on tick labels, panel letters and scale bars rather than on content?" and
#: normally re-applies the inlier FLOOR with the chrome withheld. A
#: corroborated match cannot be tested that way: its masked count is a
#: smaller number than a count already at the floor, so requiring 15 of 15
#: to survive masking refuses every such match by construction -- which is
#: what happened to both `10.1242/jcs.113191` pairs on the first attempt
#: (masked 11 of 18 and 9 of 15). The SHARE is the right instrument for a
#: small count, and the repo has a measurement for it: on 105
#: workbench-labelled false-positive `transformed_match` groups (2026-08-19)
#: a ratio cut at 0.30 demoted 21 of them where a masked-inlier floor
#: demoted 44. Both jcs pairs keep 0.60 and 0.61 of their inliers through the
#: mask, so the match is content, not chrome.
_CONTENT_RATIO_MIN = 0.30
#: The share of the panel the chrome mask must LEAVE before its recount is
#: allowed to demote anything. The recount's claim is "the aligning content
#: was the frame, not the specimen", and that claim is unsupportable when the
#: mask withheld more of the specimen than it kept: the second pass then ran
#: on a different panel, not on the same panel with its furniture removed.
#: `chrome_mask.kept_fraction` was added for exactly this diagnosis ("a ratio
#: without its denominator's provenance cannot be told apart from an
#: over-aggressive mask") and until 2026-09-14 nothing read it.
#:
#: MEASURED on `10.1242/jcs.113191` Figure 2, whose micrographs are the
#: PubPeer-labelled F2-red pair: the AP stain is a sparse purple precipitate
#: on a white slide covering 9.3% of a 112 x 85 px panel, so signal 1 reads
#: it as painted annotation (it is under the 15% area guard, which was
#: calibrated on red letters over a grayscale TEM field), and dilating those
#: scattered specks by 5 px takes an 11% raw mask to 53% withheld. The pair
#: carries 68 inliers at ratio 0.99 and grain 0.919 and was demoted on a
#: recount of 13, taken through a mask that had claimed the specimen. This is
#: the same failure the module docstring records at 26% kept on a brain
#: section, one panel type further on.
#:
#: 0.50 is not a fitted midpoint: it is the point where the mask has withheld
#: more than it kept and has stopped being the scalpel the module describes
#: ("about 11% of keypoints on the TEM panels"). The corpus offers no valley
#: to cut at -- the saturation-gap distribution over 357 masliah panels where
#: signal 1 fires is broad and unimodal -- so the threshold is the definition,
#: not a mode. PRICE, measured on the same 203-paper subset: 42 of 176
#: `chart_furniture` demotions keep under half their panel and become
#: evidence again. Abstaining is the recall-biased direction and is the one
#: the standing image policy asks for.
_CHROME_RECOUNT_MIN_KEPT = 0.50
_MIN_CLUSTER_PX = 40.0
#: ... as a share of the panel's smaller side, for panels too small for 40
#: px to mean "a region": a 205-px-wide supplement micrograph whose match
#: spans 36 px in one direction (17% of its width, 56 inliers, rotation 3
#: degrees) was refused as a "tight knot" on 2026-09-14. The floor is the
#: smaller of the two -- large panels keep the absolute 40 px.
_MIN_CLUSTER_FRAC = 0.15
#: A KNOT is small in both directions. A cluster under the floor in one
#: direction but at least this long in the other is a BAND -- a tissue
#: layer, a strip of a section, or indeed a shared axis or scale bar -- and
#: bands are the sliver rule's business (`_classify_match`), which names
#: them `chart_furniture` rather than refusing them unseen. The Supp. Fig. 9
#: retina pair above spans 30 x 218 px of inliers at ratio 0.7.
_BAND_MIN_PX = 100.0
_SCALE_RANGE = (0.2, 5.0)
_MAX_SHEAR_DEG = 15.0
_MIN_SPREAD_FRACTION = 0.15
_RANSAC_REPROJ_PX = 3.0
_MAX_KEYPOINTS = 2000

#: KEYPOINT MODE (opt-in since v1.51.0). `plain` is the tier exactly as it has
#: always run: raw SIFT descriptors and one NN-ratio test at `_SIFT_RATIO`. `heq_rootsift_g2nn`
#: re-implements three textbook steps in front of the SAME RANSAC and the SAME
#: eight gates: histogram equalisation of the gray panel before detection
#: (cv2.equalizeHist), RootSIFT descriptors (L1-normalise, square root --
#: Arandjelovic & Zisserman, CVPR 2012) and G2NN match selection (walk the
#: k nearest neighbours while consecutive distance ratios stay under a
#: threshold -- Amerini et al., IEEE TIFS 2011). MEASURED 2026-09-11 on BioFors
#: EDD pairs (all positives + 3,000 random negatives per class, raw inlier
#: count as the score): recall at 1% FPR blot 0.12 -> 0.51 and microscopy
#: 0.61 -> 0.88 (AUC 0.74 -> 0.88 and 0.93 -> 0.96); at the `_MIN_INLIERS`
#: floor microscopy recall 0.41 -> 0.60 at FPR 0.10% -> 0.23%. Equalisation
#: carried most of the blot gain. The ELIS provenance-analysis service these
#: were surveyed from also swaps our similarity RANSAC for a fundamental-
#: matrix MAGSAC fit; that was measured too and LOST (blot AUC 0.73), so it is
#: not offered. Nothing from that AGPL code is copied. The mode is a STAMP
#: flag (`retain.STAMP_FLAGS`) and stays off by default until its corpus fire
#: rate on Masliah and the composites set is measured.
#: MEASURED AGAIN 2026-09-12 on REAL papers (Masliah PubPeer subset, 203 papers,
#: 129 ran, gutter segmentation, explicit flags): `heq_rootsift_g2nn` LOST --
#: paper-level recall 14 -> 7 of 43 examined positives, figure-level 5 -> 2,
#: fire rate 17.8% -> 14.7%, gained 0 papers, lost 3. An eight-way factor grid
#: on the lost pairs named the ingredient: GLOBAL EQUALISATION. On a composite
#: JPEG figure (white ground, text, mixed content) `equalizeHist` doubles the
#: keypoint count and the true correspondences lose their nearest-neighbour
#: margin (one pair: plain 108 good / 64 inliers; RootSIFT+G2NN alone 107 /
#: 80; with equalisation 12-52 / 15-17, refused at the inlier floor). On a
#: tight BioFors crop the same step is what carried the blot gain. So the
#: modes are three: `plain`; `rootsift_g2nn`, which kept or raised the inlier
#: count on EVERY real pair walked (64->80, 60->77, 51->59) and on BioFors
#: blots still lifts recall at 1% FPR 0.12 -> 0.31 (AUC 0.74 -> 0.79); and
#: `heq_rootsift_g2nn`, retained for pre-cropped low-contrast panels and
#: documented as harmful on assembled figures. CLAHE (clip 2.0, 8x8) was
#: measured in the same grid and sat between the two on both sets.
KEYPOINT_MODE_PLAIN = "plain"
KEYPOINT_MODE_ROOT = "rootsift_g2nn"
KEYPOINT_MODE_HEQ = "heq_rootsift_g2nn"
KEYPOINT_MODES = (KEYPOINT_MODE_PLAIN, KEYPOINT_MODE_ROOT, KEYPOINT_MODE_HEQ)
#: G2NN: consecutive-neighbour distance ratio bound, and how many neighbours
#: to walk. ELIS walks half the keypoint count; 20 is what the measurement
#: above used and it bounds the BFMatcher cost.
_G2NN_NNDR = 0.75
_G2NN_K = 20

#: Keypoint-tier comparison budget. Exceeding it truncates LOUDLY -- a
#: partial sweep must never read as a complete one.
_MAX_TRANSFORM_PAIRS = 400
#: The same budget under the LEARNED splitter. MEASURED 2026-09-11 on a
#: 203-paper Masliah subset: learned mode yields 3,576 crops where gutters
#: yield 1,666, and the 400-pair cap then truncated 32 papers against 8 --
#: transformed-match groups fell 52 -> 23 while the crops the tier exists
#: to compare were the ones cut. Four times the budget for ~2.1x the crops.
#:
#: RAISED 2026-09-14, and the ORDER changed. `10.1038--nn.3070` with its
#: supplement admitted has 313 eligible panels and 41,295 candidate pairs;
#: at 1,600 the tier compared the first 4% BY UID ORDER -- alphabetical
#: xref numbers -- and a pair with 49 RANSAC inliers (the reuse PubPeer
#: documents against the paper) was never looked at, while the caveat
#: read "coverage is PARTIAL" and nothing else. Descriptors are computed
#: once per panel and a pair costs a few milliseconds, so the budget was
#: raised (20,000 then; 100,000 now), and above it the pairs are compared in
#: order of perceptual hash distance, nearest first: what is dropped is what
#: looks least alike.
_MAX_TRANSFORM_PAIRS_LEARNED = 100000

#: Caption language that states panels are re-shown on purpose.
_REUSE_CAPTION_RE = re.compile(
    r"representative|re-?(printed|produced|shown)|as in Fig|"
    r"same (section|animal|blot|membrane)",
    re.IGNORECASE,
)

_STATED_REUSE_WORDING = (
    "the paper states panels are re-shown; re-showing a stated "
    "representative image is not duplication evidence"
)

_QUARANTINE_REASON = (
    "image panel duplication is unvalidated on ground truth; "
    "calibration criteria in the module docstring"
)

_EXACT_KINDS = frozenset({"same_xref_reused", "identical_stream"})

#: A stream the document places THIS MANY times is a repeated element -- a
#: marker, a rule, a logo, a template block -- not a data panel presented
#: twice. No paper shows the same photograph four times as separate evidence.
#: MEASURED on the corpus: every tier-1 false positive sits at 8, 9, 14 or 16
#: placements (j.spinee 16 at 306x351 pt, j.tice 8 at 496x18 pt, jen.s25521 9
#: at 21x23 pt, mra 14 at 41x41 pt), while the one genuine finding in the
#: corpus has a single tier-1 placement. Count and footprint are complementary:
#: the spinee block is large but repeated, the legend key is small but repeated
#: only twice.
_MANY_PLACEMENTS = 4

#: A data panel is never this small on the page. Legends, keys, scale bars,
#: significance markers and rules are. (10.1007--s11064-015-1745-4: a
#: "Group S / Group V / Group C" key at 38x24 pt, placed once beside each of
#: two bar charts.)
_FURNITURE_MAX_PLACED_PT = 72.0


# ---------------------------------------------------------------------------
# Severity ladder
# ---------------------------------------------------------------------------


def _severity_for_k(k: int, high_precision: bool) -> str:
    """Mirror of `tools/duplication.py:_severity_for_k` (at line ~202 as of 2026-09-02).

    Mirrored rather than imported: that helper is private to the
    summary-statistic detector and its `k` counts (mean, SD) block matches;
    here `k` counts panel match groups. The ladder is kept identical on
    purpose -- three matches escalate, two accuse, a lone match accuses only
    when it is high-precision -- so the two duplication tools speak one
    severity language.
    """
    if k >= 3:
        return HIGHLY_SUSPICIOUS
    if k == 2:
        return SUSPICIOUS
    if k == 1:
        return SUSPICIOUS if high_precision else INDETERMINATE
    return CONSISTENT


def _overall_severity(groups: list[dict], n_perceptual_compared: int) -> str:
    """Severity for the whole result, from the group list.

    Byte-identity groups (tiers 1-2) are the document's own assertion and
    weigh more: two of them -- or one spanning different figures/documents --
    escalate on their own. Perceptual groups ride the mirrored ladder, where
    a lone pHash match is high-precision only when it crosses figures and a
    lone RANSAC-verified transform counts as high-precision (a verified
    geometric model is not a near-miss), keeping it at most `suspicious`.
    """
    # Context-only groups (same field, independent exposures) are reported
    # but carry no duplication weight -- counting them would let ordinary
    # overview/detail figure practice drive a severity.
    groups = [g for g in groups if g.get("duplication_evidence") is not False]
    exact = [g for g in groups if g["kind"] in _EXACT_KINDS]
    k = len(groups)

    if exact:
        if len(exact) >= 2 or any(g["spans_figures"] for g in exact):
            sev = HIGHLY_SUSPICIOUS
        else:
            sev = _severity_for_k(k, high_precision=True)
    elif k >= 1:
        if k == 1:
            g = groups[0]
            high = g["kind"] == "transformed_match" or g["spans_figures"]
            sev = _severity_for_k(1, high_precision=high)
        else:
            sev = _severity_for_k(k, high_precision=False)
    else:
        # No groups. That is `consistent` only if panels were actually
        # comparable; with fewer than two perceptual-eligible panels nothing
        # was compared and nothing is cleared.
        sev = CONSISTENT if n_perceptual_compared >= 2 else INDETERMINATE

    # HARD CAP (rulebook rules 3, 9, 11): duplication is improbable, never a
    # mathematical impossibility. The ladder above cannot currently produce
    # `impossible`; this clamp keeps that true against future edits.
    if sev not in (HIGHLY_SUSPICIOUS, SUSPICIOUS, INDETERMINATE, CONSISTENT):
        sev = HIGHLY_SUSPICIOUS
    return sev


def _drop_one_tier(sev: str) -> str:
    if sev == HIGHLY_SUSPICIOUS:
        return SUSPICIOUS
    if sev == SUSPICIOUS:
        return INDETERMINATE
    return sev


# ---------------------------------------------------------------------------
# Pixel access (perceptual tiers only)
# ---------------------------------------------------------------------------


def _gray_from_png(path: str) -> tuple[Optional[np.ndarray], str]:
    """(grayscale uint8 array, "") from a panel PNG, or (None, why not).

    Same luma convention as `extraction/panels.py:_gray_from_pixmap` (private
    there; the 8 lines are mirrored rather than importing a private helper).
    Loaded via fitz, not cv2, because the pHash tier must run on machines
    without OpenCV. The reason string travels with the panel into the
    `excluded` record -- a decode failure that vanished here used to be
    indistinguishable from a panel that was compared and clean.
    """
    try:
        import fitz

        pix = fitz.Pixmap(path)
        if pix.colorspace is None:
            return None, "stencil mask, no colorspace"
        if pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
            pix = fitz.Pixmap(fitz.csRGB, pix)
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n)
        if pix.n == 1:
            return arr[:, :, 0].copy(), ""
        rgb = arr[:, :, :3].astype(np.float64)
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1]
                + 0.114 * rgb[:, :, 2])
        return gray.astype(np.uint8), ""
    except Exception as exc:  # noqa: BLE001 - unreadable pixels = perceptual refusal
        return None, f"PNG unreadable ({type(exc).__name__}: {exc})"


#: Decoded PARENT images, shared by the crops cut from them. Every crop of a
#: montage used to decode its parent PNG twice (fitz grey, OpenCV colour):
#: a 30-panel figure was decoded 60 times. Keyed by the file's identity
#: (path, mtime_ns, size) and the decoder, so a rewritten file is decoded
#: afresh; the arrays are read-only and every crop is a `.copy()`, exactly
#: as before. Bounded per process (workers each hold their own).
_PARENT_PIXELS: dict = {}
_PARENT_PIXELS_BYTES = 256 * 1024**2


def _parent_pixels(path: str, kind: str) -> tuple[Optional[np.ndarray], str]:
    """(pixels, reason) of a crop's parent PNG: `_gray_from_png(path)` for
    `kind == "gray"`, `cv2.imread(path, IMREAD_COLOR)` for `"color"` --
    the same decoders the crops called, decoded once per file per process."""
    try:
        st = os.stat(path)
        key = (kind, os.path.abspath(path), st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    hit = _PARENT_PIXELS.get(key) if key is not None else None
    if hit is not None:
        _PARENT_PIXELS[key] = _PARENT_PIXELS.pop(key)       # most recent last
        return hit
    if kind == "gray":
        value = _gray_from_png(path)
    else:
        import cv2
        value = (cv2.imread(str(path), cv2.IMREAD_COLOR), "")
    pixels = value[0]
    if key is not None and pixels is not None and pixels.nbytes <= _PARENT_PIXELS_BYTES:
        pixels.flags.writeable = False
        _PARENT_PIXELS[key] = value
        held = sum(v[0].nbytes for v in _PARENT_PIXELS.values())
        while held > _PARENT_PIXELS_BYTES and len(_PARENT_PIXELS) > 1:
            oldest = next(iter(_PARENT_PIXELS))
            held -= _PARENT_PIXELS.pop(oldest)[0].nbytes
    return value


def _top2_bin_fraction(gray: np.ndarray) -> float:
    """Fraction of pixels in the TWO most common intensity bins.

    The glyph signature: rendered text is ink on ground -- two bins hold
    nearly everything, with only anti-aliased edges in between.
    """
    hist = (np.bincount(gray.ravel(), minlength=256)
            if gray.dtype == np.uint8
            else np.histogram(gray, bins=256, range=(0, 256))[0])
    total = hist.sum()
    if total == 0:
        return 1.0
    return float(np.sort(hist)[-2:].sum() / total)


# ---------------------------------------------------------------------------
# Panel pool
# ---------------------------------------------------------------------------


class _PoolPanel:
    """One panel in the combined pool, with lazily loaded pixels.

    A `crop_segment` record has no PNG of its own (the segmentation section's
    documented contract: "pixels are re-croppable from the parent's saved
    PNG"), so `parent_path` carries that PNG and `gray()` performs the
    re-crop. Without it a crop would be inert: it owns a pHash but no pixels,
    and the keypoint tier needs pixels.
    """

    __slots__ = ("uid", "doc", "p", "perc_reason", "parent_path", "_gray",
                 "_gray_loaded", "gray_reason", "_color", "_color_loaded")

    def __init__(self, uid: str, doc: str, p: dict, parent_path: str = ""):
        self.uid = uid
        self.doc = doc
        self.p = p
        self.parent_path = parent_path
        self.perc_reason: Optional[str] = None
        self.gray_reason: str = ""      # why pixels are absent, when they are
        self._gray: Optional[np.ndarray] = None
        self._gray_loaded = False
        self._color: Optional[np.ndarray] = None
        self._color_loaded = False

    def _hires(self) -> Optional[dict]:
        """The `hires_pixels` substitution, when the analysis attached one:
        a verified, larger rendition of the same picture whose pixels stand
        in for the stream's in the perceptual/keypoint tiers. Identity
        (uid, hashes, placements) is untouched -- only the pixels move."""
        ps = self.p.get("pixel_source")
        return ps if isinstance(ps, dict) and ps.get("path") else None

    def _scaled_box(self, ps: dict) -> Optional[tuple[int, int, int, int]]:
        box = self.p.get("crop_box")
        if not box or len(box) != 4:
            return None
        sx, sy = float(ps.get("scale_x") or 1.0), float(ps.get("scale_y") or 1.0)
        r0, c0, r1, c1 = (float(v) for v in box)
        return (int(round(r0 * sy)), int(round(c0 * sx)),
                int(round(r1 * sy)), int(round(c1 * sx)))

    def color(self) -> Optional[np.ndarray]:
        """BGR pixels, for the layer split. Loaded separately from `gray()`
        because most of the detector only ever needs luminance."""
        if not self._color_loaded:
            self._color_loaded = True
            try:
                import cv2
                ps = self._hires()
                path = self.p.get("image_path")
                snapshot = self.p.get('_prepared_pixels') or {}
                if snapshot.get('color'):
                    self._color = cv2.imread(snapshot['color'], cv2.IMREAD_COLOR)
                    if self._color is not None:
                        self._color.flags.writeable = False
                elif ps and not self.p.get("crop_box"):
                    self._color = cv2.imread(str(ps["path"]), cv2.IMREAD_COLOR)
                elif ps and self.p.get("crop_box"):
                    parent = cv2.imread(str(ps["path"]), cv2.IMREAD_COLOR)
                    box = self._scaled_box(ps)
                    if parent is not None and box:
                        r0, c0, r1, c1 = box
                        h, w = parent.shape[:2]
                        if 0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w:
                            self._color = parent[r0:r1, c0:c1].copy()
                elif path:
                    self._color = cv2.imread(str(path), cv2.IMREAD_COLOR)
                elif self.parent_path and self.p.get("crop_box"):
                    parent, _ = _parent_pixels(str(self.parent_path), "color")
                    if parent is not None:
                        r0, c0, r1, c1 = (int(v) for v in self.p["crop_box"])
                        h, w = parent.shape[:2]
                        if 0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w:
                            self._color = parent[r0:r1, c0:c1].copy()
            except Exception:  # noqa: BLE001 -- absent colour is not an error
                self._color = None
        return self._color

    def gray(self) -> Optional[np.ndarray]:
        if not self._gray_loaded:
            self._gray_loaded = True
            self._gray = self._load_gray()
        return self._gray

    def _load_gray(self) -> Optional[np.ndarray]:
        snapshot = self.p.get('_prepared_pixels') or {}
        if snapshot.get('gray'):
            try:
                return np.load(snapshot['gray'], mmap_mode='r', allow_pickle=False)
            except (OSError, ValueError) as exc:
                self.gray_reason = f'prepared_pixels_unavailable:{exc}'
                return None
        ps = self._hires()
        if ps:
            gray, why = _gray_from_png(str(ps["path"]))
            if gray is None:
                # The substitution failed to load: say so and fall back to
                # the stream's own pixels rather than losing the panel.
                self.gray_reason = f"hires pixel source unreadable ({why}); stream pixels used"
                self.p["pixel_source_failed"] = self.gray_reason
                self.p.pop("pixel_source", None)
            elif not self.p.get("crop_box"):
                return gray
            else:
                box = self._scaled_box(ps)
                if box is None:
                    self.gray_reason = "hires pixel source: crop_box unusable"
                else:
                    r0, c0, r1, c1 = box
                    h, w = gray.shape
                    if 0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w:
                        return gray[r0:r1, c0:c1].copy()
                    self.gray_reason = "hires pixel source: scaled crop_box does not fit"
                self.p["pixel_source_failed"] = self.gray_reason
                self.p.pop("pixel_source", None)
        fallback_note = self.p.get("pixel_source_failed") or ""
        path = self.p.get("image_path")
        if path:
            gray, why = _gray_from_png(path)
            # A substitute that failed is still worth saying when the stream
            # itself loaded fine: the reason must not vanish on success.
            self.gray_reason = why or fallback_note
            return gray
        box = self.p.get("crop_box")
        if not self.parent_path or not box or len(box) != 4:
            self.gray_reason = "no PNG and no usable parent crop_box"
            return None
        parent, reason = _parent_pixels(self.parent_path, "gray")
        if parent is None:
            self.gray_reason = f"parent panel PNG: {reason}"
            return None
        r0, c0, r1, c1 = (int(v) for v in box)
        h, w = parent.shape
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            self.gray_reason = "crop_box does not fit the parent image"
            return None
        return parent[r0:r1, c0:c1].copy()

    @property
    def crop_segment(self) -> bool:
        return self.p.get("acquisition") == CROP_SEGMENT

    @property
    def original_bytes(self) -> bool:
        return self.p.get("acquisition") in ORIGINAL_BYTES

    def labels(self) -> set:
        from .figure_identity import labels
        return labels(self.p)


def _perceptual_exclusion(panel: _PoolPanel) -> Optional[str]:
    """Why this panel may not enter tier 3, or None if it may.

    A pHash is the entry ticket, NOT a saved PNG: a `crop_segment` record
    carries a pHash computed from the parent's decoded pixels and no image
    file of its own, and demanding `image_path` here made every crop inert --
    excluded from the perceptual tiers and structurally barred from the
    byte-identity ones, i.e. compared by nothing while the record claimed
    otherwise. Pixels are still needed for tier 4; that is a separate
    decision (`_keypoint_exclusion`).

    Order matters: the glyph trap is judged before the texture gate so a
    rendered letter is named as what it is rather than as a low-texture blot.
    """
    p = panel.p
    if not p.get("phash"):
        return "no_decoded_pixels"
    entropy = p.get("entropy_bits")
    w, h = p.get("width", 0), p.get("height", 0)
    small = bool(w and h and (w < _GLYPH_MAX_SIDE_PX or h < _GLYPH_MAX_SIDE_PX))
    # Pixels are loaded only where a gate needs them, so a blank panel the
    # harvest already measured is excluded without a decode.
    gray = panel.gray() if (small or entropy is None) else None
    if (small and gray is not None
            and _top2_bin_fraction(gray) > _GLYPH_TOP2_MIN):
        return _GLYPH_REASON
    if entropy is None:
        if gray is None:
            return "no_decoded_pixels"
        entropy = shannon_entropy_bits(gray)
    if entropy < _ENTROPY_MIN_BITS:
        return _LOW_TEXTURE_REASON
    if gray is None:
        gray = panel.gray()
    if gray is not None and top_bin_fraction(gray) >= _TOP_BIN_MAX:
        return _LOW_TEXTURE_REASON
    return None


def _keypoint_exclusion(panel: _PoolPanel) -> Optional[str]:
    """Why a tier-3-eligible panel cannot also enter tier 4, or None.

    Tier 4 matches actual pixels, so a panel whose pixels cannot be loaded
    (or re-cropped from its parent) loses THAT tier only -- its pHash still
    took part in tier 3, and saying so is the honest record.
    """
    if panel.gray() is not None:
        return None
    return "no_pixels_for_keypoints"


def _crop_of_its_own_parent(a: _PoolPanel, b: _PoolPanel) -> bool:
    """Is one of this pair a crop taken OUT of the other?

    Such a pair matches by construction -- we cut it out of those pixels
    ourselves -- so it is a tautology, not evidence, and both perceptual
    tiers refuse it. SIBLING crops of one parent are deliberately NOT
    refused: a sub-panel repeated inside one montage is exactly the finding
    the segmentation tier exists to surface.
    """
    for parent, child in ((a, b), (b, a)):
        pid = child.p.get("parent_panel_id")
        if pid and parent.doc == child.doc and parent.p.get("panel_id") == pid:
            return True
    return False


def _overlapping_siblings(a: _PoolPanel, b: _PoolPanel) -> bool:
    """Two crops of ONE parent whose boxes intersect.

    The gutter splitter never produces these, but a learned detector can: an
    inset chart inside a micrograph, or two detections straddling a gutter.
    Overlapping crops share pixels because WE cut them that way, so their
    match is a tautology and both perceptual tiers refuse the pair. Each
    crop is still a legitimate comparand for every third panel.
    """
    if not (a.crop_segment and b.crop_segment):
        return False
    from .figure_identity import same_parent
    if not same_parent(a.doc, a.p, b.doc, b.p):
        return False
    ba, bb = a.p.get("crop_box"), b.p.get("crop_box")
    if not ba or not bb or len(ba) != 4 or len(bb) != 4:
        return False
    return (min(ba[2], bb[2]) > max(ba[0], bb[0])
            and min(ba[3], bb[3]) > max(ba[1], bb[1]))


def _render_contains_placement(a: _PoolPanel, b: _PoolPanel) -> bool:
    """Is one of this pair a page-region RENDER of the region the other one
    is placed in?

    The render was made by photographing that patch of the page, so it
    contains the other panel's pixels by construction -- a tautology, like
    a crop of its own parent. The scope rule already withholds a render for
    any figure with an eligible embedded panel, so this is the backstop for
    the panels that rule cannot see: a withheld or hidden placement, a
    supplement panel that lands on the same page, and any future always-on
    setting.

    Only fires when EXACTLY ONE side is a render; two renders of different
    figures are a real comparison.
    """
    def is_render(p: _PoolPanel) -> bool:
        return str(p.p.get("acquisition") or "") == "rendered_region" or \
            str(p.p.get("panel_id") or "").startswith("render:") or \
            str(p.p.get("parent_panel_id") or "").startswith("render:")

    ra, rb = is_render(a), is_render(b)
    if ra and rb:
        # TWO renders: refuse the pair when their regions overlap on one
        # page. Overlapping crops share pixels because we cut them that
        # way, which is a tautology and not the paper repeating itself.
        # Renders of different pages, or disjoint regions of one page, are
        # a real comparison and pass.
        for pa in (a.p.get("placements") or []):
            for pb in (b.p.get("placements") or []):
                if pa.get("page") is None or pa.get("page") != pb.get("page"):
                    continue
                ba, bb = pa.get("bbox"), pb.get("bbox")
                if not ba or not bb or len(ba) != 4 or len(bb) != 4:
                    continue
                wide = min(float(ba[2]), float(bb[2])) - max(float(ba[0]), float(bb[0]))
                high = min(float(ba[3]), float(bb[3])) - max(float(ba[1]), float(bb[1]))
                if wide > 0 and high > 0:
                    return True
        return False
    if not (ra or rb):
        return False
    render, other = (a, b) if ra else (b, a)
    for rpl in (render.p.get("placements") or []):
        page, box = rpl.get("page"), rpl.get("bbox")
        if page is None or not box or len(box) != 4:
            continue
        for opl in (other.p.get("placements") or []):
            if opl.get("page") != page:
                continue
            obox = opl.get("bbox")
            if not obox or len(obox) != 4:
                continue
            cx = (float(obox[0]) + float(obox[2])) / 2.0
            cy = (float(obox[1]) + float(obox[3])) / 2.0
            if (float(box[0]) <= cx <= float(box[2])
                    and float(box[1]) <= cy <= float(box[3])):
                return True
    return False


_RENDITION_ROLES = frozenset({"pmc_render", "publisher_render"})


def _alternate_rendition_pair(a: _PoolPanel, b: _PoolPanel) -> bool:
    """Are these two renditions of ONE figure -- its PMC copy and its
    publisher copy, or crops of them?

    A paper without a PDF is analysed from whatever renders were fetched, and
    both copies of a figure enter the pool (`alternate_source_ignored` fires
    only beside an identified main PDF). The pair then matches itself at the
    resolution ratio of the two copies. MEASURED 2026-10-01 on the RW-veins
    batch: 122 evidence items, 8 of a random 100, every one a figure matched
    against its own other copy at scale 1.7-3.8.

    Refusing the pair costs no recall: a duplication inside a figure exists
    inside each rendition and is compared there, and pairs from DIFFERENT
    figures across renditions are still compared. The figure must be named
    by a label the manifest carried, one per side; a positional label
    (`label_ordinal`) shifts when one source omits a figure, so it never
    licenses the skip. `figure_identity` deliberately scopes labels to their
    own document, which is why this compares bare figure keys.
    """
    roles = {a.p.get("doc_role"), b.p.get("doc_role")}
    if roles != _RENDITION_ROLES:
        return False
    from .figure_context import figure_key
    keys = []
    for side in (a, b):
        named = [pl for pl in (side.p.get("placements") or []) if pl.get("figure_label")]
        if len(named) != 1 or named[0].get("label_ordinal"):
            return False
        key = figure_key(named[0]["figure_label"])
        if not key:
            return False
        keys.append(key)
    return keys[0] == keys[1]


def _crop_siblings(a: _PoolPanel, b: _PoolPanel) -> bool:
    """Two crop_segments cut from the same parent montage.

    Adjacent condition letters share captions, frames and scale bars, so
    the chrome-mask second opinion (built to catch plot-template FPs)
    concentrates SIFT on those labels and demotes a real overlapping-field
    reuse. MEASURED on the 50-paper PubPeer montage run: skipping the
    masked-inlier floor for siblings recovers 6 of 30 misses (40% -> 52%
    paper-level recall), including two figure-level agreements
    (`jem.20151000` Fig 3, `pone.0003135` Fig 5A). Cross-figure pairs
    still face the floor -- that is the plot-template class.
    """
    if not (a.crop_segment and b.crop_segment):
        return False
    from .figure_identity import same_parent
    return same_parent(a.doc, a.p, b.doc, b.p)


def _spans_figures(panels: list[_PoolPanel]) -> bool:
    """Does this group's evidence cross figure boundaries?

    True only when placements name two distinct figures. Different source
    documents may be alternate downloads of one figure; missing labels are
    unresolved attribution, not proof of a cross-figure match.
    """
    labels: set = set()
    for panel in panels:
        labels |= panel.labels()
    if len(labels) >= 2:
        return True
    return False  # Different downloads are not proof of different figures.


# ---------------------------------------------------------------------------
# Tier 1: same xref, multiple placements
# ---------------------------------------------------------------------------


def _triage_hidden(hidden: list, shown: list) -> list[dict]:
    """What to make of an image the reader never sees.

    Two different facts wear the same shape in the file, and separating them
    is the point:

      * a GHOST -- the same picture also appears somewhere visible. A float
        moved pages and the layout engine left a copy behind. Nothing
        happened; recorded as context so the exclusion is not silent.
      * an image present in the file and shown NOWHERE. That is worth a
        human's attention: a panel removed late, an earlier version of a
        figure, something staged and forgotten. It is NOT duplication, so it
        carries no duplication severity and makes no claim about the authors.

    MEASURED over 263 corpus papers: 2 papers (0.8%) carry any off-page
    placement, and ZERO carry an image shown nowhere. The second branch has no
    positive instance in this corpus and ships as a prospective check with a
    synthetic control only -- said plainly rather than implying a yield it has
    not demonstrated.
    """
    out: list[dict] = []
    shas = {p.p.get("content_sha256") for p in shown if p.p.get("content_sha256")}
    hashes = [(p, p.p.get("phash")) for p in shown if p.p.get("phash")]
    for h in hidden:
        sha = h.p.get("content_sha256")
        twin = None
        # COVERED, not off-page: every placement lies under a later opaque
        # image (a replacement pasted over an original -- a publisher's
        # corrected figure, 10.1038/s41423-019-0260-y p.11). Said in those
        # words; "placed outside the visible page" would be false.
        covered = sorted({x for pl in (h.p.get("placements") or [])
                          for x in (pl.get("occluded_by") or [])})
        where = (f"painted over on its page by a later opaque image (xref "
                 f"{', '.join(str(x) for x in covered)}), so it is covered"
                 if covered else "placed outside the visible page")
        if sha and sha in shas:
            twin = "byte-identical to an image shown in the paper"
        elif h.p.get("phash"):
            for other, ph in hashes:
                if hamming64(h.p["phash"], ph) <= _PHASH_MAX_HAMMING:
                    twin = f"visually identical to {other.uid}, which IS shown"
                    break
        if twin:
            out.append({
                "kind": "layout_ghost", "panels": [h.uid],
                "duplication_evidence": False,
                "sentence": (
                    f"{h.uid} is {where} and is {twin}. "
                    + ("A replacement laid over an earlier version leaves the "
                       "original in the file; " if covered else
                       "A float that moved pages left a copy behind; ")
                    + "no reader sees it and it is not a second presentation "
                    "of the image."),
            })
        else:
            out.append({
                "kind": "hidden_image_never_shown", "panels": [h.uid],
                "duplication_evidence": False,
                "for_human_review": True,
                "sentence": (
                    f"{h.uid} is embedded in this file but "
                    + (where if covered else "placed outside the visible area of every page")
                    + ", and its content appears "
                    "nowhere the reader can see. This is NOT a duplication "
                    "claim and says nothing about the authors: an image can "
                    "be left behind by a late edit or a layout tool. It is "
                    "flagged because a picture shipped in a paper that no "
                    "reader sees is worth one human glance."),
            })
    return out


#: `hires_pixels`: a verified rendition must be at least this much wider than
#: the stream before it stands in for it. Below it the two are the same
#: picture at the same scale and the substitution buys nothing.
_HIRES_MIN_WIDTH_RATIO = 1.25


def _apply_hires_pixels(paper_dir: Optional[Path], indexed: list, excluded: list,
                        caveats: list, warnings: list) -> dict:
    """Attach `pixel_source` to embedded streams (and their crops) whose
    figure has a larger, keypoint-VERIFIED, whole-frame rendition in the
    figure source ledger. Builds the ledger in-process from the panel index
    just written, so the flag is self-contained.

    Identity stays with the stream: uid, `content_sha256`, `phash`,
    placements and the byte tiers take nothing from here (Dan, 2026-09-14).
    Only `gray()`/`color()` -- the transformed and clone tiers -- read the
    substitute. Every refusal is counted by name.
    """
    out = {"enabled": True, "ledger": None, "substituted": 0, "refused": {},
           "streams_considered": 0}
    if paper_dir is None:
        caveats.append("hires_pixels requested but no paper directory was given; "
                       "stream pixels used throughout")
        out["ledger"] = "no_paper_dir"
        return out
    try:
        from .figure_sources import (LINK_VERIFIED, SOURCE_PAGE_RENDER,
                                     SOURCE_PDF_STREAM, build_ledger, write_ledger)
        ledger = build_ledger(Path(paper_dir))
        write_ledger(Path(paper_dir), ledger)
    except Exception as exc:  # noqa: BLE001 -- the flag must never kill the run
        caveats.append(f"hires_pixels: the figure source ledger could not be built "
                       f"({type(exc).__name__}: {exc}); stream pixels used throughout")
        out["ledger"] = f"failed:{type(exc).__name__}"
        return out
    if ledger.get("refusal"):
        caveats.append(f"hires_pixels: ledger refused ({ledger['refusal']['kind']}); "
                       "stream pixels used throughout")
        out["ledger"] = f"refused:{ledger['refusal']['kind']}"
        return out
    out["ledger"] = "built"

    # Best VERIFIED whole-frame rendition per target stream uid, and why the
    # others were passed over, so a stream with renditions and no substitute
    # can say which gate refused.
    best: dict[str, dict] = {}
    refused_for: dict[str, set] = {}
    for fig in (ledger.get("figures") or {}).values():
        for r in fig.get("renditions") or []:
            if r.get("source") in (SOURCE_PDF_STREAM, SOURCE_PAGE_RENDER):
                continue
            lk = r.get("link") or {}
            target = lk.get("stream")
            if not target or lk.get("target_source") == SOURCE_PAGE_RENDER:
                continue
            if lk.get("link") != LINK_VERIFIED:
                refused_for.setdefault(target, set()).add(str(lk.get("link") or "unlinked"))
                continue
            if lk.get("framing") != "whole_frame":
                refused_for.setdefault(target, set()).add("sub_region")
                continue
            if not (r.get("width") and r.get("height") and r.get("file")):
                refused_for.setdefault(target, set()).add("unsized")
                continue
            cur = best.get(target)
            if cur is None or r["width"] * r["height"] > cur["width"] * cur["height"]:
                best[target] = r

    for panel in indexed:
        rec = panel.p
        if rec.get("acquisition") != "embedded_stream":
            continue
        # A partially visible stream is withheld itself, but its `-visible`
        # crops compete, and they read the substitute through the scaled
        # box exactly as a montage crop does. Measured on Cell 2015: 3 of 7
        # main figures are `visible_crops_only`, and without this the
        # substitution missed them.
        if rec.get("skip_reason") not in (None, "visible_crops_only"):
            continue
        out["streams_considered"] += 1
        cand = best.get(panel.uid)
        if cand is None:
            for why in sorted(refused_for.get(panel.uid, ())):
                key = f"hires_refused:{why}"
                out["refused"][key] = out["refused"].get(key, 0) + 1
                excluded.append({"panel": panel.uid, "scope": "hires_pixels",
                                 "reason": key,
                                 "detail": "a rendition exists but its link to this stream is "
                                           f"{why}; stream pixels used"})
            continue
        sw, sh = rec.get("width") or 0, rec.get("height") or 0
        if not sw or not sh or cand["width"] < _HIRES_MIN_WIDTH_RATIO * sw:
            key = "hires_refused:smaller_than_stream"
            out["refused"][key] = out["refused"].get(key, 0) + 1
            excluded.append({"panel": panel.uid, "scope": "hires_pixels", "reason": key,
                             "detail": (f"best verified rendition is {cand['width']} px wide "
                                        f"against the stream's {sw}; below the "
                                        f"{_HIRES_MIN_WIDTH_RATIO}x floor")})
            continue
        path = Path(cand["file"])
        if not path.is_absolute():
            path = Path(paper_dir) / path
        ps = {"source": cand.get("source"), "rendition_id": cand.get("rendition_id"),
              "path": str(path), "sha256": cand.get("sha256"),
              "width": cand["width"], "height": cand["height"],
              "stream_width": sw, "stream_height": sh,
              "scale_x": cand["width"] / float(sw), "scale_y": cand["height"] / float(sh),
              "link": (cand.get("link") or {}).get("link"),
              "n_inliers": (cand.get("link") or {}).get("n_inliers")}
        if rec.get("skip_reason") is None:
            rec["pixel_source"] = ps
        out["substituted"] += 1
        # The stream's crops read the same substitute through the scaled box.
        for other in indexed:
            o = other.p
            if (o.get("acquisition") == "crop_segment" and not o.get("skip_reason")
                    and o.get("parent_panel_id") == rec.get("panel_id")
                    and other.doc == panel.doc):
                o["pixel_source"] = dict(ps)
    if out["substituted"]:
        caveats.append(
            f"hires_pixels: {out['substituted']} stream(s) compared on a verified "
            "larger rendition (publisher/PMC) rather than the PDF's own pixels in "
            "the transformed and clone tiers; identity and byte tiers unchanged")
    return out


def _tag_pixel_sources(groups: list[dict], panels: list) -> None:
    """Say, on every group, which pixels each member was matched on. The
    byte tiers never read a substitute, so their groups say `stream` for
    every member; a transformed/clone group whose member carried a
    `pixel_source` names it, with both sizes in a sentence a reviewer can
    read beside the exhibit."""
    by_uid = {p.uid: p.p for p in panels}
    for g in groups:
        srcs = {}
        notes = []
        for uid in g.get("panels") or []:
            ps = (by_uid.get(uid) or {}).get("pixel_source")
            if ps and g.get("tier", 0) >= 3:
                srcs[uid] = ps.get("source") or "rendition"
                notes.append(f"{uid.split(':')[-1]} matched on {ps.get('source')} "
                             f"{ps.get('width')} px; the PDF stream is {ps.get('stream_width')} px")
            else:
                srcs[uid] = "stream"
        if any(v != "stream" for v in srcs.values()):
            g["pixel_sources"] = srcs
            g["pixel_source_note"] = "; ".join(notes)


def _tier1_same_xref(eligible: list[_PoolPanel]
                     ) -> tuple[list[dict], list[dict]]:
    """Groups where the PDF itself places one stream more than once.

    The provenance gate is the `embedded_stream` acquisition, not the xref:
    the pdfplumber fallback harvest keys its panels by stream sha256 and
    leaves `xref` None, and requiring an xref made this tier silent on
    exactly the documents that fallback exists to cover. Stream identity is
    what the tier needs, and either key supplies it.

    Placements inside captioned figures are evidence; reuse living entirely
    outside figure regions goes to `outside_figures`, capped `indeterminate`
    -- repeated page decorations that survived the furniture screen (which
    needs 3+ pages) land there, not in a finding.
    """
    groups: list[dict] = []
    outside: list[dict] = []
    for panel in eligible:
        p = panel.p
        if p.get("acquisition") != EMBEDDED_STREAM:
            continue
        if p.get("xref") is None and not p.get("content_sha256"):
            continue
        # Only placements a reader can SEE count as the paper presenting the
        # image: an off-page ghost is not a second presentation.
        placements = [pl for pl in p.get("placements", [])
                      if pl.get("visible", True)]
        if len(placements) < 2:
            continue
        # TWO GATES BEFORE ANY CLAIM, both about what the placement IS rather
        # than how similar the pixels are. Recorded as context so the
        # exclusion is visible, never silently dropped.
        n_here = len(placements)
        max_side = max((max(pl.get("placed_w_pt") or 0.0,
                            pl.get("placed_h_pt") or 0.0)
                        for pl in placements), default=0.0)
        if n_here >= _MANY_PLACEMENTS:
            groups.append({
                "kind": "repeated_element", "tier": 1,
                "duplication_evidence": False,
                "panels": [panel.uid],
                "placements": placements,
                "figure_labels": sorted({pl["figure_label"] for pl in placements
                                         if pl.get("figure_label")}),
                "spans_figures": False,
                "n_pairs": 0,
                "sentence": (
                    f"The document places {panel.uid} {n_here} times. A stream "
                    "repeated that often is a page or figure element -- a "
                    "marker, rule, logo or template block -- not a data panel "
                    "shown more than once, so it is reported as context "
                    "rather than as duplication."),
            })
            continue
        if 0 < max_side <= _FURNITURE_MAX_PLACED_PT:
            groups.append({
                "kind": "chart_furniture", "tier": 1,
                "duplication_evidence": False,
                "panels": [panel.uid],
                "placements": placements,
                "figure_labels": sorted({pl["figure_label"] for pl in placements
                                         if pl.get("figure_label")}),
                "spans_figures": False,
                "n_pairs": 0,
                "sentence": (
                    f"{panel.uid} is placed at {max_side:.0f} pt across, which "
                    "is the size of a legend, key, scale bar or significance "
                    "marker rather than of a data panel. Repeating one beside "
                    "each sub-panel is ordinary typesetting."),
            })
            continue
        labeled = [pl for pl in placements if pl.get("figure_label")]
        labels = sorted({pl["figure_label"] for pl in labeled})
        transforms = [
            {"page": pl["page"], "mirrored": pl.get("mirrored", False),
             "rotation_deg": pl.get("rotation_deg", 0.0)}
            for pl in placements
            if pl.get("mirrored") or pl.get("rotation_deg")
        ]
        if len(labeled) >= 2:
            # 2+ distinct figures, or 2+ positions inside one figure --
            # placements.py already deduplicates identical (page, bbox)
            # placements, so two labeled placements are two positions.
            if len(labels) >= 2:
                where = " and ".join(labels)
                sentence = (
                    f"The PDF places one embedded image ({panel.uid}) "
                    f"{len(placements)} times, in {where} -- the document "
                    "itself asserts these panels are the same image."
                )
            else:
                sentence = (
                    f"The PDF places one embedded image ({panel.uid}) "
                    f"{len(labeled)} times at different positions inside "
                    f"{labels[0]} -- the document itself asserts these "
                    "panels are the same image."
                )
            if transforms:
                sentence += (
                    " Placement transforms assert "
                    + "; ".join(
                        f"page {t['page']}: "
                        + ("mirrored, " if t["mirrored"] else "")
                        + f"rotation {t['rotation_deg']} deg"
                        for t in transforms)
                    + " -- the flip/rotation is the PDF's own statement, at "
                    "zero image-processing cost."
                )
            groups.append({
                "kind": "same_xref_reused",
                "tier": 1,
                "panels": [panel.uid],
                "sources": [p.get("source", "")],
                "placements": placements,
                "figure_labels": labels,
                "spans_figures": len(labels) >= 2,
                "placement_transforms": transforms,
                "n_pairs": len(placements) * (len(placements) - 1) // 2,
                "sentence": sentence,
            })
        else:
            # Mixed placement is possible here (this branch is "fewer than 2
            # LABELED placements", not "none"), so the record counts and
            # carries the UNLABELED placements it is about, and notes the one
            # labeled placement separately rather than folding it into the
            # count -- "placed 3 times outside any figure" was false of a
            # stream placed twice outside and once inside Figure 2.
            unlabeled = [pl for pl in placements if not pl.get("figure_label")]
            sentence = (
                f"Embedded image {panel.uid} is placed {len(unlabeled)} "
                "time(s) outside any captioned figure region"
                + (f", plus {len(labeled)} placement inside {labels[0]}"
                   if labeled else "")
                + ". Watermarks, backgrounds and decorations live here; this "
                "is not counted as duplication evidence."
            )
            outside.append({
                "kind": "same_xref_outside_figures",
                "panel": panel.uid,
                "n_placements": len(unlabeled),
                "n_labeled_placements": len(labeled),
                "figure_labels": labels,
                "placements": unlabeled,
                "severity": INDETERMINATE,
                "sentence": sentence,
            })
    return groups, outside


# ---------------------------------------------------------------------------
# Tier 2: identical stream bytes across distinct panels
# ---------------------------------------------------------------------------


def _tier2_identical_stream(eligible: list[_PoolPanel],
                            excluded: list[dict]) -> list[dict]:
    """Groups of distinct panels whose ORIGINAL bytes are identical.

    THE PROVENANCE GATE ACTS HERE: a panel whose pixels we re-rendered
    (rendered_region / layout_region / scan_crop) never enters, however its
    hash falls, and the exclusion is recorded by name. Byte identity is a
    statement about the authors' files; a re-render is a statement about our
    renderer.
    """
    by_sha: dict[str, list[_PoolPanel]] = {}
    for panel in eligible:
        sha = panel.p.get("content_sha256")
        if not sha:
            continue
        if not panel.original_bytes:
            excluded.append({
                "panel": panel.uid,
                "scope": "byte_identity_tiers",
                "reason": "provenance_not_original_bytes",
                "detail": (
                    f"acquisition {panel.p.get('acquisition')!r} carries "
                    "re-rendered pixels, not the authors' original bytes; "
                    "byte-identity tiers refuse it (perceptual tiers may "
                    "still see it)"
                ),
            })
            continue
        by_sha.setdefault(sha, []).append(panel)

    groups = []
    for sha, members in sorted(by_sha.items()):
        if len({m.uid for m in members}) < 2:
            continue
        members = sorted(members, key=lambda m: m.uid)
        docs = sorted({m.doc for m in members})
        sentence = (
            f"{len(members)} separately embedded image streams are "
            f"byte-identical (sha256 {sha[:12]}...): "
            + ", ".join(m.uid for m in members)
            + (f", across {len(docs)} documents" if len(docs) > 1 else "")
            + " -- the same file was inserted more than once."
        )
        kind, evidence = "identical_stream", True
        # THE SAME TWO GATES TIER 1 ALREADY APPLIES, ported to distinct
        # xrefs of the same bytes. A reporting-summary icon or Nature
        # wordmark is often re-embedded per page rather than re-placed,
        # so it never reaches `same_xref_reused` and exploded as
        # identical_stream (MEASURED 2026-08-19: 122 groups on
        # `10.1016--j.xgen.2023.100316`, 63 on `10.1038--s41586-020-2681-2`).
        # Four or more copies is a repeated element; a tiny placement is
        # a legend or marker. Two copies of a photograph stay evidence.
        n_here = len(members)
        vis = [pl for m in members for pl in m.p.get("placements", [])
               if pl.get("visible", True)]
        max_side = max((max(pl.get("placed_w_pt") or 0.0,
                            pl.get("placed_h_pt") or 0.0)
                        for pl in vis), default=0.0)
        if n_here >= _MANY_PLACEMENTS:
            kind, evidence = "repeated_element", False
            sentence += (
                f" {n_here} copies of the same stream is a repeated "
                "element -- a marker, icon or template block -- not a "
                "data panel shown more than once, so it is reported as "
                "context rather than as duplication.")
        elif 0 < max_side <= _FURNITURE_MAX_PLACED_PT:
            kind, evidence = "chart_furniture", False
            sentence += (
                f" Each copy is placed at {max_side:.0f} pt across, the "
                "size of a legend, key or marker rather than of a data "
                "panel. Reported as context.")
        elif _document_role.reshow_only(members):
            kind, evidence = "supplement_reshow", False
            sentence += _supplement_reshow_sentence(members)
        groups.append({
            "kind": kind,
            "tier": 2,
            "duplication_evidence": evidence,
            "panels": [m.uid for m in members],
            "sources": [m.p.get("source", "") for m in members],
            "placements": {m.uid: m.p.get("placements", []) for m in members},
            "figure_labels": sorted(set().union(*(m.labels() for m in members))),
            "spans_figures": _spans_figures(members),
            "content_sha256": sha,
            "n_pairs": len(members) * (len(members) - 1) // 2,
            "sentence": sentence,
        })
    return groups


#: Montage siblings below this count cannot form the template-clique FP
#: (C(3,2)=3 pairs can still be three real between-letter duplications).
_CLIQUE_MIN_SIBLINGS = 4


def _sibling_sets(pool: list[_PoolPanel]) -> list[set[str]]:
    """Sets of crop-segment uids that share a parent montage stream."""
    # Keyed by DOCUMENT and parent: an article and its supplement both have
    # an `xref23`, and two parents that merely share an id are not one
    # montage (`figure_identity.parent_key` is document-scoped for the same
    # reason).
    by_parent: dict[tuple[str, str], set[str]] = {}
    for panel in pool:
        if not panel.crop_segment:
            continue
        parent = panel.p.get("parent_panel_id")
        if not parent:
            continue
        by_parent.setdefault((panel.doc, str(parent)), set()).add(panel.uid)
    return [s for s in by_parent.values() if len(s) >= _CLIQUE_MIN_SIBLINGS]


def _undirected_pairs(uids: list[str]) -> set[tuple[str, str]]:
    u = sorted(set(uids))
    return {(u[i], u[j]) for i in range(len(u)) for j in range(i + 1, len(u))}


#: Two documents of one paper that share this many streams at the SAME
#: object number with the SAME bytes are two builds of one PDF.
_REDELIVERY_MIN_SHARED = 3
#: Largest object-number shift between two builds that still aligns a
#: byte-identical stream (`_redelivery_alignment`).
_REDELIVERY_MAX_SHIFT = 5

_XREF_IN_UID = re.compile(r"xref(\d+)")


def _same_place(a: _PoolPanel, b: _PoolPanel) -> bool:
    """Do two panels of two documents name the same region of one figure:
    the same panel id, or one id a sub-panel of the other (`xref23-seg1`
    inside `xref23`)? Two different sub-panels of one figure do not."""
    ia, ib = a.uid.rsplit(":", 1)[-1], b.uid.rsplit(":", 1)[-1]
    return ia == ib or ia.startswith(ib + "-") or ib.startswith(ia + "-")


def _panel_xref(panel: _PoolPanel) -> Optional[int]:
    x = panel.p.get("xref")
    if x:
        return int(x)
    m = _XREF_IN_UID.search(panel.uid.rsplit(":", 1)[-1])
    return int(m.group(1)) if m else None


def _demote_document_redelivery(groups: list[dict],
                                pool: list[_PoolPanel],
                                signature_pool: Optional[list[_PoolPanel]] = None) -> dict:
    """A supplement that IS the article again is not a second use of its figures.

    Cell Press ships "article + supplement" as one PDF, and the fetcher files
    it beside the article as `supplementary_info_2.pdf`. The two files differ
    in bytes (the second has 19 more pages) so `_find_pdfs`'s byte-identical
    drop never sees them, and every figure of the article is then found
    byte-identical in "another document": MEASURED 2026-09-14 on
    `10.1016--j.cell.2015.11.060`, 7 of the article's 9 streams sit in the
    supplement file at the SAME xref with the SAME sha256 (Distiller kept
    the object numbering); 3 identical_stream and 3 near_duplicate groups
    fired between the copies, all 6 went to the AI screen, and the screen
    called the pair "pixel-identical copies of the same Figure 3 ... in two
    PDFs of the same Cell article" -- eleven model calls to learn what the
    object numbers already said.

    The signature is the OBJECT NUMBER: a figure genuinely reused between an
    article and a separate supplement carries whatever xref each build
    assigned it, and two builds agreeing on >= `_REDELIVERY_MIN_SHARED`
    (xref, sha256) pairs are one PDF delivered twice. A group of ONE member
    per document, at one xref number and the same place in it (the same
    panel id, or a sub-panel inside its own parent in the other copy), is
    demoted to the `document_redelivery` context kind (evidence False, kept
    for the reader). Two different sub-panels of one figure (crops read their
    parent's xref) and a group with two members in one document stay
    evidence: that is a within-figure duplication (2026-12-02; before, every
    group at one xref was demoted). A group whose members carry DIFFERENT xrefs -- the article's
    Figure 2 found again as the supplement's Figure S4 -- stays evidence,
    because that is exactly the reuse a combined delivery would hide.

    The build signature reads `signature_pool` -- every harvested stream,
    skipped or not -- because eligibility is not identity. A figure the
    renderer clips is `visible_crops_only`: its stream leaves the pool and
    only its crops are compared, so a pool-only signature was computed from
    nothing. MEASURED 2026-09-26 on `10.1016--j.stemcr.2014.09.012`: the
    article and its "article plus supplement" mmc2 share 28 streams at the
    same xref with the same bytes, every one skipped (23 visible_crops_only),
    the gate saw 0 pairs, and 132 groups between the copies stood as evidence.
    """
    by_doc: dict[str, dict[int, str]] = {}
    for panel in (signature_pool if signature_pool is not None else pool):
        if panel.p.get("acquisition") != "embedded_stream":
            continue
        x, sha = _panel_xref(panel), panel.p.get("content_sha256")
        if x is not None and sha:
            by_doc.setdefault(panel.doc, {})[x] = sha
    pairs: dict[tuple[str, str], int] = {}
    docs = sorted(by_doc)
    for i, a in enumerate(docs):
        for b in docs[i + 1:]:
            shared = sum(1 for x, sha in by_doc[a].items() if by_doc[b].get(x) == sha)
            if shared >= _REDELIVERY_MIN_SHARED:
                pairs[(a, b)] = shared
    aligned = {k: _redelivery_alignment(by_doc[k[0]], by_doc[k[1]]) for k in pairs}
    n_demoted = n_aligned = 0
    if pairs:
        by_uid = {p.uid: p for p in pool}
        for g in groups:
            if g.get("duplication_evidence") is False:
                continue
            members = [by_uid.get(u) for u in (g.get("panels") or [])]
            if len(members) < 2 or any(m is None for m in members):
                continue
            gdocs = sorted({m.doc for m in members})
            if len(gdocs) != 2 or (gdocs[0], gdocs[1]) not in pairs:
                continue
            key = (gdocs[0], gdocs[1])
            xrefs = {_panel_xref(m) for m in members}
            if None in xrefs:
                continue
            if len(xrefs) == 1:
                # A crop has no xref of its own and reads its parent's, so
                # one object number is not yet one place. ONE member per
                # document, naming the same region (or a sub-panel inside
                # its own parent in the other copy). Two members in one
                # document -- `seg1` and `seg3`, joined into one component --
                # are a within-figure duplication and stay evidence.
                ma = [m for m in members if m.doc == gdocs[0]]
                mb = [m for m in members if m.doc == gdocs[1]]
                if len(ma) != 1 or len(mb) != 1 or not _same_place(ma[0], mb[0]):
                    continue
                how = (f" Both members are object xref{next(iter(xrefs))} of two "
                       f"builds of ONE PDF ({gdocs[0]} and {gdocs[1]} share "
                       f"{pairs[key]} streams at identical object "
                       "numbers with identical bytes)")
            else:
                # The builds renumbered their objects. A member pair counts
                # only when it is ONE stream per document, byte-identical,
                # and sits on the order-preserving alignment of the two
                # builds' shared streams -- the same picture at the same
                # place in the same sequence. Two members in one document,
                # or a match out of sequence (the article's Figure 2 found
                # again as Figure S4), stays evidence.
                shas = {m.p.get("content_sha256") for m in members}
                xa = [_panel_xref(m) for m in members if m.doc == gdocs[0]]
                xb = [_panel_xref(m) for m in members if m.doc == gdocs[1]]
                # A crop carries an EMPTY content_sha256 (no stream bytes of
                # its own), so "one sha" must be a real one: two crops of
                # aligned parents may be different regions, i.e. a
                # within-figure duplication seen across the copies.
                if (len(shas) != 1 or not next(iter(shas)) or len(set(xa)) != 1
                        or len(set(xb)) != 1 or (xa[0], xb[0]) not in aligned[key]):
                    continue
                how = (f" The members are xref{xa[0]} and xref{xb[0]} of two "
                       f"builds of ONE PDF ({gdocs[0]} and {gdocs[1]} share "
                       f"{pairs[key]} streams at identical object numbers with "
                       "identical bytes, and this pair lies on the "
                       "order-preserving alignment of their "
                       f"{len(aligned[key])} shared streams)")
                n_aligned += 1
            g["duplication_evidence"] = False
            g["kind_before_redelivery_gate"] = g.get("kind")
            g["kind"] = "document_redelivery"
            g["sentence"] = (
                (g.get("sentence") or "") + how
                + ": the supplement file is the "
                "article delivered again, not a second use of the figure. "
                "Reported for context; NOT duplication evidence."
            )
            n_demoted += 1
    return {
        "min_shared": _REDELIVERY_MIN_SHARED,
        "pairs": [{"documents": list(k), "shared_streams": v,
                   "aligned_streams": len(aligned[k])} for k, v in sorted(pairs.items())],
        "n_demoted": n_demoted,
        "n_demoted_by_alignment": n_aligned,
    }


#: A PMC Open Access bucket object that is the ARTICLE's own figure, inline
#: graphic or table rendition (`-g001`, `-i001`, `fig1`, `img1`, `table1`,
#: `276i1`), not an author supplement (`-s001`).
_PMC_RENDITION_STEM = re.compile(
    r"(?<![a-z])(?:g|i|f|fig|figure|img|t|tab|table)\d{1,4}$", re.IGNORECASE)
#: Whole-frame agreement a rendition match must show (both frames).
_RENDITION_MIN_MATCHED_FRAC = 0.6
_RENDITION_MAX_TRANSLATION_FRAC = 0.05
_RENDITION_MAX_ROTATION_DEG = 2.0


def _supplement_manifest(paper_dir: Optional[Path]) -> dict[str, dict]:
    """`filename -> files[] record` from the fetcher's supplementary_info.json."""
    if paper_dir is None:
        return {}
    out: dict[str, dict] = {}
    for path in sorted(Path(paper_dir).glob("*_supplementary_info.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for rec in data.get("files") or []:
            if isinstance(rec, dict) and rec.get("filename"):
                out[str(rec["filename"])] = rec
    return out


#: "Figure 5.A T-LKB1.jpg", "supplementary_Figure_S1.tif", sheet "Figure S2":
#: the figure a supplement file or spreadsheet sheet names, `S` for a
#: supplementary one. Panel letters are ignored.
_FIGURE_NAME = re.compile(
    r"(?<![a-z])(supp(?:l(?:ementa(?:ry|l))?)?\.?[\s._-]*)?"
    r"fig(?:ure)?s?\.?[\s._-]*(s?)(\d{1,3})(?!\d)", re.IGNORECASE)


def _named_figure(text: str) -> Optional[str]:
    m = _FIGURE_NAME.search(text or "")
    if not m:
        return None
    return ("S" if (m.group(1) or m.group(2)) else "") + str(int(m.group(3)))


def _xlsx_member_sheets(path: Path) -> dict[str, str]:
    """`xl/media` member name -> name of the sheet whose drawing places it.

    Read from the workbook's own relationships, never guessed; a member
    placed on two sheets maps to neither (it is that file's own reuse). An
    unreadable workbook gives {} -- the figure is then unread, not agreed.
    """
    import html
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())

            def rels(part: str) -> dict[str, str]:
                folder, base = part.rsplit("/", 1)
                rp = f"{folder}/_rels/{base}.rels"
                if rp not in names:
                    return {}
                text = z.read(rp).decode("utf-8", "replace")
                out = {}
                for tag in re.findall(r"<Relationship\b[^>]*>", text):
                    i = re.search(r'\bId="([^"]+)"', tag)
                    t = re.search(r'\bTarget="([^"]+)"', tag)
                    if i and t:
                        target = t.group(1)
                        out[i.group(1)] = (target.lstrip("/") if target.startswith("/")
                                           else str(Path(folder, target)).replace("\\", "/"))
                return out

            def norm(p: str) -> str:
                parts: list[str] = []
                for seg in p.split("/"):
                    if seg == "..":
                        if parts:
                            parts.pop()
                    elif seg and seg != ".":
                        parts.append(seg)
                return "/".join(parts)

            wb = z.read("xl/workbook.xml").decode("utf-8", "replace")
            wb_rels = rels("xl/workbook.xml")
            placed: dict[str, set[str]] = {}
            for tag in re.findall(r"<sheet\b[^>]*>", wb):
                name = re.search(r'\bname="([^"]+)"', tag)
                rid = re.search(r'\br:id="([^"]+)"', tag)
                if not name or not rid or rid.group(1) not in wb_rels:
                    continue
                sheet = norm(wb_rels[rid.group(1)])
                for drawing in rels(sheet).values():
                    drawing = norm(drawing)
                    if "/drawings/" not in drawing or drawing not in names:
                        continue
                    for media in rels(drawing).values():
                        media = norm(media)
                        if media.startswith("xl/media/"):
                            placed.setdefault(media[len("xl/media/"):], set()).add(
                                html.unescape(name.group(1)))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return {}
    return {m: next(iter(s)) for m, s in placed.items() if len(s) == 1}


def _demote_supplement_redelivery(groups: list[dict], pool: list[_PoolPanel],
                                  paper_dir: Optional[Path],
                                  main_doc: Optional[str]) -> dict:
    """Three delivery artefacts, read from the FETCHER's own manifest.

    All demote to `document_redelivery` (evidence False, kept for the
    reader); none touches a match inside one file or container, nor any
    cross-paper comparison.

    1. `same_file_two_archives`: an identical_stream whose members are loose
       files extracted from DIFFERENT archives, all carrying one original
       file name, where every pair of those archives shares at least
       `_REDELIVERY_MIN_SHARED` (name, sha256) members. MEASURED 2026-11-07
       on `10.1186--s13041-025-01255-1`: MOESM1 and MOESM3 each hold
       `CREB-1(G1).jpg`, `GAPDH(G1).jpg`, `PGC1a(G1).jpg` (two of each); all
       six byte-identical cross-archive copies fired, reviewer: false
       positive. One file name under two archives with the same bytes is one
       file shipped twice.
    2. `pmc_article_rendition`: a two-member match between a main-document
       panel and a file the `pmc_s3` provider fetched whose name is a PMC
       article rendition (`_PMC_RENDITION_STEM`), agreeing WHOLE-FRAME
       (byte or perceptual identity, or a transformed match covering >= 0.6
       of both frames at <= 0.05 translation, no rotation or flip). That
       file is PMC's copy of the article's own picture, not a supplement.
       MEASURED: `ns-2448552-276i1.jpg` (an author photo) and
       `ijms-25-11363-i001.jpg` (a molecule) were both filed as supplements
       and matched their main-PDF originals; reviewer: false positive.
    3. `loose_file_container_copy`: a two-member group pairing a LOOSE
       supplement file with a picture embedded in ANOTHER supplement file of
       this paper (an `.xlsx`/`.docx`/`.pptx`/`.zip` member), agreeing
       whole-frame as in 2, and ONE-TO-ONE: no other standing group pairs
       that loose file with another member of that container, or that member
       with another loose file. When both name a figure (the loose file's
       name; an `.xlsx` member's sheet) the figures must agree. MEASURED
       2026-12-03 on `10.3389--fphar.2022.870699`: each raw blot was
       deposited as `Figure 5.A T-LKB1.jpg` AND pasted, downscaled, into
       `Original data.xlsx` on sheet "Figure 5"; 19 such pairs fired
       (IMGDUP-2..20, pHash distance 0-4). A picture the container holds
       twice, a loose file matching two members, or a figure mismatch stays
       evidence: that is reuse, or a label to check.
    """
    manifest = _supplement_manifest(paper_dir)
    out = {"n_same_file_two_archives": 0, "n_pmc_article_rendition": 0,
           "n_loose_file_container_copy": 0}
    if not manifest:
        return out
    by_uid = {p.uid: p for p in pool}

    def record(panel: _PoolPanel) -> Optional[dict]:
        if panel.p.get("acquisition") != SUPPLEMENT_MEDIA:
            return None
        pid = str(panel.p.get("panel_id") or "")
        name = pid[len("media:"):] if pid.startswith("media:") else ""
        if not name or "/" in name:      # a container member, not a loose file
            return None
        return manifest.get(name)

    # Archive pairs that are one deposit shipped twice.
    by_container: dict[str, set[tuple[str, str]]] = {}
    for rec in manifest.values():
        if rec.get("extracted_from") and rec.get("original_name") and rec.get("sha256"):
            by_container.setdefault(rec["extracted_from"], set()).add(
                (rec["original_name"], rec["sha256"]))
    twin = {frozenset((a, b)) for a in by_container for b in by_container
            if a < b and len(by_container[a] & by_container[b]) >= _REDELIVERY_MIN_SHARED}

    def demote(g: dict, reason: str, why: str) -> None:
        g["duplication_evidence"] = False
        g["kind_before_redelivery_gate"] = g.get("kind")
        g["kind"] = "document_redelivery"
        g["redelivery_reason"] = reason
        g["sentence"] = ((g.get("sentence") or "") + " " + why
                         + " Reported for context; NOT duplication evidence.")
        out[f"n_{reason}"] += 1

    for g in groups:
        if g.get("duplication_evidence") is False:
            continue
        members = [by_uid.get(u) for u in (g.get("panels") or [])]
        if len(members) < 2 or any(m is None for m in members):
            continue
        recs = [record(m) for m in members]
        if g.get("kind") == "identical_stream" and twin and all(recs):
            names = {r.get("original_name") for r in recs}
            boxes = [r.get("extracted_from") for r in recs]
            if (len(names) == 1 and None not in names and all(boxes)
                    and len(set(boxes)) == len(boxes)
                    and all(frozenset((a, b)) in twin
                            for i, a in enumerate(boxes) for b in boxes[i + 1:])):
                demote(g, "same_file_two_archives",
                       f"Every copy is the file {next(iter(names))!r} extracted from a "
                       "different supplement archive, and those archives share "
                       f">= {_REDELIVERY_MIN_SHARED} identically named byte-identical "
                       "files: one deposit shipped twice, not a second use.")
                continue
        if len(members) != 2 or main_doc is None:
            continue
        mains = [m for m in members if m.doc == main_doc]
        rends = [(m, r) for m, r in zip(members, recs)
                 if r and r.get("provider") == "pmc_s3"
                 and _PMC_RENDITION_STEM.search(Path(str(r.get("original_name") or "")).stem)]
        if len(mains) != 1 or len(rends) != 1:
            continue
        if not _whole_frame(g):
            continue
        demote(g, "pmc_article_rendition",
               f"{rends[0][1].get('original_name')!r} was fetched from the PMC "
               "Open Access bucket and is PMC's rendition of the article's own "
               f"image, matching {mains[0].uid} whole-frame: the same picture "
               "delivered twice, not a supplement reusing it.")
    _demote_container_copies(groups, by_uid, manifest, Path(paper_dir), demote, out)
    return out


def _whole_frame(g: dict) -> bool:
    """Byte or perceptual identity, or a transformed match spanning both frames."""
    kind = g.get("kind")
    if kind != "transformed_match":
        return kind in {"identical_stream", "near_duplicate_phash"}
    ms = g.get("match_stats") or {}
    try:
        return (min(float(ms["matched_frac"]), float(ms["matched_frac_a"]))
                >= _RENDITION_MIN_MATCHED_FRAC
                and float(ms["translation_frac"]) <= _RENDITION_MAX_TRANSLATION_FRAC
                and abs(float(ms.get("rotation_deg") or 0.0)) <= _RENDITION_MAX_ROTATION_DEG
                and not ms.get("flip"))
    except (KeyError, TypeError, ValueError):
        return False


def _demote_container_copies(groups: list[dict], by_uid: dict[str, _PoolPanel],
                             manifest: dict[str, dict], paper_dir: Path,
                             demote, out: dict) -> None:
    """Rule 3 of `_demote_supplement_redelivery` (see there)."""
    def media_name(panel: Optional[_PoolPanel]) -> str:
        if panel is None or panel.p.get("acquisition") != SUPPLEMENT_MEDIA:
            return ""
        pid = str(panel.p.get("panel_id") or "")
        return pid[len("media:"):] if pid.startswith("media:") else ""

    def side(panel: Optional[_PoolPanel]):
        """("loose", filename) | ("member", (container, member)) | None."""
        name = media_name(panel)
        if not name:
            return None
        if "/" not in name:
            return ("loose", name) if name in manifest else None
        container, member = name.split("/", 1)
        return ("member", (container, member)) if container in manifest and member else None

    pairs: list[tuple[dict, str, tuple[str, str]]] = []
    links: dict[Any, set] = {}
    for g in groups:
        if g.get("duplication_evidence") is False:
            continue
        uids = g.get("panels") or []
        if len(uids) != 2:
            continue
        sides = [side(by_uid.get(u)) for u in uids]
        if None in sides or sorted(s[0] for s in sides) != ["loose", "member"]:
            continue
        loose = next(s[1] for s in sides if s[0] == "loose")
        member = next(s[1] for s in sides if s[0] == "member")
        if loose == member[0]:
            continue
        pairs.append((g, loose, member))
        links.setdefault((loose, member[0]), set()).add(member)
        links.setdefault(member, set()).add(loose)
    if not pairs:
        return

    from .panels import _SUPPLEMENT_SUBDIRS
    sheets: dict[str, dict[str, str]] = {}

    def sheet_of(container: str, member: str) -> Optional[str]:
        if not container.lower().endswith(".xlsx"):
            return None
        if container not in sheets:
            sheets[container] = {}
            for root in (paper_dir, *(paper_dir / d for d in _SUPPLEMENT_SUBDIRS)):
                if (root / container).is_file():
                    sheets[container] = _xlsx_member_sheets(root / container)
                    break
        return sheets[container].get(member.rsplit("/", 1)[-1])

    def loose_figure(filename: str) -> Optional[str]:
        rec = manifest.get(filename) or {}
        original = str(rec.get("original_name") or "")
        if not original:
            original = re.sub(r"^.*?_supplementary_info_\d+_", "", filename)
        return _named_figure(original)

    refused: dict[str, int] = {}
    for g, loose, member in pairs:
        if not _whole_frame(g):
            continue
        if len(links[(loose, member[0])]) != 1 or len(links[member]) != 1:
            refused["not_one_to_one"] = refused.get("not_one_to_one", 0) + 1
            continue
        sheet = sheet_of(*member)
        fig_loose, fig_member = loose_figure(loose), _named_figure(sheet or "")
        if fig_loose and fig_member and fig_loose != fig_member:
            refused["figure_mismatch"] = refused.get("figure_mismatch", 0) + 1
            g["container_copy_figure_mismatch"] = {
                "loose": loose, "loose_figure": fig_loose,
                "container": member[0], "member": member[1],
                "sheet": sheet, "sheet_figure": fig_member}
            continue
        where = f" on sheet {sheet!r}" if sheet else ""
        original = (manifest.get(loose) or {}).get("original_name") or loose
        g["container_copy"] = {"loose": loose, "container": member[0],
                               "member": member[1], "sheet": sheet}
        demote(g, "loose_file_container_copy",
               f"The supplement file {original!r} is the same picture as "
               f"{member[1]!r} inside the supplement file {member[0]!r}{where}, "
               "whole-frame and one-to-one: the authors deposited it twice, "
               "not a second use.")
    if refused:
        out["loose_file_container_copy_refused"] = refused


_JATS_FIG = re.compile(r"<fig\b[^>]*>(.*?)</fig>", re.S)
_JATS_LABEL = re.compile(r"<label>\s*(.*?)\s*</label>", re.S)
_JATS_HREF = re.compile(r"<graphic\b[^>]*?href=\"([^\"]+)\"")


def _annotate_jats_href_reuse(groups: list[dict], pool: list[_PoolPanel],
                              paper_dir: Optional[Path]) -> int:
    """Name a `same_xref_reused` that the publisher's JATS XML itself made.

    A `*_from_xml.pdf` is OUR rendering of the JATS full text. When the XML
    gives two `<fig>` elements the same `<graphic xlink:href>`, the PDF places
    one stream twice and the group is real as a statement about the XML. It
    may be the article's own reuse or the publisher's packaging slip, which
    only the publisher's PDF can decide. The group therefore STAYS EVIDENCE.
    It gains `jats_shared_href` and a sentence saying where to look.
    MEASURED 2026-11-07: pmid_20108748's XML points F13 and F14 at
    `JMedLife-02-350-g0013.jpg`, and the reviewer marked the group a false
    positive.
    """
    if paper_dir is None:
        return 0
    by_uid = {p.uid: p for p in pool}
    hits = [g for g in groups if g.get("kind") == "same_xref_reused"
            and any(by_uid.get(u) is not None and str(by_uid[u].doc).endswith("_from_xml.pdf")
                    for u in g.get("panels") or [])]
    if not hits:
        return 0
    href_labels: dict[str, set[str]] = {}
    for xml in sorted(Path(paper_dir).glob("*.xml")):
        try:
            text = xml.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for fig in _JATS_FIG.finditer(text):
            label = _JATS_LABEL.search(fig.group(1))
            for href in _JATS_HREF.findall(fig.group(1)):
                href_labels.setdefault(href, set()).add(
                    re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", label.group(1))).strip(" .")
                    if label else "")
    shared = {h: sorted(x for x in ls if x) for h, ls in href_labels.items() if len(ls) >= 2}
    def number(label: str) -> str:
        # "Fig 14", "Figure 14." and "FIGURE 14" are one figure.
        m = re.search(r"(S?\d+[A-Za-z]?)\W*$", label.strip(), re.IGNORECASE)
        return m.group(1).upper() if m else label

    n = 0
    for g in hits:
        labels = {number(str(x)) for x in g.get("figure_labels") or []}
        for href, ls in shared.items():
            if len(labels) >= 2 and labels <= {number(x) for x in ls}:
                g["jats_shared_href"] = href
                g["sentence"] = ((g.get("sentence") or "")
                                 + f" This PDF was rendered from the publisher's JATS XML, "
                                 f"which points {' and '.join(ls)} at the one file "
                                 f"{href!r}: either the article reuses the image or the "
                                 "XML was packaged wrongly. Check the publisher's PDF.")
                n += 1
                break
    return n


def _redelivery_alignment(a: dict[int, str], b: dict[int, str]) -> set[tuple[int, int]]:
    """(xref_a, xref_b) pairs on the order-preserving alignment of two builds.

    Candidates are streams whose bytes occur EXACTLY ONCE in each document (a
    sha repeated inside one build is that build's own reuse, never aligned).
    The alignment is the longest chain increasing in both object numbers.
    MEASURED 2026-11-07 on `10.1177--23969873211042192`: the Sage SI files
    sj-pdf-1 and sj-pdf-4 share 8 streams at the same xref and 9 more shifted
    by 1-3 objects, every one in sequence; all 9 shifted copies were marked
    false positive by the reviewer.
    """
    def unique(d: dict[int, str]) -> dict[str, int]:
        seen: dict[str, list[int]] = {}
        for x, sha in d.items():
            seen.setdefault(sha, []).append(x)
        return {sha: xs[0] for sha, xs in seen.items() if len(xs) == 1}
    ua, ub = unique(a), unique(b)
    # Renumbering between builds moves an object by a few numbers (at most 3
    # on the Sage pair). A figure re-placed elsewhere in a combined
    # "article + supplement" file lands hundreds of objects away, and that
    # is the reuse this gate must never hide, even when it falls in sequence.
    cand = sorted((ua[s], ub[s]) for s in ua.keys() & ub.keys()
                  if abs(ua[s] - ub[s]) <= _REDELIVERY_MAX_SHIFT)
    # Longest strictly increasing subsequence in xref_b (patience sorting).
    tails: list[int] = []
    tail_idx: list[int] = []
    prev = [-1] * len(cand)
    for i, (_, xb) in enumerate(cand):
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < xb:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(xb)
            tail_idx.append(i)
        else:
            tails[lo] = xb
            tail_idx[lo] = i
        prev[i] = tail_idx[lo - 1] if lo else -1
    chain: set[tuple[int, int]] = set()
    i = tail_idx[-1] if tail_idx else -1
    while i >= 0:
        chain.add(cand[i])
        i = prev[i]
    return chain


def _demote_complete_sibling_cliques(groups: list[dict],
                                     pool: list[_PoolPanel]) -> int:
    """A complete match-clique among montage siblings is a shared template.

    MEASURED: `10.1017--cts.2025.10159` produced 66 groups = C(12,2) with
    segment_montages on -- every pair of 12 sub-panels. That is the plot
    template, not 66 duplications. Real between-letter reuse (two condition
    panels of one figure overlapping) is a sparse pair, not a complete
    clique, and is left standing.
    """
    n_demoted = 0
    for kids in _sibling_sets(pool):
        n = len(kids)
        possible = n * (n - 1) // 2
        matched: set[tuple[str, str]] = set()
        involved: list[dict] = []
        for g in groups:
            if g.get("duplication_evidence") is False:
                continue
            pans = list(g.get("panels") or [])
            if not pans or not set(pans).issubset(kids):
                continue
            if len([u for u in pans if u in kids]) < 2:
                continue
            involved.append(g)
            matched |= _undirected_pairs([u for u in pans if u in kids])
        if len(matched) < possible:
            continue
        for g in involved:
            g["duplication_evidence"] = False
            g["kind_before_clique_gate"] = g.get("kind")
            g["kind"] = "shared_plot_template"
            g["sentence"] = (
                (g.get("sentence") or "")
                + f" Complete match-clique of {n} montage siblings "
                f"({possible} pairs); a shared plot template, not "
                f"{possible} duplications. Reported for context; NOT "
                "duplication evidence."
            )
            n_demoted += 1
    return n_demoted


#: Share of a whole figure's matched box that must lie inside ONE of its
#: sub-panels for the match to be "that sub-panel's match, seen from the
#: whole figure" (`_demote_parent_restatements`).
_RESTATEMENT_MIN_INSIDE = 0.8


def _child_holding(parent: _PoolPanel, box, panel_px, children: list[_PoolPanel]
                   ) -> Optional[_PoolPanel]:
    """The one crop of `parent` that holds `box` (detector pixels of the parent
    as compared, x0 y0 x1 y1), or None. `panel_px` is the compared size; a
    crop box is parent-stream rows/columns."""
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
        pw, ph = (float(v) for v in panel_px)
        sx = float(parent.p.get("width") or pw) / pw
        sy = float(parent.p.get("height") or ph) / ph
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    x0, x1, y0, y1 = x0 * sx, x1 * sx, y0 * sy, y1 * sy
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area <= 0:
        return None
    holders = []
    for child in children:
        cb = child.p.get("crop_box")
        if not cb or len(cb) != 4:
            continue
        r0, c0, r1, c1 = (float(v) for v in cb)
        inter = max(0.0, min(x1, c1) - max(x0, c0)) * max(0.0, min(y1, r1) - max(y0, r0))
        if inter / area >= _RESTATEMENT_MIN_INSIDE:
            holders.append(child)
    return holders[0] if len(holders) == 1 else None


def _demote_parent_restatements(groups: list[dict], pool: list[_PoolPanel]) -> int:
    """A whole-figure match that one sub-panel pair already reports.

    MEASURED 2026-11-08 (`10.3390--microorganisms12020272`, Dan): Figure 1
    panel A and Figure 2 panel A are one micrograph, and the keypoint tier
    filed it four times -- whole figure x whole figure, whole x panel A,
    panel A x whole, panel A x panel A -- because only a parent against its
    OWN crop is refused (`_is_parent_child`); the clone tier already searches
    leaves only. Each side of a pair-level group that is a segmented parent
    is replaced by the one crop holding >= `_RESTATEMENT_MIN_INSIDE` of its
    matched box; when a standing group pairs exactly those two leaves, the
    whole-figure group says nothing that one does not, and becomes context
    (`parent_level_restatement`). A whole-figure match spanning several
    sub-panels (a figure reused entire) is NOT held by one crop and stays
    evidence, as does any group whose leaf pair was not itself found.
    """
    by_uid = {p.uid: p for p in pool}   # the caller's pools overlap
    children: dict[tuple[str, str], list[_PoolPanel]] = {}
    for panel in by_uid.values():
        pid = panel.p.get("parent_panel_id")
        if panel.crop_segment and pid:
            children.setdefault((panel.doc, str(pid)), []).append(panel)
    if not children:
        return 0
    standing = {}
    for g in groups:
        pans = g.get("panels") or []
        if g.get("duplication_evidence") is not False and len(pans) == 2:
            standing.setdefault(frozenset(pans), g)
    n = 0
    for g in groups:
        pans = g.get("panels") or []
        ms = g.get("match_stats") or {}
        if (g.get("duplication_evidence") is False or len(pans) != 2
                or g.get("kind") == "intra_panel_clone"):
            continue
        leaves, moved = [], False
        for uid, box, px in ((pans[0], ms.get("inlier_box_a"), ms.get("panel_px_a")),
                             (pans[1], ms.get("inlier_box_b"), ms.get("panel_px_b"))):
            panel = by_uid.get(uid)
            kids = (children.get((panel.doc, str(panel.p.get("panel_id"))))
                    if panel is not None else None)
            if not kids:
                leaves.append(uid)
                continue
            if box is None or px is None or ms.get("flip") and uid == pans[1]:
                # Under `flip` B's box is in the mirrored frame; do not guess.
                leaves = None
                break
            child = _child_holding(panel, box, px, kids)
            if child is None:
                leaves = None
                break
            leaves.append(child.uid)
            moved = True
        if not leaves or not moved:
            continue
        leaf_group = standing.get(frozenset(leaves))
        if leaf_group is None or leaf_group is g:
            continue
        g["duplication_evidence"] = False
        g["kind_before_restatement"] = g.get("kind")
        g["kind"] = "parent_level_restatement"
        g["restated_by"] = list(leaf_group["panels"])
        g["sentence"] = (
            (g.get("sentence") or "")
            + f" The match lies inside one sub-panel on each side, and that "
            f"sub-panel pair ({leaves[0]} x {leaves[1]}) is reported on its "
            "own; this whole-figure view of it is context, NOT a second "
            "duplication.")
        n += 1
    return n


# ---------------------------------------------------------------------------
# Tier 3: perceptual near-duplicates
# ---------------------------------------------------------------------------


def _learned_siblings(a: _PoolPanel, b: _PoolPanel) -> bool:
    """Two LEARNED crops of one parent.

    MEASURED 2026-09-11 (203-paper Masliah subset): with the learned
    splitter, 47 of 53 pHash groups were two crops of the SAME parent, 39 of
    them Microscopy pairs, and the tier's fire rate went 3.1% -> 17.8%. A
    learned box is tight -- no frame, label or scale bar -- so two adjacent
    micrographs of one tissue at one magnification hash within the Hamming
    threshold on texture alone, where a gutter crop's chrome told them
    apart. Skipping them cost 3 of 14 paper-level PubPeer hits (B2, same
    day), so under the recall-first policy they are kept and TAGGED.
    """
    if not (a.crop_segment and b.crop_segment):
        return False
    if a.p.get("segmenter") != LEARNED or b.p.get("segmenter") != LEARNED:
        return False
    from .figure_identity import same_parent
    return same_parent(a.doc, a.p, b.doc, b.p)


def _near_phash_pairs(candidates: list[_PoolPanel]):
    """(i, j, distance) for the pairs `_tier3_phash` must examine, in the
    order `combinations(range(n), 2)` visits them.

    Only pairs within `_PHASH_MAX_HAMMING` can do anything in that loop --
    every other pair reaches a `continue` with no side effect -- so the
    distances are taken for all pairs at once (numpy popcount over the
    64-bit hashes, one row at a time) and only the near pairs are yielded,
    with their distance. Hashes that are not 16-hex-digit strings fall back
    to yielding every pair with distance None, which the loop computes with
    `hamming64` exactly as before (including its errors)."""
    n = len(candidates)
    codes = []
    for c in candidates:
        h = c.p.get("phash")
        try:
            if not isinstance(h, str) or len(h) > 16:
                raise ValueError(h)
            value = int(h, 16)
            if not 0 <= value < 2 ** 64:
                raise ValueError(h)
            codes.append(value)
        except (TypeError, ValueError):
            codes = None
            break
    if codes is None or not hasattr(np, "bitwise_count"):
        for i, j in combinations(range(n), 2):
            yield i, j, None
        return
    v = np.array(codes, dtype=np.uint64)
    for i in range(n - 1):
        dist = np.bitwise_count(v[i] ^ v[i + 1:])
        for k in np.flatnonzero(dist <= _PHASH_MAX_HAMMING):
            yield i, i + 1 + int(k), int(dist[k])


def _tier3_phash(candidates: list[_PoolPanel],
                 caveats: list[str] | None = None) -> list[dict]:
    """Connected components of panels within Hamming distance 4.

    Pairs sharing a NON-EMPTY sha256 are skipped -- byte identity already
    owns them (tier 2, or the same deduped stream seen from two documents).
    The emptiness test is load-bearing: a `crop_segment` record carries
    `content_sha256 == ""` by contract, so a bare equality check read every
    pair of crops as "the same bytes" and skipped the whole tier for them.
    Groups made only of learned sibling crops are TAGGED `sibling_phash`
    (`_learned_siblings`) and counted in a caveat, never withheld.
    """
    n = len(candidates)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pair_h: dict[tuple[int, int], int] = {}
    # Hash-near pairs whose pixels did not agree (r under the support floor):
    # left to the transformed tier, which still compares them -- counted so
    # the drop is a stated fact rather than a silence.
    n_pixel_refused = 0
    for i, j, d in _near_phash_pairs(candidates):
        a, b = candidates[i], candidates[j]
        sa, sb = a.p.get("content_sha256"), b.p.get("content_sha256")
        # Tier 2 owns a byte-identical pair ONLY when tier 2 can see it. Two
        # PMC renders (or any non-original-bytes channel) with the same
        # bytes were skipped here as "tier 2's" and refused there as "not
        # the authors' bytes" -- compared by nobody, which is the exact case
        # of an author re-uploading one file under two figures. Found by
        # the first test of the pmc_render channel (2026-09-02).
        if sa and sa == sb and a.original_bytes and b.original_bytes:
            continue
        if _crop_of_its_own_parent(a, b) or _render_contains_placement(a, b) \
                or _overlapping_siblings(a, b) or _alternate_rendition_pair(a, b):
            continue
        if d is None:
            d = hamming64(a.p["phash"], b.p["phash"])
        if d <= _PHASH_MAX_HAMMING:
            from .prepared_images import perceptual_support
            support = perceptual_support(a, b)
            if not support['accepted']:
                if support['status'] == 'incomplete' and caveats is not None:
                    caveats.append(f"perceptual text exclusion incomplete: {a.uid}, {b.uid}: {support['reason']}")
                elif support['status'] == 'measured':
                    n_pixel_refused += 1
                continue
            pair_h[(i, j)] = d
            parent[find(i)] = find(j)

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)

    groups = []
    n_learned_siblings = 0
    for members in comps.values():
        if len(members) < 2:
            continue
        panels = sorted((candidates[i] for i in members), key=lambda m: m.uid)
        hams = [d for (i, j), d in pair_h.items()
                if i in members and j in members]
        max_h = max(hams) if hams else 0
        sentence = (
            "Panels "
            + " and ".join(m.uid for m in panels)
            + f" are perceptually near-identical (perceptual-hash distance "
            f"<= {max_h} of 64) -- consistent with one image re-encoded, "
            "resaved or rescaled. This is probabilistic evidence, not byte "
            "identity."
        )
        # TAGGED, not suppressed (Dan, 2026-09-11: bias to recall; a
        # look-alike is cheap to skim in the workbench). Two tight learned
        # crops of adjacent micrographs hash alike on texture alone -- 47 of
        # 53 such groups on the Masliah subset -- so the reviewer is told
        # which groups are that, and the skip that cost 3 of 14 paper-level
        # hits is gone.
        sibling = all(_learned_siblings(x, y) for x, y in combinations(panels, 2))
        if sibling:
            n_learned_siblings += 1
            sentence += (" All members are learned crops of ONE parent figure: "
                         "adjacent sub-panels of one montage hash alike on "
                         "texture alone, so this needs a look, not a verdict.")
        # A grey channel and its merge hash alike too -- pHash is computed
        # on luminance. For a PAIR the same measurement as tier 4, at
        # identity (no recorded fit here); a larger component is not a pair
        # and is left as it is.
        kind, evidence = "near_duplicate_phash", None
        overlay = None
        reshow = None
        unmix = None
        if len(panels) == 2:
            from .prepared_images import eligibility
            channel_eligibility = [eligibility(p, 'channels') for p in panels]
            if any(e.mode == 'enforce' and e.reason for e in channel_eligibility):
                overlay = dict(status='incomplete', reason='required_text_eligibility_unavailable')
            else:
                from .prepared_images import retain_aligned_usage
                overlay = _channel_overlay.measure(panels[0].color(), panels[1].color(), None,
                    valid_a=channel_eligibility[0].valid(), valid_b=channel_eligibility[1].valid(),
                    audit=lambda valid,error: retain_aligned_usage(panels[0],panels[1],
                        'channels',valid,stage='channel_overlay',error=error))
            if overlay.get("status") != "incomplete":
                reshow = _channel_overlay.measure_reshow(
                    panels[0].color(), panels[1].color(), None,
                    valid_a=channel_eligibility[0].valid(), valid_b=channel_eligibility[1].valid())
            else:
                reshow = dict(status='incomplete', reshow=None,
                              reason='required_text_eligibility_unavailable')
            if overlay.get("status") != "incomplete":
                unmix = _channel_overlay.measure_unmix(
                    panels[0].color(), panels[1].color(), None,
                    valid_a=channel_eligibility[0].valid(), valid_b=channel_eligibility[1].valid())
            else:
                unmix = dict(status='incomplete', unmix=None,
                             reason='required_text_eligibility_unavailable')
            # Tier 3 compares at identity: a near-duplicate hash at identity
            # is already the same framing, so registration is given.
            single = _is_channel_overlay({"channel_overlay": overlay}, registered=True)
            subset = _is_channel_reshow({"channel_reshow": reshow}, registered=True)
            colour = _is_channel_unmix({"channel_unmix": unmix}, registered=True)
            if (single or subset or colour) and _same_parent_figure(panels[0], panels[1]):
                kind, evidence = "channel_overlay_reshow", False
                sentence += (" " + (_channel_overlay.describe(overlay) if single
                                    else _describe_reshow(reshow) if subset
                                    else _channel_overlay.describe_unmix(unmix))
                             + " A channel shown beside its own overlay is the "
                             "figure's design, not a reused result. Reported "
                             "for context; NOT duplication evidence.")
        if kind == "near_duplicate_phash" and _document_role.reshow_only(panels):
            kind, evidence = "supplement_reshow", False
            sentence += _supplement_reshow_sentence(panels)
        groups.append({
            "kind": kind,
            "duplication_evidence": evidence,
            "channel_overlay": overlay,
            "channel_reshow": reshow,
            "channel_unmix": unmix,
            "tier": 3,
            "sibling_phash": sibling,
            "panels": [m.uid for m in panels],
            "sources": [m.p.get("source", "") for m in panels],
            "placements": {m.uid: m.p.get("placements", []) for m in panels},
            "figure_labels": sorted(set().union(*(m.labels() for m in panels))),
            "spans_figures": _spans_figures(panels),
            "max_hamming": max_h,
            "n_pairs": len(panels) * (len(panels) - 1) // 2,
            # The pairs this tier actually verified (hash distance AND pixel
            # support). A component of three is joined through its middle
            # member; its outer pair was never compared here.
            "verified_pairs": sorted(
                sorted((candidates[i].uid, candidates[j].uid))
                for (i, j) in pair_h if i in members and j in members),
            "sentence": sentence,
        })
    if n_pixel_refused and caveats is not None:
        caveats.append(
            f"{n_pixel_refused} perceptual-hash-near pair(s) did not verify on "
            "their pixels (correlation under the support floor) and were left "
            "to the transformed tier")
    if n_learned_siblings and caveats is not None:
        caveats.append(
            f"{n_learned_siblings} perceptual-hash group(s) consist only of "
            "learned crops of one parent (tagged sibling_phash): adjacent "
            "sub-panels hash alike on texture alone")
    return groups


# ---------------------------------------------------------------------------
# Tier 4: transformed matches (cv2-gated)
# ---------------------------------------------------------------------------


def _make_detector():
    """(name, detector, norm, cv2) or None when no keypoint engine exists.

    SIFT first (patent-free since 2020, present in opencv-contrib builds);
    ORB as the fallback for plain builds.
    """
    try:
        import cv2
    except ImportError:
        return None
    for attr, norm_name in (("SIFT_create", "NORM_L2"),
                            ("ORB_create", "NORM_HAMMING")):
        try:
            det = getattr(cv2, attr)(nfeatures=_MAX_KEYPOINTS)
            return (attr.split("_")[0], det, getattr(cv2, norm_name), cv2)
        except (AttributeError, cv2.error):
            continue
    return None


#: A panel that yields fewer keypoints than this at SIFT's default contrast
#: threshold (0.04) is detected again at `_LOW_CONTRAST_THRESHOLD`. The
#: default is tuned for photographs; a faint enzymatic stain or a dark
#: fluorescence field has real structure below it. MEASURED 2026-09-14 on
#: `10.1038--nn.3070` (keypoints at 0.04 -> 0.02): the GFP/AP-Nogo66 panel
#: PubPeer matches to a supplement panel went 154 -> 571 keypoints and 9 ->
#: 57 RANSAC inliers, from unmatchable to a clear match; Figure 4c's
#: CS-B/CS-D region pair went 35 -> 53 inliers, from the chrome-mask floor's
#: edge to well above it. Textured panels are untouched: they clear the
#: count at the default and are never re-detected.
_LOW_CONTRAST_MIN_KEYPOINTS = 300
_LOW_CONTRAST_THRESHOLD = 0.02


def _low_contrast_detector(cv2, name: str):
    """The same engine at the lower contrast threshold, or None for ORB."""
    if name != "SIFT":
        return None
    try:
        return cv2.SIFT_create(nfeatures=_MAX_KEYPOINTS,
                               contrastThreshold=_LOW_CONTRAST_THRESHOLD)
    except (AttributeError, cv2.error):
        return None


def _decompose_partial_affine(M: np.ndarray) -> tuple[float, float, float]:
    """(scale, rotation_deg, shear_deg) of an estimateAffinePartial2D model.

    A partial affine IS a similarity transform -- rotation, uniform scale,
    translation -- so its shear is 0 by construction. The shear value is
    still computed and gated so the <=15-degree bound is enforced in code,
    where a future switch to a full-affine fit cannot silently lose it.
    """
    scale = float(math.hypot(M[0, 0], M[1, 0]))
    rotation = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    col_a = np.array([M[0, 0], M[1, 0]])
    col_b = np.array([M[0, 1], M[1, 1]])
    denom = float(np.linalg.norm(col_a) * np.linalg.norm(col_b))
    if denom <= 0:
        return scale, rotation, 90.0
    cosang = float(np.clip(np.dot(col_a, col_b) / denom, -1.0, 1.0))
    shear = abs(90.0 - math.degrees(math.acos(cosang)))
    return scale, rotation, shear


#: SHARED GRAIN separates "the same picture again" from "the same field
#: photographed again". Undo the transform, strip the gross structure both
#: would share anyway, and correlate what is left: film grain, scan noise and
#: compression texture. An enlargement carries the parent's grain; a second
#: exposure of the same field carries its own.
#:
#: MEASURED on Fig. 3 of 10.1007--s004010051012 (2026-08-17): 0.656 for the
#: h/i pair and 0.604 for e/f, against 0.004 for two panels showing different
#: fields. The floor sits far below the observed same-source values and far
#: above the different-field control, so it does not need to be delicate.
_GRAIN_SAME_SOURCE_MIN = 0.25

#: Furniture is recognised by SHAPE and by NOT HAVING MOVED, never by area:
#: the areas of the real and the spurious cases overlap (0.117 against 0.088)
#: and these two do not. Such a match has very HIGH grain, because identical
#: rendered text really is identical pixels, so without an explicit rule the
#: partial-match exemption below would promote every shared strapline in the
#: corpus to duplication evidence.
#:
#: A long thin BAND is a caption strip, running header or axis whatever its
#: position. MEASURED inlier-cluster aspect ratios: the
#: `10.1007--s12035-017-0742-9` strapline is 1439x42 px (34:1) and its other
#: shared banners run 16-18:1, while real duplications run 1.4-6.4:1.
_FURNITURE_BAND_ASPECT = 10.0

#: An elongated element that sits at the SAME PLACE in both panels has not
#: been moved, so it is part of the frame rather than content carried from
#: one panel to another. MEASURED: the TEM instrument info bar behind all 45
#: groups of `10.21608--mjfmct.2023.217551.1065` recovers a translation of
#: EXACTLY 0 px at aspect 7.6, whereas every real duplication in the corpus
#: moved 278-1057 px. Both conditions are required: a chunky region at zero
#: translation is a genuine same-registration re-photograph, which is grain's
#: business and not this rule's.
_FURNITURE_STATIC_ASPECT = 5.0
_FURNITURE_STATIC_TRANSLATION_FRAC = 0.05

#: Backstop for a match too small to be anything at all, whatever its shape.
_FURNITURE_MATCH_MAX_FRAC = 0.02

#: The partial-match exemption disqualifies grain, so geometry alone has to
#: carry the finding -- and it must therefore be well clear of the bare
#: minimum a match needs to exist at all (`_MIN_INLIERS`, 30). MEASURED: the
#: three real region duplications in `10.1007--s12035-017-0742-9` carry 286,
#: 143 and 99 inliers, while the chart-frame matches the exemption wrongly
#: released in `10.4236--health.2014.619297` and `10.3390--ijms241512080`
#: carry 38 apiece.
_PARTIAL_MIN_INLIERS = 80

#: Below this share of the target panel, a match is a REGION duplication
#: rather than a whole-panel reuse, and the grain test stops being a valid
#: veto: most of what it measures is content the match never claimed. The
#: cut sits above the 18-30% measured on `10.1007--s12035-017-0742-9` and
#: below the near-total coverage of a genuine re-photograph, which is the
#: case grain exists to clear.
_PARTIAL_MATCH_MAX_FRAC = 0.50
_GRAIN_BLUR_SIGMA = 2.0


def _warped_footprint(shape_a, shape_b, M, cv2) -> np.ndarray:
    """Where panel a lands in b's frame under M -- geometry, not intensity.

    `warpAffine(...) > 0` on the IMAGE was the footprint before, which also
    discarded every genuinely black pixel inside it: the background of a
    fluorescence field, where two copies of one exposure share identical
    sensor noise (review 2026-10-01). `valid()` is None for a panel with no
    text, so this reached `enforce` runs too, not only the other modes."""
    ones = np.full(shape_a[:2], 255, np.uint8)
    return cv2.warpAffine(ones, M, (shape_b[1], shape_b[0])) > 0


def _grain_residual_r(gray_a, gray_b, M, cv2, inlier_pts=None, valid_a=None, valid_b=None) -> tuple:
    """(correlation of the HIGH-FREQUENCY residual after aligning a onto b,
    or None with the reason it could not be computed).

    The reason travels into the group record: a discriminator that fails
    silently would leave a group looking merely unclassified, which reads as
    "we checked and could not say" when in fact nothing was checked.

    `inlier_pts` restricts the measurement to the bounding box of the matched
    keypoints. MEASURED on `10.1007--s12035-017-0742-9`: the duplicated patch
    is 18-30% of each panel, so averaging over the whole warped overlap
    dilutes the statistic with the surrounding NON-duplicated tissue --
    0.506 over the overlap against 0.718 over the matched region for the
    same pair. Grain answers "are these the same pixels"; asking it about
    pixels the match never claimed is asking the wrong question.
    """
    if gray_a is None or gray_b is None or M is None:
        return None, "no decoded pixels for one panel"
    try:
        w = cv2.warpAffine(gray_a, M, (gray_b.shape[1], gray_b.shape[0]))
        mask = _warped_footprint(gray_a.shape, gray_b.shape, M, cv2)
        if valid_a is not None or valid_b is not None:
            from .sample_validity import aligned, neighborhood
            mask = neighborhood(aligned(valid_a, valid_b, M, gray_a.shape, gray_b.shape), 8)
        if inlier_pts is not None and len(inlier_pts) >= 3:
            pts = np.asarray(inlier_pts, dtype=np.float64).reshape(-1, 2)
            x0, y0 = np.floor(pts.min(axis=0)).astype(int)
            x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
            box = np.zeros(mask.shape, dtype=bool)
            box[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
            # Only if the restriction leaves enough to measure: a tight
            # cluster must fall back to the full overlap rather than return
            # "could not measure" and lose the discriminator entirely.
            if int((mask & box).sum()) >= 2000:
                mask = mask & box
        if int(mask.sum()) < 2000:
            return None, "aligned overlap too small to measure grain"
        hw = w.astype(np.float64) - cv2.GaussianBlur(
            w.astype(np.float64), (0, 0), _GRAIN_BLUR_SIGMA)
        hb = gray_b.astype(np.float64) - cv2.GaussianBlur(
            gray_b.astype(np.float64), (0, 0), _GRAIN_BLUR_SIGMA)
        a_, b_ = hw[mask], hb[mask]
        if a_.std() < 1e-9 or b_.std() < 1e-9:
            return None, "no high-frequency content to correlate"
        return float(np.corrcoef(a_, b_)[0, 1]), ""
    except Exception as exc:  # noqa: BLE001 -- never break a run, never hide
        return None, f"grain test failed: {type(exc).__name__}: {exc}"


def _sharpness(gray, valid=None) -> Optional[float]:
    """Pixel-scale detail, normalised so exposure cannot move it. An
    enlargement resolves LESS than its parent; a genuine higher-power capture
    resolves more."""
    if gray is None or gray.std() < 1e-9:
        return None
    import cv2 as _cv2
    from .sample_validity import neighborhood
    selected = np.ones(gray.shape, bool) if valid is None else neighborhood(valid, 1)
    if selected.sum() < 16 or gray[selected].std() < 1e-9:
        return None
    g = (gray.astype(np.float64) - gray[selected].mean()) / gray[selected].std()
    return float(_cv2.Laplacian(g, _cv2.CV_64F)[selected].var())


def _check_keypoint_mode(mode: str) -> str:
    """Refuse an unknown mode BY NAME: a typo must not silently run plain."""
    if mode not in KEYPOINT_MODES:
        raise ValueError(
            f"keypoint_mode must be one of {KEYPOINT_MODES}, got {mode!r}")
    return mode


def _rootsift(des):
    """Hellinger-kernel SIFT: L1-normalise each descriptor, take the square
    root. Euclidean distance between RootSIFT vectors is the Hellinger
    distance between the originals, which matches gradient histograms
    better than L2 on the raw bins. `None` stays `None`."""
    if des is None:
        return None
    des = np.asarray(des, np.float32)
    des = des / (np.abs(des).sum(axis=1, keepdims=True) + 1e-7)
    return np.sqrt(des).astype(np.float32)


def _good_matches(des_a, des_b, norm, cv2, mode: str) -> list:
    """The candidate correspondences RANSAC sees, per mode.

    `plain`: the 2-NN ratio test at `_SIFT_RATIO`. Every other mode: G2NN
    -- for each query walk its `_G2NN_K` nearest neighbours and keep neighbour
    i while d_i / d_{i+1} < `_G2NN_NNDR`, stopping at the first failure, then
    make the set one-to-one by keeping the closest match per keypoint on
    either side. G2NN admits a keypoint that recurs several times (a repeated
    band, a tiled texture) where the 2-NN ratio rejects it outright because
    its second neighbour is as good as its first.
    """
    matcher = cv2.BFMatcher(norm)
    if mode == KEYPOINT_MODE_PLAIN:
        knn = matcher.knnMatch(des_a, des_b, k=2)
        return [m for pair in knn if len(pair) == 2
                for m in (pair[0],) if m.distance < _SIFT_RATIO * pair[1].distance]
    k = min(_G2NN_K, len(des_b))
    if k < 2:
        return []
    knn = matcher.knnMatch(des_a, des_b, k=k)
    best_q: dict[int, Any] = {}
    best_t: dict[int, Any] = {}
    for ms in knn:
        for i in range(len(ms) - 1):
            if ms[i].distance / (ms[i + 1].distance + 1e-7) >= _G2NN_NNDR:
                break
            m = ms[i]
            q, t = best_q.get(m.queryIdx), best_t.get(m.trainIdx)
            if (q is not None and q.distance <= m.distance) or \
                    (t is not None and t.distance <= m.distance):
                continue
            if q is not None:
                best_t.pop(q.trainIdx, None)
            if t is not None:
                best_q.pop(t.queryIdx, None)
            best_q[m.queryIdx] = m
            best_t[m.trainIdx] = m
    return list(best_q.values())


def _raw_inliers(feats_a, feats_b, norm, cv2,
                 mode: str = KEYPOINT_MODE_PLAIN) -> int:
    """RANSAC inliers with NO gate applied. A COUNT, never a verdict.

    `_match_once` is the wrong instrument for the chrome-masked second opinion
    and measuring with it produced a false negative on a whole corpus. It
    returns None on EIGHT separate gates -- too few ratio-test survivors,
    `_MIN_INLIERS`, `_MIN_INLIER_RATIO`, `_MIN_CLUSTER_PX`, `_SCALE_RANGE`,
    `_MAX_SHEAR_DEG`, `_MIN_SPREAD_FRACTION`, a degenerate fit -- and the
    caller collapsed every one of them to `n_inliers_masked = 0`. So "0" meant
    "failed some gate", not "no content survived", and `content_match_ratio`
    was a boolean wearing a ratio's clothes.

    MEASURED CONSEQUENCE (session 0b319aa2, 783 groups on the settled Masliah
    corpus): the ratio came out BIMODAL at exactly 0 and >= 1.0 with 3-16% in
    between, so every threshold from 0.0001 to 0.30 gave byte-identical
    results -- the signature of a cliff, which is `_MIN_INLIERS` at 30, not of
    a distribution. And the direction inverted: PubPeer-flagged groups were
    exactly 0 76% of the time against 52% for undiscussed ones, because
    Masliah's flagged evidence is micrograph and blot montages carrying the
    HEAVIEST panel furniture -- so masking removed the most keypoints there
    and pushed real, weakened matches under the floor. The two true positives
    the mask was built on survived only because they started at 280 and 144
    inliers; the cliff never bit them. n=2 hid this.

    A ratio ABOVE 1.0 is real and not a bug: identical repeated glyphs (tick
    labels, panel letters) are ambiguous under the NN ratio test and pollute
    RANSAC, so withholding them can let true content matches through that were
    previously suppressed. That bucket means the match never rested on chrome
    at all.
    """
    pts_a, des_a = feats_a
    pts_b, des_b = feats_b
    if des_a is None or des_b is None or len(pts_a) < 2 or len(pts_b) < 2:
        return 0
    good = _good_matches(des_a, des_b, norm, cv2, mode)
    if len(good) < 4:                     # the RANSAC minimum, not a gate
        return 0
    src = np.float32([pts_a[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pts_b[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    _M, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=_RANSAC_REPROJ_PX)
    return 0 if mask is None else int(mask.ravel().astype(bool).sum())


#: RECALL LEVERS UNDER MEASUREMENT (review 2026-10-01). Each is OFF unless
#: named in `METASCIENCE_IMAGE_EXPERIMENTS` (comma-separated), so one code
#: version -- one fingerprint -- can be measured with and without it. The
#: active set is part of the sweep stamp (`retain.make_stamp`), the sweep id
#: and every paper's findings, so a result never forgets which levers made
#: it. A lever graduates to a default only on the per-family overlap
#: benchmark AND the gate, never on a single corpus.
EXPERIMENTS = {
    "spread_floor_px": (
        "replace the inlier-spread floor of 15% of the smaller panel side "
        "(which refuses any region under ~37% of the side) with an absolute "
        "RMS floor; a region under the old floor is admitted only if its own "
        "pixels share grain"),
    "symmetric_ratio": (
        "fit RANSAC on the union of a->b and b->a ratio-test survivors, and "
        "retry the reverse direction from the corroborated floor (15) "
        "rather than 30, so a pair's fate stops depending on uid order"),
    "affine_fallback": (
        "when the similarity fit is refused with enough candidates, try a "
        "full affine fit (anisotropy <= 1.5, shear gate unchanged) for "
        "aspect-changed reuse"),
    "masked_detection": (
        "detect keypoints inside the text-eligible area instead of "
        "filtering text keypoints after detection, so the keypoint cap is "
        "not spent on text"),
    "crop_siblings": (
        "exempt crops of one parent montage from the chrome-recount "
        "demotion, as before 2026-09-09 (measured then: +6 of 30 misses)"),
    "upsample_small": (
        "detect keypoints on a 2x upsampled copy of a panel whose smaller "
        "side is under 256 px, keypoints mapped back to the panel's own "
        "pixels: small blot crops starve SIFT of candidates"),
    "clahe_retry": (
        "in the low-contrast retry, also detect on a CLAHE-normalised copy "
        "and keep whichever finds more keypoints"),
    # COVERAGE levers (review 2026-10-01): panels the harvest withholds
    # today, so no tier compares them. Read by `panels.extract_panels`.
    "strip_panels": (
        "admit strip-shaped streams the tiny gate withholds (long side >= "
        "200 px, short side >= 24 px; blot strips embedded one lane-row per "
        "stream) to the KEYPOINT tier only, unless a uniform/colour-bar "
        "suppressor names them"),
    "hairline_identity": (
        "keep stream identity (tiers 1-2 and the whole stream) for a "
        "placement clipped by a hairline (>= 99.5% of its area visible, or "
        "<= 2 source px hidden per edge) instead of withholding the stream "
        "as visible_crops_only"),
    "scan_crops": (
        "on a scanned document, run the learned panel detector on each page "
        "image and compare its boxes as `scan_crop` panels (perceptual and "
        "keypoint tiers only), labelled from the page's captions"),
    "clone_gates_v2": (
        "tier-5 region gates scoped to what the panel is: on a LEAF panel "
        "(a crop of a split figure, or a legacy hit found inside a segmented "
        "sub-panel) `bbox_is_a_sub_panel` does not run, and "
        "`periodic_scaffold` refuses only when the half-offset self-match is "
        "as good as the claimed source->copy match, not merely above 0.85"),
    "blot_seam_channel": (
        "run the straight-seam localiser (`blot_seam`) on Blots-typed and "
        "blot-like panels and emit a `splice_seam_candidate` CONTEXT group "
        "(never duplication evidence) carrying the seam box, for review"),
    "clone_gate_v3": (
        "hybrid tier-5 clone hits must pass `clone_gate` (A/B overlap, border "
        "strip, 2-D texture, uniqueness against the rest of the panel, a "
        "stricter floor for rotated/rescaled/reflected maps, no Body Imaging "
        "panels) and must not lie on a segmented parent whose leaves are "
        "searched; refused hits are counted per panel and rule, not kept"),
    "clone_gate_v3_annotate": (
        "measure `clone_gate` on every hybrid tier-5 hit (the same cascade "
        "`clone_gate_v3` runs) and record its features and verdict on the "
        "hit, refusing nothing (calibration)"),
}

#: `upsample_small`: panels with a smaller side under this are upsampled 2x
#: for DETECTION only (descriptors are scale-invariant; every gate still
#: judges the panel's own pixels).
_UPSAMPLE_BELOW_PX = 256


#: Within-panel clone engines. `hybrid_fast` is the `hybrid` search with the
#: template lattice cut to translation views and pre-verification skips
#: (`copy_move_hybrid`, profile `fast`); it is only defined behind the
#: `clone_gate_v3` experiment, which refuses what it no longer proposes.
HYBRID_CLONE_ENGINES = frozenset({"hybrid", "hybrid_core", "hybrid_fast"})
CLONE_ENGINES = HYBRID_CLONE_ENGINES | {"legacy"}


def _require_gate_for_fast_clones() -> None:
    from . import clone_gate
    if clone_gate.EXPERIMENT not in active_experiments():
        raise ValueError(
            "clone_engine hybrid_fast requires METASCIENCE_IMAGE_EXPERIMENTS to include "
            f"{clone_gate.EXPERIMENT}: its template search omits rotated/rescaled/reflected "
            "views because that gate refuses them, so without the gate it silently reports less")


def active_experiments() -> tuple[str, ...]:
    """The experiments this process runs, sorted. An unknown name REFUSES:
    a typo must not run the shipped defaults under a stamp naming a lever."""
    raw = os.environ.get("METASCIENCE_IMAGE_EXPERIMENTS", "")
    names = sorted({n.strip() for n in raw.split(",") if n.strip()})
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"unknown image experiment(s) {unknown}; "
                         f"known: {sorted(EXPERIMENTS)}")
    return tuple(names)


#: `spread_floor_px`: the absolute RMS inlier spread (pixels, each panel's
#: own frame) below which a cluster is a knot whatever the panel size, and
#: the grain a region under the fractional floor must show inside its own
#: inlier box. Stricter than `_GRAIN_SAME_SOURCE_MIN` because a small region
#: has fewer pixels to vouch for it.
_SMALL_REGION_MIN_SPREAD_PX = 20.0
_SMALL_REGION_GRAIN_MIN = 0.5
#: `affine_fallback`: the largest ratio of the fitted axes' scales.
_MAX_ANISOTROPY = 1.5


#: Why `_match_once` refused a pair, one name per gate in the order they
#: run. A refusal used to be a bare None for nine different reasons, so a
#: recall question ("how many 40-inlier pairs did the spread gate stop?")
#: could not be asked of a run at all (LESSONS.md #4: a guard returning
#: "nothing found" is indistinguishable from a broken one).
MATCH_REFUSALS = ("no_features", "too_few_candidates", "ransac_failed",
                  "inlier_floor", "inlier_ratio", "knot", "scale_range",
                  "shear", "inlier_spread", "uncorroborated",
                  "small_region_uncorroborated", "anisotropy")


def _refuse(sink: Optional[dict], reason: str, **detail):
    """Record why a match was refused (when a caller asked) and refuse."""
    if sink is not None:
        sink.clear()
        sink.update(reason=reason, **detail)
    return None


#: Near misses kept per paper: the refused pairs with the most inliers, which
#: is where a recall question about a gate starts.
_NEAR_MISSES_KEPT = 25


def new_refusal_tally() -> dict:
    """An empty per-run record of why the transformed tier refused pairs."""
    return {"pairs_computed": 0, "pairs_refused": 0, "by_reason": {},
            "near_misses": []}


def merge_refusal_tally(into: dict, part: Optional[dict]) -> dict:
    """Fold one worker's (or batch's) tally into another; returns `into`."""
    if not part:
        return into
    into["pairs_computed"] += part.get("pairs_computed", 0)
    into["pairs_refused"] += part.get("pairs_refused", 0)
    for reason, n in (part.get("by_reason") or {}).items():
        into["by_reason"][reason] = into["by_reason"].get(reason, 0) + n
    near = into["near_misses"] + list(part.get("near_misses") or [])
    near.sort(key=lambda r: (-(r.get("n_inliers") or 0), r.get("a", ""), r.get("b", "")))
    into["near_misses"] = near[:_NEAR_MISSES_KEPT]
    return into


def _detect_scaled(detector, gray, mask, cv2, factor: int = 1):
    """`detectAndCompute`, on a copy upsampled by `factor` when > 1, with the
    keypoints mapped back to the panel's own pixel frame."""
    if factor == 1:
        return detector.detectAndCompute(gray, mask)
    big = cv2.resize(np.ascontiguousarray(gray), None, fx=factor, fy=factor,
                     interpolation=cv2.INTER_CUBIC)
    big_mask = None if mask is None else cv2.resize(
        mask, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST)
    kps, des = detector.detectAndCompute(big, big_mask)
    kps = [cv2.KeyPoint(k.pt[0] / factor, k.pt[1] / factor, k.size / factor,
                        k.angle, k.response, k.octave, k.class_id) for k in kps]
    return kps, des


def _union_matches(ab: list, ba: list, cv2) -> list:
    """`symmetric_ratio`: a->b survivors plus the b->a survivors turned to
    face a->b, each correspondence once. The 2-NN ratio test is asymmetric,
    so either direction alone drops pairs the other keeps."""
    seen = {(m.queryIdx, m.trainIdx) for m in ab}
    out = list(ab)
    for m in ba:
        key = (m.trainIdx, m.queryIdx)
        if key not in seen:
            seen.add(key)
            out.append(cv2.DMatch(m.trainIdx, m.queryIdx, m.distance))
    return out


def _match_once(feats_a, feats_b, dims_a, dims_b, norm, cv2,
                gray_a=None, gray_b=None,
                mode: str = KEYPOINT_MODE_PLAIN,
                good: Optional[list] = None, inlier_sink: Optional[dict] = None,
                valid_a=None, valid_b=None,
                refusal: Optional[dict] = None,
                experiments: tuple = ()) -> Optional[dict]:
    """One directed keypoint match a->b through every Acuna gate, or None.

    `mode` changes only which correspondences RANSAC is handed
    (`_good_matches`); every gate after that is identical in both modes.
    `good` lets a caller that already ran the ratio test hand its result in.
    `refusal`, when given, is filled with the refusing gate (one of
    `MATCH_REFUSALS`) and the numbers it judged; it changes no answer."""
    pts_a, des_a = feats_a
    pts_b, des_b = feats_b
    if des_a is None or des_b is None or len(pts_a) < 2 or len(pts_b) < 2:
        return _refuse(refusal, "no_features")
    if good is None:
        good = _good_matches(des_a, des_b, norm, cv2, mode)
    # The CANDIDATE floor is the lowest a match could be admitted at; the
    # inlier floor proper is applied after RANSAC, and the corroboration
    # requirement after grain (see `_MIN_INLIERS_CORROBORATED`).
    if len(good) < max(4, _MIN_INLIERS_CORROBORATED):
        return _refuse(refusal, "too_few_candidates", n_candidates=len(good))
    src = np.float32([pts_a[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pts_b[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    M, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=_RANSAC_REPROJ_PX)
    if M is None or mask is None:
        return _refuse(refusal, "ransac_failed", n_candidates=len(good))
    inlier = mask.ravel().astype(bool)
    n_inliers = int(inlier.sum())
    ratio = n_inliers / len(good)
    ratio_floor = (_MIN_INLIER_RATIO_LARGE_CORE if n_inliers >= _LARGE_CORE_INLIERS
                   else _MIN_INLIER_RATIO)
    affine_model = "similarity"
    if ("affine_fallback" in experiments and len(good) >= _MIN_INLIERS
            and (n_inliers < _MIN_INLIERS_CORROBORATED or ratio < ratio_floor)):
        # A copy stretched along one axis has no similarity fit. Try the
        # full affine model, bounded: the axes may differ in scale by at
        # most `_MAX_ANISOTROPY`, and the shear gate below still applies.
        M2, mask2 = cv2.estimateAffine2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=_RANSAC_REPROJ_PX)
        # A full affine can MIRROR (negative determinant); a mirrored copy is
        # the flip path's to find, where it is reported as such. Accepting
        # the reflection here matched flipped pairs as an unmirrored
        # identity and skipped the flip path (3 of 37 dev-bench flips lost,
        # 2026-10-01).
        if (M2 is not None and mask2 is not None
                and float(np.linalg.det(M2[:, :2])) > 0):
            sv = np.linalg.svd(M2[:, :2], compute_uv=False)
            anisotropy = float(sv[0] / max(sv[1], 1e-9))
            inlier2 = mask2.ravel().astype(bool)
            if int(inlier2.sum()) > n_inliers:
                if anisotropy > _MAX_ANISOTROPY:
                    return _refuse(refusal, "anisotropy", n_candidates=len(good),
                                   n_inliers=int(inlier2.sum()),
                                   anisotropy=round(anisotropy, 3))
                M, inlier, affine_model = M2, inlier2, "affine"
                n_inliers = int(inlier.sum())
                ratio = n_inliers / len(good)
                ratio_floor = (_MIN_INLIER_RATIO_LARGE_CORE
                               if n_inliers >= _LARGE_CORE_INLIERS else _MIN_INLIER_RATIO)
    if n_inliers < _MIN_INLIERS_CORROBORATED or ratio < ratio_floor:
        return _refuse(refusal,
                       "inlier_floor" if n_inliers < _MIN_INLIERS_CORROBORATED
                       else "inlier_ratio",
                       n_candidates=len(good), n_inliers=n_inliers,
                       inlier_ratio=round(ratio, 3))
    in_a = src.reshape(-1, 2)[inlier]
    in_b = dst.reshape(-1, 2)[inlier]
    ext_a = in_a.max(axis=0) - in_a.min(axis=0)
    ext_b = in_b.max(axis=0) - in_b.min(axis=0)
    floor_a = min(_MIN_CLUSTER_PX, _MIN_CLUSTER_FRAC * min(dims_a))
    floor_b = min(_MIN_CLUSTER_PX, _MIN_CLUSTER_FRAC * min(dims_b))

    def _knot(ext, floor) -> bool:
        return min(ext) < floor and max(ext) < _BAND_MIN_PX

    if _knot(ext_a, floor_a) or _knot(ext_b, floor_b):
        return _refuse(refusal, "knot", n_candidates=len(good),
                       n_inliers=n_inliers)
    scale, rotation, shear = _decompose_partial_affine(M)
    if not (_SCALE_RANGE[0] <= scale <= _SCALE_RANGE[1]):
        return _refuse(refusal, "scale_range", n_candidates=len(good),
                       n_inliers=n_inliers, scale=round(scale, 3))
    if shear > _MAX_SHEAR_DEG:
        return _refuse(refusal, "shear", n_candidates=len(good),
                       n_inliers=n_inliers, shear_deg=round(shear, 2))
    # Inlier spread, judged in EACH panel's own frame against that panel's
    # smaller dimension: a tight knot of inliers is a shared arrowhead or
    # scale bar, not a shared micrograph.
    small_region = False
    for side, (pts, dims) in enumerate(((in_a, dims_a), (in_b, dims_b))):
        cen = pts.mean(axis=0)
        spread = float(np.sqrt(((pts - cen) ** 2).sum(axis=1).mean()))
        if spread <= _MIN_SPREAD_FRACTION * min(dims):
            if ("spread_floor_px" in experiments
                    and spread > _SMALL_REGION_MIN_SPREAD_PX):
                # A region too small for the fractional floor, but no knot:
                # admitted only if its own pixels vouch for it (below).
                small_region = True
                continue
            return _refuse(refusal, "inlier_spread", n_candidates=len(good),
                           n_inliers=n_inliers, side="ab"[side],
                           spread_frac=round(spread / float(max(min(dims), 1)), 3))
    coverage = None
    if gray_a is not None and gray_b is not None:
        ones = np.full(gray_a.shape, 255, np.uint8)
        coverage = float((cv2.warpAffine(
            ones, M, (gray_b.shape[1], gray_b.shape[0])) > 0).mean())
    grain, grain_note = _grain_residual_r(gray_a, gray_b, M, cv2,
                                          inlier_pts=in_b, valid_a=valid_a, valid_b=valid_b)
    sharp_a, sharp_b = _sharpness(gray_a, valid_a), _sharpness(gray_b, valid_b)
    # What share of the target panel the matched region actually spans. A
    # match over a MINORITY of the panel is a region duplication, and the
    # grain threshold was calibrated on whole-panel enlargements, where the
    # statistic covers the evidence -- see `_tier4_transformed`.
    # Measured in BOTH frames, because the pair of numbers is what separates
    # the two cases. An overview and its own magnified detail is partial in
    # the overview and near-TOTAL in the detail -- that is the case grain
    # exists to clear, and it must keep clearing it. A region duplication,
    # one patch carried from one panel into another, is partial in BOTH.
    # THE CORROBORATION REQUIREMENT. A match that did not clear the geometric
    # floor on its own must be confirmed by the matched region's own pixels;
    # an unmeasurable grain is not a confirmation (LESSONS.md #1: absence is
    # not evidence). Applied HERE so grain is computed only for pairs that
    # already passed every geometry gate.
    if small_region and (grain is None or grain < _SMALL_REGION_GRAIN_MIN):
        return _refuse(refusal, "small_region_uncorroborated", n_candidates=len(good),
                       n_inliers=n_inliers,
                       grain_residual_r=None if grain is None else round(grain, 3))
    corroborated = n_inliers < _MIN_INLIERS
    if corroborated and (grain is None or grain < _GRAIN_SAME_SOURCE_MIN):
        return _refuse(refusal, "uncorroborated", n_candidates=len(good),
                       n_inliers=n_inliers,
                       grain_residual_r=None if grain is None else round(grain, 3))
    matched_frac = matched_frac_a = None
    if gray_a is not None and gray_a.size:
        matched_frac_a = round(float(ext_a[0] * ext_a[1]) /
                               float(gray_a.shape[0] * gray_a.shape[1]), 3)
    if gray_b is not None and gray_b.size:
        matched_frac = round(float(ext_b[0] * ext_b[1]) /
                             float(gray_b.shape[0] * gray_b.shape[1]), 3)
    if inlier_sink is not None:
        inlier_sink.update(a=in_a, b=in_b)
    return {
        "n_inliers": n_inliers,
        "inlier_ratio": round(ratio, 3),
        # The floor this match actually cleared, so every later reader --
        # the chrome-mask second opinion above all -- judges it against the
        # same bar rather than against 30.
        "inlier_floor": _MIN_INLIERS_CORROBORATED if corroborated else _MIN_INLIERS,
        "corroborated_low_inliers": corroborated,
        "grain_residual_r": None if grain is None else round(grain, 3),
        "grain_note": grain_note,
        "matched_frac": matched_frac,
        "matched_frac_a": matched_frac_a,
        # How far the ORIGIN moved under the fitted affine (|M[:, 2]|), as a
        # share of the target panel's smaller side. It equals the region's
        # displacement only at scale 1 and rotation 0; zero then means the
        # region did not move: it is part of the frame.
        "translation_frac": round(
            float(np.hypot(M[0, 2], M[1, 2])) / float(max(min(dims_b), 1)), 3),
        # REGISTRATION SIGNATURE: rotation ~0, scale ~1 and near-total
        # coverage together mean "the same field, framed the same way" --
        # a stain or exposure series, not a rotated or cropped reuse.
        "coverage_frac": None if coverage is None else round(coverage, 3),
        "same_registration": None if coverage is None else bool(
            abs(rotation) < 1.0 and 0.98 <= scale <= 1.02 and coverage > 0.9),
        "affine": [[round(float(v), 6) for v in row] for row in M],
        "same_source": None if grain is None
        else bool(grain >= _GRAIN_SAME_SOURCE_MIN),
        "sharpness_a": None if sharp_a is None else round(sharp_a, 3),
        "sharpness_b": None if sharp_b is None else round(sharp_b, 3),
        "cluster_px_a": [round(float(v), 1) for v in ext_a],
        "cluster_px_b": [round(float(v), 1) for v in ext_b],
        # WHERE the matched region is, not merely how big. `cluster_px_*` is
        # an extent with no origin, so a client holding it cannot draw the
        # box, and the review manifest carried no coordinates at all -- the
        # duplicated region existed only as pixels baked into the exhibit PNG.
        # A studio given that can show a flat image and nothing else: no box
        # of its own, no zoom into the region, no overlay on the
        # full-resolution panel. The corners are already in hand here and were
        # being thrown away.
        #
        # `[x0, y0, x1, y1]` in EACH PANEL'S OWN pixel space, with the panel
        # dimensions beside them so a client can scale to whatever size it
        # renders at. `_a` is the source frame and `_b` the target's, which is
        # why they are not the same box transformed -- they are the same
        # region seen in two different images.
        "inlier_box_a": [round(float(v), 1) for v in
                         (*in_a.min(axis=0), *in_a.max(axis=0))],
        "inlier_box_b": [round(float(v), 1) for v in
                         (*in_b.min(axis=0), *in_b.max(axis=0))],
        "panel_px_a": [int(dims_a[0]), int(dims_a[1])],
        "panel_px_b": [int(dims_b[0]), int(dims_b[1])],
        "scale": round(scale, 3),
        "rotation_deg": round(rotation, 1),
        "shear_deg": round(shear, 2),
        # Experiments' marks on the match, so a reviewer (and the benchmark)
        # can tell a lever's admissions from the shipped tier's.
        "small_region": small_region,
        "affine_model": affine_model,
    }


#: ADDITIONAL REGIONS OF ONE PAIR (2026-12-09). `_match_once` keeps ONE
#: transform per pair, the largest RANSAC consensus. Two panels can share two
#: regions placed differently: `10.1073--pnas.2509165123` Fig 7 F vs G, two
#: strips of one micrograph, each mirrored, the upper one 15 px out of step
#: with the lower. The lower strip won (747 inliers) and the upper strip's 430
#: correspondences were the first fit's outliers (reported on anomalies.io,
#: missed here). `_additional_regions` refits what the first transform does
#: not explain. ANNOTATION ONLY: it adds `additional_regions` to the pair's
#: `match_stats` and a sentence; it never creates a group, and never changes
#: a group's kind or evidence flag. The key is absent when nothing was found.
#: At most this many are recorded per pair.
_EXTRA_REGION_MAX = 3
#: A further fit must place its region at least this far (px, at the corners
#: of the region's own box) from where the first transform puts it; under
#: that, it is the first region continuing past the 3 px reprojection band
#: (lens or resampling warp), not a second one. CHOSEN, not measured: the one
#: known case is 15 px.
_EXTRA_REGION_MIN_OFFSET_PX = 8.0
#: ... and may share at most this share of its own box (target frame) with a
#: region already held: a periodic texture aligns with itself at every
#: period, over the same pixels.
_EXTRA_REGION_MAX_OVERLAP = 0.5


def _additional_regions(pts_a, pts_b, good, first_affine, dims_a, dims_b, cv2,
                        gray_a=None, gray_b=None, valid_a=None, valid_b=None) -> list[dict]:
    """Further regions two matched panels share under a DIFFERENT transform
    than `first_affine`, largest first. Each passes the first fit's own
    geometry gates at the uncorroborated floor (`_MIN_INLIERS`, the inlier
    ratio over the correspondences still unexplained, knot, scale, shear,
    spread). The search stops at the first consensus that fails a gate."""
    if not good or first_affine is None:
        return []
    src = np.float32([pts_a[m.queryIdx] for m in good]).reshape(-1, 2)
    dst = np.float32([pts_b[m.trainIdx] for m in good]).reshape(-1, 2)
    M1 = np.asarray(first_affine, np.float64)

    def _apply(M, pts):
        return pts @ M[:, :2].T + M[:, 2]

    def _box(pts):
        return [float(v) for v in (*pts.min(axis=0), *pts.max(axis=0))]

    explained = np.hypot(*(_apply(M1, src) - dst).T) <= _RANSAC_REPROJ_PX
    if not explained.any():
        return []
    held = [_box(dst[explained])]
    rest = ~explained
    out: list[dict] = []
    for _ in range(2 * _EXTRA_REGION_MAX):
        n_rest = int(rest.sum())
        if len(out) >= _EXTRA_REGION_MAX or n_rest < _MIN_INLIERS:
            break
        idx = np.flatnonzero(rest)
        M, mask = cv2.estimateAffinePartial2D(
            src[idx].reshape(-1, 1, 2), dst[idx].reshape(-1, 1, 2),
            method=cv2.RANSAC, ransacReprojThreshold=_RANSAC_REPROJ_PX)
        if M is None or mask is None:
            break
        inl = idx[mask.ravel().astype(bool)]
        n = len(inl)
        if n < _MIN_INLIERS or n / n_rest < _MIN_INLIER_RATIO:
            break
        in_a, in_b = src[inl], dst[inl]
        ext_a = in_a.max(axis=0) - in_a.min(axis=0)
        ext_b = in_b.max(axis=0) - in_b.min(axis=0)
        scale, rotation, shear = _decompose_partial_affine(M)
        refused = (not (_SCALE_RANGE[0] <= scale <= _SCALE_RANGE[1])
                   or shear > _MAX_SHEAR_DEG)
        for pts, ext, dims in ((in_a, ext_a, dims_a), (in_b, ext_b, dims_b)):
            floor = min(_MIN_CLUSTER_PX, _MIN_CLUSTER_FRAC * min(dims))
            spread = float(np.sqrt(((pts - pts.mean(axis=0)) ** 2).sum(axis=1).mean()))
            refused = (refused or (min(ext) < floor and max(ext) < _BAND_MIN_PX)
                       or spread <= _MIN_SPREAD_FRACTION * min(dims))
        if refused:
            break
        rest[inl] = False
        box_a, box_b = _box(in_a), _box(in_b)
        corners = np.float64([[box_a[0], box_a[1]], [box_a[2], box_a[1]],
                              [box_a[2], box_a[3]], [box_a[0], box_a[3]]])
        offset = float(np.hypot(*(_apply(np.asarray(M, np.float64), corners)
                                  - _apply(M1, corners)).T).max())
        area = max((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]), 1e-9)
        shared = max(max(0.0, min(box_b[2], h[2]) - max(box_b[0], h[0]))
                     * max(0.0, min(box_b[3], h[3]) - max(box_b[1], h[1])) for h in held) / area
        if offset < _EXTRA_REGION_MIN_OFFSET_PX or shared > _EXTRA_REGION_MAX_OVERLAP:
            # The first region continuing, or a periodic alias of a held one:
            # its correspondences are spent, and it is not reported.
            continue
        held.append(box_b)
        grain, _note = _grain_residual_r(gray_a, gray_b, M, cv2, inlier_pts=in_b,
                                         valid_a=valid_a, valid_b=valid_b)
        out.append({
            "n_inliers": n,
            "n_candidates_unexplained": n_rest,
            "inlier_ratio": round(n / n_rest, 3),
            "affine": [[round(float(v), 6) for v in row] for row in M],
            "scale": round(scale, 3),
            "rotation_deg": round(rotation, 1),
            "offset_from_first_px": round(offset, 1),
            "inlier_box_a": [round(v, 1) for v in box_a],
            "inlier_box_b": [round(v, 1) for v in box_b],
            "grain_residual_r": None if grain is None else round(grain, 3),
        })
    return out


#: Saturation above this is painted overlay rather than photographic tone.
#: Shared with `chrome_mask` through `constants` (one number, no cycle).
_OVERLAY_SAT_MIN = OVERLAY_SAT_MIN


#: Two panels showing the SAME PIXELS are the same COLOUR. Two fluorescence
#: channels of one field are the same structure in different colour, and no
#: geometric statistic can tell those apart -- the structures really do align.
#: MEASURED on `10.1523--jneurosci.0775-16.2016`, which Dan called a false
#: positive across all ten groups after looking at it ("one is green, one is
#: pink showing tubulin or ngf expression levels"): a green Fig. 2 grid against
#: a blue/red Fig. 8 grid with the SAME four column headers separates at 44
#: deg, while a true within-figure duplication sits at 0.1 deg. The chrome mask
#: does not reach this case -- that pair scores `content_match_ratio` 0.595 at
#: 14% kept, because the header text is INSIDE the segment rather than at its
#: frame, so the edge-run rule never sees it.
#:
#: Corpus-wide over the 193 Masliah review groups (session 0b319aa2): 159 have
#: colour, 34 abstain, median angle 2.9 deg, p90 30.3. At this cut 16 of 159
#: demote, one paper clears, and NO PubPeer-flagged paper is lost -- the first
#: signal tested here that does not trade recall proportionally
#: (`spans_figures` took the fire rate 29.1%->10.2% and recall 61%->20%).
#:
#: CALIBRATED ON ONE CORPUS AGAINST A BIASED LABEL SET. PubPeer covers papers
#: somebody already suspected, so "no flagged paper lost" is weaker than it
#: sounds. This is a measured threshold, not a physical constant.
#:
#: NOT A GENERAL FURNITURE TEST, and the distinction matters: two segments of
#: ONE figure share their headers AND their colourway, so colour is blind to
#: them by construction. It separates CROSS-FIGURE CHANNEL PAIRS. A 2 deg angle
#: means "these panels are the same colour", never "this is a duplication".
_COLOUR_MAX_ANGLE_DEG = 30.0

#: A single channel re-shown inside its own merge: the merge's best channel
#: must reproduce the single channel at this correlation INSIDE THE MATCHED
#: REGION before the pair is called a channel/overlay re-show. MEASURED
#: 2026-09-14 on the internal collection run (stored affines, retained
#: panels): `10.1128--jvi.00651-17` Fig 3 grey alpha-NSP2 vs Overlay 0.98
#: (green) inside the inlier box against 0.44 over the whole overlap -- the
#: whole-overlap figure is why `channel_merge.measure`'s 0.85 never fired;
#: `10.7554--elife.62155` green-only vs green+red 0.79; `10.1016--
#: j.cell.2021.08.002` LAMP-1 vs its merge 0.45, which this floor MISSES and
#: which stays a human's to clear. The floor is deliberately under the
#: grain floor: a merge is re-encoded, contrast-stretched and often
#: JPEG'd, so 0.98 is the clean case, not the typical one.
_CHANNEL_OVERLAY_MIN_R = 0.70


#: `supplement_reshow` at tier 4 (2026-10-01): a peer-review or source-data
#: copy is the figure shown again, unrotated and unflipped, covering a whole
#: panel on at least one side. A flipped or rotated copy, or a sliver of
#: overlap, stays evidence.
_RESHOW_MAX_ROTATION_DEG = 3.0
_RESHOW_MIN_MATCHED_FRAC = 0.6


def _boxed_inset(stats: dict, a: "_PoolPanel", b: "_PoolPanel") -> bool:
    from .zoom_context import boxed_inset
    try:
        stats["boxed_inset"] = boxed_inset(stats, a.color(), b.color())
    except Exception as exc:  # noqa: BLE001 -- a failed measurement is not a clearance
        stats["boxed_inset"] = {"status": "abstained", "boxed": None,
                                "reason": f"{type(exc).__name__}: {exc}"}
    return stats["boxed_inset"].get("boxed") is True


def _supplement_reshow_sentence(members) -> str:
    kinds = sorted({m.p.get("doc_kind") for m in members
                    if m.p.get("doc_kind") in _document_role.REPRODUCTION_KINDS})
    what = " and ".join(k.replace("_", "-") for k in kinds)
    return (f" Every copy but one is in a {what} file, which reproduces the "
            "paper's own figures by design: the paper shows this image once. "
            "Reported for context; NOT duplication evidence.")


def _same_parent_figure(a: "_PoolPanel", b: "_PoolPanel") -> bool:
    """Do these two panels come from ONE figure?

    Two crops of one parent (any splitter), or two panels whose placements
    name exactly one figure and the same one. Two panels with no figure
    label at all are NOT the same figure: unknown stays unknown, and the
    channel/overlay demotion falls back to keeping the pair as evidence.
    """
    from .figure_identity import same_figure
    return same_figure(a.doc, a.p, b.doc, b.p)


def _overlay_split(color_a, color_b, M, cv2, valid_a=None, valid_b=None) -> Optional[dict]:
    """Separate a painted overlay from the image UNDER it, once aligned.

    A statistical map (fMRI activation, a heat map, a segmentation) is colour
    laid over a shared grayscale backdrop -- an atlas or template. When two
    panels match because they share that backdrop, the grayscale layers
    correlate and the coloured layers do NOT. Measured on
    10.25692--acen.2018.3.4, where five figures report five different drugs on
    one SPM5 template: grey r 0.73-0.83, colour r 0.29-0.35.

    Returns None for panels with no meaningful colour -- an achromatic
    micrograph has no overlay to separate, and reporting a split for it would
    invite a reading the pixels do not support.
    """
    if color_a is None or color_b is None or M is None:
        return None
    try:
        wa = cv2.warpAffine(color_a, M, (color_b.shape[1], color_b.shape[0]))
        mask = _warped_footprint(color_a.shape, color_b.shape, M, cv2)
        if valid_a is not None or valid_b is not None:
            from .sample_validity import aligned, neighborhood
            mask = aligned(neighborhood(valid_a, 1), neighborhood(valid_b, 1), M,
                           color_a.shape[:2], color_b.shape[:2])
        if int(mask.sum()) < 2000:
            return None
        sat = lambda im: cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))[1]  # noqa: E731
        sa, sb = sat(wa)[mask].astype(np.float64), sat(color_b)[mask].astype(np.float64)
        ga = cv2.cvtColor(wa, cv2.COLOR_BGR2GRAY)[mask].astype(np.float64)
        gb = cv2.cvtColor(color_b, cv2.COLOR_BGR2GRAY)[mask].astype(np.float64)
        if max(sa.mean(), sb.mean()) < 25:
            return None                      # achromatic: nothing to split
        act_a, act_b = sa > _OVERLAY_SAT_MIN, sb > _OVERLAY_SAT_MIN
        union = int((act_a | act_b).sum())
        out = {
            "backdrop_r": None if ga.std() < 1e-9 or gb.std() < 1e-9
            else round(float(np.corrcoef(ga, gb)[0, 1]), 3),
            "overlay_r": None if sa.std() < 1e-9 or sb.std() < 1e-9
            else round(float(np.corrcoef(sa, sb)[0, 1]), 3),
            "overlay_iou": round(int((act_a & act_b).sum()) / union, 3)
            if union else None,
            "overlay_frac_a": round(float(act_a.mean()), 3),
            "overlay_frac_b": round(float(act_b.mean()), 3),
        }
        br, orr = out["backdrop_r"], out["overlay_r"]
        out["backdrop_shared_overlay_differs"] = bool(
            br is not None and orr is not None and br >= 0.6 and orr <= 0.5)
        return out
    except Exception as exc:  # noqa: BLE001 -- never a run-breaker, never silent
        # A measurement that failed is not a measurement that came back
        # negative: the adjudicator must not read a missing split as "the
        # layers do not separate".
        return {"error": f"overlay split failed: {type(exc).__name__}: {exc}"}


def _chart_typed_panels(*panels) -> list:
    """Which of these panels the panel detector typed as a chart.

    Reads `panel_type`, written by the learned detector only, and returns the
    panels rather than a boolean so the sentence can name which one and what
    it was typed. An untyped panel is UNKNOWN, never "not a chart": absence of
    a type is absence of the typer, and this returns the empty list for it.
    """
    return [p for p in panels
            if str((getattr(p, "p", None) or {}).get("panel_type")) in _CHART_PANEL_TYPES]


def _is_channel_overlay(stats: dict, *, registered: bool | None = None) -> bool:
    """The measured block clears the floor AND the pair is the same framing
    of one field (`_same_framing`). False for abstained: absence of a
    measurement is not a measurement. `registered` overrides the geometric
    test: True for a tier with no recorded fit (tier 3 compares at identity),
    and for a caller asking only whether the MEASUREMENT fired."""
    blk = stats.get("channel_overlay")
    if not (isinstance(blk, dict) and blk.get("status") == "measured"
            and isinstance(blk.get("r_channel"), (int, float))
            and blk["r_channel"] >= _CHANNEL_OVERLAY_MIN_R):
        return False
    return registered if registered is not None else _same_framing(stats)


#: A channel re-show is the SAME framing of the field: the region may move by
#: at most this share of the smaller panel side. MEASURED 2026-09-29 on the
#: deduplicated masliah_subset labels: 7 of 9 true issues are shifted fields
#: (translation_frac 0.44-1.5), while 81 of 91 overlay FPs are
#: `same_registration` (median translation_frac 0.013).
_CHANNEL_RESHOW_MAX_TRANSLATION = 0.05


def _same_framing(stats: dict) -> bool:
    """One field framed the same way: not mirrored, not rotated, not
    rescaled, and moved by at most `_CHANNEL_RESHOW_MAX_TRANSLATION`.

    The orientation terms are checked EXPLICITLY, not left to
    `same_registration`: a flip match is fitted against the MIRRORED target,
    so b = fliplr(a) recovers the identity and reads as "same registration"
    -- and a mirrored copy of a channel beside the merge was then demoted as
    the figure's own design (review 2026-10-01; latent, no instance in the
    gate corpora). A missing rotation or scale is unmeasured, never
    identity."""
    if stats.get("flip"):
        return False
    rot, scale = stats.get("rotation_deg"), stats.get("scale")
    if not (isinstance(rot, (int, float)) and abs(rot) < 1.0
            and isinstance(scale, (int, float)) and 0.98 <= scale <= 1.02):
        return False
    tr = stats.get("translation_frac")
    return bool(stats.get("same_registration")) or (
        isinstance(tr, (int, float)) and tr <= _CHANNEL_RESHOW_MAX_TRANSLATION)


def _is_channel_reshow(stats: dict, *, registered: bool | None = None) -> bool:
    """`channel_overlay.measure_reshow` said `reshow` AND the pair is the same
    framing of one field (`_same_framing`). `registered` overrides the
    geometric test for a tier with no recorded fit (tier 3 compares at
    identity by construction) or a caller asking about the measurement."""
    blk = stats.get("channel_reshow")
    if not (isinstance(blk, dict) and blk.get("status") == "measured"
            and blk.get("reshow") is True):
        return False
    return registered if registered is not None else _same_framing(stats)


#: The colour-unmix rule's geometry: A's corners land within this share of
#: B's width/height (any scale), rotation under `_CHANNEL_UNMIX_MAX_ROTATION_DEG`,
#: never mirrored. MEASURED 2026-10-24 on the frozen 803-case set: 330 of 392
#: transformed overlay false positives in one figure pass, 5 of 113 true
#: issues (and those carry the same colours on both sides, which the
#: measurement refuses); the 6 true issues the colour test alone would pass
#: are shifted fields at 0.38-0.69.
_CHANNEL_UNMIX_MAX_FOV_ERROR = 0.05
_CHANNEL_UNMIX_MAX_ROTATION_DEG = 3.0


def _same_field_of_view(stats: dict) -> bool:
    """The same field of view at ANY pixel scale: not mirrored, not rotated,
    and A's corners land on B's (`channel_unmix.fov_error`). A missing
    rotation or corner error is unmeasured, never identity."""
    if stats.get("flip"):
        return False
    rot = stats.get("rotation_deg")
    fov = (stats.get("channel_unmix") or {}).get("fov_error")
    return bool(isinstance(rot, (int, float)) and abs(rot) < _CHANNEL_UNMIX_MAX_ROTATION_DEG
                and isinstance(fov, (int, float)) and fov <= _CHANNEL_UNMIX_MAX_FOV_ERROR)


def _is_channel_unmix(stats: dict, *, registered: bool | None = None) -> bool:
    """`channel_overlay.measure_unmix` said `unmix` AND the pair is the same
    field of view (`_same_field_of_view`). `registered` overrides the
    geometric test, as for `_is_channel_reshow`."""
    blk = stats.get("channel_unmix")
    if not (isinstance(blk, dict) and blk.get("status") == "measured"
            and blk.get("unmix") is True):
        return False
    return registered if registered is not None else _same_field_of_view(stats)


def _describe_reshow(blk: dict) -> str:
    return (f"Channel by channel inside the matched region: {blk.get('reason')} "
            "-- the same field with a channel added or removed.")


def _chrome_carried_the_match(stats: dict) -> bool:
    """Did the match rest on chrome rather than on content?

    A match admitted on the ordinary floor is re-tested against that floor
    with the chrome withheld. A CORROBORATED low-inlier match is tested on
    the SHARE that survives instead -- see `_CONTENT_RATIO_MIN` for why an
    absolute count cannot work there. An unmeasurable second opinion demotes
    nothing (LESSONS.md #1), and a recount taken through a mask that withheld
    most of the panel is unmeasurable in exactly that sense: it did not
    re-examine this panel without its furniture, it examined what was left.
    See `_CHROME_RECOUNT_MIN_KEPT`.
    """
    masked = stats.get("n_inliers_masked")
    if masked is None:
        return False
    kept = [stats.get("mask_kept_frac_a"), stats.get("mask_kept_frac_b")]
    kept = [k for k in kept if isinstance(k, (int, float))]
    if kept and min(kept) < _CHROME_RECOUNT_MIN_KEPT:
        return False
    if stats.get("corroborated_low_inliers"):
        ratio = stats.get("content_match_ratio")
        return ratio is not None and ratio < _CONTENT_RATIO_MIN
    return masked < stats.get("inlier_floor", _MIN_INLIERS)


def _classify_match(stats: dict) -> tuple[bool, bool]:
    """(is furniture, is a partial-region match) for one keypoint match.

    Two independent questions, both answered from the recovered geometry:

    * FURNITURE -- a long thin band (a caption strip, running header, axis or
      scale bar) wherever it sits, or an elongated element that has not MOVED
      between the two panels, which makes it part of the frame rather than
      content carried from one panel into the other. Never decided by area:
      the areas of the real and the spurious cases overlap and these two
      signals do not.
    * PARTIAL -- a region duplication rather than a whole-panel reuse, in
      which case grain may not veto (its threshold was calibrated on
      whole-panel enlargements, and over a partial match it is measuring
      mostly content the match never claimed). Required in BOTH frames,
      because an overview and its own magnified detail is partial in the
      overview and near-total in the detail -- precisely the case grain
      exists to clear. And required to be geometrically substantial, since
      the exemption disqualifies grain and geometry must then carry the
      finding alone.
    """
    def aspect(cluster):
        if not cluster or min(cluster) <= 0:
            return None
        return max(cluster) / min(cluster)

    aspects = [a for a in (aspect(stats.get("cluster_px_a")),
                           aspect(stats.get("cluster_px_b")))
               if a is not None]
    elongation = max(aspects) if aspects else 0.0
    moved = stats.get("translation_frac")
    frac, frac_a = stats.get("matched_frac"), stats.get("matched_frac_a")
    sliver = bool(
        elongation >= _FURNITURE_BAND_ASPECT
        or (elongation >= _FURNITURE_STATIC_ASPECT and moved is not None
            and moved < _FURNITURE_STATIC_TRANSLATION_FRAC)
        or (frac is not None and frac < _FURNITURE_MATCH_MAX_FRAC))
    partial = bool(
        not sliver and frac is not None and frac_a is not None
        and max(frac, frac_a) < _PARTIAL_MATCH_MAX_FRAC
        and stats.get("n_inliers", 0) >= _PARTIAL_MIN_INLIERS)
    return sliver, partial


def _pair_evaluator(candidates, keypoint_mode, retain_uncertain, max_pairs, caveats, bounded_cache=False, feature_store=None):
    """One process-local comparator and checkpoint connection; never shared."""
    mode = _check_keypoint_mode(keypoint_mode)
    engine = _make_detector()
    if engine is None:  # callers gate on panel_engine_status; belt and braces
        return (lambda pair: None), (lambda: None), (lambda panel, flipped: (np.empty((0, 2)), None))
    name, det, norm, cv2 = engine
    equalise = mode == KEYPOINT_MODE_HEQ and name == "SIFT"
    rootsift = mode != KEYPOINT_MODE_PLAIN and name == "SIFT"
    if mode != KEYPOINT_MODE_PLAIN and name != "SIFT":
        # RootSIFT is a transform of SIFT's histogram bins; ORB's binary
        # descriptors have none, and equalising without it would change
        # the tier's meaning under a different name. Say so, run plain.
        caveats.append(
            f"keypoint_mode {mode!r} needs SIFT; this build has only {name}, "
            "so the transformed tier ran in plain mode")
        mode = KEYPOINT_MODE_PLAIN

    experiments = active_experiments()
    feats: dict[str, tuple] = {}
    flip_feats: dict[str, tuple] = {}
    masked: dict[str, tuple] = {}
    masked_flip: dict[str, tuple] = {}
    mask_kept: dict[str, float] = {}

    low_det = _low_contrast_detector(cv2, name)

    from .prepared_images import eligibility as text_eligibility
    text_masks = {p.uid: text_eligibility(p, "transformed") for p in candidates}
    feature_metadata = {}
    channel_masks = {p.uid: text_eligibility(p, "channels") for p in candidates}

    def _detect(gray, mask, cache, uid: str, flipped=False) -> tuple:
        if equalise:
            eligible = text_masks[uid].valid(flip=flipped)
            if eligible is None or eligible.all():
                gray = cv2.equalizeHist(np.ascontiguousarray(gray))
            else:
                # Text must not change the contrast transform applied to the
                # retained specimen, even when descriptors avoid its location.
                histogram = np.bincount(gray[eligible], minlength=256).astype(float)
                cumulative = histogram.cumsum()
                nonzero = np.flatnonzero(histogram)
                if len(nonzero) > 1:
                    start = cumulative[nonzero[0]]
                    table = np.clip(np.rint((cumulative-start)*255/(cumulative[-1]-start)),0,255).astype(np.uint8)
                    gray = cv2.LUT(np.ascontiguousarray(gray), table)
        kps, des = _detect_scaled(det, gray, mask, cv2,
                                  2 if ("upsample_small" in experiments
                                        and min(gray.shape[:2]) < _UPSAMPLE_BELOW_PX) else 1)
        original_count = len(kps)
        keys_before = kps
        exclusion = text_masks.get(uid)
        if exclusion is not None:
            kps, des = exclusion.keypoints(kps, des, flip=flipped)
        if low_det is not None and len(kps) < _LOW_CONTRAST_MIN_KEYPOINTS:
            # Faint stain or dark field: look again below the default
            # contrast threshold (see `_LOW_CONTRAST_MIN_KEYPOINTS`).
            factor = 2 if ("upsample_small" in experiments
                           and min(gray.shape[:2]) < _UPSAMPLE_BELOW_PX) else 1
            kps2, des2 = _detect_scaled(low_det, gray, mask, cv2, factor)
            if "clahe_retry" in experiments:
                normalised = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
                    np.ascontiguousarray(gray))
                kps3, des3 = _detect_scaled(low_det, normalised, mask, cv2, factor)
                if len(kps3) > len(kps2):
                    kps2, des2 = kps3, des3
            original_count2 = len(kps2)
            keys_before2 = kps2
            if exclusion is not None:
                kps2, des2 = exclusion.keypoints(kps2, des2, flip=flipped)
            if len(kps2) > len(kps):
                kps, des = kps2, des2
                original_count = original_count2
                keys_before = keys_before2
        from .prepared_images import retain_feature_usage
        retain_feature_usage(by_uid[uid], 'transformed', exclusion, keys_before, kps,
                             flipped=flipped, chrome=mask is not None)
        feature_metadata[(uid, flipped)] = dict(
            sizes=np.array([k.size for k in kps], dtype=np.float32),
            original_count=original_count, retained_count=len(kps))
        if rootsift:
            des = _rootsift(des)
        pts = np.float32([kp.pt for kp in kps]) if kps else \
            np.empty((0, 2), np.float32)
        cache[uid] = (pts, des)
        return cache[uid]

    def features(panel: _PoolPanel, flipped: bool) -> Optional[tuple]:
        cache = flip_feats if flipped else feats
        if panel.uid not in cache:
            if feature_store is not None:
                from .within_parallel import load_features
                cache[panel.uid] = load_features(feature_store, panel.uid, flipped)
                return cache[panel.uid]
            gray = panel.gray()
            if gray is None:
                cache[panel.uid] = (np.empty((0, 2), np.float32), None)
            else:
                if flipped:
                    gray = np.ascontiguousarray(np.fliplr(gray))
                detect_mask = None
                if "masked_detection" in experiments:
                    eligible = text_masks[panel.uid].valid(flip=flipped)
                    if eligible is not None and not eligible.all() \
                            and eligible.shape == gray.shape[:2]:
                        detect_mask = np.ascontiguousarray(eligible.astype(np.uint8) * 255)
                _detect(gray, detect_mask, cache, panel.uid, flipped)
        if max_pairs == 0:
            cache[panel.uid] = cache.pop(panel.uid)
        return cache[panel.uid]

    features.metadata = feature_metadata

    def chrome_features(panel: _PoolPanel, flipped: bool) -> Optional[tuple]:
        """The same keypoints, with the panel's CHROME withheld.

        The second opinion behind `content_match_ratio`: whether a match
        survives once tick labels, panel letters, scale bars, instrument
        footers and painted annotation are taken off the table. Colour is
        preferred as input because the saturation signal only exists there.
        """
        cache = masked_flip if flipped else masked
        if panel.uid not in cache:
            gray = panel.gray()
            if gray is None:
                cache[panel.uid] = (np.empty((0, 2), np.float32), None)
            else:
                src = panel.color()
                mask = _chrome_mask(src if src is not None else gray, cv2)
                # How much of the panel the mask KEPT, recorded per panel so
                # `content_match_ratio` can be diagnosed from outside. A 0.0
                # ratio on a panel 26% kept is a mask that claimed the
                # evidence, not a match that rested on chrome, and without
                # this number the two are indistinguishable in the output.
                mask_kept[panel.uid] = _mask_kept_fraction(mask)
                if flipped:
                    gray = np.ascontiguousarray(np.fliplr(gray))
                    if mask is not None:
                        mask = np.ascontiguousarray(np.fliplr(mask))
                _detect(gray, mask, cache, panel.uid, flipped)
        if max_pairs == 0:
            cache[panel.uid] = cache.pop(panel.uid)
        return cache[panel.uid]

    refusal_tally = new_refusal_tally()

    def _note_refusal(pair_uids, attempts):
        # The attempt that got furthest speaks for the pair: most inliers,
        # then most candidates. A pair with too few candidates in every
        # direction is counted, never listed -- that is nearly every pair.
        direction, best = max(
            attempts, key=lambda t: (t[1].get("n_inliers", -1),
                                     t[1].get("n_candidates", -1)))
        reason = best.get("reason", "unrecorded")
        refusal_tally["pairs_refused"] += 1
        refusal_tally["by_reason"][reason] = refusal_tally["by_reason"].get(reason, 0) + 1
        if best.get("n_inliers", 0) >= _MIN_INLIERS_CORROBORATED:
            refusal_tally["near_misses"].append(
                {"a": pair_uids[0], "b": pair_uids[1], "attempt": direction, **best})
            if len(refusal_tally["near_misses"]) > 4 * _NEAR_MISSES_KEPT:
                refusal_tally["near_misses"].sort(
                    key=lambda r: (-(r.get("n_inliers") or 0), r["a"], r["b"]))
                del refusal_tally["near_misses"][_NEAR_MISSES_KEPT:]

    def _dims(panel) -> tuple:
        # The pixels actually compared, not the record: under `hires_pixels`
        # `gray()` is a larger rendition than the stream the record sizes, and
        # judging its keypoints against the stream's width loosened the
        # cluster and spread gates, inflated `translation_frac` and wrote a
        # `panel_px` no box fits (review 2026-10-01).
        g = panel.gray()
        if g is not None and getattr(g, "ndim", 0) >= 2:
            return (int(g.shape[1]), int(g.shape[0]))
        return (panel.p.get("width") or 1, panel.p.get("height") or 1)

    def compare_pair(a, b):
        # Independent tasks must not inherit another pair's OpenCV RNG state.
        cv2.setRNGSeed(0)
        dims_a, dims_b = _dims(a), _dims(b)
        fa, fb = features(a, False), features(b, False)
        inlier_points: dict = {}
        good_ab: list = []
        if fa[1] is not None and fb[1] is not None and len(fa[0]) >= 2 and len(fb[0]) >= 2:
            good_ab = _good_matches(fa[1], fb[1], norm, cv2, mode)
            if "symmetric_ratio" in experiments:
                good_ab = _union_matches(good_ab, _good_matches(fb[1], fa[1], norm, cv2, mode), cv2)
        pair_uids = (a.uid, b.uid)
        attempts: list[tuple[str, dict]] = [("forward", {})]
        refusal_tally["pairs_computed"] += 1
        stats = _match_once(fa, fb, dims_a, dims_b, norm, cv2,
                            gray_a=a.gray(), gray_b=b.gray(), mode=mode,
                            good=good_ab, inlier_sink=inlier_points,
                            valid_a=text_masks[a.uid].valid(), valid_b=text_masks[b.uid].valid(),
                            refusal=attempts[-1][1], experiments=experiments)
        flip = False
        reverse_floor = (_MIN_INLIERS_CORROBORATED if "symmetric_ratio" in experiments
                         else _MIN_INLIERS)
        if stats is None and len(good_ab) >= reverse_floor:
            # THE OTHER DIRECTION, for a pair that had enough candidate
            # correspondences to fit and failed a LATER gate. The 2-NN ratio
            # test is asymmetric (a query keypoint's two nearest TRAIN
            # neighbours), so a pair can clear every gate as b->a and fail
            # as a->b. MEASURED 2026-09-14 on `10.1038--nn.3070` Supp. Fig. 9
            # a/NoZymosan vs c/NoZymosan (one retina section shown under two
            # probes, per PubPeer): a->b 69 inliers at ratio 0.198, refused
            # by two thousandths; b->a 86 inliers at 0.262, a match. The pair
            # is re-labelled so the stats describe the direction that
            # matched. A pair with too few candidates forward is not retried:
            # that is nearly every pair, and the retry would double the
            # tier's cost for nothing.
            attempts.append(("reverse", {}))
            rev = _match_once(fb, fa, dims_b, dims_a, norm, cv2,
                              gray_a=b.gray(), gray_b=a.gray(), mode=mode,
                              inlier_sink=inlier_points,
                              valid_a=text_masks[b.uid].valid(), valid_b=text_masks[a.uid].valid(),
                              refusal=attempts[-1][1], experiments=experiments)
            if rev is not None:
                a, b, dims_a, dims_b, stats = b, a, dims_b, dims_a, rev
        if stats is None:
            # A mirrored copy defeats SIFT/ORB descriptors outright (measured:
            # 0 ratio-test survivors on a mirrored texture, 834 after flipping
            # back), so the flip is tried explicitly and reported as such.
            gb = b.gray()
            attempts.append(("flip", {}))
            fbf = features(b, True)
            good_flip = None
            if ("symmetric_ratio" in experiments and fa[1] is not None and fbf[1] is not None
                    and len(fa[0]) >= 2 and len(fbf[0]) >= 2):
                good_flip = _union_matches(_good_matches(fa[1], fbf[1], norm, cv2, mode),
                                           _good_matches(fbf[1], fa[1], norm, cv2, mode), cv2)
            stats = _match_once(
                features(a, False), fbf, dims_a, dims_b,
                norm, cv2, gray_a=a.gray(),
                gray_b=None if gb is None
                else np.ascontiguousarray(np.fliplr(gb)), mode=mode,
                good=good_flip, inlier_sink=inlier_points,
                valid_a=text_masks[a.uid].valid(), valid_b=text_masks[b.uid].valid(flip=True),
                refusal=attempts[-1][1], experiments=experiments)
            flip = stats is not None
        if stats is None:
            _note_refusal(pair_uids, attempts)
            return None
        stats["flip"] = flip
        stats["engine"] = name
        # What the one fitted transform does not explain: further regions of
        # the same two panels placed differently (`_additional_regions`).
        # Same frames as `stats`: a, and b mirrored when the match was a flip.
        _fa, _fb = features(a, False), features(b, flip)
        _gb = b.gray()
        more_regions = [] if _fa[1] is None or _fb[1] is None else _additional_regions(
            _fa[0], _fb[0], _good_matches(_fa[1], _fb[1], norm, cv2, mode),
            stats.get("affine"), dims_a, dims_b, cv2, gray_a=a.gray(),
            gray_b=_gb if _gb is None or not flip else np.ascontiguousarray(np.fliplr(_gb)),
            valid_a=text_masks[a.uid].valid(), valid_b=text_masks[b.uid].valid(flip=flip))
        if more_regions:
            stats["additional_regions"] = more_regions
        # THE SECOND OPINION: does the match survive with the chrome withheld?
        # Counted with `_raw_inliers`, NOT `_match_once`: this is a
        # measurement of how much of the match rests on content, and running
        # it back through eight accept/reject gates turned it into a boolean
        # that reported "failed a gate" as "no content" -- see `_raw_inliers`
        # for what that cost on the Masliah corpus.
        #
        # ACTED ON below, against the SAME inlier floor as the unmasked pass
        # (`_MIN_INLIERS`, 30) -- except a CORROBORATED low-inlier match,
        # which is judged on the surviving share (`_CONTENT_RATIO_MIN`, see
        # `_chrome_carried_the_match`). MEASURED 2026-08-19
        # on 105 workbench-labelled false-positive transformed_match groups:
        # a ratio cut at 0.30 demoted 21 of them and a masked-inlier floor of
        # 30 demoted 44; the ratio is kept as a diagnostic. Demote, never
        # drop -- a human can overturn chart_furniture, not a deletion.
        stats["n_inliers_masked"] = _raw_inliers(
            chrome_features(a, False), chrome_features(b, flip), norm, cv2,
            mode=mode)
        stats["keypoint_mode"] = mode
        stats["content_match_ratio"] = (
            None if not stats.get("n_inliers")
            else round(stats["n_inliers_masked"] / float(stats["n_inliers"]), 3))
        stats["mask_kept_frac_a"] = mask_kept.get(a.uid)
        stats["mask_kept_frac_b"] = mask_kept.get(b.uid)
        # Whether the recount above is admissible as a SECOND OPINION on this
        # pair, recorded next to it so a reader never has to infer it from the
        # ratio alone. See `_CHROME_RECOUNT_MIN_KEPT`.
        _kept = [k for k in (stats["mask_kept_frac_a"], stats["mask_kept_frac_b"])
                 if isinstance(k, (int, float))]
        stats["chrome_recount_admissible"] = (
            None if not _kept else bool(min(_kept) >= _CHROME_RECOUNT_MIN_KEPT))
        _da = _colour_direction(a.color(), cv2, text_masks[a.uid].valid())
        _db = _colour_direction(b.color(), cv2, text_masks[b.uid].valid())
        if _da is None or _db is None:
            stats["colour_angle_deg"] = None
            stats["colour_angle_note"] = (
                "abstained: " + ("neither panel carries" if _da is None and _db is None
                                 else "one panel does not carry")
                + " enough chromatic pixel area to compare colour")
        else:
            stats["colour_angle_deg"] = round(float(np.degrees(np.arccos(
                float(np.clip(float(_da @ _db), -1.0, 1.0))))), 1)
            stats["colour_angle_note"] = ""
        split_b = b.color()
        # The fit is into b's MIRRORED frame whenever the match was a flip,
        # whatever the text mode; outside `enforce` the split used to apply
        # it to an unflipped b and measure misaligned pixels.
        split_flip = flip
        if split_flip and split_b is not None:
            split_b = np.ascontiguousarray(split_b[:, ::-1])
        split = _overlay_split(a.color(), split_b,
                               np.array(stats["affine"], np.float64), cv2,
                               valid_a=text_masks[a.uid].valid(), valid_b=text_masks[b.uid].valid(flip=split_flip))
        if split is not None:
            stats["overlay_split"] = split
        # THE CHANNEL/OVERLAY QUESTION, measured on every pair and recorded
        # whether or not it decides anything: a grey (or single-channel)
        # panel beside the merge that contains it. Absent is never "not an
        # overlay" -- the block says `abstained` and why.
        from .prepared_images import retain_aligned_usage
        stats["channel_overlay"] = _channel_overlay.measure(
            a.color(), b.color(), stats.get("affine"), flip=flip,
            box_b=stats.get("inlier_box_b"),
            valid_a=channel_masks[a.uid].valid(), valid_b=channel_masks[b.uid].valid(),
            audit=lambda valid,error: retain_aligned_usage(a,b,'channels',valid,
                stats.get('affine'),flip=flip,stage='channel_overlay',error=error))
        # ... and the wider question, channel by channel: the same field with
        # a channel added or removed (green+DAPI beside the triple merge).
        # Recorded on every pair; it decides only with registration and
        # same figure, below.
        stats["channel_reshow"] = _channel_overlay.measure_reshow(
            a.color(), b.color(), stats.get("affine"), flip=flip,
            box_b=stats.get("inlier_box_b"),
            valid_a=channel_masks[a.uid].valid(), valid_b=channel_masks[b.uid].valid())
        # ... and in colour space (2026-10-24): one hue or colour plane beside
        # the panel that adds colour to it, by linear unmix. Recorded on every
        # pair; decides only with the same field of view and same figure.
        stats["channel_unmix"] = _channel_overlay.measure_unmix(
            a.color(), b.color(), stats.get("affine"), flip=flip,
            box_b=stats.get("inlier_box_b"),
            valid_a=channel_masks[a.uid].valid(), valid_b=channel_masks[b.uid].valid())
        geom = (
            f"Panel {b.uid} matches panel {a.uid} under a recovered "
            f"transform (rotation {stats['rotation_deg']} deg"
            + (", mirrored" if flip else "")
            + f", scale {stats['scale']}) with {stats['n_inliers']} "
            f"geometrically consistent {name} keypoints "
            f"(inlier ratio {stats['inlier_ratio']})."
        )
        # THE GRAIN QUESTION: same picture again, or same field photographed
        # again? Geometry alone cannot tell them apart, and the second is
        # ordinary practice (an overview and its detail) rather than
        # duplicated image data. Extracted so the decision can be tested on
        # the measured statistics directly, without a fixture that has to
        # reproduce them in pixels.
        frac = stats.get("matched_frac")
        same_src = stats.get("same_source")
        sliver, partial = _classify_match(stats)
        _angle = stats.get("colour_angle_deg")
        _charts = _chart_typed_panels(a, b)
        if _charts:
            # A MATCH BETWEEN CHARTS IS A SHARED PLOT TEMPLATE. Dan, 2026-09-12,
            # after hand-reviewing all 2,031 candidates of internal collection:
            # ~90% were charts, graphs and graphics, and "chart duplications are
            # exceedingly rare so not a concern if we have lower detection
            # threshold -- they are rare anyway". So the demotion is deliberately
            # AGGRESSIVE: one typed chart in the pair is enough, because a chart
            # aligned against anything is aligning on axes, legends and plot
            # furniture. Ordered first: the detector's own class is a more
            # specific statement about the panel than any of the pixel
            # statistics below.
            #
            # Demoted, never withheld: the pair stays in the record and stays
            # findable, so a duplicated graph is still DETECTED -- it simply
            # stops being a candidate a human must clear. That is what settles
            # the policy note in docs/datasets/rsiid.md.
            #
            # INERT WITHOUT PANEL TYPING. `panel_type` is written only by the
            # learned panel detector, which needs the operator-supplied ONNX.
            # `--panel-detector auto` (the default since v1.52.0) resolves to
            # it only when a model is installed; a run resolved to gutter
            # carries no types and this branch never fires (the internal collection
            # sweep, reviewed by hand, ran that way).
            kind, evidence = "chart_template", False
            _types = ", ".join(f"{q.uid} is {q.p.get('panel_type')}" for q in _charts)
            sentence = (
                geom + " The panel detector typed "
                + ("both panels" if len(_charts) == 2 else "one panel")
                + f" as a chart ({_types}). What two charts share is a plot "
                "template -- axes, ticks, legends, gridlines and titles set "
                "once -- and a duplicated graph is a rare class beside that. "
                "Reported for context; NOT duplication evidence."
            )
        elif (_angle is not None and _angle > _COLOUR_MAX_ANGLE_DEG
              and not _is_channel_reshow(stats, registered=True)
              and not _is_channel_unmix(stats, registered=True)):
            # Same structure, different COLOUR: two channels of one field, or
            # two figures built on one template and stained differently. The
            # pixels cannot be the same pixels, whatever the geometry says --
            # and the geometry says a great deal here, because the shared
            # headers and frames really do align. Demoted, never dropped: this
            # is the adjudicator's own `same_field_different_channel`, and a
            # demotion a human can overturn is recoverable where a deletion is
            # not. Ordered before the pixel statistics (after the chart class)
            # because it is the only test that can speak to a pair whose match
            # is entirely furniture INSIDE the panel, which the chrome mask's
            # edge-run rule does not reach.
            #
            # NOT when the channel-by-channel measurement says one panel's
            # channels reproduce inside the other's (`measure_reshow`): then
            # the same pixels ARE two colours -- a green channel and the
            # green+red merge that contains it sit ~45 deg apart -- and the
            # premise above is false. Those pairs go to the channel rule
            # below, which demotes only the same framing in the same figure;
            # a channel re-shown inside ANOTHER figure's merge stays evidence,
            # as that rule promises (review 2026-10-01). A re-show needs a
            # channel SHARED by both panels, so two figures that merely share
            # headers in different colours (the jneurosci case above) are not
            # exempted.
            kind, evidence = "same_field_independent_capture", False
            sentence = (
                geom + " The two panels are DIFFERENT COLOURS: their mean "
                f"chromatic directions differ by {_angle:.0f} deg (over "
                f"{_COLOUR_MAX_ANGLE_DEG:.0f} deg). The same pixels cannot be "
                "two colours, so this is one structure imaged in two channels "
                "or two figures sharing a template and a stain protocol -- "
                "the aligning content is the shared headers, frames and axes. "
                "Reported for context; NOT duplication evidence."
            )
        elif ((_is_channel_overlay(stats) or _is_channel_reshow(stats)
               or _is_channel_unmix(stats))
              and _same_parent_figure(a, b)):
            # ONE CHANNEL SHOWN BESIDE ITS OWN MERGE. The most common false
            # positive on internal collection (Dan, 2026-09-14, on
            # 10.1128--jvi.00651-17 Fig 3: grey alpha-NSP2 beside Overlay).
            # Every pixel gate above and below says "same pixels" -- and it
            # IS the same pixels, as one channel of the composite; that is
            # the figure's design. Before `sliver`/chrome/grain because none
            # of those can speak to a whole-panel re-show carrying full grain
            # (jvi: grain 0.949, which promoted it). SAME FIGURE ONLY: the
            # same channel appearing inside a merge in ANOTHER figure is a
            # real class (a grey field recoloured into a different claim),
            # so that stays evidence, tagged below.
            kind, evidence = "channel_overlay_reshow", False
            # WHICH verdict fired, so a reader (and a later audit) can tell
            # the v1.61 single-channel rule from the 2026-09-29 subset rule.
            stats["channel_overlay_path"] = (
                "single_vs_merge" if _is_channel_overlay(stats)
                else "channel_subset" if _is_channel_reshow(stats) else "colour_unmix")
            sentence = (
                geom + " " + (_channel_overlay.describe(stats["channel_overlay"])
                              if _is_channel_overlay(stats)
                              else _describe_reshow(stats["channel_reshow"])
                              if _is_channel_reshow(stats)
                              else _channel_overlay.describe_unmix(stats["channel_unmix"]))
                + " A channel shown beside its own overlay is the figure's "
                "design, not a reused result. Reported for context; NOT "
                "duplication evidence.")
        elif sliver:
            kind, evidence = "chart_furniture", False
            sentence = (
                geom + " The matched region is a narrow band ("
                f"{stats.get('cluster_px_b')} px, {frac:.0%} of the panel): "
                "that is a shared caption, running header, axis, legend or "
                "scale bar rather than a region of data. Shared "
                "rendered text is identical by design, so the high grain "
                "residual here says the type was set once, not that a "
                "result was reused. Reported for context; NOT duplication "
                "evidence."
            )
        elif _chrome_carried_the_match(stats) and not (
                "crop_siblings" in experiments and _crop_siblings(a, b)):
            # The unmasked match was real. The evidence was chrome: once
            # tick labels, panel letters, scale bars and instrument footers
            # are withheld, fewer than `_MIN_INLIERS` correspondences remain,
            # so the same floor that licensed the match now refuses it.
            # Same-figure crops must meet the same content evidence floor.
            kind, evidence = "chart_furniture", False
            sentence = (
                geom + " The match does not survive once tick labels, panel "
                "letters, scale bars and instrument chrome are withheld from "
                f"the keypoints ({stats['n_inliers_masked']} of "
                f"{stats.get('n_inliers')} inliers remain; "
                + (f"that is {stats.get('content_match_ratio')} of them, under "
                   f"{_CONTENT_RATIO_MIN}"
                   if stats.get("corroborated_low_inliers")
                   else f"floor is {stats.get('inlier_floor', _MIN_INLIERS)}")
                + "). The aligning content was the frame, not "
                "the specimen. Reported for context; NOT duplication "
                "evidence."
            )
        elif _same_parent_figure(a, b) and _boxed_inset(stats, a, b):
            # The overview outlines the region its enlargement shows: the
            # figure's design, said with a rectangle instead of words
            # (zoom_context.boxed_inset). Without the outline an enlarged
            # crop stays evidence -- one condition's field enlarged and
            # shown as another is the misconduct this tier exists for.
            kind, evidence = "explained_zoom", False
            sentence = (geom + " The overview outlines the region this enlargement "
                        "shows (a drawn box, found along "
                        f"{sum(v is not None and v >= 0.35 for v in stats['boxed_inset']['edges'].values())}"
                        " edges): an inset and its overview are one image shown "
                        "at two magnifications by design. Reported for context; "
                        "NOT duplication evidence.")
        elif same_src is False and not partial:
            kind, evidence = "same_field_independent_capture", False
            sentence = (
                geom + " The aligned pixels do NOT share high-frequency "
                f"grain (residual r = {stats['grain_residual_r']}), so these "
                "are two separate exposures of the same field rather than "
                "one image shown twice -- an overview and its detail, or "
                "two frames of one specimen. Reported for context; NOT "
                "duplication evidence."
            )
        elif (_document_role.reshow_only([a, b]) and not stats.get("flip")
                and abs(float(stats.get("rotation_deg") or 0.0)) < _RESHOW_MAX_ROTATION_DEG
                and max(float(stats.get("matched_frac") or 0.0),
                        float(stats.get("matched_frac_a") or 0.0)) >= _RESHOW_MIN_MATCHED_FRAC):
            kind, evidence = "supplement_reshow", False
            sentence = geom + _supplement_reshow_sentence([a, b])
        else:
            kind, evidence = "transformed_match", True
            sentence = geom + " Probabilistic evidence from image content, "
            sentence += "not byte identity."
            if (_is_channel_overlay(stats, registered=True)
                    or _is_channel_reshow(stats, registered=True)
                    or _is_channel_unmix(stats, registered=True)):
                # Measured as a channel inside a merge, but ACROSS figures
                # (or with no figure to attribute either panel to), or not
                # the same framing (moved, mirrored, rotated, rescaled): kept
                # as evidence, said in words, ranked after the unflagged
                # groups of its tier by `triage_rank`.
                stats["channel_overlay_cross_figure"] = True
                sentence += (" " + (_channel_overlay.describe(stats["channel_overlay"])
                                    if _is_channel_overlay(stats, registered=True)
                                    else _describe_reshow(stats["channel_reshow"])
                                    if _is_channel_reshow(stats, registered=True)
                                    else _channel_overlay.describe_unmix(stats["channel_unmix"]))
                             + " The single channel and the merge sit in "
                             "DIFFERENT figures (or cannot be attributed to "
                             "one), or are not one framing of the field (a "
                             "moved, mirrored, rotated or rescaled copy): a "
                             "channel re-shown that way needs the captions "
                             "read.")
            if partial and same_src is False:
                sentence += (
                    f" The matched region spans only "
                    f"{stats['matched_frac']:.0%} of the panel, so the grain "
                    f"residual (r = {stats['grain_residual_r']}) is measuring "
                    "mostly unrelated content and does NOT clear this: a "
                    "region duplication leaves the rest of the panel "
                    "genuinely different. Weaker than a whole-panel match; "
                    "the region should be inspected directly.")
            if stats.get("corroborated_low_inliers"):
                sentence += (
                    f" The fit rests on {stats['n_inliers']} geometrically "
                    f"consistent keypoints, below the usual floor of "
                    f"{_MIN_INLIERS}: a sparse field yields few keypoints per "
                    "unit area, so this match was admitted on the matched "
                    "region's own pixels agreeing (grain r = "
                    f"{stats.get('grain_residual_r')}, at or above "
                    f"{_GRAIN_SAME_SOURCE_MIN}), not on the count.")
            if same_src is True:
                sentence += (
                    f" The aligned region has high-frequency correlation "
                    f"r = {stats['grain_residual_r']}. Shared labels can also "
                    "produce this; scientific-content reuse requires visual "
                    "verification. Sharpness does not establish copying direction."
                )
        if retain_uncertain and not evidence:
            stats.setdefault("review_annotations", []).append({
                "reason": kind,
                "detail": "A legacy heuristic suggests a layout/channel/annotation explanation; this is unverified and remains available for review."})
            kind, evidence = "transformed_match", True
            sentence = geom + " Geometric agreement is retained for review; the alternative explanation is an annotation, not a clearance."
        from . import text_support
        if a.p.get('text_regions') or b.p.get('text_regions'):
            from .text_regions import pair_diagnostic
            support = pair_diagnostic(text_masks[a.uid], text_masks[b.uid],
                                      inlier_points, flip=flip)
            support.update(uid_a=a.uid, uid_b=b.uid)
            stats['text_support'] = support
        elif evidence and inlier_points:
            support = text_support.measure(
                text_support.localize(a.color()), text_support.localize(b.color()),
                inlier_points['a'], inlier_points['b'],
                floor=_MIN_INLIERS_CORROBORATED, flip=flip)
            if support['status'] == 'measured' and not support['would_demote']:
                box_b = stats['inlier_box_b']
                if flip:
                    width = b.color().shape[1]
                    box_b = [width-1-box_b[2],box_b[1],width-1-box_b[0],box_b[3]]
                support = text_support.measure(
                    text_support.localize(a.color(), stats['inlier_box_a']),
                    text_support.localize(b.color(), box_b),
                    inlier_points['a'], inlier_points['b'],
                    floor=_MIN_INLIERS_CORROBORATED, flip=flip)
            support.update(uid_a=a.uid, uid_b=b.uid)
            stats['text_support'] = support
            if support['demote']:
                kind, evidence = 'chart_furniture', False
                sentence = (geom + " OCR localizes the matching keypoints to text labels "
                            f"({support['text_inliers_both']} of {support['n_inliers']}); "
                            f"only {support['nontext_inliers']} non-text inliers remain "
                            "under the same transform. Retained as text-label context.")
        else:
            stats['text_support'] = dict(status='not_measured', reason='existing_context_or_inliers_unavailable',
                                         policy=text_support.POLICY, demote=False)
        return {
            "kind": kind,
            "duplication_evidence": evidence,
            "tier": 4,
            "panels": [a.uid, b.uid],
            "sources": [a.p.get("source", ""), b.p.get("source", "")],
            "placements": {a.uid: a.p.get("placements", []),
                           b.uid: b.p.get("placements", [])},
            "figure_labels": sorted(a.labels() | b.labels()),
            "spans_figures": _spans_figures([a, b]),
            "match_stats": stats,
            "n_pairs": 1,
            "low_texture_pair": bool(a.p.get("low_texture") or b.p.get("low_texture")),
            "sentence": sentence + ("" if not more_regions else (
                f" The same two panels also share {len(more_regions)} further region(s) "
                "under a different placement ("
                + "; ".join(f"{r['n_inliers']} keypoints, {r['offset_from_first_px']} px "
                            "from where the first transform puts it" for r in more_regions)
                + "): each is a separately positioned match and should be inspected "
                "as well as the boxed one.")),
        }

    # Unlimited enumeration must also be resumable. Cache measurements by pixels
    # and the metadata which affects classification; restore current placements
    # on read so a scratch path or prior occurrence can never become identity.
    from .search_checkpoint import SearchCheckpoint, array_hash
    from .text_support import signature as text_support_signature
    checkpoint = SearchCheckpoint("within-pairs") if max_pairs == 0 else None
    identities = {}
    def identity(panel):
        if panel.uid not in identities:
            identities[panel.uid] = {
                "uid": panel.uid, "gray": array_hash(panel.gray()),
                "color": array_hash(panel.color()), "labels": sorted(panel.labels()),
                "type": panel.p.get("panel_type"), "low_texture": panel.p.get("low_texture"),
                "width": panel.p.get("width"), "height": panel.p.get("height"),
                "parent": panel.p.get("parent_panel_id"), "doc": panel.doc,
                "text_regions": {k:v for k,v in (panel.p.get("text_regions") or {}).items() if k in ("sha256", "key")},
                "text_policy": text_masks[panel.uid].mode,
            }
        return identities[panel.uid]
    by_uid = {p.uid: p for p in candidates}
    from collections import OrderedDict
    pixels = OrderedDict()

    def evaluate(pair):
        a, b = (by_uid[uid] for uid in pair)
        if checkpoint is None:
            group = compare_pair(a, b)
        else:
            group = checkpoint.evaluate([mode, name, retain_uncertain, text_support_signature(), identity(a), identity(b)],
                                        lambda: compare_pair(a, b))
        if group is not None:
            current = {a.uid: a, b.uid: b}
            group["sources"] = [current[uid].p.get("source", "") for uid in group["panels"]]
            group["placements"] = {uid: current[uid].p.get("placements", []) for uid in group["panels"]}
        if max_pairs == 0 or bounded_cache:
            for panel in (a, b):
                pixels.pop(panel.uid, None)
                pixels[panel.uid] = panel
            while len(pixels) > 32:
                _, panel = pixels.popitem(last=False)
                panel._gray = panel._color = None
                panel._gray_loaded = panel._color_loaded = False
            for cache_ in (feats, flip_feats, masked, masked_flip):
                while len(cache_) > 32:
                    del cache_[next(iter(cache_))]
        return group

    def take_refusals() -> dict:
        """This evaluator's refusals since the last call, then reset. Pairs
        read back from the checkpoint are not recomputed and so not counted;
        `pairs_computed` says how many the tally covers."""
        out = merge_refusal_tally(new_refusal_tally(), refusal_tally)
        refusal_tally.update(new_refusal_tally())
        return out

    evaluate.take_refusals = take_refusals
    return evaluate, (checkpoint.close if checkpoint is not None else lambda: None), features


def _tier4_transformed(candidates: list[_PoolPanel],
                       skip_pairs: set[tuple[str, str]],
                       caveats: list[str],
                       max_pairs: int = _MAX_TRANSFORM_PAIRS,
                       keypoint_mode: str = KEYPOINT_MODE_PLAIN,
                       retain_uncertain: bool = False,
                       workers: int = 1, progress=None,
                       refusals: Optional[dict] = None) -> list[dict]:
    """Stable pair enumeration; identical scientific comparator in every worker.
    `refusals` receives which gate refused each compared pair (see
    `MATCH_REFUSALS`)."""
    # Byte-identical pairs are tier 2's -- when tier 2 can SEE them, i.e.
    # both carry the authors' original bytes (the same rule as
    # `_tier3_phash`; two identical PMC renders were compared by nobody).
    # An EMPTY sha on both sides is not byte identity, it is two records
    # that never had stream bytes (crops), and excluding those was the same
    # defect as in `_tier3_phash`.
    # One pass over the pairs: `_overlapping_siblings` is both a filter and
    # the count the caveat reports (it used to be a second full O(n^2) loop).
    pairs = []
    n_overlapping = 0
    for a, b in combinations(sorted(candidates, key=lambda m: m.uid), 2):
        overlapping = _overlapping_siblings(a, b)
        n_overlapping += overlapping
        if ((a.uid, b.uid) not in skip_pairs
                and not (a.p.get("content_sha256")
                         and a.p.get("content_sha256") == b.p.get("content_sha256")
                         and a.original_bytes and b.original_bytes)
                and not _crop_of_its_own_parent(a, b)
                and not _render_contains_placement(a, b)
                and not overlapping
                and not _alternate_rendition_pair(a, b)):
            pairs.append((a, b))
    if n_overlapping:
        caveats.append(
            f"{n_overlapping} pair(s) of overlapping crops of one parent were "
            "not compared: crops that share pixels match by construction")
    n_renditions = sum(
        1 for a, b in combinations(sorted(candidates, key=lambda m: m.uid), 2)
        if _alternate_rendition_pair(a, b))
    if n_renditions:
        caveats.append(
            f"{n_renditions} pair(s) between the PMC and publisher copies of one "
            "figure were not compared: two renditions of a figure match by "
            "construction; each copy is still compared within itself")
    if max_pairs > 0 and len(pairs) > max_pairs:
        # Nearest by perceptual hash first, so the budget drops the pairs
        # that look least alike rather than the ones with the highest xref.
        def _ham(pair):
            ha, hb = pair[0].p.get("phash"), pair[1].p.get("phash")
            try:
                return hamming64(ha, hb) if ha and hb else 64
            except (TypeError, ValueError):
                return 64
        pairs.sort(key=_ham)
        caveats.append(
            f"transformed-match budget: only the {max_pairs} candidate pairs "
            f"nearest by perceptual hash of {len(pairs)} were compared; this "
            "tier UNDER-counts and its coverage is PARTIAL"
        )
        pairs = pairs[:max_pairs]

    from .within_parallel import run_pairs
    return run_pairs(candidates, [(a.uid, b.uid) for a, b in pairs],
                     keypoint_mode, retain_uncertain, max_pairs,
                     workers=workers, progress=progress, caveats=caveats,
                     refusals=refusals)


#: Tier-6 pairs in flight at once when a device computes their maps; on the
#: CPU path pairs stay serial.
_OVERLAP_DEVICE_CONCURRENCY = 4
#: A paper with at least this many candidate sibling pairs computes its tier-6
#: maps on the device in its own process (`compute.overlap.LocalDevice`): one
#: CUDA initialisation instead of a broker round trip per pair.
_OVERLAP_LOCAL_MIN_PAIRS = 64
_OVERLAP_LOCAL_WORK_BYTES = 4 * 1024**3


def _overlap_execution(telemetry: dict):
    """Where tier 6's correlation maps are computed (`compute` workload
    `overlap`): a qualified accelerator under `auto`, the CPU otherwise. An
    EXPLICITLY requested device that is absent refuses the tier by name."""
    from ..compute.devices import resolve
    execution = resolve("overlap")
    telemetry["execution"] = {"device": execution.device, "requested": execution.requested,
                              "reason": execution.reason}
    return execution


def _tier6_local(execution, telemetry: dict, pair_bound: int):
    """The in-process device for a paper with many tier-6 pairs, or None (the
    broker then computes each pair, or the CPU when no device qualified)."""
    if (execution is None or not str(execution.device).startswith("cuda")
            or pair_bound < _OVERLAP_LOCAL_MIN_PAIRS):
        return None
    try:
        from ..compute.overlap import LocalDevice
        local = LocalDevice(execution.device, _OVERLAP_LOCAL_WORK_BYTES,
                            _OVERLAP_DEVICE_CONCURRENCY)
    except Exception as exc:  # noqa: BLE001 -- the broker path, and said so
        telemetry.setdefault("execution", {})["in_process"] = f"refused: {type(exc).__name__}: {exc}"
        return None
    telemetry.setdefault("execution", {})["in_process"] = True
    return local


def _tier6_overlap(candidates: list[_PoolPanel],
                   claimed: set[tuple[str, str]],
                   caveats: list[str],
                   telemetry: Optional[dict] = None) -> list[dict]:
    """Masked-NCC translation search between crops of ONE parent; see
    `overlap_field`. Every pair gets measured; only a pair over both the
    peak and the margin floor becomes a group, and the block is kept in
    `match_stats` so the exhibit and the audit can read the control.

    Per-panel work is done once per panel, not once per pair: the
    eligibility record (a file read, a sha256 check and a mask decode), the
    searched signal and its spectra (`overlap_field.Prepared`), and the
    sampling-usage audit -- a content-addressed ledger that depends only on
    the panel's shape and eroded mask, so repeating it per pair rewrote
    nothing. Pairs are visited in the same order as before, and `progress`
    (a `within_parallel.PaperProgress`) records the phase as `overlap`."""
    try:
        import cv2
    except ImportError:
        return []
    telemetry = {} if telemetry is None else telemetry
    execution = None
    local, local_tried = None, False
    by_parent: dict[tuple[str, str], list[_PoolPanel]] = {}
    from .figure_identity import parent_key
    for p in candidates:
        parent = parent_key(p.doc, p.p)
        if not p.crop_segment or parent is None:
            continue
        if p.p.get("panel_type") in _CHART_PANEL_TYPES:
            continue
        by_parent.setdefault(parent, []).append(p)
    pair_bound = sum(len(k) * (len(k) - 1) // 2 for k in by_parent.values())
    groups: list[dict] = []
    n_pairs = 0
    from collections import Counter
    refusals: Counter = Counter()
    from .text_regions import require_spatial_eligibility
    try:
        for kids in by_parent.values():
            # Each panel is prepared ONCE per parent (its blurred channel and
            # eroded mask depend on the panel alone; `measure` used to rebuild
            # both sides for every pair), and the pairs' maps are computed
            # after the loop -- concurrently when a device computes them.
            # Audits run here, in pair order, as they did inside `measure`.
            prepared: dict[str, Any] = {}
            jobs: list[tuple] = []
            for a, b in combinations(sorted(kids, key=lambda m: m.uid), 2):
                if (a.uid, b.uid) in claimed or _overlapping_siblings(a, b):
                    continue
                ca, cb = a.color(), b.color()
                if ca is None or cb is None:
                    continue
                n_pairs += 1
                from .prepared_images import eligibility
                ea, eb = eligibility(a, 'overlap'), eligibility(b, 'overlap')
                if ea.mode == 'enforce' and (ea.reason or eb.reason):
                    refusals['text_exclusion_incomplete'] += 1
                    continue
                if execution is None:
                    execution = _overlap_execution(telemetry)
                if not local_tried:
                    local_tried = True
                    local = _tier6_local(execution, telemetry, pair_bound)
                va, vb = ea.valid(), eb.valid()
                require_spatial_eligibility('overlap', va, vb)
                for panel, color, valid in ((a, ca, va), (b, cb, vb)):
                    if panel.uid not in prepared:
                        prepared[panel.uid] = _overlap_field.prepare(color, cv2, valid)
                pa, pb = prepared[a.uid], prepared[b.uid]
                if pa is not None and pb is not None and ea.mode == 'enforce':
                    from .eligibility_audit import capture, grid
                    from .prepared_images import retain_sampling_usage
                    for panel, safe in ((a, pa[1]), (b, pb[1])):
                        with capture(panel.gray().shape) as entries:
                            grid('overlap_filter_centers', safe, dict(radius=8,units='analysis pixels'))
                        retain_sampling_usage(panel, 'overlap', list(entries.values()))
                jobs.append((a, b, ca, cb, None if pa is None or pb is None else (pa, pb)))

            def run(job):
                counts: dict = {}
                if job[4] is None:
                    return None, counts
                return _overlap_field.measure_prepared(*job[4], execution=execution,
                                                       telemetry=counts, local=local), counts
            if execution is not None and execution.device != "cpu" and len(jobs) > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(_OVERLAP_DEVICE_CONCURRENCY) as pool:
                    measured = list(pool.map(run, jobs))
            else:
                measured = [run(job) for job in jobs]
            prepared.clear()
            for (a, b, ca, cb, _), (blk, counts) in zip(jobs, measured):
                _overlap_field.merge_telemetry(telemetry, counts)
                why = _overlap_field.refusal(blk)
                if why is not None:
                    refusals[why.split(":")[0].split("(")[0].strip()[:60]] += 1
                    continue
                ty, tx = blk["b_origin_in_a"]
                box_a, box_b = _overlap_field.overlap_boxes(ca.shape[:2], cb.shape[:2], ty, tx)
                stats = {
                    "engine": "masked_ncc",
                    "affine": blk["affine"], "flip": False,
                    "rotation_deg": 0.0, "scale": 1.0, "shear_deg": 0.0,
                    "n_inliers": None, "inlier_ratio": None,
                    "grain_residual_r": None, "grain_note": "not measured by this tier",
                    "matched_frac": round(blk["overlap_frac"], 3),
                    "matched_frac_a": round(blk["overlap_frac"], 3),
                    "inlier_box_a": box_a, "inlier_box_b": box_b,
                    "translation_frac": None,
                    "overlap_field": blk,
                }
                sentence = (
                    f"Panel {b.uid} and panel {a.uid} are one field of view shown "
                    f"twice with a shift: at the best translation their overlap "
                    f"({blk['overlap_frac']:.0%} of the smaller panel) correlates at "
                    f"r = {blk['peak']:.2f}, and the next-best translation outside "
                    f"{_overlap_field.SIDELOBE_RADIUS} px of it reaches only "
                    f"{blk['sidelobe']:.2f} (margin {blk['margin']:.2f}) -- the "
                    "agreement is specific to this alignment, not a repeating "
                    "pattern. Translation only, measured on the dominant colour "
                    "channel; probabilistic evidence, not byte identity."
                )
                groups.append({
                    "kind": "shared_field_overlap",
                    "duplication_evidence": True,
                    "tier": 6,
                    "panels": [a.uid, b.uid],
                    "sources": [a.p.get("source", ""), b.p.get("source", "")],
                    "placements": {a.uid: a.p.get("placements", []),
                                   b.uid: b.p.get("placements", [])},
                    "figure_labels": sorted(a.labels() | b.labels()),
                    "spans_figures": _spans_figures([a, b]),
                    "match_stats": stats,
                    "n_pairs": 1,
                    "sentence": sentence,
                })
    finally:
        if local is not None:
            local.close()
    if n_pairs:
        top = ", ".join(f"{n} {r}" for r, n in refusals.most_common(3))
        caveats.append(
            f"shared-field overlap: {n_pairs} sibling pair(s) searched over "
            f"every translation; {len(groups)} passed all three tests (peak >= "
            f"{_overlap_field.PEAK_MIN}, margin >= {_overlap_field.MARGIN_MIN}, "
            f"overlap <= {_overlap_field.OVERLAP_MAX_FRAC:.0%} of the panel and "
            f">= {_overlap_field.OVERLAP_MIN_SIDE_PX} px on both sides)"
            + (f"; refused: {top}" if top else ""))
    if telemetry.get("fallback_reasons"):
        n_fb = sum(telemetry["fallback_reasons"].values())
        first = next(iter(telemetry["fallback_reasons"]))
        caveats.append(
            f"shared-field overlap: {n_fb} pair(s) fell back from "
            f"{telemetry['execution']['device']} to the CPU map ({first}); the "
            "CPU map is the reference computation, so coverage is unchanged")
    return groups


#: Region gates for tier 5, applied to the REPEATED REGION rather than the
#: whole panel. MEASURED 2026-09-05 on the first 85 papers of
#: `image_discovery_2026-09`: `intra_panel_clone` fired on 33 (38.8%, format
#: alarm) with every one of 103 hits classed `photographic` by
#: `classify_panel_kind`, and 7 of 8 overlays drawn were a journal logo's two
#: letter C's, a Venn diagram cell against white, a colour bar's ends,
#: heat-map cells, a gel's kDa labels, the white gap between blot strips, and
#: two petri dishes at a 2x2 figure's row pitch. The classifier is paper-white
#: only and judges the whole composite; the clone lands in a rendered
#: sub-region of it. Each gate below is an existing rule pointed at the region.
_T5_MODAL_TOL = 4            # +-levels around the mode: JPEG'd flat fill
_T5_RENDERED_MODAL_FRAC = 0.5   # that much of the region within it = a fill
_T5_RENDERED_MAX_ENTROPY = 4.0  # bits; a micrograph is > 6, a fill < 4
_T5_GLYPH_TOP2 = _GLYPH_TOP2_MIN  # two levels hold the region = text/line art
_T5_SUBPANEL_SPAN = 0.4           # a box this wide or tall is a sub-panel
_T5_PERIOD_NCC = 0.85             # self-match at half offset = a scaffold
_T5_PERIOD_MIN_SHIFT = 6          # px; below this half-offset is the same spot
#: `clone_gates_v2`: the half-offset self-match counts as a scaffold only when
#: it is within this much of the claimed source->copy NCC. A periodic ruler
#: matches itself equally well at every multiple of its period; a pasted band
#: in a row of lanes matches its source far better than its neighbour lane.
#: Declared, not fitted: about the JPEG-noise spread of a true paste's NCC.
_T5_PERIOD_REL_MARGIN = 0.05
#: A figure that yields this many "clones" is a template (a logo's letters,
#: a tiled grid), the same reasoning as the sibling-clique demotion.
_T5_MAX_PER_FIGURE = 2


_T5_LOW_SIGNAL_STD = 12          # nearly uniform, dark or pale
_T5_REPLICATED_DIFF = 1.0        # mean |neighbour diff| along the replicated axis
_T5_MIN_GRAIN = 2.0              # high-pass residual std below this = rendered
_T5_SOLID_DARK, _T5_SOLID_LIGHT = 30, 225
_T5_MARKER_MAX_PX = 4000         # arrowheads, asterisks, scale bars are small
_T5_MARKER_SOLID_FRAC = 0.35
# A long arrow's bounding box is not small and contains plenty of real tissue,
# so the simple marker-area rule above cannot recognize it.  In the defining
# CMJ regression, the common black overlay is 20% of the box but supplies 77%
# of the A/B covariance; after withholding it the residual correlation is 0.64.
_T5_OVERLAY_MIN_FRAC = 0.08
_T5_OVERLAY_COV_FRAC = 0.65
_T5_OVERLAY_RESIDUAL_NCC = 0.75
_T5_OVERLAY_COMPONENT_FRAC = 0.70
_T5_OVERLAY_COMPONENT_FILL = 0.40


_T5_EDGE_STRENGTH = 25           # |neighbour difference| that counts as an edge
_T5_EDGE_RUN_FRAC = 0.7          # ... over this share of the region's extent
_T5_MIN_STRAIGHT_EDGES = 2


def _straight_edges(crop: np.ndarray) -> int:
    """How many full-length, axis-aligned straight edges cross the region."""
    if crop.ndim != 2 or min(crop.shape) < 8:
        return 0
    x = crop.astype(np.int16)
    dx = np.abs(np.diff(x, axis=1)) >= _T5_EDGE_STRENGTH   # vertical edges
    dy = np.abs(np.diff(x, axis=0)) >= _T5_EDGE_STRENGTH   # horizontal edges
    cols = int((dx.mean(axis=0) >= _T5_EDGE_RUN_FRAC).sum())
    rows = int((dy.mean(axis=1) >= _T5_EDGE_RUN_FRAC).sum())
    return cols + rows


_T5_TEXT_MIN_CHARS = 3
_T5_TEXT_MIN_CONF = 60
_T5_OCR_UPSCALE = 3              # OCR wants ~30 px glyphs; labels are ~10
_ocr_engine_state: dict[str, Any] = {}   # probed once per process


def _ocr_text_chars(crop: np.ndarray) -> tuple[int, bool]:
    """(alphanumeric characters OCR reads at >= 60% confidence, engine_ok).
    `engine_ok` False means the machine has no pytesseract -- a property of
    the installation, reported by the tier, never mistaken for 'no text'."""
    if not _ocr_engine_state:
        try:
            import pytesseract  # noqa: F401
            from PIL import Image  # noqa: F401
            pytesseract.get_tesseract_version()
            _ocr_engine_state["ok"] = True
        except Exception as exc:  # noqa: BLE001 -- named once, below
            _ocr_engine_state["ok"] = False
            _ocr_engine_state["reason"] = f"{type(exc).__name__}: {exc}"
    if not _ocr_engine_state.get("ok"):
        return 0, False
    try:
        import pytesseract
        from PIL import Image
        h, w = crop.shape[:2]
        im = Image.fromarray(crop).resize((w * _T5_OCR_UPSCALE, h * _T5_OCR_UPSCALE),
                                          Image.BICUBIC)
        data = pytesseract.image_to_data(im, config="--psm 6",
                                         output_type=pytesseract.Output.DICT)
        n = 0
        for txt, conf in zip(data.get("text") or [], data.get("conf") or []):
            try:
                c = float(conf)
            except (TypeError, ValueError):
                continue
            if c >= _T5_TEXT_MIN_CONF:
                n += sum(ch.isalnum() for ch in str(txt))
        return n, True
    except Exception:  # noqa: BLE001 -- an OCR fault is not text
        return 0, True


def _highpass_std(crop: np.ndarray) -> float | None:
    """Std of (crop - 3x3 box blur): pixel-scale grain, insensitive to
    shading. Pure numpy so it runs wherever the pHash tier runs."""
    if crop.ndim != 2 or min(crop.shape) < 5:
        return None
    x = crop.astype(np.float64)
    k = np.ones((3, 3)) / 9.0
    pad = np.pad(x, 1, mode="edge")
    blur = sum(pad[i:i + x.shape[0], j:j + x.shape[1]] * k[i, j]
               for i in range(3) for j in range(3))
    return float((x - blur)[1:-1, 1:-1].std())


def _ncc(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.shape != b.shape or a.size < 64:
        return None
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else None


def _annotation_overlay(gray: np.ndarray, regs: list[dict]) -> tuple[str, str] | None:
    """Recognize when an extreme-tone overlay, not the photograph, drives A/B.

    This deliberately evaluates both aligned boxes.  A dark biological feature
    alone is not enough: the same extreme pixels must dominate covariance and
    the remaining photographic pixels must fall below the detector's local-NCC
    support threshold.  The mask is only a diagnostic and is never persisted.
    """
    if len(regs) < 2:
        return None
    h, w = gray.shape[:2]
    crops = []
    for r in regs[:2]:
        x0, y0, x1, y1 = [int(v) for v in r.get("bbox") or (0, 0, 0, 0)]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return None
        crops.append(gray[y0:y1, x0:x1].astype(np.float64))
    if crops[0].shape != crops[1].shape or crops[0].size < 64:
        return None
    a, b = crops
    extreme = (((a < _T5_SOLID_DARK) & (b < _T5_SOLID_DARK)) |
               ((a > _T5_SOLID_LIGHT) & (b > _T5_SOLID_LIGHT)))
    share = float(extreme.mean())
    if share < _T5_OVERLAY_MIN_FRAC or (~extreme).sum() < 64:
        return None
    # Fluorescence signal can also be extreme white on black. An annotation
    # is one coherent, sparse glyph/line; biological puncta are scattered.
    from scipy.ndimage import label
    components, n_components = label(extreme)
    if not n_components:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    component_id = int(sizes.argmax())
    component = components == component_id
    coherent_share = float(component.sum() / extreme.sum())
    ys, xs = np.nonzero(component)
    box_area = int((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    component_fill = float(component.sum() / box_area)
    if (coherent_share < _T5_OVERLAY_COMPONENT_FRAC
            or component_fill > _T5_OVERLAY_COMPONENT_FILL):
        return None
    product = (a - a.mean()) * (b - b.mean())
    total = float(product.sum())
    if total <= 0:
        return None
    covariance_share = float(product[extreme].sum() / total)
    residual = _ncc(a[~extreme], b[~extreme])
    if (covariance_share >= _T5_OVERLAY_COV_FRAC and residual is not None
            and residual < _T5_OVERLAY_RESIDUAL_NCC):
        return (
            "annotation_overlay",
            f"one sparse connected overlay holds {coherent_share:.0%} of the "
            f"common solid black/white pixels ({share:.0%} of the two aligned "
            f"boxes), which supply {covariance_share:.0%} of their covariance; "
            f"after withholding that overlay the residual NCC is {residual:.2f} "
            f"(< {_T5_OVERLAY_RESIDUAL_NCC:.2f}): an arrow, scale bar, asterisk "
            "or other annotation drives the match, not copied photographic content",
        )
    return None


def _tier5_leaf(panel: "_PoolPanel", hit: dict) -> str | None:
    """Why this clone search ran on ONE panel rather than a composite, or None.

    Positive evidence only: a `crop_segment` (the harvest split its parent, so
    this is one of the pieces) or a legacy hit found inside a segmented
    sub-panel. An unsplit embedded stream is NOT a leaf -- `segment_gray`
    answers "one panel" for edge-flush montages too, which is the very case
    `bbox_is_a_sub_panel` exists for -- so it keeps every gate."""
    if panel is not None and panel.crop_segment:
        return "crop_segment"
    if (hit or {}).get("sub_panel"):
        return "searched_inside_segmented_sub_panel"
    return None


def _tier5_region_gate(gray: np.ndarray, hit: dict, text_prepared=False, valid=None,
                       leaf: bool = False, gates_v2: bool | None = None) -> tuple[str, str] | None:
    """Why a copy-move hit must NOT be reported, or None if it may be.

    `gates_v2` (default: the `clone_gates_v2` experiment) scopes two rules
    whose premises assume a clone is a small part of a COMPOSITE: with
    `leaf`, `bbox_is_a_sub_panel` does not run (a leaf has no sub-panels to
    repeat), and `periodic_scaffold` compares the half-offset self-match with
    the claimed full-offset match instead of with a fixed 0.85. MEASURED
    2026-09-12 (dense engine, 25 BioFors IDD blots): the v1 gates refused 6 of
    7 correctly localised fires, 5 as `bbox_is_a_sub_panel`, 3 periodic.

    Returns (reason, detail). Reasons: `bbox_is_a_sub_panel` (the copy's box
    covers more of the image than a pasted region can -- the mask-area cap
    in `copy_move`, applied to the bounding box), `rendered_fill` (the
    region is a JPEG'd flat fill: chart, heat-map cell, colour bar, blank
    membrane), `glyph_or_line_art` (two intensity levels hold the region:
    text, logo, ladder labels), or `annotation_overlay` (a common solid marker
    drives the match while the photographic residual does not)."""
    regs = hit.get("regions") or []
    if len(regs) < 2:
        return None
    if gates_v2 is None:
        gates_v2 = "clone_gates_v2" in active_experiments()
    h, w = gray.shape[:2]
    if valid is not None:
        # These legacy context diagnostics require whole rectangular samples
        # (straight lines, periodicity, connected annotation shape). Do not
        # reinterpret holes as background or score contaminated rectangles.
        from .sample_validity import neighborhood
        from .text_regions import TextExclusionIncomplete
        safe = neighborhood(valid, 1)
        boxes = [list(map(int,r['bbox'])) for r in regs[:2]]
        ax,ay,_,_ = boxes[0]
        bx,by,ex,ey = boxes[1]
        dx,dy = bx-ax,by-ay
        if abs(dx)+abs(dy) >= 2*_T5_PERIOD_MIN_SHIFT:
            hx,hy = bx-dx//2,by-dy//2
            if 0 <= hx and 0 <= hy and hx+ex-bx <= w and hy+ey-by <= h:
                boxes.append([hx,hy,hx+ex-bx,hy+ey-by])
        for x0,y0,x1,y1 in boxes:
            region = safe[max(0,y0):min(h,y1),max(0,x0):min(w,x1)]
            if not region.size or not region.all():
                raise TextExclusionIncomplete('clone_context: insufficient uncontaminated rectangular support')
        text_prepared = True
    from .copy_move import _MAX_AREA_FRACTION
    for r in ([] if (gates_v2 and leaf) else regs):
        x0, y0, x1, y1 = [int(v) for v in r.get("bbox") or (0, 0, 0, 0)]
        bw, bh = max(0, x1 - x0), max(0, y1 - y0)
        # Area at the cap, OR either dimension spanning most of the image:
        # both dish figures and the PLoS two-row figure sat at 22-25% by
        # area while spanning half the image's width -- a sub-panel's shape.
        if bw * bh >= _MAX_AREA_FRACTION * h * w or bw >= _T5_SUBPANEL_SPAN * w \
                or bh >= _T5_SUBPANEL_SPAN * h:
            return ("bbox_is_a_sub_panel",
                    f"the {r.get('role')} box covers {bw * bh / (h * w):.0%} of "
                    f"the image and {bw / w:.0%} x {bh / h:.0%} of its sides "
                    f"(caps {_MAX_AREA_FRACTION:.0%} area, {_T5_SUBPANEL_SPAN:.0%} "
                    "span); a match that large is a repeated sub-panel, the "
                    "figure's layout")
    sx0, sy0, sx1, sy1 = [int(v) for v in regs[0]["bbox"]]
    x0, y0, x1, y1 = [int(v) for v in regs[1].get("bbox") or regs[0]["bbox"]]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    crop = gray[y0:y1, x0:x1]          # the region itself, no margin: a thin
    if crop.size < 64:                 # gap between blot strips is a fill too
        return None
    # PERIODIC SCAFFOLD: a ruler's ticks, a ladder's rungs, a column of
    # "hsa-miR-" labels, a colour bar -- these match at the reported offset
    # AND at half of it, because they repeat every few pixels. A one-off
    # paste matches nowhere else. So the copy region is compared with the
    # image at HALF the source->copy displacement; a strong match there is
    # the scaffold, not a clone.
    dx, dy = (x0 - sx0), (y0 - sy0)
    if abs(dx) + abs(dy) >= 2 * _T5_PERIOD_MIN_SHIFT:
        hx, hy = x0 - dx // 2, y0 - dy // 2
        if 0 <= hx and 0 <= hy and hx + (x1 - x0) <= w and hy + (y1 - y0) <= h:
            half = gray[hy:hy + (y1 - y0), hx:hx + (x1 - x0)]
            ncc = _ncc(crop, half)
            full = None
            if gates_v2 and ncc is not None and ncc >= _T5_PERIOD_NCC:
                # The claimed match, measured the same way on the same window:
                # the copy box against the image at the full displacement.
                if 0 <= sx0 and 0 <= sy0 and sx0 + (x1 - x0) <= w and sy0 + (y1 - y0) <= h:
                    full = _ncc(crop, gray[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)])
            if ncc is not None and ncc >= _T5_PERIOD_NCC and (
                    full is None or ncc >= full - _T5_PERIOD_REL_MARGIN):
                return ("periodic_scaffold",
                        f"the copy region also matches the image at half its "
                        f"offset (NCC {ncc:.2f} at ({-dx // 2}, {-dy // 2}) px"
                        + (f", against {full:.2f} at the claimed offset" if full is not None else "")
                        + "): a repeating scale, ladder, label column or colour bar, "
                        "not a one-off paste")
    hist = (np.bincount(crop.ravel(), minlength=256)
            if crop.dtype == np.uint8
            else np.bincount(crop.ravel().astype(np.int64), minlength=256))
    mode = int(hist.argmax())
    lo, hi = max(0, mode - _T5_MODAL_TOL), min(255, mode + _T5_MODAL_TOL)
    modal_frac = float(hist[lo:hi + 1].sum() / crop.size)
    entropy = shannon_entropy_bits(crop)
    if modal_frac >= _T5_RENDERED_MODAL_FRAC or entropy < _T5_RENDERED_MAX_ENTROPY:
        return ("rendered_fill",
                f"{modal_frac:.0%} of the repeated region sits within "
                f"+-{_T5_MODAL_TOL} levels of one grey (entropy "
                f"{entropy:.1f} bits): a flat fill, not photographic tone")
    # LOW SIGNAL: the dark corner of a fluorescence field matches any other
    # dark corner. Nearly black and nearly uniform is not a pasted region.
    cmean, cstd = float(crop.mean()), float(crop.std())
    if cstd < _T5_LOW_SIGNAL_STD:
        # Dark OR pale: a near-black fluorescence corner and the pale
        # background of an in-situ section are the same non-feature.
        return ("low_contrast_region",
                f"the repeated region is nearly uniform (mean {cmean:.0f}, std "
                f"{cstd:.1f}): background, not a pasted feature")
    # REPLICATED EDGE: a panel resized or padded by repeating its border
    # column (row) carries a strip in which every column (row) is the same;
    # copy-move finds that strip matching itself a few pixels over.
    col_var = float(np.abs(np.diff(crop.astype(np.int16), axis=1)).mean())
    row_var = float(np.abs(np.diff(crop.astype(np.int16), axis=0)).mean())
    if min(col_var, row_var) < _T5_REPLICATED_DIFF and max(col_var, row_var) > 4 * max(min(col_var, row_var), 0.5):
        return ("replicated_edge",
                f"the repeated region's {'columns' if col_var < row_var else 'rows'} "
                f"are identical (mean neighbour difference "
                f"{min(col_var, row_var):.2f}): a border padded by repetition, "
                "not a pasted feature")
    # GRAIN: a photograph carries sensor noise at the pixel scale; a rendered
    # gradient (a Venn sphere, a shaded cartoon) carries only JPEG ringing.
    # The same test the keypoint tier's grain residual rests on, as a scalar.
    grain = _highpass_std(crop)
    if grain is not None and grain < _T5_MIN_GRAIN:
        return ("rendered_gradient",
                f"the repeated region has no pixel-scale grain (high-pass "
                f"std {grain:.2f}, floor {_T5_MIN_GRAIN}): rendered shading, "
                "not a photograph")
    # ANNOTATION MARKER: an arrowhead, asterisk or scale bar is a small,
    # solid black or white shape the authors stamped on every field.
    solid = float(((crop < _T5_SOLID_DARK) | (crop > _T5_SOLID_LIGHT)).mean())
    if crop.size <= _T5_MARKER_MAX_PX and solid >= _T5_MARKER_SOLID_FRAC:
        return ("annotation_marker",
                f"a small region ({crop.size} px) that is {solid:.0%} solid "
                "black or white: an arrowhead, asterisk or scale bar, not a "
                "pasted field")
    overlay = _annotation_overlay(gray, regs)
    if overlay is not None:
        return overlay
    # STRAIGHT-EDGE GRID: bar borders, heat-map strips and the gutter between
    # two panel columns are perfectly straight, axis-aligned edges running
    # the full height or width of the region. Tissue, membranes and cells
    # have none. Counted as columns (rows) where the gradient is strong over
    # most of the region's height (width).
    n_edges = _straight_edges(crop)
    if n_edges >= _T5_MIN_STRAIGHT_EDGES:
        return ("straight_edge_grid",
                f"{n_edges} full-length straight edge(s) run through the "
                "repeated region: rendered bars, heat-map strips or a panel "
                "gutter, not photographic content")
    # TEXT LABEL: "20 um", "Rax/GFP Dapi", a "90" beside a ladder -- printed
    # on every panel, so it repeats. Read, not guessed: OCR on the region.
    # Three outcomes, kept apart: text found (refuse), no text found (pass),
    # and NO ENGINE ON THIS MACHINE (pass, and the tier says so once).
    n_chars, engine_ok = (0, False) if text_prepared else _ocr_text_chars(crop)
    if engine_ok and n_chars >= _T5_TEXT_MIN_CHARS:
        return ("text_label",
                f"OCR reads {n_chars} character(s) in the repeated region: a "
                "printed label, scale legend or lane mark, not a pasted field")
    # Tolerant two-level test: mass near the two most common levels.
    order = np.argsort(hist)[::-1]
    a, b = int(order[0]), int(order[1])
    near = np.zeros(256, dtype=bool)
    for c in (a, b):
        near[max(0, c - _T5_MODAL_TOL):min(256, c + _T5_MODAL_TOL + 1)] = True
    top2_tol = float(hist[near].sum() / crop.size)
    if top2_tol >= _T5_GLYPH_TOP2:
        return ("glyph_or_line_art",
                f"two intensity levels hold {top2_tol:.0%} of the "
                "repeated region: text, a logo, or line art")
    return None


def _tier5_template_gate(groups: list[dict]) -> int:
    """A FIGURE THAT YIELDS MANY CLONES IS A TEMPLATE. The journal logo in
    `10.12659--msm.929149` produced eight, one per segmented letter; a tiled
    micrograph grid does the same. Same reasoning as the sibling-clique gate:
    reported, counted, and set aside as context. Returns how many were."""
    by_fig: dict[str, list[dict]] = {}
    for g in groups:
        uid = g["panels"][0]
        parent = uid.rsplit("-seg", 1)[0] if "-seg" in uid else uid
        by_fig.setdefault(parent, []).append(g)
    n = 0
    for parent, gs in by_fig.items():
        if len(gs) > _T5_MAX_PER_FIGURE:
            for g in gs:
                g["duplication_evidence"] = False
                g["kind_before_template_gate"] = g["kind"]
                g["kind"] = "repeated_template"
                g["sentence"] = (g.get("sentence") or "") + (
                    f" Set aside: this figure ({parent}) yielded {len(gs)} such "
                    "repeats, which is a template -- a logo, a tiled grid, a "
                    "lettered scaffold -- not several independent pastes.")
                n += 1
    return n


def _tier5_hybrid(pool: list[_PoolPanel], caveats: list[str],
                  excluded: list[dict], coverage: list[dict],
                  workers: int = 1, progress=None, engine="hybrid",
                  chart_boxes=None, parent_ids=None) -> list[dict]:
    """Retain verified transform candidates; legacy heuristics are annotations."""
    from .within_parallel import run_clones
    parents = (set(parent_ids) if parent_ids is not None
               else {str(p.p.get("parent_panel_id")) for p in pool if p.crop_segment})
    chart_boxes = chart_boxes or {}
    for panel in pool:
        if chart_boxes.get(panel.uid):
            excluded.append({"panel": panel.uid, "scope": "intra_panel_clone", "searched": True,
                             "reason": "chart_regions_masked",
                             "detail": (f"{len(chart_boxes[panel.uid])} chart-typed sub-panel(s) of this "
                                        "figure were masked out of its clone search")})
    from . import clone_gate
    gate_on = clone_gate.EXPERIMENT in active_experiments()
    def candidates():
        for panel, result, error in run_clones(pool, workers=workers, progress=progress, engine=engine,
                                               chart_boxes=chart_boxes):
            if error:
                caveats.append(f"intra_panel_clone: {panel.uid} search failed: {error}")
                coverage.append({"panel": panel.uid, "searched": False, "complete": False, "reason": error})
                excluded.append({"panel": panel.uid, "scope": "intra_panel_clone",
                                 "reason": error, "searched": False})
                continue
            gray = panel.gray()
            record = {"panel": panel.uid, "searched": result["searched"],
                      "reason": result["reason"], "complete": result.get("complete", result["searched"]),
                      "search": result["coverage"],
                      "matches": len(result["hits"])}
            coverage.append(record)
            if not result["searched"]:
                excluded.append({"panel": panel.uid, "scope": "intra_panel_clone",
                                 "reason": result["reason"], "searched": False})
            refused: dict[str, int] = {}
            on_parent = panel.uid in parents or panel.p.get("panel_id") in parents
            capped: set[int] = set()
            if gate_on and not on_parent:
                # REVIEW CAP: of the hits every rule passed, the panel keeps
                # the `max_per_panel` that `clone_gate.rank_score` orders
                # first; the rest are counted, never silently dropped.
                standing = [i for i, h in enumerate(result["hits"])
                            if h.get("clone_gate") and not h["clone_gate"]["refused"]]
                cap = clone_gate.MAX_PER_PANEL
                if cap and len(standing) > cap:
                    order = sorted(standing, key=lambda i: (-clone_gate.rank_score(
                        result["hits"][i]["clone_gate"]["features"], result["hits"][i]), i))
                    capped = set(order[cap:])
            for index, hit in enumerate(result["hits"]):
                if on_parent:
                    hit["review_annotations"].append({"reason": "segmented_parent",
                        "detail": "This parent has proposed subpanels; repeated layout or uncertain segmentation requires review."})
                if gate_on:
                    # `clone_gate_v3`: refuse by the first named rule. A hit
                    # the worker did not measure is kept, and said so: an
                    # unmeasured hit is not a refused one.
                    verdict = hit.get("clone_gate")
                    reasons = ([r["reason"] for r in verdict["refused"]] if verdict
                               else [])
                    if on_parent:
                        # The legacy engine searched leaves only; the leaves
                        # of this parent are in the pool and searched.
                        reasons.insert(0, "segmented_parent_leaves_searched")
                    if index in capped:
                        reasons.append("panel_review_cap")
                    if verdict is None:
                        hit["review_annotations"].append({"reason": "clone_gate_not_measured",
                            "detail": "clone_gate_v3 is on but this hit carries no measurement."})
                    if reasons:
                        refused[reasons[0]] = refused.get(reasons[0], 0) + 1
                        continue
                # Translation-specific gates cannot judge a rotated/resized pair.
                # Even for translations these describe alternatives, not innocence.
                # `region_gate` records which of three facts holds, so triage
                # can tell a clone that passed every gate from one no gate
                # could judge (both carry no gate annotation).
                hit["region_gate"] = "not_applicable"
                if not hit["flip"] and abs(hit["rotation_deg"]) < 1 and abs(hit["scale"] - 1) < .02:
                    from .prepared_images import eligibility, retain_sampling_usage
                    from .text_regions import TextExclusionIncomplete
                    leaf = _tier5_leaf(panel, hit)
                    if leaf:
                        hit["leaf_basis"] = leaf
                    try:
                        annotation = _tier5_region_gate(gray, hit, valid=eligibility(panel,'clones').valid(),
                                                        leaf=leaf is not None)
                        hit["region_gate"] = "annotated" if annotation else "passed"
                    except TextExclusionIncomplete as exc:
                        annotation = ('clone_context_incomplete', str(exc))
                        retain_sampling_usage(panel,'clones',[],error=str(exc))
                    if annotation:
                        hit["review_annotations"].append({"reason": annotation[0], "detail": annotation[1]})
                hit["review_annotations"].extend(panel.p.get("review_annotations", []))
                if panel.p.get("panel_type"):
                    hit["review_annotations"].append({"reason": "panel_type", "detail": panel.p["panel_type"]})
                yield {"kind": "intra_panel_clone", "duplication_evidence": True,
                               "tier": 5, "panels": [panel.uid],
                               "sources": [panel.p.get("source", "")],
                               "placements": {panel.uid: panel.p.get("placements", [])},
                               "figure_labels": sorted(panel.labels()), "spans_figures": False,
                               "match_stats": hit, "n_pairs": 1,
                               "pair_scope": "regions_within_one_panel", "sentence": hit["sentence"]}
            if gate_on:
                n = sum(refused.values())
                record["clone_gate"] = {"version": clone_gate.VERSION, "refused": refused,
                                        "kept": len(result["hits"]) - n}
                if n:
                    excluded.append({"panel": panel.uid, "scope": "intra_panel_clone", "searched": True,
                                     "reason": "clone_gate_refused", "clone_gate": refused,
                                     "detail": (f"{n} of {len(result['hits'])} verified region pair(s) refused "
                                                f"by clone_gate v{clone_gate.VERSION}: "
                                                + ", ".join(f"{k} {v}" for k, v in sorted(refused.items())))})
    from .clone_identity import deduplicate
    return deduplicate(candidates(), pool)


def _tier5_copy_move(pool: list[_PoolPanel], caveats: list[str],
                     excluded: list[dict], workers: int = 1, progress=None) -> list[dict]:
    """Tier 5, `intra_panel_clone`: a region of ONE panel pasted from
    elsewhere in the SAME panel.

    Every other tier compares DISTINCT panels, so the canonical western-blot
    manipulation -- a band cloned from one lane into another on a single
    membrane -- is invisible to all of them. In the PubPeer ground truth
    that mechanism is 88 of 236 alleged figures. `copy_move.detect_copy_move`
    is exact on synthetic ground truth and carries its own gates (montage
    pitch, chart flatness, paper-white, shape); see its docstring for the
    four measured calibration passes and the fire rate they reached
    (PubPeer 18/50, other 1/40). OPT-IN via `copy_move=True` until the
    adjudicated fire rate is measured on the same split.

    Runs over `pool` -- every eligible panel, not only the keypoint pool --
    because a low-texture blot is exactly the target class and is what the
    perceptual exclusions withhold. Rendered whole-figure regions are not in
    `pool`, which is right: a whole figure's repeated sub-panels are its
    layout, not a paste.

    A group here names ONE panel. `n_pairs` is 1 -- one (source, copy) pair
    of REGIONS -- and `pair_scope` says so, so a reader dividing
    `n_duplicate_pairs` by anything knows what was counted.
    """
    groups: list[dict] = []
    n_searched = 0
    # Leaves only: a composite that was split into `crop_segment` children
    # is searched through its children, not also as a whole -- the whole is
    # where a rendered sub-region's repeat gets reported as a clone.
    parents = {str(p.p.get("parent_panel_id")) for p in pool
               if p.crop_segment and p.p.get("parent_panel_id")}
    leaves = [p for p in pool if p.uid not in parents and p.p.get("panel_id") not in parents]
    from .within_parallel import run_clones
    observations = run_clones(leaves, workers=workers, progress=progress, engine="legacy")
    for panel, hit, error in observations:
        if error:
            caveats.append(f"intra_panel_clone: {panel.uid} was not searched ({error})")
            continue
        gray = panel.gray()
        n_searched += 1
        if not hit.get("found"):
            continue
        from .prepared_images import eligibility, retain_sampling_usage
        from .text_regions import TextExclusionIncomplete
        leaf = _tier5_leaf(panel, hit)
        if leaf:
            hit["leaf_basis"] = leaf
        try:
            refused = _tier5_region_gate(gray, hit, valid=eligibility(panel,'clones').valid(),
                                         leaf=leaf is not None)
            hit["region_gate"] = "passed"
        except TextExclusionIncomplete as exc:
            # Preserve the spatially verified clone; this auxiliary context
            # measurement could not be made, not evidence against the clone.
            refused = None
            hit["region_gate"] = "not_applicable"
            hit.setdefault('review_annotations',[]).append(dict(reason='clone_context_incomplete',detail=str(exc)))
            retain_sampling_usage(panel,'clones',[],error=str(exc))
        if refused is not None:
            excluded.append({"panel": panel.uid, "scope": "intra_panel_clone",
                             "reason": refused[0], "detail": refused[1]})
            continue
        stats = {k: hit.get(k) for k in (
            "offset", "area_px", "mean_ncc", "flat_fraction", "region_std",
            "regions", "scale_searched", "sub_panel", "panel_kind",
            "segmentation_uncertain", "review_annotations", "margins_trimmed",
            "region_gate", "leaf_basis") if k in hit}
        groups.append({
            "kind": "intra_panel_clone",
            "duplication_evidence": True,
            "tier": 5,
            "panels": [panel.uid],
            "sources": [panel.p.get("source", "")],
            "placements": {panel.uid: panel.p.get("placements", [])},
            "figure_labels": sorted(panel.labels()),
            "spans_figures": False,
            "match_stats": stats,
            "n_pairs": 1,
            "pair_scope": "regions_within_one_panel",
            "sentence": hit.get("sentence", ""),
        })
    if pool and not n_searched:
        caveats.append("intra_panel_clone: no panel's pixels could be loaded, "
                       "so nothing was searched inside any panel")
    if groups and _ocr_engine_state and not _ocr_engine_state.get("ok"):
        caveats.append("intra_panel_clone: the text-label gate did not run "
                       f"(no OCR engine: {_ocr_engine_state.get('reason', '')[:80]}); "
                       "a repeated printed label may be reported as a clone")
    _tier5_template_gate(groups)
    return groups


def _seam_channel(panels: list[_PoolPanel], excluded: list[dict],
                  text_coverage: dict) -> list[dict]:
    """`blot_seam_channel` experiment: a straight-seam LOCALISER on blot panels.

    Runs `blot_seam.seam_candidate` on every Blots-typed panel and on every
    untyped panel `blot_seam.blot_like` admits, and emits ONE context group
    per panel whose top vertical seam is isolated. NEVER duplication
    evidence: the seam score does not separate cut blots from their task
    negatives (BioFors CSTD image-level AUC 0.53 for isolation, 0.61-0.64 for
    the peak score), so this is a pointer for a reviewer already looking at
    the panel, licensed only by its localisation lift -- an isolated top seam
    lands on the annotated cut 56% of the time held out against an 11%
    random-line null (`docs/datasets/clone-tier-2026-10-01.md`). Typed
    non-blot panels are skipped; refusals are named in `excluded`."""
    from .blot_seam import blot_like, seam_candidate
    from .prepared_images import eligibility, eligible_panels
    from .text_regions import TextExclusionIncomplete
    groups: list[dict] = []
    seen: set[str] = set()
    for panel in eligible_panels(panels, "seams", text_coverage):
        if panel.uid in seen:
            continue
        seen.add(panel.uid)
        ptype = panel.p.get("panel_type")
        if ptype is not None and str(ptype) != "Blots":
            continue
        gray = panel.gray()
        if gray is None:
            excluded.append({"panel": panel.uid, "scope": "splice_seam_candidate",
                             "reason": "pixels_unavailable", "searched": False})
            continue
        basis = "panel_type:Blots"
        if ptype is None:
            color = panel.color()
            admitted, why = blot_like(color if color is not None else gray)
            if not admitted:
                continue
            basis = why
        try:
            cand = seam_candidate(gray, valid=eligibility(panel, "seams").valid())
        except TextExclusionIncomplete as exc:
            excluded.append({"panel": panel.uid, "scope": "splice_seam_candidate",
                             "reason": "seam_context_incomplete", "detail": str(exc),
                             "searched": False})
            continue
        if not cand["searched"]:
            excluded.append({"panel": panel.uid, "scope": "splice_seam_candidate",
                             "reason": "seam_not_searched", "detail": cand["reason"],
                             "searched": False})
            continue
        if not cand["found"]:
            continue
        stats = {k: v for k, v in cand.items() if k not in ("searched", "found", "reason", "box")}
        stats.update(eligibility_basis=basis,
                     regions=[{"role": "seam", "bbox": cand["box"]}])
        g = {"duplication_evidence": False, "tier": 5, "panels": [panel.uid],
             "sources": [panel.p.get("source", "")],
             "placements": {panel.uid: panel.p.get("placements", [])},
             "figure_labels": sorted(panel.labels()), "spans_figures": False,
             "match_stats": stats, "n_pairs": 0, "pair_scope": "one_line_within_one_panel",
             "sentence": (f"The strongest straight vertical discontinuity in this blot panel "
                          f"runs down column {cand['position']} (coherence "
                          f"{cand['coherence']:.2f}, {cand['isolation'] or 0:.1f}x the next "
                          "line). Context for a reviewer, not evidence: a cut, a splice "
                          "or a lane boundary all produce one.")}
        g["kind"] = "splice_seam_candidate"
        groups.append(g)
    return groups


# ---------------------------------------------------------------------------
# Harvest plumbing
# ---------------------------------------------------------------------------


def _harvest_pdf(pdf_path: Path, out_dir: Path, max_panels: int,
                 segment_montages: bool = False,
                 panel_detector: str = GUTTER,
                 panel_detector_onnx: str | None = None,
                 reassemble_tiles: bool = False,
                 adjacent_caption_labels: bool = False,
                 stencil_art: bool = False,
                 figure_map_sink: dict | None = None,
                 ) -> tuple[dict, list[str], dict | None]:
    """(panel harvest, caption texts, figure map) for one PDF, never raising.

    `figure_map_sink`, when given, receives a deep copy of a SUCCESSFUL
    figure map as `extract_figures` returned it (before `extract_panels`
    reads it) plus the directory it wrote into, so the image track can write
    `figures/figures.json` from this pass instead of walking and rendering
    the document a second time (`image_track._write_figure_captions`).

    The figure map is returned as well as consumed, because the caller needs
    the same caption-anchored crops to build the `rendered_region` channel --
    re-running `extract_figures` there would render every page a second time.

    Figure-caption mapping is best-effort: if `extract_figures` fails, the
    placements simply carry no figure attribution (tier 1 then routes reuse
    to `outside_figures` instead of accusing), and the failure is recorded
    in the harvest's warnings.

    A file fitz cannot open at all is a RETURNED refusal carrying
    `unreadable: True` (`extract_panels` stopped raising on garbage bytes),
    so that flag -- not an exception -- is what selects the pdfplumber
    fallback. Watching for the exception instead left the fallback
    unreachable, silently downgrading every MuPDF-unreadable PDF from
    "byte-identity evidence only" to "not examined". If the fallback also
    refuses, the ORIGINAL refusal stands: it names the primary engine's
    failure, which is the more useful fact.

    MuPDF format complaints on stderr (broken structure trees, malformed
    ICC profiles) are NOT that case. extract_panels records them as
    warnings on a successful harvest. Routing those papers here would
    drop every perceptual tier on documents that already decoded.
    """
    captions: list[str] = []
    figs = None
    fig_warning = ""
    fig_notes: list[str] = []
    try:
        figs = extract_figures(pdf_path, out_dir=out_dir / "figmap",
                               render_pages=False)
        fig_notes = [
            w for w in (figs.get("warnings") or [])
            if isinstance(w, str) and w.startswith("MuPDF format note:")
        ]
        if figs.get("success"):
            captions = [f.get("caption", "") for f in figs.get("figures", ())
                        if f.get("caption")]
            if figure_map_sink is not None:
                import copy
                figure_map_sink.update(result=copy.deepcopy(figs),
                                       out_dir=str(out_dir / "figmap"))
        else:
            figs = None
    except Exception as exc:  # noqa: BLE001 - mapping is optional, harvest is not
        figs = None
        fig_warning = (
            f"figure-caption mapping failed ({type(exc).__name__}); "
            "placements carry no figure attribution"
        )
    try:
        harvest = extract_panels(pdf_path, out_dir=out_dir,
                                 figures_result=figs, max_panels=max_panels,
                                 segment_montages=segment_montages,
                                 panel_detector=panel_detector,
                                 panel_detector_onnx=panel_detector_onnx,
                                 reassemble_tiles=reassemble_tiles,
                                 adjacent_caption_labels=adjacent_caption_labels,
                                 stencil_art=stencil_art)
    except Exception as exc:  # noqa: BLE001 - a harvest never raises at a caller
        harvest = {
            "success": False, "unreadable": True,
            "error": (f"panel harvest of {pdf_path.name} raised "
                      f"{type(exc).__name__}: {exc}; this document's panels "
                      "are UNKNOWN, not absent"),
            "panels": [], "n_panels": 0, "n_skipped": {}, "warnings": [],
        }
    if not harvest.get("success") and harvest.get("unreadable"):
        fallback = extract_panels_pdfplumber(pdf_path, max_panels=max_panels)
        if fallback.get("success"):
            fallback.setdefault("warnings", []).insert(
                0,
                f"PyMuPDF could not read {pdf_path.name} "
                f"({harvest.get('error', 'unreadable')}); the pdfplumber "
                "fallback harvested its raw streams instead")
            harvest = fallback
    if fig_warning and harvest.get("success"):
        harvest.setdefault("warnings", []).append(fig_warning)
    if fig_notes:
        dest = harvest.setdefault("warnings", [])
        for note in fig_notes:
            if note not in dest:
                dest.append(note)
    return harvest, captions, figs


def _refusal(harvest: dict) -> dict:
    """The pass-through refusal shape for an unreadable/engine-less harvest.

    Deliberately carries NO counting keys: `n_duplicate_groups: 0` on a
    paper whose panels were never read would let ignorance impersonate a
    clean result -- the exact shape-conflation this repo's invariants ban.
    """
    out = {
        "success": False,
        "severity": INDETERMINATE,
        "error": harvest.get("error", "panel harvest failed"),
        "warnings": harvest.get("warnings", []),
        "methodology": (
            "analyze_paper_images: no comparison ran. The failure is "
            "named in `error`; it is a property of this installation or "
            "this file, not evidence about the paper."
        ),
        "explanation": (
            "This paper's panels are UNKNOWN, not absent, and no "
            "duplication verdict is issued."
        ),
    }
    for key in ("panels_unavailable", "unreadable", "engine_status",
                "paper_id", "pdf"):
        if key in harvest:
            out[key] = harvest[key]
    return out


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


#: The per-panel index a CROSS-paper pass needs, written beside the panel
#: PNGs. Deliberately on disk and NOT in the returned dict: this tool's result
#: goes straight into a model's context through the MCP wrapper, and 200
#: panels of hashes is several thousand tokens of material no model will ever
#: reason about. On disk it is free and it is complete.
PANEL_INDEX = "panel_index.json"


def _relpath(out_root: Path, image_path: str) -> str:
    from .panels import panel_image_relpath
    try:
        return panel_image_relpath(Path(out_root).parent, image_path) if image_path else ""
    except (OSError, ValueError):
        return ""


def _write_panel_index(out_root: Path, paper_id: str,
                       panels: list, warnings: list) -> None:
    """Record every harvested panel's identity hashes for the corpus index.

    Without this the cross-paper screen can only see papers some OTHER
    pipeline happened to describe, and a furniture stream in an undescribed
    paper is invisible -- which reads as "no shared streams" rather than "not
    looked at". A write failure is a NAMED warning, never a silent skip, for
    the same reason.
    """
    try:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / PANEL_INDEX).write_text(json.dumps({
            "paper_id": paper_id,
            "panels": [{"uid": p.uid, "doc": p.p.get("source_document") or p.doc,
                        "panel_id": p.p.get("panel_id", ""),
                        "content_sha256": p.p.get("content_sha256", ""),
                        "phash": p.p.get("phash"),
                        "acquisition": p.p.get("acquisition", ""),
                        # A crop has no PNG of its own; without these two a
                        # reviewer cannot be SHOWN it. See `materialise_crops`.
                        "source_identity": p.p.get("source_identity"),
                        "skip_reason": p.p.get("skip_reason"),
                        "warnings": p.p.get("warnings", []),
                        "occurrence_revision": p.p.get("occurrence_revision"),
                        "visibility_unresolved": p.p.get("visibility_unresolved", False),
                        "placements": p.p.get("placements", []),
                        "crop_box": p.p.get("crop_box"),
                        "parent_panel_id": p.p.get("parent_panel_id"),
                        # A `tile_composite` names the strips it was pasted
                        # from and the seam ratio that licensed the paste;
                        # without these a reviewer shown `tile_p4_g1.png`
                        # cannot tell what it is or trace it to the page.
                        "member_panel_ids": p.p.get("member_panel_ids"),
                        "seam_ratio_median": p.p.get("seam_ratio_median"),
                        "seam_ratio_max": p.p.get("seam_ratio_max"),
                        # Learned detector outputs (None when it did not run).
                        "panel_type": p.p.get("panel_type"),
                        "panel_type_confidence": p.p.get("panel_type_confidence"),
                        "segmenter": p.p.get("segmenter"),
                        # WHERE the panel is, not only what it is. This index
                        # is the FALLBACK surface -- per
                        # `webapp_index.image_channel` the detector ran and
                        # wrote an index but no result survived on 369 of 370
                        # cerebrolysin papers -- so for most papers it is the
                        # only thing a reviewer's client can read, and it
                        # could prove the panel existed without saying which
                        # figure or page it came from.
                        "doc_role": p.p.get("doc_role", "unknown"),
                        "pages": sorted({pl["page"] for pl in
                                         (p.p.get("placements") or [])
                                         if pl.get("page") is not None}),
                        "figure_labels": sorted({
                            pl["figure_label"] for pl in
                            (p.p.get("placements") or [])
                            if pl.get("figure_label")}),
                        "image_path": p.p.get("image_path", ""),
                        # The same path RELATIVE to the paper directory, and
                        # the pixel size: a run happens in a work copy that
                        # is deleted afterwards, so the absolute path dangles
                        # (all 3,012 in masliah_subset, 2026-10-01), and
                        # without the size `tiny` cannot be audited without
                        # opening every PNG. Read through
                        # `panels.resolve_panel_image`.
                        "image_relpath": _relpath(out_root, p.p.get("image_path", "")),
                        "width": p.p.get("width"), "height": p.p.get("height"),
                        # `hires_pixels`: which pixels the perceptual/keypoint
                        # tiers actually saw for this panel, when substituted.
                        "pixel_source": p.p.get("pixel_source"),
                        "text_regions": p.p.get("text_regions"),
                        "text_analysis_image": p.p.get("text_analysis_image"),
                        # Raw-stream proof (Phase 6): the bytes fitz hands
                        # over vs the bytes the authors embedded.
                        "raw_stream_sha256": p.p.get("raw_stream_sha256"),
                        "passthrough": p.p.get("passthrough"),
                        "stream_filter": p.p.get("stream_filter"),
                        "alias_xrefs": p.p.get("alias_xrefs")}
                       for p in panels],
        }), encoding="utf-8")
    except OSError as exc:
        warnings.append(
            f"the panel index could not be written ({type(exc).__name__}); "
            "this paper will be ABSENT from any cross-paper screen built "
            "from it, which is not the same as having nothing in common "
            "with the corpus")


def materialise_crops(paper_dir: str | Path,
                      uids: Iterable[str] | None = None) -> dict:
    """Write a PNG for each `crop_segment` panel, so a reviewer can SEE it.

    A crop's pixels live in its parent's PNG -- the segmentation contract is
    "re-croppable from the parent's saved PNG", and `_PoolPanel.gray()` does
    exactly that in memory. Nothing wrote them out, so every image path an
    adjudication prompt printed for a segment pointed at a file that did not
    exist. MEASURED on the Masliah corpus: 1,744 of 1,744 segment references
    in firing groups, i.e. ALL of them. A model told to open those images
    correctly returns `insufficient_evidence` every time, so the whole
    segmented run was unreviewable while looking reviewable.

    ON DEMAND, not during the sweep: only the groups somebody actually reads
    need pixels on disk, which is ~170 papers rather than ~930.

    Returns `{"written": [...], "failed": [{"panel_id", "reason"}]}`. A crop
    that could NOT be written is named, never silently absent -- the caller
    puts it in the prompt's gaps block, because a reviewer who cannot tell
    "the paper shows nothing here" from "we failed to write the file" will
    manufacture a verdict out of our own gap.
    """
    paper_dir = Path(paper_dir)
    panels_dir = paper_dir / "panels"
    written: list[str] = []
    failed: list[dict] = []
    index_path = panels_dir / PANEL_INDEX
    try:
        records = json.loads(index_path.read_text(encoding="utf-8"))["panels"]
    except (OSError, ValueError, KeyError) as exc:
        return {"written": [], "failed": [{
            "panel_id": "*", "reason": (
                f"the panel index at {index_path} could not be read "
                f"({type(exc).__name__}); no crop could be written and the "
                "segment panels of this paper CANNOT be shown to a reviewer")}]}

    wanted = None if uids is None else {u.split(":", 1)[-1] for u in uids}
    by_id = {r.get("panel_id"): r for r in records}
    try:
        import cv2
    except ImportError:
        return {"written": [], "failed": [{
            "panel_id": "*",
            "reason": "OpenCV is absent, so no crop could be written"}]}

    for pid, rec in by_id.items():
        if not pid or (wanted is not None and pid not in wanted):
            continue
        if rec.get("image_path"):
            continue                     # has its own PNG already
        box, parent_id = rec.get("crop_box"), rec.get("parent_panel_id")
        out = panels_dir / f"{pid}.png"
        if out.exists():
            written.append(str(out))
            continue
        if not box or len(box) != 4 or not parent_id:
            failed.append({"panel_id": pid, "reason": (
                "no crop_box/parent recorded, so its pixels cannot be "
                "reconstructed")})
            continue
        parent_rec = by_id.get(parent_id) or {}
        parent_path = parent_rec.get("image_path") or \
            str(panels_dir / f"{parent_id}.png")
        image = cv2.imread(str(parent_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            failed.append({"panel_id": pid, "reason": (
                f"the parent panel {parent_id} could not be read from "
                f"{parent_path}")})
            continue
        r0, c0, r1, c1 = (int(v) for v in box)
        h, w = image.shape[:2]
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            failed.append({"panel_id": pid, "reason": (
                f"crop_box {box} does not fit the parent's {w}x{h} pixels")})
            continue
        if not cv2.imwrite(str(out), image[r0:r1, c0:c1]):
            failed.append({"panel_id": pid,
                           "reason": f"the crop could not be written to {out}"})
            continue
        written.append(str(out))
    return {"written": written, "failed": failed}


def _tile_reassembly_summary(requested: bool, harvests: list) -> dict:
    """Whether strip-sliced figures were pasted back together, and how many.

    `mode` "off" says the pass was not asked for, so a paper whose figures
    are all `tile_member` strips reads as "not reassembled", never as
    "nothing to reassemble". Counts are summed over every harvested
    document; the per-document counters stay in each harvest's
    `n_skipped` (`n_tile_composites`, `n_tile_groups_discontinuous`,
    `n_tile_groups_full_page`, `tile_groups_refused`).
    """
    if not requested:
        return {"mode": "off"}
    out = {"mode": "on", "n_composites": 0, "n_groups_discontinuous": 0,
           "n_groups_full_page": 0, "groups_refused": {}}
    for _name, h in harvests:
        sk = h.get("tile_reassembly") or {}
        out["n_composites"] += int(sk.get("n_tile_composites", 0) or 0)
        out["n_groups_discontinuous"] += int(sk.get("n_tile_groups_discontinuous", 0) or 0)
        out["n_groups_full_page"] += int(sk.get("n_tile_groups_full_page", 0) or 0)
        for reason, n in (sk.get("tile_groups_refused") or {}).items():
            out["groups_refused"][reason] = out["groups_refused"].get(reason, 0) + int(n)
    return out


def _panel_detector_summary(segment_montages: bool, panel_detector: str,
                            detector_status: dict | None,
                            pool: list) -> dict:
    """What segmentation/typing ran, said in one block a reader can check.

    `mode` is "off" when no segmentation pass ran at all (so "no types"
    reads as "not asked", never as "found nothing"); in learned mode the
    model identity, the classes the MODEL declares, and how many panels
    were typed are recorded beside the answer they shaped.
    """
    if not segment_montages:
        return {"mode": "off", "segmenter": None}
    out: dict = {"mode": panel_detector, "segmenter": panel_detector}
    if panel_detector != LEARNED:
        return out
    typed = [m for m in pool if m.p.get("panel_type")]
    by_type: dict[str, int] = {}
    for m in typed:
        by_type[str(m.p["panel_type"])] = by_type.get(str(m.p["panel_type"]), 0) + 1
    detections = [m.p.get("detection") for m in pool if m.p.get("detection")]
    out.update({
        "weights_sha256": (detector_status or {}).get("weights_sha256", ""),
        "weights_path": (detector_status or {}).get("weights_path", ""),
        "model_id": next((d.get("model_id") for d in detections if d.get("model_id")), None),
        "n_panels_detected_on": len(detections),
        "n_panels_typed": len(typed),
        "types": dict(sorted(by_type.items())),
        "n_crops_learned": sum(1 for m in pool if m.crop_segment
                               and m.p.get("segmenter") == LEARNED),
        # Figures the detector saw boxes in but did not split, cut by the
        # gutter splitter instead (`panels._segment_one`); counted so a
        # learned run says how often it was really a gutter run.
        "n_gutter_fallbacks": sum(1 for d in detections
                                  if (d.get("fallback") or {}).get("segmenter")),
        "n_gutter_fallback_crops": sum(1 for m in pool if m.crop_segment
                                       and m.p.get("segmenter") == GUTTER),
    })
    return out


from .image_resources import managed_run


@managed_run
class _StageClock:
    """Wall seconds per analysis stage, kept in `analysis_progress.json` as
    `stage_wall_seconds` (and so in the result's `execution`). Timing only:
    no answer reads it. Before 2026-10-01 everything outside the text, pair
    and clone stages was one unmeasured remainder -- 25-59% of a paper."""

    def __init__(self):
        self._now = time.monotonic
        self.last = self._now()
        self.seconds: dict[str, float] = {}
        self.progress = None

    def mark(self, stage: str) -> None:
        now = self._now()
        self.seconds[stage] = round(self.seconds.get(stage, 0.0) + now - self.last, 3)
        self.last = now
        if self.progress is not None:
            self.progress.state["stage_wall_seconds"] = dict(self.seconds)


def analyze_paper_images(
    pdf_path: str | Path | None,
    out_dir: str | Path | None = None,
    stated_reuse: bool = False,
    max_panels: int = 200,
    si_pdfs: Optional[list] = None,
    main_identified: bool = True,
    paper_dir: str | Path | None = None,
    captions: Optional[list] = None,
    furniture_sha256: Optional[set] = None,
    segment_montages: bool = False,
    include_supplements: bool = False,
    rendered_regions: bool = False,
    copy_move: bool = False,
    clone_engine: str = "legacy",
    max_pairs: int | None = None,
    image_workers: int = 1,
    panel_detector: str = "auto",
    panel_detector_onnx: str | None = None,
    reassemble_tiles: bool = False,
    keypoint_mode: str = KEYPOINT_MODE_PLAIN,
    low_texture_keypoints: bool = True,
    hires_pixels: bool = False,
    adjacent_caption_labels: bool = False,
    stencil_art: bool = False,
    figure_map_sink: Optional[dict] = None,
    panel_classifier: str = "off",
    panel_classifier_onnx: str | None = None,
) -> dict:
    """Detect duplicated image panels within one paper's documents.

    Args:
        pdf_path: the main PDF.
        out_dir: where panel PNGs / figure crops go (default:
            `<paper_dir>/panels`).
        stated_reuse: the paper SAYS it re-shows panels (a stated
            representative image, a re-printed blot). Caps the whole result
            at `indeterminate` -- re-showing a stated image is not
            duplication evidence.
        max_panels: harvest budget per document (truncation is announced).
        si_pdfs: supplementary-information PDFs to pool with the main PDF.
        paper_dir: when given, supplement containers and loose images in it
            are harvested into the pool as well.
        captions: figure caption strings, scanned for reuse language
            ("representative", "re-probed", "as in Fig ..."); a match adds a
            named caveat and drops one severity tier even when
            `stated_reuse` was not set.
        furniture_sha256: content hashes known to be publisher furniture
            because they appear in SEVERAL UNRELATED papers -- compute with
            `image_corpus.screen_corpus_furniture`. Panels carrying one are
            withheld from every tier and listed in `excluded`. This catches
            the class the within-paper screen cannot see: an advert or
            society mark placed only twice per paper, which looks exactly
            like a paper showing one image twice until you look at the
            corpus. A hash shared across unrelated papers cannot be evidence
            about any one of them.
        segment_montages: split a multi-panel composite on its gutters and
            compare the SUB-PANELS as well as the whole stream. A six-panel
            figure arrives as ONE embedded stream, so without this a
            duplication BETWEEN panels of one figure is invisible by
            construction -- which is exactly how
            `10.1007--s12035-017-0742-9` kept three cross-panel duplications
            through a sweep that fired on the paper for something else.
        panel_detector: which splitter `segment_montages` uses -- `"auto"`
            (default since v1.52.0: `learned` when a model is configured,
            else `gutter`, said in a warning), `"gutter"`
            (projection profiles) or `"learned"` (the ONNX panel detector,
            which also TYPES every eligible panel as Blots / Graphs /
            Microscopy / ...; class names come from the model file). Learned
            mode on a machine without the model REFUSES the paper
            (`panels_unavailable`), never falls back to gutters: the same
            flags must mean the same detector everywhere.
        panel_detector_onnx: explicit model path; default is the
            `METASCIENCE_PANEL_DETECTOR_ONNX` environment variable.
        low_texture_keypoints: let panels the texture gate would withhold
            from every tier (`low_texture_blot_channel_uncalibrated`) enter
            the KEYPOINT tier only, with any match tagged `low_texture_pair`.
            The pHash tier still refuses them. ON by default since v1.52.0
            (RSIID: pairs found 66 -> 80 of 440, no new false positives);
            see `docs/datasets/rsiid.md`.
        reassemble_tiles: paste each strip-sliced photograph back into one
            `tile_composite` panel (perceptual tiers only) instead of
            withholding its strips; see `panels._reassemble_tiles`. Default
            FALSE, and the harvest output is then byte-identical.
        keypoint_mode: how the transformed tier prepares descriptors and
            selects matches -- `"plain"` (raw SIFT, 2-NN ratio; the default,
            byte-identical to every earlier run), `"rootsift_g2nn"` (RootSIFT
            descriptors + G2NN selection, no equalisation; the candidate
            under measurement) or `"heq_rootsift_g2nn"` (the same after
            global histogram equalisation; helps tight low-contrast crops,
            HURTS assembled figures -- see `KEYPOINT_MODES`). A stamp flag.
            The RANSAC fit and all gates are unchanged in every mode.
        include_supplements: harvest SI PDFs and loose supplement media into
            the same pool as the main PDF. Default FALSE: two copies of the
            same SI (NIHMS + publisher MOESM) are byte-identical streams
            across documents, and MEASURED on Masliah 2026-08-19 that class
            was 149 of 295 evidence groups. Pass True to compare SI.
        figure_map_sink: a dict that receives the main PDF's figure map
            (see `_harvest_pdf`); the result is unchanged. Not a stamp flag.

    Returns:
        dict with `severity` (hard-capped at `highly_suspicious`, delivered
        quarantined), `duplicate_groups` (tiers strongest first, each with a
        plain-language sentence), `outside_figures`, `excluded` (every
        withheld panel, by name), `tiers_not_run`, and the three DISTINCT
        counting keys `n_duplicate_groups` / `n_duplicate_pairs` /
        `n_panels_implicated`. An unreadable file or missing engine returns
        the refusal shape instead (no counting keys at all).
    """
    if clone_engine not in CLONE_ENGINES:
        raise ValueError("clone_engine must be legacy, hybrid, hybrid_core or hybrid_fast")
    if clone_engine == "hybrid_fast" and copy_move:
        _require_gate_for_fast_clones()
    if max_panels < 0 or (max_pairs is not None and max_pairs < 0):
        raise ValueError("Panel and pair limits must be nonnegative; zero means unlimited")
    # NO PDF IS A LEGAL INPUT since 2026-09-02: a paper that reached us as
    # XML only can still carry fetched PMC figure renders (`pmc_figures/`),
    # and 18 of the 69 Masliah PubPeer positives were exactly that. The
    # main harvest is then absent (not empty) and the renders are the only
    # document; with neither, this is a refusal.
    pdf_path = Path(pdf_path) if pdf_path else None
    if pdf_path is None and paper_dir is None:
        return quarantine(_refusal({
            "error": "no PDF and no paper_dir: nothing to harvest",
            "warnings": ["analyze_paper_images was given no document at all"]}),
            _QUARANTINE_REASON)
    out_root = Path(out_dir) if out_dir else (
        (pdf_path.parent if pdf_path is not None else Path(paper_dir)) / "panels")
    clock = _StageClock()
    # The model the run was GIVEN: probing only the environment variable made
    # every status file say "no model configured" beside `mode: learned`.
    status = panel_engine_status(panel_detector_onnx)
    from .panels import resolve_panel_detector
    panel_detector, auto_note = resolve_panel_detector(panel_detector, panel_detector_onnx)
    learned = bool(segment_montages) and panel_detector == LEARNED
    keypoint_mode = _check_keypoint_mode(keypoint_mode)
    if panel_classifier not in ("off", "learned"):
        from .panels import unavailable_result
        bad = unavailable_result("this paper")
        bad["error"] = (f"panel_classifier={panel_classifier!r} is not one of "
                        f"('off', 'learned'); nothing was examined.")
        return quarantine(_refusal(bad), _QUARANTINE_REASON)
    if segment_montages and panel_detector not in (GUTTER, LEARNED):
        from .panels import unavailable_result
        bad = unavailable_result("this paper")
        bad["error"] = (f"panel_detector={panel_detector!r} is not one of "
                        f"('gutter', 'learned'); nothing was examined.")
        return quarantine(_refusal(bad), _QUARANTINE_REASON)
    detector_status: dict | None = None
    if learned:
        from .panel_detector import panel_detector_status
        detector_status = panel_detector_status(panel_detector_onnx)
        status["engines"] = [e for e in status["engines"]
                             if e.get("engine") != "panel_detector"] + [detector_status]
        status["learned_panel_detector_available"] = detector_status["available"]
        if not detector_status["available"]:
            from .panels import unavailable_result
            bad = unavailable_result("this paper")
            bad["engine_status"] = status
            bad["error"] = (
                "The learned panel detector was requested (--panel-detector "
                f"learned) but is unavailable on this machine: "
                f"{detector_status['reason']}. The paper was NOT examined -- a "
                "property of this installation, NOT of the paper; the run "
                "refuses rather than silently splitting on gutters under the "
                f"same flags. Install: {detector_status['install']}")
            return quarantine(_refusal(bad), _QUARANTINE_REASON)

    clock.mark("setup")
    caveats: list[str] = []
    warnings: list[str] = []
    if auto_note and segment_montages:
        warnings.append(auto_note)
    documents: list[dict] = []
    caption_pool: list[str] = [c for c in (captions or []) if c]
    #: An empty sha256 is the harvest's "unknown", not a value -- a bare
    #: membership test against it would withhold every panel whose bytes we
    #: never hashed.
    furniture = {s for s in (furniture_sha256 or ()) if s}

    harvests: list[tuple[str, dict]] = []
    main_harvest: dict = {}
    #: Bound BEFORE the branch: a paper with no PDF (PMC renders only) never
    #: enters it, and the rendered-region channel below reads this. An
    #: unbound name there would be a crash on exactly the papers the image
    #: track exists to keep covering.
    main_figs: dict | None = None
    if pdf_path is not None:
        main_harvest, main_caps, main_figs = _harvest_pdf(
            pdf_path, out_root, max_panels, segment_montages,
            panel_detector, panel_detector_onnx,
            reassemble_tiles=reassemble_tiles,
            adjacent_caption_labels=adjacent_caption_labels,
            stencil_art=stencil_art,
            **({"figure_map_sink": figure_map_sink} if figure_map_sink is not None else {}))
        if not main_harvest.get("success"):
            return quarantine(_refusal(main_harvest), _QUARANTINE_REASON)
        caption_pool.extend(main_caps)
        harvests.append((pdf_path.name, main_harvest))
        # `unknown`, not `main`, when the caller could not identify the main
        # document: a paper shipping its text as XML and only its supplements
        # as PDFs makes the largest SUPPLEMENT the fallback pick, and stamping
        # that `main` tells a reviewer the opposite of the truth.
        documents.append({"path": str(pdf_path),
                          "role": "main" if main_identified else "unknown",
                          "n_panels": main_harvest.get("n_panels", 0),
                          "n_eligible": main_harvest.get("n_eligible", 0),
                          "n_skipped": main_harvest.get("n_skipped", {}),
                          # PER DOCUMENT, because the budget is per document:
                          # a truncated SI and a truncated main PDF bound
                          # different claims, and one number for the paper
                          # could not say which was cut.
                          "truncated": bool(main_harvest.get("truncated")),
                          # Coverage experiments' summaries, present only
                          # when the lever ran (`panels.extract_panels`).
                          **{k: main_harvest[k] for k in
                             ("strip_panels", "hairline_identity", "scan_crops")
                             if k in main_harvest}})

    # PMC figure renders, whenever they were fetched -- not gated by
    # `include_supplements`, because they are the paper's own figures, not
    # its supplement. Their channel bars them from the byte-identity tiers.
    pmc_manifest = (Path(paper_dir) / "pmc_figures" / "manifest.json"
                    if paper_dir is not None else None)
    if pmc_manifest is not None and pmc_manifest.is_file():
        try:
            pmc = harvest_pmc_figures(paper_dir, out_dir=out_root / "pmc",
                                      segment_montages=segment_montages,
                                      max_files=max_panels,
                                      panel_detector=panel_detector,
                                      panel_detector_onnx=panel_detector_onnx)
        except Exception as exc:  # noqa: BLE001 - never let renders kill the run
            pmc = None
            documents.append({"path": str(pmc_manifest.parent), "role": "pmc_render",
                              "error": f"{type(exc).__name__}: {exc}"})
            warnings.append(f"PMC figure harvest failed ({type(exc).__name__}); "
                            "the fetched renders are UNKNOWN, not absent")
        if pmc and pmc.get("success"):
            harvests.append(("pmc_figures", pmc))
            caption_pool.extend(
                str(r.get("caption") or "") for r in
                (json.loads(pmc_manifest.read_text(encoding="utf-8")).get("figures") or [])
                if isinstance(r, dict) and r.get("caption"))
            documents.append({"path": str(pmc_manifest.parent), "role": "pmc_render",
                              "n_panels": pmc.get("n_panels", 0),
                              "n_eligible": pmc.get("n_eligible", 0),
                              "n_skipped": pmc.get("n_skipped", {}),
                              "truncated": bool(pmc.get("truncated"))})
        elif pmc is not None:
            documents.append({"path": str(pmc_manifest.parent), "role": "pmc_render",
                              "error": pmc.get("error", "unreadable")})
            warnings.append("PMC figure renders could not be harvested: "
                            f"{pmc.get('error', 'unreadable')}")

    # Publisher figure renders (`publisher_figures/`), the same way. The
    # channel existed from 2026-09-02 and no harvest consumed it; these are
    # the highest-resolution copies the system holds (Elsevier median 1,644
    # px, Cell 2015 measured 2905 vs the PDF's 1743).
    pub_manifest = (Path(paper_dir) / "publisher_figures" / "manifest.json"
                    if paper_dir is not None else None)
    if pub_manifest is not None and pub_manifest.is_file():
        try:
            pub = harvest_publisher_figures(paper_dir, out_dir=out_root / "publisher",
                                            segment_montages=segment_montages,
                                            max_files=max_panels,
                                            panel_detector=panel_detector,
                                            panel_detector_onnx=panel_detector_onnx)
        except Exception as exc:  # noqa: BLE001 - never let renders kill the run
            pub = None
            documents.append({"path": str(pub_manifest.parent), "role": "publisher_render",
                              "error": f"{type(exc).__name__}: {exc}"})
            warnings.append(f"publisher figure harvest failed ({type(exc).__name__}); "
                            "the fetched renders are UNKNOWN, not absent")
        if pub and pub.get("success"):
            harvests.append(("publisher_figures", pub))
            caption_pool.extend(
                str(r.get("caption") or "") for r in
                (json.loads(pub_manifest.read_text(encoding="utf-8")).get("figures") or [])
                if isinstance(r, dict) and r.get("caption"))
            documents.append({"path": str(pub_manifest.parent), "role": "publisher_render",
                              "n_panels": pub.get("n_panels", 0),
                              "n_eligible": pub.get("n_eligible", 0),
                              "n_skipped": pub.get("n_skipped", {}),
                              "truncated": bool(pub.get("truncated"))})
        elif pub is not None:
            documents.append({"path": str(pub_manifest.parent), "role": "publisher_render",
                              "error": pub.get("error", "unreadable")})
            warnings.append("publisher figure renders could not be harvested: "
                            f"{pub.get('error', 'unreadable')}")

    if not harvests:
        return quarantine(_refusal({
            "error": ("no document to harvest: no PDF, and no fetched PMC or "
                      "publisher figures (metascience image-fetch-pmc-figures / "
                      "image-fetch-publisher-figures)"),
            "warnings": warnings}), _QUARANTINE_REASON)

    clock.mark("harvest")
    from .pdf_deliveries import DeliveryInventory
    deliveries = DeliveryInventory()
    if pdf_path is not None and include_supplements:
        deliveries.add(pdf_path)
    si_list = [Path(p) for p in (si_pdfs or [])]
    if include_supplements:
        for si in si_list:
            alias = deliveries.add(si)
            if deliveries.error:
                warnings.append(f"{si.name}: alternate-delivery identity unresolved "
                                f"({deliveries.error}); retained as a separate input.")
            if alias:
                documents.append({"path": str(si), "role": "supplementary",
                                  "skipped": True, "reason": "alternate_document_delivery",
                                  "source_identity": alias, "n_panels": None, "n_eligible": None})
                warnings.append(f"{si.name}: verified alternate delivery of "
                                f"{Path(alias['canonical_path']).name}; compared once "
                                f"({alias['proof']}, {alias['pages_compared']} pages).")
                continue
            h, caps, _si_figs = _harvest_pdf(si, out_root / f"si_{si.stem}", max_panels,
                                   segment_montages, panel_detector,
                                   panel_detector_onnx,
                                   reassemble_tiles=reassemble_tiles,
                                   adjacent_caption_labels=adjacent_caption_labels,
                                   stencil_art=stencil_art)
            if h.get("success"):
                harvests.append((si.name, h))
                caption_pool.extend(caps)
                documents.append({"path": str(si), "role": "supplementary",
                                  "n_panels": h.get("n_panels", 0),
                                  "n_eligible": h.get("n_eligible", 0),
                                  "n_skipped": h.get("n_skipped", {}),
                                  "truncated": bool(h.get("truncated"))})
            else:
                documents.append({"path": str(si), "role": "supplementary",
                                  "error": h.get("error", "unreadable")})
                warnings.append(
                    f"SI document {si.name} could not be harvested: its panels "
                    "are UNKNOWN, not absent, and comparisons do NOT cover it"
                )

        if paper_dir is not None:
            try:
                supp = harvest_supplement_media(paper_dir, out_dir=out_root, max_files=max_panels)
            except Exception as exc:  # noqa: BLE001 - never let media kill the run
                supp = None
                documents.append({"path": str(paper_dir), "role": "supplement",
                                  "error": f"{type(exc).__name__}: {exc}"})
                warnings.append(
                    f"supplement-media harvest failed ({type(exc).__name__}); "
                    "supplement images are UNKNOWN, not absent"
                )
            if supp and supp.get("success"):
                harvests.append(("supplement", supp))
                documents.append({"path": str(paper_dir), "role": "supplement",
                                  "n_panels": supp.get("n_panels", 0),
                                  "n_eligible": supp.get("n_eligible", 0),
                                  "n_skipped": supp.get("n_skipped", {}),
                                  "truncated": bool(supp.get("truncated"))})
            elif supp is not None:
                # A refusal (a missing directory, say) must not vanish into the
                # same silence as "this paper ships no supplement images".
                documents.append({"path": str(paper_dir), "role": "supplement",
                                  "error": supp.get("error", "unreadable")})
                warnings.append(
                    f"supplement media under {paper_dir} could not be harvested: "
                    "those images are UNKNOWN, not absent, and comparisons do "
                    "NOT cover them")
    else:
        # Named, not silent. A main-PDF-only run that found nothing is not
        # "we checked the SI and it was clean".
        for si in si_list:
            documents.append({
                "path": str(si), "role": "supplementary",
                "skipped": True, "reason": "supplements_not_compared",
                "n_panels": None, "n_eligible": None,
            })
        if si_list or paper_dir is not None:
            warnings.append(
                f"{len(si_list)} supplement PDF(s) and loose supplement media "
                "were NOT harvested (include_supplements=false); comparisons "
                "cover the main document only. Duplicate SI deposits "
                "(NIHMS vs publisher) are therefore not findings."
            )

    clock.mark("supplements")
    # ---- pool -----------------------------------------------------------
    pool: list[_PoolPanel] = []
    indexed: list[_PoolPanel] = []
    hidden: list[_PoolPanel] = []
    excluded: list[dict] = []
    # WHICH DOCUMENT a panel came from, stamped from the caller that already
    # knows. `documents` has carried `role` per path all along and nothing put
    # it on the panel, so every consumer asking "is this in the supplement?"
    # had to guess from the filename -- a substring match on "supplement" that
    # is wrong for any publisher naming its files differently, and wrong
    # silently. It is the reviewer's first question on a cross-figure match:
    # one panel in the paper and one in the SI can be entirely proper, and the
    # same pair inside one figure is not.
    role_by_doc = {Path(d["path"]).name: d.get("role", "unknown")
                   for d in documents}
    # Peer-review and source-data files reproduce the paper's figures; the
    # `supplement_reshow` demotion reads this (document_role.py).
    kind_by_doc = {Path(d["path"]).name: _document_role.classify(d["path"])
                   for d in documents
                   if d.get("role") in ("supplementary", "supplement")
                   and Path(d["path"]).is_file()}

    for tag, harvest in harvests:
        warnings.extend(harvest.get("warnings", []))
        if harvest.get("truncated"):
            caveats.append(
                f"{tag}: the harvest budget truncated this document; every "
                "count below UNDER-counts and this sweep is PARTIAL"
            )
        # A crop's pixels live in its PARENT's PNG, so the parent's path is
        # resolved here, while the harvest that owns both is in hand.
        png_by_id = {p["panel_id"]: p.get("image_path", "")
                     for p in harvest.get("panels", [])}
        # A crop carries no stream bytes of its own (empty `content_sha256`),
        # so a corpus-furniture screen on the crop's own hash never matched
        # the crops cut from a furniture parent (15 such crops stayed
        # eligible in 3 Masliah papers, review 2026-10-01).
        sha_by_id = {p["panel_id"]: p.get("content_sha256") or ""
                     for p in harvest.get("panels", [])}
        for p in harvest.get("panels", []):
            p.setdefault("doc_role", role_by_doc.get(tag, "unknown"))
            p.setdefault("doc_kind", kind_by_doc.get(tag, _document_role.OTHER))
            panel = _PoolPanel(
                f"{tag}:{p['panel_id']}", tag, p,
                parent_path=png_by_id.get(p.get("parent_panel_id", ""), ""))
            indexed.append(panel)
            # The identified publication PDF is the canonical visual record.
            # PMC/publisher figure downloads are alternate deliveries used
            # for provenance and recovery only; comparing them to the PDF
            # manufactures parent/child matches and can even cross figure
            # numbers when an accepted manuscript was renumbered.  When no
            # identified main PDF exists they remain eligible rather than
            # turning missing primary evidence into zero coverage. The hybrid
            # profile searches these deliveries too; full-figure registration
            # below distinguishes aliases and preserves native source locations.
            if (clone_engine == "legacy" and pdf_path is not None and main_identified
                    and p.get("doc_role") in ("pmc_render", "publisher_render")):
                p["skip_reason"] = "alternate_source_ignored"
                p["source_identity"] = {
                    "revision": 2,
                    "role": p.get("doc_role"),
                    "canonical_document": pdf_path.name if pdf_path else None,
                    "basis": "identified_main_pdf_is_gold_standard",
                }
                excluded.append({
                    "panel": panel.uid,
                    "scope": "all_detection_tiers",
                    "reason": "alternate_source_ignored",
                    "detail": (f"{p.get('doc_role')} is an alternate rendering; "
                               f"the identified main PDF {pdf_path.name!r} is the "
                               "gold-standard source for duplication detection"),
                })
                continue
            if p.get("never_displayed") and p.get("skip_reason") == "never_displayed":
                hidden.append(panel)
            if p.get("skip_reason"):
                excluded.append({
                    "panel": panel.uid, "scope": "all_tiers",
                    "reason": p["skip_reason"],
                    "detail": "; ".join(p.get("warnings", [])) or
                              p.get("decode_caveat", ""),
                })
                continue
            if furniture and (p.get("content_sha256") or sha_by_id.get(
                    p.get("parent_panel_id") or "", "")) in furniture:
                p["skip_reason"] = "corpus_furniture"
                excluded.append({
                    "panel": panel.uid, "scope": "all_tiers",
                    "reason": "corpus_furniture",
                    "detail": (
                        "this exact stream (sha256 "
                        f"{(p.get('content_sha256') or sha_by_id.get(p.get('parent_panel_id') or '', ''))[:12]}...) "
                        + ("" if p.get("content_sha256") else "-- the parent this crop was cut from -- ")
                        + "appears in several "
                        "UNRELATED papers, so it is a publisher mark rather "
                        "than anything this paper did"),
                })
                continue
            if p.get("never_displayed"):
                # SHOWN TO NOBODY. Held out of the match tiers -- a pair where
                # one member is invisible is a layout ghost, not a paper
                # presenting one image twice -- and triaged below, because
                # whether its content appears anywhere visible is the whole
                # question.
                hidden.append(panel)
                continue
            pool.append(panel)

    hidden_records = _triage_hidden(hidden, pool)
    paper_id_ = main_harvest.get("paper_id") or harvests[0][1].get("paper_id", "")
    _write_panel_index(out_root, paper_id_, indexed, warnings)
    clock.mark("pool")
    hires = {"enabled": False}
    if hires_pixels:
        hires = _apply_hires_pixels(Path(paper_dir) if paper_dir else None,
                                    indexed, excluded, caveats, warnings)

    clock.mark("hires_pixels")
    visual_pool = _withhold_charts_from_visual_matching(pool, excluded, indexed)

    # ---- perceptual eligibility (tiers 3-4) -----------------------------
    # Two decisions, not one: tier 3 needs a pHash, tier 4 needs pixels. A
    # crop segment has the first without the second until its parent PNG is
    # re-cropped, and losing one tier must not be recorded as losing both.
    perceptual: list[_PoolPanel] = []
    keypoint_pool: list[_PoolPanel] = []
    n_low_texture_keypoints = 0
    n_low_texture_charts = sum(
        panel.p.get("panel_type") in _CHART_PANEL_TYPES
        and panel.p.get("entropy_bits") is not None
        and panel.p["entropy_bits"] < _ENTROPY_MIN_BITS
        for panel in pool) if low_texture_keypoints else 0
    for panel in visual_pool:
        if panel.p.get("strip_panel"):
            # `strip_panels` experiment: a blot strip the tiny gate used to
            # withhold (`panels._admit_strip`). KEYPOINT tier only -- a
            # 32-px-high strip hashes like any other strip -- and the
            # glyph/texture gates, calibrated on whole panels, are not asked.
            if (status.get("transformed_tier_available")
                    and _keypoint_exclusion(panel) is None):
                keypoint_pool.append(panel)
                scope, why = "phash_tier", ("strip panel: withheld from the "
                                            "perceptual-hash tier only; compared by keypoints")
            else:
                scope, why = "perceptual_tiers", ("strip panel: keypoint tier "
                                                  "unavailable or no pixels; not compared")
            excluded.append({"panel": panel.uid, "scope": scope,
                             "reason": "strip_panel_keypoint_only", "detail": why})
            continue
        reason = _perceptual_exclusion(panel)
        panel.perc_reason = reason
        if (reason == _LOW_TEXTURE_REASON and low_texture_keypoints
                and status.get("transformed_tier_available")
                and _keypoint_exclusion(panel) is None):
            # RECALL-FIRST (Dan, 2026-09-11). A low-texture panel is refused
            # the pHash tier -- two blank panels hash alike and prove only
            # that both are blank -- but it enters the keypoint tier, where a
            # blank panel yields no keypoints and a real blot yields its
            # bands. MEASURED on RSIID: 145 of the localized duplicated-panel
            # crops had been withheld from every tier by this reason alone.
            panel.p["low_texture"] = True
            keypoint_pool.append(panel)
            n_low_texture_keypoints += 1
            excluded.append({
                "panel": panel.uid, "scope": "phash_tier",
                "reason": reason,
                "detail": ("low texture: withheld from the perceptual-hash tier "
                           "only; compared by keypoints (tagged low_texture_pair "
                           "on any match)"),
            })
            continue
        if reason is None:
            perceptual.append(panel)
            kp_reason = _keypoint_exclusion(panel)
            if kp_reason is None:
                keypoint_pool.append(panel)
            elif status.get("transformed_tier_available"):
                # Recorded only when that tier actually runs: with no cv2,
                # `tiers_not_run` already says the whole tier covered nothing,
                # and a per-panel exclusion beside it would read as a second,
                # different reason.
                excluded.append({
                    "panel": panel.uid, "scope": "transformed_tier",
                    "reason": kp_reason,
                    "detail": (
                        "its perceptual hash was compared (tier 3), but no "
                        "pixels could be loaded"
                        + (f" ({panel.gray_reason})" if panel.gray_reason
                           else "")
                        + (f" -- the crop_box of parent "
                           f"{panel.p.get('parent_panel_id')!r} could not be "
                           "re-cropped from that parent's saved PNG"
                           if panel.crop_segment else "")
                        + "; the keypoint tier does not cover it"),
                })
            continue
        if panel.p.get("content_sha256") and panel.original_bytes:
            detail = ("still compared by the byte-identity tiers; withheld "
                      "from perceptual tiers only")
        else:
            detail = (
                "withheld from the perceptual tiers, and it carries no "
                f"original stream bytes ({panel.p.get('acquisition')!r}, "
                "content_sha256 "
                f"{'empty' if not panel.p.get('content_sha256') else 'set'}) "
                "for the byte-identity tiers either -- NO tier compares this "
                "panel")
        excluded.append({
            "panel": panel.uid, "scope": "perceptual_tiers",
            "reason": reason,
            "detail": detail,
        })

    clock.mark("perceptual_eligibility")
    # ---- rendered regions: the figures the embedded harvest cannot see ---
    #
    # Runs HERE, after the perceptual pass, because the scope rule needs to
    # know which embedded panels survived it: a figure whose panels were all
    # withheld as low-texture is exactly the gap this channel fills, and a
    # figure with a live embedded panel must NOT get a render (the render
    # would re-find the same pixels resampled and match itself).
    #
    # Keypoint tier ONLY. A whole-figure crop carries the caption band, the
    # panel letters and the page margins, so a 32x32 perceptual hash measures
    # the layout rather than the content, and tier 3 has no plot-template
    # gate to catch that. Tier 4 has the chrome mask, chart_furniture and the
    # sibling-clique demotion.
    rendered_index = []
    rr = {}
    if rendered_regions:
        covered = {lab for panel in keypoint_pool
                   for pl in (panel.p.get("placements") or [])
                   for lab in [pl.get("figure_label")] if lab}
        try:
            from .panels import harvest_rendered_regions
            rr = harvest_rendered_regions(
                Path(paper_dir) if paper_dir else out_root.parent,
                main_figs, out_dir=out_root, covered=covered,
                segment_montages=segment_montages, max_files=max_panels,
                panel_detector=panel_detector,
                panel_detector_onnx=panel_detector_onnx)
        except Exception as exc:  # noqa: BLE001 -- named, never silent
            rr = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
        if rr.get("success"):
            # A render's segments take their pixels from the render's own
            # PNG, exactly as an embedded montage's segments do.
            rpng = {r["panel_id"]: r.get("image_path", "")
                    for r in (rr.get("panels") or [])}
            rendered = [
                _PoolPanel(f"render_region:{r['panel_id']}", "render_region", r,
                           parent_path=rpng.get(r.get("parent_panel_id", ""), ""))
                for r in (rr.get("panels") or []) if not r.get("skip_reason")]
            rendered_index = [
                _PoolPanel(f"render_region:{r['panel_id']}", "render_region", r,
                           parent_path=rpng.get(r.get("parent_panel_id", ""), ""))
                for r in (rr.get("panels") or [])]
            for panel in rendered_index + rendered:
                panel.p["source_document"] = str(pdf_path) if pdf_path else None
                panel.p["doc_role"] = "main" if pdf_path and main_identified else "unknown"
            n_added = 0
            for panel in _withhold_charts_from_visual_matching(
                    rendered, excluded, rendered_index):
                reason = _perceptual_exclusion(panel)
                panel.perc_reason = reason
                excluded.append({
                    "panel": panel.uid, "scope": "perceptual_hash_tier",
                    "reason": "rendered_region_phash_uncalibrated",
                    "detail": ("a whole-figure render's hash measures the "
                               "figure's layout -- caption band, panel "
                               "letters, margins -- not its content; it is "
                               "compared by the keypoint tier only"),
                })
                if reason is not None:
                    excluded.append({
                        "panel": panel.uid, "scope": "perceptual_tiers",
                        "reason": reason,
                        "detail": "rendered region withheld from every tier"})
                    continue
                if _keypoint_exclusion(panel) is None:
                    keypoint_pool.append(panel)
                    n_added += 1
            documents.append({
                "path": str(out_root / "figmap"), "role": "rendered_region",
                "n_panels": rr.get("n_panels", 0),
                "n_eligible": rr.get("n_eligible", 0),
                "n_compared": n_added,
                "n_figures_covered_by_embedded":
                    rr.get("n_figures_covered_by_embedded", 0),
                "truncated": bool(rr.get("truncated"))})
            warnings.extend(rr.get("warnings") or [])
        else:
            documents.append({"path": str(out_root / "figmap"),
                              "role": "rendered_region",
                              "error": rr.get("error", "unreadable")})

    clock.mark("rendered_regions")
    hybrid_extra = []
    if clone_engine in HYBRID_CLONE_ENGINES:
        present = {panel.uid for panel in keypoint_pool}
        for panel in _withhold_charts_from_visual_matching(indexed, excluded, indexed):
            reason = panel.p.get("skip_reason")
            # Size and layout exclusions are re-searched by the hybrid
            # profile. `corpus_furniture` is not one of them: it is a stream
            # identified as a PUBLISHER mark across unrelated papers, and
            # re-admitting it put journal adverts and logos back into the
            # within-paper pair and clone search.
            if reason not in {"tiny", "page_furniture", "tile_member", "scanned_page"}:
                continue
            if panel.p.get("never_displayed") or panel.p.get("visibility_unresolved"):
                continue
            if panel.uid not in present:
                hybrid_extra.append(panel)
                keypoint_pool.append(panel)
                present.add(panel.uid)
                panel.p.setdefault("review_annotations", []).append({
                    "reason": reason, "detail": "A legacy size/layout exclusion; pixels are searched by the hybrid profile."})
        recovered = {p.uid for p in hybrid_extra}
        for exclusion in excluded:
            if exclusion.get("panel") in recovered and exclusion.get("scope") in {"all_tiers", "all_detection_tiers"}:
                exclusion["scope"] = "legacy_harvest_gate"
                exclusion["hybrid_searched"] = True

    from .within_parallel import PaperProgress, resolve_workers
    parallel_progress = PaperProgress(out_root / "analysis_progress.json", image_workers)
    clock.progress = parallel_progress
    clock.mark("clone_prep")
    pair_workers = resolve_workers(image_workers, "pairs")

    from .prepared_images import prepare as prepare_text_regions
    visual_pool = _withhold_charts_from_visual_matching(
        pool + keypoint_pool, excluded, indexed + rendered_index)
    n_charts_withheld = sum(e.get("reason") == _CHART_VISUAL_REASON for e in excluded)
    if n_charts_withheld:
        caveats.append(
            f"{n_charts_withheld} chart panel(s) or all-chart parents were not "
            "searched by visual matching and were skipped before text localization; "
            "exact stream identity remains eligible. See excluded for each panel.")
    text_localization = prepare_text_regions(visual_pool, out_root, parallel_progress)
    clock.mark("text_localization")

    # ---- tiers ----------------------------------------------------------
    tier1, outside_figures = _tier1_same_xref(pool)
    tier2 = _tier2_identical_stream(pool, excluded)
    from .prepared_images import eligible_panels
    text_coverage = {}
    tier3 = _tier3_phash(eligible_panels(perceptual, 'perceptual', text_coverage), caveats)
    clock.mark("tiers_1_3")

    tiers_run = ["same_xref_reused", "identical_stream",
                 "near_duplicate_phash"]
    tiers_not_run: list[dict] = []
    clone_coverage: list[dict] = []
    tier4: list[dict] = []
    # Which gate refused which compared pair: the instrument a recall change
    # to any of `_match_once`'s gates is measured with. None (not an empty
    # tally) when the tier did not run -- no tally is not "nothing refused".
    transformed_refusals: Optional[dict] = None
    if status.get("transformed_tier_available"):
        skip_pairs: set[tuple[str, str]] = set()
        for g in tier2:
            for a, b in combinations(sorted(g["panels"]), 2):
                skip_pairs.add((a, b))
        # Tier 3 hands over only the pairs it VERIFIED. Its union-find joins
        # A-B and B-C into one group, and skipping every pair of the group
        # meant A-C was compared by no tier at all (review 2026-10-01).
        for g in tier3:
            skip_pairs.update(tuple(pair) for pair in g.get("verified_pairs", ()))
        tier4 = _tier4_transformed(
            eligible_panels(keypoint_pool, "transformed", text_coverage), skip_pairs, caveats,
            max_pairs=(max_pairs if max_pairs is not None else
                       _MAX_TRANSFORM_PAIRS_LEARNED if learned else _MAX_TRANSFORM_PAIRS),
            keypoint_mode=keypoint_mode, retain_uncertain=clone_engine in HYBRID_CLONE_ENGINES,
            workers=pair_workers, progress=parallel_progress,
            refusals=(transformed_refusals := new_refusal_tally()))
        tiers_run.append("transformed_match")
    else:
        cv2_row = next((e for e in status.get("engines", ())
                        if e.get("engine") == "cv2"), {})
        tiers_not_run.append({
            "tier": "transformed_match",
            "reason": (
                f"{cv2_row.get('reason') or 'OpenCV unavailable'} -- a "
                "property of this installation, not of the paper. Rotated/"
                "flipped/rescaled copies were NOT looked for and are not "
                "ruled out."
            ),
            "install": cv2_row.get("install", "pip install "
                                              "opencv-python-headless"),
        })

    clock.mark("tier4")
    if clone_engine not in CLONE_ENGINES:
        raise ValueError("clone_engine must be legacy, hybrid, hybrid_core or hybrid_fast")

    # Tier 5 looks INSIDE one panel; opt-in, and its absence is announced
    # rather than silent -- a reader must be able to tell "no clone found"
    # from "clones were not looked for".
    tier5: list[dict] = []
    if copy_move:
        clone_workers = resolve_workers(image_workers, "clones")
        clone_eligible = eligible_panels(visual_pool, "clones", text_coverage)
        clone_parents = {str(p.p.get("parent_panel_id")) for p in clone_eligible if p.crop_segment}
        clone_pool = _withhold_charts_from_clones(clone_eligible, excluded,
                                                  chart_parents=_all_chart_parents(indexed + rendered_index))
        tier5 = (_tier5_hybrid(clone_pool, caveats, excluded, clone_coverage,
                              workers=clone_workers, progress=parallel_progress, engine=clone_engine,
                              chart_boxes=_chart_boxes_by_parent(indexed + rendered_index), parent_ids=clone_parents)
                 if clone_engine in HYBRID_CLONE_ENGINES
                 else _tier5_copy_move(eligible_panels(
                     _withhold_charts_from_visual_matching(pool, excluded, indexed), "clones", text_coverage),
                                       caveats, excluded, workers=clone_workers, progress=parallel_progress))
        tiers_run.append("intra_panel_clone")
    else:
        tiers_not_run.append({
            "tier": "intra_panel_clone",
            "reason": ("opt-in tier not requested (--copy-move). A region "
                       "pasted from elsewhere in the SAME panel -- the "
                       "canonical within-blot manipulation, 88 of 236 "
                       "alleged figures in the PubPeer ground truth -- was "
                       "NOT looked for and is not ruled out."),
            "install": "pass --copy-move (metascience image-sweep / "
                       "image-analysis)",
        })

    # The seam localiser (experiment `blot_seam_channel`): context only, so
    # it rides with tier 5's within-panel groups and never adds evidence.
    seam_groups: list[dict] = []
    if "blot_seam_channel" in active_experiments():
        seam_groups = _seam_channel(visual_pool, excluded, text_coverage)
        tiers_run.append("splice_seam_candidate")

    clock.mark("tier5")
    # Tier 6 looks for ONE field shown twice with a shift between crops of
    # one figure -- the overlapping-field class keypoints cannot see on a
    # dark sparse field (`overlap_field`). Pairs tiers 3-4 already claimed
    # are skipped.
    tier6: list[dict] = []
    overlap_execution: dict = {}
    if status.get("transformed_tier_available"):
        claimed: set[tuple[str, str]] = set()
        for g in tier2 + tier3 + tier4:
            for a, b in combinations(sorted(g["panels"]), 2):
                claimed.add((a, b))
        from ..compute.contracts import BackendUnavailable
        try:
            tier6 = _tier6_overlap(eligible_panels(keypoint_pool, "overlap", text_coverage), claimed,
                                   caveats, overlap_execution)
            tiers_run.append("shared_field_overlap")
        except BackendUnavailable as exc:
            tiers_not_run.append({
                "tier": "shared_field_overlap",
                "reason": (f"{exc} -- the requested device is a property of this "
                           "run, not of the paper. One field shown twice with a "
                           "shift was NOT looked for and is not ruled out."),
                "install": "request --device auto or cpu (METASCIENCE_OVERLAP_DEVICE)",
            })

    clock.mark("tier6")
    groups = tier1 + tier2 + tier3 + tier4 + tier5 + seam_groups + tier6
    groups.sort(key=lambda g: g["tier"])
    if hires.get("substituted"):
        _tag_pixel_sources(groups, pool + keypoint_pool)
    _demote_complete_sibling_cliques(groups, pool)
    if clone_engine in HYBRID_CLONE_ENGINES:
        for group in groups:
            if group.get("kind") == "shared_plot_template":
                group["kind"] = group.pop("kind_before_clique_gate", "transformed_match")
                group["duplication_evidence"] = True
                group.setdefault("match_stats", {}).setdefault("review_annotations", []).append({
                    "reason": "complete_match_clique", "detail": "Numerous matching montage siblings may share a template; retained for review."})
                group["sentence"] = "Multiple montage siblings share geometrically supported regions; a shared template is a possible explanation requiring review."
    _demote_parent_restatements(groups, pool + keypoint_pool)
    document_redelivery = _demote_document_redelivery(groups, pool + keypoint_pool,
                                                      signature_pool=indexed)
    document_redelivery.update(_demote_supplement_redelivery(
        groups, pool + keypoint_pool,
        Path(paper_dir) if paper_dir else None,
        pdf_path.name if pdf_path is not None else None))
    _annotate_jats_href_reuse(groups, pool + keypoint_pool,
                              Path(paper_dir) if paper_dir else None)
    # Last of the demotions, so a group another rule already explained keeps
    # that rule's kind. `off` scores nothing and loads no model.
    panel_classifier_summary: dict = {"mode": panel_classifier}
    if panel_classifier == "learned":
        from .panel_types import gate as _type_gate
        from .panel_types import model as _type_model
        _typed_pool = {p.uid: p for p in pool + keypoint_pool}

        def _open_typed(uid: str):
            panel = _typed_pool.get(uid)
            bgr = panel.color() if panel is not None else None
            if bgr is None or bgr.ndim != 3:
                return None
            from PIL import Image
            return Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))

        panel_classifier_summary.update(_type_gate.demote_typed_charts(
            groups, _open_typed,
            lambda: _type_model.load(
                panel_classifier_onnx,
                device=os.environ.get("METASCIENCE_PANEL_CLASSIFIER_DEVICE", "cpu"))))
    from .source_identity import build_alias_graph, resolve_groups
    records = [{**p.p, "doc": p.doc} for p in pool + keypoint_pool]
    alias_graph = build_alias_graph(groups, records, Path(paper_dir) if paper_dir else pdf_path.parent)
    source_resolution = resolve_groups(
        groups, records, Path(paper_dir) if paper_dir else pdf_path.parent, alias_graph=alias_graph)
    if clone_engine in HYBRID_CLONE_ENGINES:
        from .clone_identity import deduplicate
        old_ids = {key: {id(groups[i-1]) for i in source_resolution[key]}
                   for key in ("verified_artifacts", "unresolved")}
        clones = deduplicate([g for g in groups if g.get("kind") == "intra_panel_clone"],
                             pool + keypoint_pool, alias_graph=alias_graph)
        groups = [g for g in groups if g.get("kind") != "intra_panel_clone"] + clones
        groups.sort(key=lambda g: g["tier"])
        for key, ids in old_ids.items():
            source_resolution[key] = [i for i, group in enumerate(groups, 1) if id(group) in ids]
    if source_resolution["verified_artifacts"]:
        by_uid = {p.uid: p for p in pool + keypoint_pool}
        for g in groups:
            for pair in (g.get("source_identity") or {}).get("pairs", []):
                for uid, parent in zip(pair["panels"], pair["parents"]):
                    if uid in by_uid:
                        by_uid[uid].p["source_identity"] = {
                            "revision": source_resolution["revision"],
                            "figure": pair["figure"], "parent_panel_id": parent,
                            "basis": "verified_full_figure_registration"}
    clock.mark("source_identity")
    from .prepared_images import finalize_audit
    finalize_audit(out_root, text_coverage)
    _write_panel_index(out_root, paper_id_, indexed + rendered_index, warnings)
    if clone_engine in HYBRID_CLONE_ENGINES:
        from .zoom_context import annotate_groups
        annotate_groups(groups, Path(paper_dir) if paper_dir else pdf_path.parent)

    clock.mark("audit_and_zoom")
    # Cross-paper pixels and eligibility are shared analysis evidence. Their
    # retention must not depend on the selected within-panel clone algorithm.
    from .shared_inventory import write_inventory
    shared_inventory = write_inventory(
        out_root, paper_id_, visual_pool,
        exclusions=excluded, caveats=caveats + warnings,
        parameters={"clone_engine": clone_engine, "include_supplements": include_supplements,
                    "max_panels": max_panels, "max_pairs": max_pairs,
                    "copy_move": copy_move, "hires_pixels": hires_pixels,
                    "rendered_regions": rendered_regions})

    clock.mark("write_inventory")
    # ---- counting (three DISTINCT keys; see module docstring) ------------
    # COUNT DUPLICATION, NOT CONTEXT. Groups carrying
    # `duplication_evidence: False` -- a shared template, a stain series, a
    # repeated page element, a layout ghost -- are reported so the reader can
    # see what was considered and set aside, but they are not duplication and
    # must not be counted as it. A reader who divides these keys by anything
    # is entitled to a numerator that means what its name says (the
    # raw-duplication "39% of rows" misreading is the precedent).
    evidence = [g for g in groups if g.get("duplication_evidence") is not False]
    n_context_groups = len(groups) - len(evidence)
    n_duplicate_groups = len(evidence)
    n_duplicate_pairs = sum(g.get("n_pairs", 0) for g in evidence)
    n_panels_implicated = len({uid for g in evidence for uid in g["panels"]})

    severity = _overall_severity(groups, len(perceptual))

    # PER-GROUP PRE-QUARANTINE SEVERITY, which three consumers read and nothing
    # wrote. `image_track._findings_rows`, `cli.py` and
    # `image_forensics.sweep` (via the child) all call
    # `group.get("severity_before_quarantine")`; `tools/quarantine.quarantine`
    # only ever stamps that key on the RESULT, never on a group, so all three
    # read `None`. The CLI printed a literal empty parenthesis on every line --
    # `same_xref_reused () The PDF places...` -- and the calibration JSONL
    # recorded `null` for the one field the calibration exists to score, which
    # is what the release criteria are measured against.
    #
    # Computed as "what would this group say ON ITS OWN", through the same
    # `_overall_severity` the whole result uses, so the per-group and the
    # overall number cannot drift into two ladders. A context group scores
    # whatever a list containing only it scores, which is the honest answer:
    # `_overall_severity` filters it out and returns the no-groups verdict.
    for _g in groups:
        _g["severity_before_quarantine"] = _overall_severity([_g], len(perceptual))

    if not pool and not keypoint_pool:
        caveats.append(
            "no eligible panels: nothing was compared and nothing is "
            "cleared. Coverage of this check is limited to embedded raster "
            "panels; vector-drawn figures are invisible to it."
        )
    elif len(perceptual) < 2:
        caveats.append(
            "fewer than two panels were eligible for the perceptual tiers; "
            "only byte-identity comparisons ran"
        )

    # ---- caption reuse language -----------------------------------------
    reuse_matches = sorted({
        c.strip() for c in caption_pool if _REUSE_CAPTION_RE.search(c)
    })
    if reuse_matches and severity in (HIGHLY_SUSPICIOUS, SUSPICIOUS):
        severity = _drop_one_tier(severity)
        caveats.append(
            "caption language states or implies deliberate re-showing "
            f"({'; '.join(m[:100] for m in reuse_matches[:3])}); severity "
            "dropped one tier -- a re-shown stated image is weaker evidence "
            "than an unacknowledged duplicate"
        )

    explanation = (
        f"{n_duplicate_groups} duplicate panel group(s) across "
        f"{len(harvests)} document(s); strongest tier: "
        f"{groups[0]['kind']}." if groups else
        f"No duplicate panels found among {len(perceptual)} compared "
        "panel(s). Coverage is embedded rasters only -- vector figures, "
        "splices and contrast edits are not examined."
    )

    clock.mark("summary")
    result: dict[str, Any] = {
        "success": True,
        "severity": severity,
        "paper_id": paper_id_,
        "pdf": str(pdf_path) if pdf_path is not None else None,
        "documents": documents,
        "n_panels": sum(h.get("n_panels", 0) for _, h in harvests) + rr.get("n_panels", 0),
        "n_eligible": len({p.uid for p in pool + keypoint_pool}),
        # WHY the harvested panels are not the eligible ones, summed across
        # every document. Each `extract_panels` call already counts this and it
        # stopped at the per-harvest boundary, so a caller holding the aggregate
        # could see that 135 panels became 0 eligible and not which screen did
        # it. `run_track` needs exactly that to tell a scan sliced into strips
        # (`tile_member`) from a paper of pure publisher furniture
        # (`page_furniture`) -- two different facts that both present as zero.
        "n_skipped": {
            reason: sum((h.get("n_skipped") or {}).get(reason, 0)
                        for _, h in harvests)
            for reason in sorted({r for _, h in harvests
                                  for r in (h.get("n_skipped") or {})})
        },
        "n_perceptual_eligible": len(perceptual),
        "n_keypoint_eligible": len(keypoint_pool),
        "duplicate_groups": groups,
        "source_resolution": source_resolution,
        "document_redelivery": document_redelivery,
        "outside_figures": outside_figures,
        "hidden_images": hidden_records,
        "excluded": excluded,
        "tiers_run": tiers_run,
        "tiers_not_run": tiers_not_run,
        "panel_classifier": panel_classifier_summary,
        "clone_engine": clone_engine,
        "shared_inventory": shared_inventory,
        "text_localization": text_localization,
        "text_exclusion_coverage": text_coverage,
        "clone_coverage": clone_coverage,
        "max_pairs": max_pairs,
        "transformed_refusals": transformed_refusals,
        "experiments": list(active_experiments()),
        "execution": parallel_progress.finish(),
        "overlap_execution": overlap_execution,
        "panel_detector": _panel_detector_summary(
            segment_montages, panel_detector, detector_status, pool),
        "low_texture_keypoints": {"enabled": bool(low_texture_keypoints),
                                  "n_panels_routed": n_low_texture_keypoints,
                                  "n_chart_panels_withheld": n_low_texture_charts},
        "tile_reassembly": _tile_reassembly_summary(reassemble_tiles, harvests),
        "keypoint_mode": keypoint_mode,
        "hires_pixels": hires,
        "n_duplicate_groups": n_duplicate_groups,
        "n_context_groups": n_context_groups,
        "n_duplicate_pairs": n_duplicate_pairs,
        "n_panels_implicated": n_panels_implicated,
        "stated_reuse": bool(stated_reuse),
        "include_supplements": bool(include_supplements),
        "supplements_not_compared": not bool(include_supplements),
        "caption_reuse_matches": reuse_matches,
        "caveats": caveats,
        "warnings": warnings,
        "engine_status": status,
        "explanation": explanation,
        "methodology": (
            "Local computation only -- no network, no model. Tiers run: "
            + ", ".join(tiers_run)
            + ("; NOT run: "
               + ", ".join(t["tier"] for t in tiers_not_run)
               + " (engine absent on this installation -- a property of the "
               "installation, never of the paper)" if tiers_not_run else "")
            + ". Byte-identity tiers accept only original-bytes channels "
            "(embedded_stream, supplement_media); perceptual tiers apply "
            "the texture gate and text-glyph trap. Counting keys are "
            "distinct: groups / pairs / panels implicated."
            + (f" Transformed tier keypoint mode: {keypoint_mode}."
               if keypoint_mode != KEYPOINT_MODE_PLAIN else "")
        ),
    }

    if stated_reuse:
        # A semantic refusal, not the quarantine: the paper DECLARED the
        # reuse, so there is no accusation to withhold, only one to decline
        # to manufacture. Recorded before quarantine so the more specific
        # wording is what the reader sees.
        if severity in (HIGHLY_SUSPICIOUS, SUSPICIOUS):
            result["severity_before_stated_reuse_cap"] = severity
        result["severity"] = INDETERMINATE
        result["explanation"] = (
            f"{_STATED_REUSE_WORDING}. "
            f"{n_duplicate_groups} matching group(s) were still computed "
            "and are listed for the record."
        )
        result["caveats"] = [_STATED_REUSE_WORDING] + caveats

    # LAST step, always: this check is unvalidated on ground truth, so it
    # runs but never accuses (run-but-never-accuse, tools/quarantine.py).
    return quarantine(result, _QUARANTINE_REASON)

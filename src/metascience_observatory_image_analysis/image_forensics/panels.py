"""
Panel harvest: the authors' original image bitstreams, out of the PDF, intact.

This module is the substrate of the image-duplication track. It does ONE job:
collect every raster image a paper ships -- embedded in the main PDF, embedded
in a supplement PDF, or packed inside a supplement container -- and record, for
each, the facts the duplication detector needs:

  * the ORIGINAL stream bytes' sha256 (byte-identity evidence -- two panels
    with equal stream hashes are the same file, whatever they claim to show),
  * every PLACEMENT of that stream on a page, with the placement transform
    (the PDF placing one xref twice, mirrored, is duplication asserted by the
    document itself, with zero image processing on our side),
  * a 64-bit perceptual hash and an entropy measure of the decoded pixels
    (near-duplicate evidence, and the texture gate that keeps blank panels
    from matching each other).

WHY `doc.extract_image` AND NOT A LAYOUT TOOL. Surveyed against docling,
pdffigures2, marker, MinerU, unstructured and GROBID on this corpus
(2026-08-17): PyMuPDF's `extract_image` is the ONLY route that returns the
original bitstreams. Every other tool returns re-rendered crops or bounding
boxes -- and a re-render destroys exactly the evidence the strongest match
tiers rest on (stream identity, xref identity). On the smoke paper
`10.1007--s004010051012`, `extract_image` returns the nine confocal panels of
Fig. 3 as nine separate original JPEGs; docling returns ONE merged region,
doubly resampled. Layout tools have a role (finding figure REGIONS on pages
where caption anchoring fails), but that role is region geometry, never
pixels.

PROVENANCE CHANNELS. Every panel carries an `acquisition` tag, and the
detector gates match tiers on it:

  * `embedded_stream` -- original bytes from the PDF. The only channel whose
    panels may enter the byte-identity tiers (`same_xref_reused`,
    `identical_stream`).
  * `supplement_media` -- original bytes from a container (.docx/.pptx/
    .xlsx/.epub zip media, a one-level .zip, a .doc read through a
    LibreOffice conversion, or a standalone image file). Byte identity is
    meaningful, xref identity is structurally inapplicable.
  * `rendered_region` / `layout_region` / `scan_crop` -- re-rendered pixels
    (from `extract_figures` crops, a layout model's bbox, or a page scan).
    Perceptual tiers only, and the detector says so in the group record.
  * `tile_composite` -- one sliced photograph pasted back together from its
    `tile_member` strips (opt-in, `reassemble_tiles=True`). Derived pixels
    with no stream identity, so perceptual tiers only, like a
    `crop_segment`; `member_panel_ids` names the strips and the record
    carries the seam-continuity ratio that licensed the paste.
  * `stencil_art` -- a 1-bit `/ImageMask` stream of figure size, drawn as
    artwork (opt-in, `stencil_art=True`). MEASURED 2026-09-14 on
    `10.1074/jbc.m001151200`: its figures are 4155x1819 and 4281x2000 px
    CCITT stencils, and the default harvest skips both as `stencil`. The
    mask is rendered to 8-bit grey (ink 0, paper 255) for the perceptual
    and keypoint tiers only; it is OUTSIDE `ORIGINAL_BYTES` because byte
    identity of a bilevel scan says nothing about the authors' pixels.
    Note the texture gate: a bilevel image carries at most 1 bit of entropy,
    so the detector routes it as low-texture (keypoint tier only under the
    default `low_texture_keypoints`).

Every embedded stream also carries its RAW-STREAM PROOF
(`raw_stream_sha256`, `passthrough`, `stream_filter`, via
`figure_sources.raw_stream_proof`): `passthrough` is True only when the
bytes `extract_image` hands us are byte-for-byte the xref stream. A Flate/
CCITT/JBIG2 stream is repacked to PNG and a CMYK JPEG is re-encoded, so for
those `content_sha256` is the sha256 of PyMuPDF's repack, not of the
authors' stream -- the semantics of `content_sha256` are UNCHANGED
(furniture sets and cross-paper indexes key on it); the proof says what it
is a hash OF. Inline (`BI ... ID ... EI`) images have no xref and no stream
identity: they are COUNTED per page (`n_skipped["inline_image"]`) and named
in a warning, never harvested and never silent.

THE ENGINE SEAM (same contract as `extraction/ocr.py`). "PyMuPDF is not
installed on this machine" and "this paper embeds no raster images" are
OPPOSITE facts and must never arrive in the same shape: the first is a
property of the installation, the second a property of the paper. Every
refusal here carries `panels_unavailable: True` (or `unreadable: True` for a
corrupt file) and says in words that the paper's panels are UNKNOWN, not
absent. A vector-figure paper genuinely has zero embedded rasters -- that is
a real result, reported as `success: True, n_panels: 0` WITH the coverage
sentence, because "no embedded rasters" is not "no figures" and is certainly
not "no image duplication".

EXCLUSIONS ARE RECORDED, NEVER SILENT. Three classes of raster are collected
but withheld from matching, each with a named counter and a `skip_reason` on
the record, because a detector that quietly drops input cannot be audited:

  * `tiny` -- spacers, icons, decorative rules (min side < 64 px). Nothing
    that small is a data panel, and small solid blocks match each other
    constantly.
  * `page_furniture` -- journal logos, mastheads, watermarks, adverts. This
    is the corpus-sweep lesson from `tools/raw_duplication.py` applied BEFORE
    the detector ever sees the data: a detector that fires on most of a
    corpus is describing the file format, and page furniture is exactly the
    input that would make it do so. Four rules, pooled by CONTENT rather than
    by xref (see `_classify_furniture` for the measured cases each one
    answers): the same picture at one fixed spot on 3+ pages; on 1+ page when
    it sits in a margin band and is too small to be a data panel; on 2+ pages
    when it covers essentially the whole sheet (a background, advert or cover
    plate); or, uncaptioned and too small to be a data panel, only inside the
    top quarter of page 1 (a title-page masthead mark).
  * `scanned_page` -- the page images of a scanned document: at least half
    of its pages carry a picture covering the whole sheet, each its own
    picture (`_classify_scanned_pages`). The figures are pixels inside those
    images; `image_track` names the paper `scanned_pages`.
  * `tile_member` -- several streams on one page whose placements butt edge
    to edge and jointly fill a rectangle: one photograph sliced into strips
    by the producing pipeline. Strips of one logical image must never be
    compared with each other. The fill requirement (union covers >= 97% of
    the group's bounding box) is what keeps a figure GRID with gutters --
    nine real micrograph panels -- from being mistaken for a sliced photo.
    Strips below the tiny gate (a 390x21 px band) are `tiny` first and so
    never reach this rule; under `reassemble_tiles=True` they are grouped
    anyway and, when the pixels continue across every seam, pasted into one
    `tile_composite` (above). A flush group whose seams do NOT continue --
    blot strips stacked edge to edge -- is named `tile_group_discontinuous`
    in its members' warnings and left exactly as it was; a group covering
    the whole sheet is a scanned page and is recorded as
    `tile_composite_full_page` without touching a pixel.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Provenance / acquisition tags
# ---------------------------------------------------------------------------

EMBEDDED_STREAM = "embedded_stream"
SUPPLEMENT_MEDIA = "supplement_media"
#: A figure image fetched from PubMed Central (`pmc_figures.py`): the
#: publisher's re-encoded render of the WHOLE figure, one file per figure.
#: Deliberately NOT in ORIGINAL_BYTES -- byte identity between two renders
#: would testify about PMC's pipeline, not the authors' bytes -- so it can
#: reach only the perceptual and keypoint tiers, and needs montage
#: segmentation to see anything inside the figure.
PMC_RENDER = "pmc_render"
#: The same shape from a publisher's own full-text service
#: (`publisher_figures.py`; Elsevier IMAGE-HIGH-RES today): the whole figure
#: at full resolution, with its label and caption from the same XML. Outside
#: ORIGINAL_BYTES for the same reason as PMC_RENDER.
PUBLISHER_RENDER = "publisher_render"
RENDERED_REGION = "rendered_region"
LAYOUT_REGION = "layout_region"
#: Reserved: nothing in this package produces it (2026-10-01). A scanned
#: page is withheld as `scanned_page` instead (`_classify_scanned_pages`).
SCAN_CROP = "scan_crop"
#: One photograph the producing pipeline sliced into edge-adjacent strips
#: (each strip its own xref), pasted back together by `_reassemble_tiles`
#: under `extract_panels(reassemble_tiles=True)`. Derived pixels: it has no
#: stream bytes and no xref, so it is OUTSIDE ORIGINAL_BYTES and reaches the
#: perceptual and keypoint tiers only -- exactly like a `crop_segment`. The
#: strips it was built from stay withheld as `tile_member`.
TILE_COMPOSITE = "tile_composite"
#: A figure-sized 1-bit `/ImageMask` drawn as artwork, harvested under
#: `extract_panels(stencil_art=True)` (see the module docstring). Rendered
#: pixels of a bilevel mask, so OUTSIDE ORIGINAL_BYTES: perceptual and
#: keypoint tiers only.
STENCIL_ART = "stencil_art"
#: Shorter decoded side, in px, below which a stencil stays `stencil` even
#: under `stencil_art=True`: the JBC figures measure 1819 and 2000 on that
#: side; a 200-px mask is a glyph, rule or logo.
_STENCIL_ART_MIN_SIDE = 600

#: Channels carrying the authors' original bytes. Only these may enter the
#: detector's byte-identity match tiers.
ORIGINAL_BYTES = frozenset({EMBEDDED_STREAM, SUPPLEMENT_MEDIA})

#: The two splitters a segmentation pass may use. `GUTTER` is
#: `segment_gray` (projection profiles, this module); `LEARNED` is the ONNX
#: panel detector in `panel_detector.py`. There is deliberately no
#: "learned, else gutter" value: the same flags must give the same answer on
#: every machine, and a machine without the model REFUSES the paper.
GUTTER = "gutter"
LEARNED = "learned"
#: The DEFAULT since v1.52.0 (Dan, 2026-09-11: recall first). Resolved ONCE
#: per run to `LEARNED` when a model is configured and loadable, else to
#: `GUTTER`, and the RESOLVED value is what the stamp records -- "auto" itself
#: never reaches a stamp, so two machines' stamps still say what ran.
AUTO = "auto"
PANEL_DETECTORS = (GUTTER, LEARNED)


def resolve_panel_detector(panel_detector: str, panel_detector_onnx=None) -> tuple[str, str]:
    """(resolved mode, note). `auto` -> learned when the ONNX model is usable
    here, else gutter with a note naming why; explicit modes pass through."""
    if panel_detector != AUTO:
        return panel_detector, ""
    from .panel_detector import panel_detector_status
    st = panel_detector_status(panel_detector_onnx)
    if st["available"]:
        return LEARNED, ""
    return GUTTER, (f"panel_detector auto resolved to gutter: {st['reason']} "
                    f"(install: {st['install']})")

#: Image-file suffixes treated as standalone supplement media.
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".webp",
                   ".bmp"}

#: Git LFS pointer files masquerade as supplements: ~130 bytes of text where a
#: corpus record claims an image. A known hazard on these corpora -- see the
#: memory note on LFS stub corruption. Detected by prefix, refused by name.
_LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"

#: Exclusion thresholds. `tiny` is pixels of the DECODED image (a 60x60 icon
#: is furniture at any DPI); furniture needs the same bytes on this many
#: distinct pages at roughly the same spot.
_TINY_MIN_SIDE = 64
_TINY_MIN_AREA = 96 * 96


def _is_tiny(width: int, height: int) -> bool:
    """The `tiny` gate, in decoded pixels. One definition: it was written
    out at six harvest sites (embedded streams, visible crops, tile
    composites, supplement media, manifest renders, rendered regions)."""
    return min(width, height) < _TINY_MIN_SIDE or width * height < _TINY_MIN_AREA


def _experiment(name: str) -> bool:
    """Is recall lever `name` (`image_analysis.EXPERIMENTS`) active here?
    Imported lazily: `image_analysis` imports this module."""
    from .image_analysis import active_experiments
    return name in active_experiments()


#: `strip_panels` (experiment, review 2026-10-01). A Western blot embedded
#: one lane-row per stream is a STRIP: 272x32 and 287x48 px on
#: 10.1038/ncb2090 Figs 3j and 6, visually confirmed bands, withheld as
#: `tiny` by the 64-px short-side gate although the learned splitter keeps
#: crops down to 40 px -- whether a blot is compared depended on how the
#: publisher embedded it. A tiny-gated stream at least this long and this
#: thick is admitted to the KEYPOINT tier only (`image_analysis` routes on
#: the record's `strip_panel` key), unless `_strip_bar_reason` names it.
_STRIP_MIN_LONG_SIDE = 200
_STRIP_MIN_SHORT_SIDE = 24
#: The uniform / colour-bar suppressor. A strip whose grey levels barely
#: vary is a rule or a blank band; a strip whose variation is almost all
#: ALONG its long axis (each cross-section nearly constant) is a 1-D
#: profile -- a colour/intensity scale bar or gradient legend -- not a blot,
#: whose bands sit on background above and below. Text strips (two-bin ink
#: on ground) are the glyph signature `image_analysis` already names.
_STRIP_MIN_STD = 6.0
_STRIP_MAX_PROFILE_SHARE = 0.92
_STRIP_GLYPH_TOP2_MIN = 0.85


def _is_strip(width: int, height: int) -> bool:
    return (max(width, height) >= _STRIP_MIN_LONG_SIDE
            and min(width, height) >= _STRIP_MIN_SHORT_SIDE)


def _strip_bar_reason(gray: np.ndarray | None) -> str | None:
    """Why a strip-shaped stream is NOT a blot candidate, or None.

    `uniform_bar` (no texture), `profile_bar` (a 1-D gradient / colour
    scale: >= 92% of its variance is explained by the long-axis profile),
    `text_strip` (two grey bins hold >= 85% of the pixels) or
    `no_decoded_pixels`.
    """
    if gray is None or gray.size == 0:
        return "no_decoded_pixels"
    g = np.asarray(gray, dtype=np.float64)
    if g.shape[0] > g.shape[1]:
        g = g.T                       # long axis along columns
    total = float(g.var())
    if total < _STRIP_MIN_STD ** 2:
        return "uniform_bar"
    profile = g.mean(axis=0)          # the long-axis profile
    if float(profile.var()) / total >= _STRIP_MAX_PROFILE_SHARE:
        return "profile_bar"
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    top2 = float(np.sort(hist)[-2:].sum()) / max(int(hist.sum()), 1)
    if top2 >= _STRIP_GLYPH_TOP2_MIN:
        return "text_strip"
    return None


def _admit_strip(panel: Panel, gray: np.ndarray | None,
                 strips: dict[str, Any]) -> bool:
    """`strip_panels`: should this tiny-gated panel be admitted as a strip?

    Records the decision in `strips` (admitted ids; suppressed counts by
    reason) and on the panel's warnings when it is strip-shaped, so a
    strip the suppressor withheld stays `tiny` WITH its reason named."""
    if not _is_strip(panel.width, panel.height):
        return False
    why = _strip_bar_reason(gray)
    if why is not None:
        strips["suppressed"][why] = strips["suppressed"].get(why, 0) + 1
        panel.warnings.append(
            f"strip-shaped ({panel.width}x{panel.height} px) but {why}: "
            "left `tiny` by the strip_panels suppressor")
        return False
    strips["admitted"].append(panel.panel_id)
    panel.warnings.append(
        f"strip-shaped ({panel.width}x{panel.height} px), below the tiny "
        "gate: admitted to the KEYPOINT tier only (strip_panels experiment)")
    return True


#: `hairline_identity` (experiment, review 2026-10-01). A placement is
#: `partial` when its clip trims more than 0.05 pt off any edge, and the
#: stream is then withheld (`visible_crops_only`): its crops are compared,
#: but they have no stream identity, so tiers 1-2 never see the stream.
#: MEASURED: 569 of 596 partial placements were >= 98% visible (254 >=
#: 99.5%) -- typesetting hairlines, not cropping -- and the single TRUE
#: ISSUE of the 581 reviewed internal papers was withheld this way. At or above
#: this visible share of its placed area the placement counts as SHOWN --
#: or when the clip hides at most `_HAIRLINE_MAX_TRIM_PX` source pixels on
#: every edge. The second rule exists because the first, alone, misses the
#: case that defined the lever: MEASURED 2026-10-01, that true issue is one
#: 313x236 px stream placed TWICE in its Figure 3, each placement clipped
#: to the 311x234 px inside it -- one pixel per edge, 99.44% of the area.
#: Two hidden rows or columns cannot carry a duplication claim, whatever
#: share of a small panel they are.
_HAIRLINE_MIN_VISIBLE_FRAC = 0.995
_HAIRLINE_MAX_TRIM_PX = 2.0


def _visible_area_frac(bbox, visible_bbox) -> float | None:
    """Visible share of a placement's area, in PDF points; None unknown."""
    if not bbox or not visible_bbox:
        return None
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    if area <= 0:
        return None
    vis = (max(0.0, visible_bbox[2] - visible_bbox[0])
           * max(0.0, visible_bbox[3] - visible_bbox[1]))
    return round(min(1.0, vis / area), 5)


#: `scan_crops` (experiment, review 2026-10-01). A detection on a page image
#: covering this much of the page is the page, not a panel.
_SCAN_CROP_MAX_PAGE_FRAC = 0.80


def _scan_crop_records(page_panels: list[Panel], figures_result,
                       panel_detector_onnx, warnings: list[str]
                       ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """`scan_crops`: panels cut from a SCANNED document's page images.

    `_classify_scanned_pages` withholds every page image of a scan, because
    the figures are pixels inside them. Here the learned panel detector runs
    on each page image; every box it keeps (at least `min_panel_side` on
    both sides, under `_SCAN_CROP_MAX_PAGE_FRAC` of the page) becomes a
    `scan_crop` record re-croppable from the page PNG through
    `parent_panel_id` / `crop_box`, exactly like a `crop_segment`. The
    channel is outside ORIGINAL_BYTES, so only the perceptual and keypoint
    tiers see it. Its one placement is the box mapped onto the page through
    the page image's transform, labelled from the page's captions
    (`_map_placement_to_figure`). MEASURED (review 2026-10-01) on
    `10.1016--0197-4580(96)00021-8`: the detector found all 6 micrographs of
    Fig. 2 at 0.81-0.97, typed a Northern blot `Graphs` and missed a
    Western -- the type is recorded as detected, and is not trusted beyond
    what the chart gates already do with it.

    Returns (records, summary). A detector unavailable here is REFUSED by
    name in the summary and in `warnings`, and nothing is produced: the
    paper then stays `scanned_pages`, never "examined"."""
    import fitz
    from .panel_detector import detect_panels_png, min_panel_side, panel_detector_status
    summary: dict[str, Any] = {"n_page_images": len(page_panels), "n_pages_run": 0,
                               "n_detections": 0, "n_crops": 0, "n_labelled": 0,
                               "dropped": {}}
    st = panel_detector_status(panel_detector_onnx)
    if not st["available"]:
        summary.update(status="detector_unavailable", reason=st["reason"])
        warnings.append(
            f"scan_crops: the learned panel detector is unavailable here "
            f"({st['reason']}); the {len(page_panels)} page image(s) of this "
            "scan stay withheld -- their figures are UNEXAMINED, not clean")
        return [], summary
    records: list[dict[str, Any]] = []
    for page in page_panels:
        pls = [pl for pl in page.placements
               if pl.get("visibility") in ("visible", "partial") and pl.get("transform")]
        if not page.image_path or not page.width or not pls:
            # `unknown` visibility is NOT admitted: on a mixed-raster scan the
            # page image sits under a separately embedded figure stream, and
            # a crop of the page's low-resolution copy would "match" the
            # figure laid over it (10.1002/ana.410290409, 4 of 8 pages).
            why = ("page_not_decoded" if not page.image_path or not page.width
                   else "page_visibility_unknown")
            summary["dropped"][why] = summary["dropped"].get(why, 0) + 1
            continue
        seg = detect_panels_png(page.image_path, panel_detector_onnx)
        if seg.get("unavailable"):
            summary["dropped"]["detector_failed"] = summary["dropped"].get("detector_failed", 0) + 1
            warnings.append(f"scan_crops: {page.panel_id}: detector failed ({seg['reason']}); "
                            "this page's figures are UNEXAMINED")
            continue
        summary["n_pages_run"] += 1
        dets = seg.get("detections") or []
        summary["n_detections"] += len(dets)
        H, W = page.height, page.width
        floor = min_panel_side(H, W)
        gray = None
        pl = pls[0]
        matrix = fitz.Matrix(*pl["transform"])
        for k, d in enumerate(dets, start=1):
            r0, c0, r1, c1 = (int(round(v)) for v in d["box"])
            r0, c0 = max(0, r0), max(0, c0)
            r1, c1 = min(H, r1), min(W, c1)
            if r1 - r0 < floor or c1 - c0 < floor:
                why = "below_min_panel_side"
            elif (r1 - r0) * (c1 - c0) >= _SCAN_CROP_MAX_PAGE_FRAC * H * W:
                why = "whole_page"
            else:
                why = ""
            if why:
                summary["dropped"][why] = summary["dropped"].get(why, 0) + 1
                continue
            if gray is None:
                gray = _gray_from_png_path(page.image_path)
                if gray is None:
                    summary["dropped"]["page_undecodable"] = (
                        summary["dropped"].get("page_undecodable", 0) + 1)
                    break
            crop = gray[r0:r1, c0:c1]
            rect = fitz.Rect(c0 / W, r0 / H, c1 / W, r1 / H) * matrix
            bbox = [round(rect.x0, 2), round(rect.y0, 2), round(rect.x1, 2), round(rect.y1, 2)]
            label, basis = _map_placement_to_figure(int(pl["page"]), bbox, figures_result)
            rec = Panel(
                paper_id=page.paper_id, panel_id=f"{page.panel_id}-scan{k}",
                source=page.source, acquisition=SCAN_CROP, ext="png",
                width=c1 - c0, height=r1 - r0, phash=phash64(crop),
                entropy_bits=round(shannon_entropy_bits(crop), 3),
                occurrence_revision=page.occurrence_revision,
                segmenter=LEARNED, panel_type=d.get("class"),
                panel_type_confidence=d.get("confidence"))
            rec.detection = {"model_id": seg.get("model_id"),
                             "weights_sha256": seg.get("weights_sha256"),
                             "class": d.get("class"), "confidence": d.get("confidence"),
                             "type_source": "scan_page_detection"}
            if _is_tiny(rec.width, rec.height):
                rec.skip_reason = "tiny"
            rec.placements = [{
                "page": int(pl["page"]), "bbox": bbox, "visible": True,
                "visibility": "visible", "visible_bbox": bbox,
                "mirrored": pl.get("mirrored", False),
                "rotation_deg": pl.get("rotation_deg", 0.0),
                "placed_w_pt": round(bbox[2] - bbox[0], 2),
                "placed_h_pt": round(bbox[3] - bbox[1], 2),
                "figure_label": label, "label_basis": basis,
                "note": (f"detector box on the page image {page.panel_id}; "
                         "the box mapped onto the page through its transform")}]
            rec.n_visible_placements = 1
            rec.warnings.append(
                f"cut from the scanned page image {page.panel_id} by the learned "
                f"panel detector ({d.get('class')}, {d.get('confidence')}): "
                "re-scanned pixels, perceptual/keypoint tiers only, no stream "
                "identity (scan_crops experiment)")
            out = rec.as_dict()
            out.update(parent_panel_id=page.panel_id,
                       crop_box=[int(r0), int(c0), int(r1), int(c1)])
            records.append(out)
            summary["n_crops"] += 1
            summary["n_labelled"] += bool(label)
    summary["status"] = "ran"
    summary["n_eligible"] = sum(1 for r in records if r["skip_reason"] is None)
    return records, summary


def _hairline_trim_px(transform, visible_bbox, width: int, height: int) -> float | None:
    """The most SOURCE pixels a clip hides on any one edge of an
    axis-aligned placement (0 = nothing hidden), or None when it cannot be
    read (rotated/skewed transform, singular matrix, no size)."""
    import fitz
    if not transform or not visible_bbox or not width or not height:
        return None
    a, b, c, d, e, f = transform
    if not ((abs(b) < 1e-6 and abs(c) < 1e-6) or (abs(a) < 1e-6 and abs(d) < 1e-6)):
        return None
    if abs(a * d - b * c) < 1e-9:
        return None
    unit = fitz.Rect(visible_bbox) * ~fitz.Matrix(a, b, c, d, e, f)
    trims = (unit.x0 * width, (1 - unit.x1) * width,
             unit.y0 * height, (1 - unit.y1) * height)
    return round(max(0.0, max(trims)), 3)


def _mark_strips(records: list[dict[str, Any]], strips: dict[str, Any]) -> list[str]:
    """Tag admitted strips' records in place (`strip_panel: True`), the key
    `image_analysis` routes on, and return the ids of those still ELIGIBLE
    (a strip stream later withheld -- e.g. `visible_crops_only`, its crop
    admitted in its place -- is tagged but not counted)."""
    admitted = set(strips["admitted"])
    eligible = []
    for rec in records:
        if rec.get("panel_id") in admitted:
            rec["strip_panel"] = True
            if rec.get("skip_reason") is None:
                eligible.append(rec["panel_id"])
    return eligible


#: `extract_panels(max_panels=N)` budgets N NON-tiny streams; every distinct
#: stream, tiny or not, is still decoded, so the total is capped at this
#: multiple of N to keep a pathological PDF (thousands of glyph images)
#: bounded. 10.1038/ncb2090 has 357 streams on 29 pages.
_STREAM_HARD_CAP_FACTOR = 5
_FURNITURE_MIN_PAGES = 3
_FURNITURE_POSITION_TOL_PT = 6.0
#: The margin rule (see `_classify_furniture`): no page-count threshold at
#: all when a placement sits WHOLLY inside a page-margin band and is too small
#: to be a data panel. One placement is enough because the geometry alone
#: settles it -- the band is 10% of page height, so a figure large enough to
#: carry data cannot fit inside one, while publisher marks are exactly this
#: shape. Measured: the CrossMark "Check for updates" badge is placed ONCE per
#: paper at 45x45 pt in the top band (it matched across two Wiley papers and
#: was caught by neither the per-page nor the corpus screen), and the Bentham
#: end-page mark appears on exactly 2 pages.
_FURNITURE_MARGIN_MIN_PAGES = 1
_FURNITURE_MAX_SIDE_PT = 72.0
_MARGIN_BAND_FRAC = 0.10
#: The first-page header rule: a small, UNCAPTIONED stream placed only on page
#: 1, wholly inside its top quarter, is a publisher mark. The 10% margin band
#: is too shallow for a title-page masthead block. Measured 2026-09-25 on
#: sajani_s_lakka_rw20260922: the Elsevier tree logo (60x65 pt, bottom edge
#: at 138 of 794 pt = 17% of the page) is placed once per paper, cleared none
#: of the other rules, and was reported as cross-paper reuse between every
#: pair of four Elsevier papers (6 of that run's 12 cross items). A read-only
#: scan of existing panel indexes found this shape withholds 4 of 9,024
#: eligible Masliah panels and 14 of 42,165 internal-reviewed ones -- every one a
#: header mark (Elsevier tree and cover thumbnail, CrossMark, ASM, Ivyspring).
_FIRST_PAGE_HEADER_FRAC = 0.25
#: A placement covering essentially the whole page is a background, advert or
#: cover plate -- never a figure panel. Measured: the image shared by five
#: Bentham papers (sha `e1a7a7da...`) is laid down at 595x842 pt, the full A4
#: sheet, on two pages of each paper.
_FULL_PAGE_COVER_FRAC = 0.90
#: The full-page rule needs the SAME picture on this many pages. It used to
#: borrow `_FURNITURE_MARGIN_MIN_PAGES`, and when that was lowered 2 -> 1 for
#: the CrossMark badge (48eb1fa6) the full-page rule silently went to ONE
#: page: every page image of a scanned paper -- a different picture on every
#: page, nothing repeated -- became "a background, advert or cover plate".
#: MEASURED 2026-10-01 on masliah_subset: 10 of its 26 `all_panels_withheld`
#: papers were exactly that (Acrobat 3.0 Capture, PageGenie and Acrobat
#: Image Conversion scans), 16 scans in all. A lone full-sheet picture is
#: not furniture; a scanned DOCUMENT is named by `_classify_scanned_pages`.
_FURNITURE_FULL_PAGE_MIN_PAGES = 2
#: A document is a SCAN when at least this fraction of its pages carry a
#: picture covering `_FULL_PAGE_COVER_FRAC` of the sheet. MEASURED
#: 2026-10-01: the 16 masliah_subset scans have such a picture on 100% of
#: their pages, four more mixed scans (strip-sliced text pages, page-image
#: figure plates, a JSTOR cover sheet) on 54-95%; across all 572 internal-reviewed
#: papers ONE document has any, on 1 of its 17 pages.
_SCAN_MIN_PAGE_FRAC = 0.5
_TILE_EDGE_TOL_PT = 1.5

_TILE_FILL_MIN = 0.97
#: Tile REASSEMBLY (`reassemble_tiles=True`). Adjacency plus fill says the
#: strips jointly cover a rectangle; it cannot say whether they are one
#: photograph or several stacked flush (a column of western-blot strips is
#: exactly that shape). The pixels can: across a real slice the last row of
#: one strip continues into the first row of the next, so the seam
#: difference is no larger than the strip's own row-to-row drift. The
#: statistic is `(seam + 1) / (internal + 1)` with `seam` the mean absolute
#: difference across the joint and `internal` the mean difference between
#: rows three apart on either side of it; the group verdict is the MEDIAN
#: over its seams, so one seam that lands on a real edge inside a
#: 53-strip micrograph cannot veto the figure. MEASURED 2026-09-11 over
#: 1,086 corpus PDFs: true slices (Springer 1998, Wiley, Elsevier 2019,
#: MDPI 2023-25, and the Masliah page scans) score 0.15-0.75; a stack of
#: distinct blot strips scores 1.08 and equal-size panel grids 1.5-5. The
#: separation is narrow and rests on ~10 papers, which is why every group
#: records its ratio whether or not it is reassembled: the first corpus run
#: with the flag on can re-derive this number from the output.
_TILE_SEAM_MAX_RATIO = 0.9
#: Strips of one photograph are laid down at one pixel scale. A member whose
#: px-per-pt differs from the group median by more than this fraction is a
#: different image that happens to touch; the group is refused, not resampled
#: into a fake.
_TILE_SCALE_TOL = 0.02
#: A seam needs rows three apart on each side, so a member thinner than this
#: along the seam axis cannot be tested and refuses the group.
_TILE_MIN_SEAM_PX = 4
#: A group whose union spans this fraction of the page WIDTH is a scanned
#: sheet, whatever its height: a strip laid from x=0 to x=612 is a page,
#: never a figure (a figure sits inside the text block). Needed beside the
#: cover-fraction test because a scanned page's strip chain is broken by
#: strips the harvest withheld for other reasons (a header stream reused on
#: every page), so its fragments cover well under 90% of the sheet each.
#: MEASURED 2026-09-11 on `10.1016--0006-8993(96)00014-5`: four fragments of
#: 10-17 strips, 2550 px wide, entropy 0.3-1.0 -- text, not panels.
_TILE_PAGE_WIDTH_FRAC = 0.95


# ---------------------------------------------------------------------------
# The panel record
# ---------------------------------------------------------------------------


@dataclass
class Panel:
    """One raster image and every place the paper uses it."""

    paper_id: str
    panel_id: str                   # "xref34", "media:supp2.docx/image3.png"
    source: str                     # file the bytes came from
    acquisition: str                # provenance channel, see module docstring
    xref: int | None = None         # PDF xref, embedded_stream only
    ext: str = ""                   # stream format as shipped ("jpeg", "png")
    colorspace: str = ""
    width: int = 0                  # decoded pixel dimensions
    height: int = 0
    content_sha256: str = ""        # sha256 of the ORIGINAL stream bytes
    decoded_digest: str = ""       # resource aliases share a paint inventory
    rendered_pixel_sha256: str = ""
    occurrence_revision: int | None = None
    visibility_unresolved: bool = False
    smask: int | None = None        # soft-mask xref if the PDF attached one
    #: The soft mask was decoded and EVERY sample is 255: it hides nothing.
    #: Word/Acrobat PDFMaker attaches one to most PNG figures (12 of 16 on
    #: the Dickendesher thesis, 2026-09-14); read as unmasked. False also
    #: when the mask could not be decoded -- unknown is not opaque.
    smask_opaque: bool = False
    #: `opaque` / `cutout` / `blend` / `undecodable` (`_soft_mask_verdict`);
    #: a cut-out is compared with its hidden pixels blanked to white.
    smask_kind: str = ""
    smask_opaque_frac: float | None = None
    phash: str | None = None        # 64-bit perceptual hash, 16 hex chars
    entropy_bits: float | None = None
    #: Every placement: {"page": int (1-based), "bbox": [x0,y0,x1,y1] in PDF
    #: points, "mirrored": bool, "rotation_deg": float, "figure_label": str|None,
    #: "label_basis": one of `LABEL_BASES` (None when unlabelled)}
    placements: list[dict] = field(default_factory=list)
    image_path: str = ""            # normalized PNG written by this module
    skip_reason: str | None = None  # None = eligible for matching
    decode_caveat: str = ""         # non-empty when pixels could not be decoded
    n_visible_placements: int = 0   # placements a reader can actually see
    never_displayed: bool = False   # in the file, shown on no page
    warnings: list[str] = field(default_factory=list)
    #: Learned panel detector (`panel_detector.py`), learned mode only. The
    #: TYPE is set on a whole panel when one detection covers it, or -- for a
    #: figure the detector saw boxes in but that stays ONE panel (refused
    #: split, below the montage gate, boxes too small) -- as the majority
    #: class of its detections (`detection["type_source"]` says which); a
    #: split parent keeps `panel_type=None` and the crops carry theirs.
    #: `segmenter` names the splitter that produced a CROP ("gutter" /
    #: "learned"); on a parent it is set in learned mode only, so gutter
    #: segmentation leaves parent records byte-identical to a run without it.
    panel_type: str | None = None
    panel_type_confidence: float | None = None
    segmenter: str | None = None
    detection: dict | None = None   # compact learned record, see _segment_one
    #: Raw-stream proof (`figure_sources.raw_stream_proof`), embedded
    #: streams only: sha256 of the xref stream AS STORED, whether
    #: `content_sha256` hashes those same bytes, and the stream's `/Filter`
    #: ("DCTDecode", "FlateDecode", "JPXDecode", "" when unfiltered). None /
    #: "" on every other channel and when the proof could not be read.
    raw_stream_sha256: str | None = None
    passthrough: bool | None = None
    stream_filter: str = ""
    #: xrefs whose decoded bitmap is this panel's (resource aliases absorbed
    #: as `same_visible_occurrence`); empty when the stream has one xref.
    alias_xrefs: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Perceptual hash + texture measures (numpy + scipy only -- both are declared
# hard dependencies, so THIS tier of evidence needs nothing optional at all)
# ---------------------------------------------------------------------------


def _block_mean_resize(gray: np.ndarray, size: int = 32) -> np.ndarray:
    """Area-average `gray` down to `size` x `size` without cv2.

    Block boundaries come from linspace, so any input >= 1x1 works; an image
    SMALLER than the target is index-repeated rather than interpolated, which
    is fine for a hash (tiny images are excluded from matching anyway).
    """
    h, w = gray.shape
    row_edges = np.linspace(0, h, size + 1).round().astype(int)
    col_edges = np.linspace(0, w, size + 1).round().astype(int)
    out = np.empty((size, size), dtype=np.float64)
    for i in range(size):
        r0, r1 = row_edges[i], max(row_edges[i + 1], row_edges[i] + 1)
        band = gray[min(r0, h - 1):max(r1, 1), :]
        for j in range(size):
            c0, c1 = col_edges[j], max(col_edges[j + 1], col_edges[j] + 1)
            out[i, j] = band[:, min(c0, w - 1):max(c1, 1)].mean()
    return out


def _block_means_exact(gray: np.ndarray, size: int = 32) -> np.ndarray | None:
    """`_block_mean_resize(gray.astype(float64), size)`, bit for bit, in two
    `np.add.reduceat` passes instead of size*size Python-level `mean` calls
    (42% of a figure-heavy paper's harvest) -- or None where that identity
    is not guaranteed, and the caller takes the loop.

    Guaranteed when the image is at least `size` on both sides (the
    linspace edges then strictly increase, so the loop's blocks are exactly
    the partition reduceat sums over) and the pixels are 8- or 16-bit
    unsigned (or bool): every partial sum is then an integer below 2**53,
    exact in float64 in any order, and `mean` is that sum divided by the
    block's pixel count -- the same division done here."""
    h, w = gray.shape
    if h < size or w < size or gray.dtype.kind not in "bu" or gray.dtype.itemsize > 2:
        return None
    rows = np.linspace(0, h, size + 1).round().astype(int)
    cols = np.linspace(0, w, size + 1).round().astype(int)
    rh, cw = np.diff(rows), np.diff(cols)
    if rh.min() < 1 or cw.min() < 1:
        return None
    sums = np.add.reduceat(np.add.reduceat(gray, rows[:-1], axis=0, dtype=np.float64),
                           cols[:-1], axis=1)
    return sums / (rh[:, None] * cw[None, :])


def phash64(gray: np.ndarray) -> str:
    """64-bit DCT perceptual hash of a grayscale array, as 16 hex chars.

    The standard construction (pHash): area-resize to 32x32, 2-D DCT, keep the
    top-left 8x8 of coefficients, drop the DC term, threshold at the median.
    Self-contained on numpy + `scipy.fft.dct` rather than the `imagehash`
    package (not installed here) or `cv2.img_hash` (lives only in the CONTRIB
    build of OpenCV -- a plain `opencv-python` install lacks it, and the
    near-duplicate tier must not be hostage to which OpenCV variant is
    present).
    """
    from scipy.fft import dct

    small = _block_means_exact(gray, 32)
    if small is None:
        small = _block_mean_resize(gray.astype(np.float64), 32)
    coeff = dct(dct(small, axis=0, norm="ortho"), axis=1, norm="ortho")
    block = coeff[:8, :8].flatten()
    block = np.delete(block, 0)                      # drop DC
    bits = block > np.median(block)
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:016x}"


def hamming64(a: str, b: str) -> int:
    """Hamming distance between two 16-hex-char hashes."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def shannon_entropy_bits(gray: np.ndarray) -> float:
    """Shannon entropy of the 256-bin grayscale histogram, in bits.

    The texture gate: a uniform white panel is ~0 bits, a micrograph is
    typically > 6. Matching two low-entropy panels proves only that both are
    blank -- the BioFors lesson (plain textures flood matchers) enforced as a
    number rather than a hope.
    """
    hist = (np.bincount(gray.ravel(), minlength=256)
            if gray.dtype == np.uint8
            else np.histogram(gray, bins=256, range=(0, 256))[0])
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-(p * np.log2(p)).sum())


def top_bin_fraction(gray: np.ndarray) -> float:
    """Fraction of pixels in the single most common intensity bin."""
    hist = (np.bincount(gray.ravel(), minlength=256)
            if gray.dtype == np.uint8
            else np.histogram(gray, bins=256, range=(0, 256))[0])
    total = hist.sum()
    return float(hist.max() / total) if total else 1.0


# ---------------------------------------------------------------------------
# Engine seam
# ---------------------------------------------------------------------------


def _probe_fitz() -> str:
    try:
        import fitz  # noqa: F401
    except ImportError:
        return "PyMuPDF is not installed"
    return ""


def _mute_mupdf() -> None:
    """Stop MuPDF writing publisher-PDF format complaints to stderr.

    Lines like `No common ancestor in structure tree`, `cmsOpenProfileFromMem
    failed`, and `ICC profile (N=3) is not Gray` are C-library diagnostics,
    not Python exceptions, and they do not mean the harvest failed. Measured
    on the masliah image track: papers that printed them still returned
    panels, perceptual hashes, and (where present) duplicate groups.

    They must NOT select the pdfplumber fallback. That path is for a file
    MuPDF cannot OPEN (`unreadable` / repaired). It drops every perceptual
    tier, which would hide near-duplicates on papers that harvested fine.
    """
    try:
        import fitz
    except ImportError:
        return
    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)


def _drain_mupdf_warnings() -> list[str]:
    """Take stored MuPDF messages off the process so they stay auditable.

    Display is muted separately; without this drain the complaints exist
    only as terminal scrollback and vanish. Deduped: the same structure-tree
    line is often printed once per page.
    """
    try:
        import fitz
    except ImportError:
        return []
    raw = fitz.TOOLS.mupdf_warnings(reset=True) or ""
    out: list[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        line = line.strip()
        if not line or line in seen:
            continue
        seen.add(line)
        out.append(f"MuPDF format note: {line}")
    return out


def _attach_mupdf_notes(warnings: list[str]) -> list[str]:
    """Append drained MuPDF notes to a harvest warnings list, in place.

    Returns the RAW lines drained by this call (deduped), so a caller that
    drains immediately after one stream's decode can attribute them to that
    stream; nothing is lost -- every line still lands in `warnings`.
    """
    raw: list[str] = []
    for note in _drain_mupdf_warnings():
        raw.append(note[len("MuPDF format note: "):])
        if note not in warnings:
            warnings.append(note)
    return raw


#: MuPDF lines that are colour-management chatter, not a decode failure
#: (`_mute_mupdf` names them): a stream that printed one of these decoded.
_MUPDF_BENIGN_MARKERS = ("icc", "profile", "cms", "structure tree",
                         "common ancestor")


#: Words MuPDF's decoders use for themselves, per `/Filter` codec, so a
#: page's drained messages can be attributed to the stream they describe.
_CODEC_MESSAGE_MARKERS = {
    "JBIG2Decode": ("jbig2",),
    "CCITTFaxDecode": ("faxd", "ccitt", "fax "),
    "JPXDecode": ("jpx", "openjpeg", "jp2", "jpeg 2000", "jpeg2000"),
    "DCTDecode": ("jpeg", "dct", "huffman", "jfif"),
    "FlateDecode": ("flate", "zlib", "inflate"),
    "LZWDecode": ("lzw",),
    "RunLengthDecode": ("runlength", "run length"),
}


def _decode_error_lines(lines: list[str], codec: str) -> list[str]:
    """The MuPDF lines drained during ONE PAGE's pass that describe a
    stream of this codec failing to decode.

    MEASURED 2026-09-14, PyMuPDF 1.27.2: a JBIG2 or CCITT stream that
    cannot be decoded does NOT raise -- `extract_image` and `fitz.Pixmap`
    return an all-zero or garbage bitmap and leave "jbig2dec error ...
    cannot complete jbig2 image" / "format error: overflow in 1d faxd" in
    the warning store; only JPX raises. A raise-only guard would therefore
    never fire on the two codecs it was written for. And the messages
    arrive ONCE, when the renderer inventory first decodes the page: the
    harvest's own decode a moment later is served from MuPDF's image store
    in silence, so they are collected per page and attributed by codec
    rather than drained per stream. Colour-management chatter (`_mute_mupdf`
    names it) is not a decode failure and is excluded.
    """
    markers = _CODEC_MESSAGE_MARKERS.get(codec, ())
    if not markers:
        return []
    out = []
    for ln in lines:
        low = ln.lower()
        if any(m in low for m in _MUPDF_BENIGN_MARKERS):
            continue
        if any(m in low for m in markers):
            out.append(ln)
    return out


def _attribute_decode_errors(page_panels: list[Panel], page_lines: list[str],
                             skipped: dict[str, int]) -> None:
    """Apply one page's drained MuPDF decode messages to the streams first
    read on it (see `_decode_error_lines`), and WITHHOLD each one.

    A pixmap MuPDF filled with zeros or garbage after "cannot complete
    jbig2 image" / "overflow in 1d faxd" is not the authors' picture, and a
    pHash or keypoint match on garbage would be a manufactured finding
    (lead's call, 2026-09-14). So the panel is `undecodable` like a stream
    that raised, its pixels are withdrawn, the caveat names the filter and
    the MuPDF text, and the count is `decode_errors_<codec>` -- distinct
    from `undecoded_<codec>`, which is the RAISING case -- so the gate can
    tell the two failure shapes apart by filter."""
    if not page_lines:
        return
    for panel in page_panels:
        if panel.decode_caveat or panel.skip_reason == "undecodable":
            continue
        codec = _filter_codec(panel.stream_filter)
        errs = _decode_error_lines(page_lines, codec)
        if not errs:
            continue
        detail = "; ".join(errs)
        panel.decode_caveat = (
            f"{codec} stream {panel.xref} could not be decoded (MuPDF: "
            f"{detail}); the bitmap MuPDF returned is blank or garbage, not "
            "the authors' picture, so this panel is withheld from every "
            "tier -- UNREAD, not absent")
        if panel.image_path:
            Path(panel.image_path).unlink(missing_ok=True)
        panel.phash = None
        panel.entropy_bits = None
        panel.image_path = ""
        panel.skip_reason = "undecodable"
        skipped["undecodable"] += 1
        skipped[f"decode_errors_{codec}"] = skipped.get(f"decode_errors_{codec}", 0) + 1


def _filter_codec(stream_filter: str) -> str:
    """`/Filter` -> the image codec name for a counter key: the LAST filter
    of a chain (`[/FlateDecode /DCTDecode]` -> `DCTDecode`), `unfiltered`
    for a raw stream."""
    names = [t.strip("/[]") for t in str(stream_filter or "").split()
             if t.strip("/[] ")]
    return names[-1] if names else "unfiltered"


def _inline_image_rows(page) -> tuple[list[dict] | None, str]:
    """`(rows, error)`: `get_image_info(xrefs=True)` rows with xref 0 --
    inline (`BI ... ID ... EI`) images, which have no stream identity and
    cannot be harvested. `rows` is None and `error` names the failure when
    the inventory itself could not be read (a named refusal, never zero)."""
    try:
        return [row for row in page.get_image_info(xrefs=True)
                if not row.get("xref")], ""
    except Exception as exc:  # noqa: BLE001 -- named in the page warning
        return None, f"{type(exc).__name__}: {exc}"


def _stencil_art_gray(pix) -> np.ndarray:
    """An `/ImageMask` pixmap (colorspace None, one alpha byte per pixel,
    255 = painted) -> 8-bit grey artwork: ink 0, paper 255. MuPDF applies
    the stream's `/Decode` before we see the samples (measured both
    polarities 2026-09-14), so 255 always means "this pixel is painted"."""
    samples = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n)[:, :, 0]
    return (255 - samples).astype(np.uint8)


def _probe_cv2() -> str:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "opencv (cv2) is not installed"
    return ""


def _probe_panel_detector(panel_detector_onnx=None) -> str:
    """Reason the learned panel detector is unusable here, or "" -- for the
    model path the RUN was given (`--panel-detector-onnx`), else the one the
    environment names."""
    from .panel_detector import panel_detector_status
    return panel_detector_status(panel_detector_onnx)["reason"]


#: (key, human name, probe, what its absence costs, install hint).
ENGINES: tuple[tuple[str, str, Any, str, str], ...] = (
    ("fitz", "PyMuPDF", _probe_fitz,
     "no panel extraction at all -- every image tier is unavailable",
     "pip install pymupdf"),
    ("cv2", "OpenCV", _probe_cv2,
     "exact and near-duplicate tiers still run; the transformed-match tier "
     "(rotated/flipped/rescaled panels) is unavailable",
     "pip install opencv-python-headless"),
    ("panel_detector", "learned panel detector (ONNX)", _probe_panel_detector,
     "gutter segmentation still runs; learned montage splitting and panel "
     "typing are unavailable, and a run that asked for them "
     "(--panel-detector learned) REFUSES rather than silently using gutters",
     "pip install onnxruntime; export weights per docs/panel_detector_weights.md; "
     "set METASCIENCE_PANEL_DETECTOR_ONNX"),
)


def panel_engine_status(panel_detector_onnx: str | Path | None = None
                        ) -> dict[str, Any]:
    """Which image engines this machine has, and what each absence costs.

    Same contract as `ocr.engine_status()`: returned rather than raised, and
    reported verbatim in refusals, so "no engine here" can never be read as
    "no duplication there".

    `panel_detector_onnx` is the model path the run was GIVEN. Without it the
    probe could only read the environment variable, and every status file of
    a sweep that passes `--panel-detector-onnx` said
    `learned_panel_detector_available: false, "no model configured"` beside
    `panel_detector.mode: learned` (2026-10-01; LESSONS 12). The detector row
    names the path it probed, so a reader can see which model it means.
    """
    from .panel_detector import resolve_weights_path
    probed = []
    for key, name, probe, cost, hint in ENGINES:
        try:
            reason = (probe(panel_detector_onnx) if key == "panel_detector"
                      else probe())
        except Exception as exc:                      # a probe must never raise
            reason = f"probe failed: {type(exc).__name__}: {exc}"
        row = {"engine": key, "name": name, "available": not reason,
               "reason": reason, "cost_of_absence": cost, "install": hint}
        if key == "panel_detector":
            weights = resolve_weights_path(panel_detector_onnx)
            row["weights_path"] = str(weights) if weights else ""
        probed.append(row)
    by_key = {row["engine"]: row for row in probed}
    return {
        "available": by_key["fitz"]["available"],
        "transformed_tier_available": (by_key["fitz"]["available"]
                                       and by_key["cv2"]["available"]),
        "learned_panel_detector_available": by_key["panel_detector"]["available"],
        "engines": probed,
    }


def unavailable_result(what: str) -> dict[str, Any]:
    """The refusal a caller gets when there is no extraction engine.

    A DISTINCT shape from an empty harvest -- `panels_unavailable: True`,
    never `n_panels: 0` -- for the reason the module docstring insists on.
    """
    st = panel_engine_status()
    missing = "; ".join(f"{e['name']}: {e['reason']}"
                        for e in st["engines"] if not e["available"])
    return {
        "success": False,
        "error": (
            f"No image-extraction engine is available on this machine, so "
            f"{what} was NOT examined. This is a property of this "
            f"installation, NOT of the paper: it says nothing about whether "
            f"the paper embeds images or duplicates them. Do not record it "
            f"as 'no panels found'. Probed -- {missing}."
        ),
        "panels_unavailable": True,
        "engine_status": st,
        "panels": [], "n_panels": 0, "n_skipped": {},
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# PDF harvest (tier 1: PyMuPDF streams; tier 2: pdfplumber fallback)
# ---------------------------------------------------------------------------


def _luma_gray(arr: np.ndarray) -> np.ndarray:
    """uint8 HxW or HxWxC array -> 2-D uint8 gray via the standard luma weights.

    One formula for every channel: a `tile_composite` hashed through this
    helper carries the same pHash a single-stream harvest of the same pixels
    would, which is what lets a reassembled figure match its whole-stream
    twin in tier 3.
    """
    if arr.ndim == 2:
        return arr.copy()
    if arr.shape[2] == 1:
        return arr[:, :, 0].copy()
    rgb = arr[:, :, :3].astype(np.float64)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return gray.astype(np.uint8)


def _gray_from_pixmap(pix) -> np.ndarray:
    """Decoded pixmap -> 2-D uint8 grayscale via the standard luma weights."""
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n)
    return _luma_gray(arr)


def _placement_geometry(matrix) -> tuple[bool, float]:
    """(mirrored, rotation_deg) of one placement transform.

    The determinant's sign says whether the placement flips orientation; the
    rotation comes from the matrix's first column. Both are the PDF's own
    assertion about how the stream was laid on the page -- evidence that costs
    no image processing at all.
    """
    import math
    a, b, c, d = float(matrix.a), float(matrix.b), float(matrix.c), float(matrix.d)
    det = a * d - b * c
    rotation = math.degrees(math.atan2(b, a)) % 360.0
    return det < 0, round(rotation, 1)


#: `label_basis` vocabulary: HOW a placement got its `figure_label`.
#: `same_page_caption` -- the containment rule below (a captioned region on
#: the placement's own page); `adjacent_page_pointer` -- a "(see figure on
#: previous page)" caption on the next page, opt-in (`adjacent_caption_labels`);
#: `manifest` -- a publisher/PMC manifest or the figure map named the render;
#: `inherited` -- a crop or composite carrying its parent's or members' label.
#: An unlabelled placement has basis None: absence of a label is not a basis.
LABEL_BASIS_SAME_PAGE = "same_page_caption"
LABEL_BASIS_ADJACENT = "adjacent_page_pointer"
LABEL_BASIS_MANIFEST = "manifest"
LABEL_BASIS_INHERITED = "inherited"
LABEL_BASES = frozenset({LABEL_BASIS_SAME_PAGE, LABEL_BASIS_ADJACENT,
                         LABEL_BASIS_MANIFEST, LABEL_BASIS_INHERITED})

#: A page whose largest visible raster covers at least this fraction of the
#: page and whose placements ALL lack a label is named in the harvest's
#: warnings (`figure_label_unassigned`) and counted (`n_pages_unlabelled`).
#: Below it the page holds icons and mastheads, not a figure nobody captioned.
_UNLABELLED_PAGE_MIN_COVER = 0.10
#: Two unlabelled placements closer than this (PDF points, either axis)
#: belong to one candidate figure region: sub-panels of one figure sit a few
#: points apart, two figures on a page are separated by a caption block.
#: NOT MEASURED on a corpus yet -- the flag that consumes it is opt-in until
#: the Phase 5 gate (30 hand-checked pages) has run.
_ADJACENT_CLUSTER_GAP_PT = 24.0


def _map_placement_to_figure(page: int, bbox: tuple,
                             figures_result) -> tuple[str | None, str | None]:
    """`(figure_label, label_basis)` of the captioned figure region, if any,
    that contains this placement; `(None, None)` when no figure claims it.

    Containment is by center point plus majority overlap, in PDF points --
    the space both `get_image_rects` and `extract_figures` bboxes use. A
    placement no figure claims returns None; the detector reports those
    separately (backgrounds and watermarks live there), and
    `_label_unlabelled_pages` names the pages where that leaves a whole
    figure-sized raster without a label.
    """
    if not figures_result:
        return None, None
    figs = figures_result.get("figures", figures_result) \
        if isinstance(figures_result, dict) else figures_result
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    best = None
    best_overlap = 0.0
    for fig in figs:
        f = fig if isinstance(fig, dict) else fig.as_dict()
        if f.get("page") != page or not f.get("bbox"):
            continue
        fx0, fy0, fx1, fy1 = f["bbox"]
        if not (fx0 <= cx <= fx1 and fy0 <= cy <= fy1):
            continue
        ox = max(0.0, min(bbox[2], fx1) - max(bbox[0], fx0))
        oy = max(0.0, min(bbox[3], fy1) - max(bbox[1], fy0))
        area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1e-9)
        overlap = (ox * oy) / area
        if overlap > best_overlap:
            best_overlap = overlap
            best = f.get("label")
    # Majority overlap REQUIRED, not just a center hit: a placement 4% inside
    # a figure region is beside the figure, not in it, and inheriting the
    # label there would hand tier 1 a "two different figures" claim the page
    # geometry does not support. (First shipped as `else best` -- a no-op --
    # and caught by the test suite before anything downstream consumed it.)
    if best_overlap >= 0.5 and best is not None:
        return best, LABEL_BASIS_SAME_PAGE
    return None, None


def _bbox_clusters(boxes: list[list], gap: float = _ADJACENT_CLUSTER_GAP_PT
                   ) -> list[list[int]]:
    """Connected components of `boxes` where two boxes join when they overlap
    or come within `gap` points of each other on both axes (union-find;
    singletons returned too). One component = one candidate figure region."""
    n = len(boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def near(a: list, b: list) -> bool:
        return (min(a[2], b[2]) - max(a[0], b[0]) > -gap
                and min(a[3], b[3]) - max(a[1], b[1]) > -gap)

    for i in range(n):
        for j in range(i + 1, n):
            if near(boxes[i], boxes[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _adjacent_pointer_label(next_page, page_no: int, unlabelled: list[dict],
                            warnings: list[str]) -> bool:
    """Label page `page_no`'s unlabelled placements from a "(see figure on
    previous page)" caption on `next_page`, in place; True if it did.

    Licensed ONLY when the next page points back with exactly one label and
    the unlabelled placements form exactly one candidate region
    (`_bbox_clusters`); anything else is refused BY NAME
    (`adjacent_pointer_ambiguous`) rather than guessed. Document-scoped:
    the pointer and the artwork are pages of one PDF, never JATS order.
    """
    from .caption_context import previous_page_pointer_captions
    try:
        rows = previous_page_pointer_captions(next_page)
    except Exception as exc:  # noqa: BLE001 -- a text layer MuPDF cannot read
        warnings.append(
            f"adjacent_pointer_unread: page {page_no + 1} text layer not "
            f"readable ({type(exc).__name__}); page {page_no} stays unlabelled")
        return False
    labels = sorted({str(row[0]) for row in rows})
    if not labels:
        return False
    clusters = _bbox_clusters([list(pl["bbox"]) for pl in unlabelled])
    if len(labels) != 1 or len(clusters) != 1:
        warnings.append(
            f"adjacent_pointer_ambiguous: page {page_no + 1} says '(see figure "
            f"on previous page)' for {', '.join(labels)}, and page {page_no} "
            f"holds {len(clusters)} candidate figure region(s) in "
            f"{len(unlabelled)} unlabelled placement(s); no label assigned")
        return False
    for pl in unlabelled:
        pl["figure_label"] = labels[0]
        pl["label_basis"] = LABEL_BASIS_ADJACENT
    return True


def _label_unlabelled_pages(doc, panels: dict, adjacent_caption_labels: bool,
                            warnings: list[str]) -> int:
    """The post-pass over every page's visible placements, once all pages
    are harvested: (opt-in) adjacent-page pointer labels, then ONE named
    warning per page that still holds a figure-sized raster with no label.
    Returns that page count (`n_pages_unlabelled` -- a count, not a skip).

    Runs BEFORE the resource-alias union, which copies placement dicts, so a
    label written here reaches every alias. Margin-band placements (running
    heads, end marks) are neither candidates nor counted: a masthead on
    every page would otherwise make every page a second region.
    """
    by_page: dict[int, list[dict]] = {}
    for panel in panels.values():
        for pl in panel.placements:
            if pl.get("visible") and not pl.get("margin_band"):
                by_page.setdefault(int(pl["page"]), []).append(pl)
    n_unlabelled = 0
    for page_no in sorted(by_page):
        pls = by_page[page_no]
        unlabelled = [pl for pl in pls if not pl.get("figure_label")]
        if adjacent_caption_labels and unlabelled and page_no < doc.page_count:
            _adjacent_pointer_label(doc[page_no], page_no, unlabelled, warnings)
            unlabelled = [pl for pl in pls if not pl.get("figure_label")]
        if len(unlabelled) != len(pls):
            continue
        largest = max(float(pl.get("page_cover_frac") or 0.0) for pl in pls)
        if largest < _UNLABELLED_PAGE_MIN_COVER:
            continue
        n_unlabelled += 1
        warnings.append(
            f"figure_label_unassigned: page {page_no}, {len(pls)} raster "
            f"placement(s) (largest cover {largest:.0%}), no same-page caption")
    return n_unlabelled


def _classify_furniture(panels: list[Panel]) -> None:
    """Mark repeated-at-one-spot streams as page furniture, in place.

    Placements are bucketed into position SLOTS and a stream is furniture
    when ANY ONE slot carries enough pages. The obvious alternative --
    requiring every per-page anchor to agree within a tolerance -- is what
    shipped first, and a SINGLE outlier placement defeats it. Both measured
    on this corpus:

      * `10.18103--mra.v11i8.4345` places its masthead identically on 13
        pages (41x41 pt at x=71.5, y=6.6) plus one 126 pt cover copy on page
        1. The cover pushed the y-spread to 36.6 pt, so all 13 header
        placements were kept and the logo was reported as panel reuse
        "in Figure 1 and Figure 2 and ...".
      * `10.4137--jen.s25521` alternates its publisher logo between outer
        corners on facing pages (x~539 even, x~36 odd), putting the two
        anchors ~500 pt apart.

    Slot voting handles both without a mirror-aware special case: each
    mirrored corner independently clears the page threshold.

    THE MARGIN RULE is separate and deliberately weaker in page count: an
    end-page mark appearing on just TWO pages is still furniture when it
    sits in a margin band at one fixed spot and is too small to be a data
    panel. Five Bentham papers (`10.2174--*`) share one such image and each
    places it exactly twice, under any 3-page threshold.
    """
    # Group by CONTENT, not by xref. A publisher mark is often embedded more
    # than once -- the Bentham end-page image arrives as two separate xrefs
    # with one placement each, so a per-xref view sees two lone placements
    # and no repetition at all, while the content view sees the same picture
    # in the same margin slot on two pages.
    by_content: dict[str, list[Panel]] = {}
    for panel in panels:
        if panel.skip_reason:
            continue
        by_content.setdefault(panel.content_sha256 or panel.panel_id,
                              []).append(panel)

    for group in by_content.values():
        placements = [pl for p in group for pl in p.placements]
        # One vote per (slot, page): a stream placed six times on ONE page is
        # a tiling artifact, not evidence that it is a running header.
        slots: dict[tuple, dict] = {}
        for pl in placements:
            key = (round(pl["bbox"][0] / _FURNITURE_POSITION_TOL_PT),
                   round(pl["bbox"][1] / _FURNITURE_POSITION_TOL_PT))
            slot = slots.setdefault(key, {"pages": set(), "margin": True,
                                          "max_side": 0.0, "min_cover": 1.0})
            slot["pages"].add(pl["page"])
            slot["margin"] = slot["margin"] and bool(pl.get("margin_band"))
            slot["max_side"] = max(slot["max_side"],
                                   pl.get("placed_w_pt") or 0.0,
                                   pl.get("placed_h_pt") or 0.0)
            slot["min_cover"] = min(slot.get("min_cover", 1.0),
                                    pl.get("page_cover_frac") or 0.0)
        if not slots:
            continue
        best = max(slots.values(), key=lambda s: len(s["pages"]))
        n_pages = len(best["pages"])

        reason = ""
        if n_pages >= _FURNITURE_MIN_PAGES:
            reason = (f"same stream at one fixed position on {n_pages} pages "
                      f"(of {len(placements)} placement(s))")
        else:
            margin_slot = next(
                (s for s in slots.values()
                 if len(s["pages"]) >= _FURNITURE_MARGIN_MIN_PAGES
                 and s["margin"]
                 and s["max_side"] <= _FURNITURE_MAX_SIDE_PT), None)
            full_page_slot = next(
                (s for s in slots.values()
                 if len(s["pages"]) >= _FURNITURE_FULL_PAGE_MIN_PAGES
                 and s["min_cover"] >= _FULL_PAGE_COVER_FRAC), None)
            if margin_slot is not None:
                reason = (f"same stream at one fixed position in a page "
                          f"margin band on {len(margin_slot['pages'])} pages, "
                          f"placed at most "
                          f"{margin_slot['max_side']:.0f} pt")
            elif full_page_slot is not None:
                reason = (f"same stream covering the whole page on "
                          f"{len(full_page_slot['pages'])} pages "
                          f"({full_page_slot['min_cover']:.0%} of the sheet) "
                          f"-- a background, advert or cover plate")
            elif all(pl.get("first_page_header")
                     and not pl.get("figure_label") for pl in placements):
                max_side = max(max(pl.get("placed_w_pt") or 0.0,
                                   pl.get("placed_h_pt") or 0.0)
                               for pl in placements)
                if max_side <= _FURNITURE_MAX_SIDE_PT:
                    reason = (f"uncaptioned stream only in the first-page "
                              f"header block, placed at most {max_side:.0f} pt "
                              f"-- a publisher mark")
        if reason:
            # EVERY MEMBER OF THE GROUP, not `panel`. This loop iterates
            # `by_content.values()`, but `panel` is the leftover loop variable
            # from the grouping loop above and therefore holds `panels[-1]` --
            # so a furniture verdict reached about one content group was
            # applied to whichever panel happened to be harvested last.
            #
            # It went both ways at once: the real masthead stayed ELIGIBLE, and
            # an innocent data panel was WITHHELD. Introduced 2026-08-17 when
            # this was converted from a per-panel loop to a per-group one; the
            # tests passed because in every fixture the furniture panel is also
            # the last one, and `n_skipped` is recomputed by rescanning
            # `ordered`, so the counter agreed with itself and hid it.
            for member in group:
                member.skip_reason = "page_furniture"
                member.warnings.append(
                    f"{reason} -- journal furniture (logo/masthead/watermark), "
                    "withheld from matching")


def _classify_scanned_pages(panels: list[Panel], n_pages: int) -> int:
    """Mark the page images of a SCANNED document `scanned_page`, in place.

    A page image is a placement covering `_FULL_PAGE_COVER_FRAC` of its
    sheet. When at least `_SCAN_MIN_PAGE_FRAC` of the document's pages carry
    one, the document is a scan, and every still-eligible stream whose every
    placement is a page image is withheld under its own name: the figures
    are pixels inside those page images, which a panel comparison cannot
    reach, and comparing whole pages of text with each other is not a
    duplication check. `image_track` refuses such a paper as
    `scanned_pages` rather than `all_panels_withheld`. Any other raster in
    the document (a figure laid over the page image by a mixed-raster scan,
    10.1002/ana.410290409) is left exactly as it was.

    A supplement built from one full-sheet figure picture per page has the
    same shape and is withheld the same way -- as it has been, under
    `page_furniture`, since the full-page rule lost its page count. Named,
    not silent. Returns the number of streams marked.
    """
    if n_pages <= 0:
        return 0
    page_images: dict[int, list[Panel]] = {}
    for panel in panels:
        if panel.skip_reason is not None or not panel.placements:
            continue
        if all((pl.get("page_cover_frac") or 0.0) >= _FULL_PAGE_COVER_FRAC
               for pl in panel.placements):
            for pl in panel.placements:
                page_images.setdefault(int(pl["page"]), []).append(panel)
    if not page_images or len(page_images) < _SCAN_MIN_PAGE_FRAC * n_pages:
        return 0
    marked = {id(p): p for ps in page_images.values() for p in ps}
    for panel in marked.values():
        panel.skip_reason = "scanned_page"
        panel.warnings.append(
            f"page image of a scanned document: a picture covering the whole "
            f"sheet on {len(page_images)} of {n_pages} page(s) -- the figures "
            "are pixels inside page images, so this stream is withheld from "
            "matching (not cleared)")
    return len(marked)


def _edges_touch(a: list, b: list) -> bool:
    """Do two placement rects butt against each other (share an edge)?"""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    t = _TILE_EDGE_TOL_PT
    horiz = (abs(ax1 - bx0) <= t or abs(bx1 - ax0) <= t) and \
            (min(ay1, by1) - max(ay0, by0)) > t
    vert = (abs(ay1 - by0) <= t or abs(by1 - ay0) <= t) and \
           (min(ax1, bx1) - max(ax0, bx0)) > t
    return horiz or vert


def _classify_tiles(panels: list[Panel], exempt: frozenset[str] = frozenset()) -> None:
    """Mark strips of one sliced photograph as tile members, in place.

    Adjacency alone is NOT enough: a figure grid of real, distinct panels can
    sit flush. The group must also FILL its bounding box (union >= 97%), which
    a gutter-separated grid does not and a sliced photograph does.

    `exempt` panel ids take no part in grouping: the streams a coverage
    experiment admitted (`hairline_identity`, `strip_panels`) were withheld
    BEFORE this rule under the defaults, so they never grouped. MEASURED on
    10.1038/ncb2090 (2026-10-01): three hairline-clipped 134x135 micrographs
    sit flush with a fourth, and grouping them withheld all four as
    `tile_member` -- a coverage LOSS from a coverage lever.
    """
    by_page: dict[int, list[tuple[Panel, list]]] = {}
    for panel in panels:
        if panel.skip_reason or panel.panel_id in exempt:
            continue
        for pl in panel.placements:
            by_page.setdefault(pl["page"], []).append((panel, pl["bbox"]))

    for _page, entries in by_page.items():
        if len(entries) < 2:
            continue
        for members in _adjacent_groups([e[1] for e in entries]):
            if len(members) < 2:
                continue
            boxes = [entries[i][1] for i in members]
            if _fill_fraction(boxes) >= _TILE_FILL_MIN:
                distinct = {id(entries[i][0]) for i in members}
                if len(distinct) < 2:
                    continue        # one stream repeated is a matter for the detector
                for i in members:
                    panel = entries[i][0]
                    if not panel.skip_reason:
                        panel.skip_reason = "tile_member"
                        panel.warnings.append(
                            "edge-adjacent strips jointly filling a rectangle "
                            "-- one photograph sliced by the producing "
                            "pipeline; strips are not compared with each other")


def _adjacent_groups(boxes: list[list]) -> list[list[int]]:
    """Connected components of `boxes` under `_edges_touch` (union-find).

    Every index appears in exactly one group; singletons are returned too so
    a caller can count them. Order within a group follows the input.
    """
    n = len(boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _edges_touch(boxes[i], boxes[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _fill_fraction(boxes: list[list]) -> float:
    """Summed member area over the group's bounding-box area.

    A SUM, not a geometric union: two placements that overlap count twice,
    so this can exceed 1. `_classify_tiles` has always used it this way;
    `_reassemble_tiles` adds an explicit no-overlap check because of it.
    """
    total = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    bx0 = min(b[0] for b in boxes)
    by0 = min(b[1] for b in boxes)
    bx1 = max(b[2] for b in boxes)
    by1 = max(b[3] for b in boxes)
    return total / max((bx1 - bx0) * (by1 - by0), 1e-9)


def _union_bbox(boxes: list[list]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _rects_overlap(a: list, b: list, tol: float) -> bool:
    """Do two placement rects share more than a `tol`-wide sliver?"""
    return (min(a[2], b[2]) - max(a[0], b[0]) > tol
            and min(a[3], b[3]) - max(a[1], b[1]) > tol)


def _seam_ratio(a: np.ndarray, b: np.ndarray, axis: int) -> float:
    """`(seam + 1) / (internal + 1)` across the joint between grays `a` and
    `b`, where `a` sits above (`axis=0`) or left of (`axis=1`) `b`.

    See `_TILE_SEAM_MAX_RATIO` for what the number means. Widths along the
    joint are trimmed to the shorter side rather than resampled; the two
    edges of one photograph line up pixel for pixel when the strips share a
    scale, which the caller has already required.
    """
    if axis == 1:
        a, b = a.T, b.T
    n = min(a.shape[1], b.shape[1])
    last, first = a[-1, :n].astype(np.float64), b[0, :n].astype(np.float64)
    seam = float(np.mean(np.abs(last - first)))
    internal = 0.5 * (float(np.mean(np.abs(last - a[-4, :n].astype(np.float64))))
                      + float(np.mean(np.abs(b[3, :n].astype(np.float64) - first))))
    return (seam + 1.0) / (internal + 1.0)


def _tile_group_refusal(members: list[tuple[Panel, dict]]) -> str | None:
    """Why this adjacent, rectangle-filling group may not be pasted back
    together, or None. Every reason names one measurable fact, so a refused
    group can be counted by cause on a corpus run.
    """
    panels_seen: dict[int, int] = {}
    for panel, _pl in members:
        panels_seen[id(panel)] = panels_seen.get(id(panel), 0) + 1
    if any(n > 1 for n in panels_seen.values()):
        return "member_placed_twice_in_group"
    for panel, pl in members:
        if pl.get("visibility") != "visible":
            # The MDPI shape: every strip placed twice, one copy clipped, so
            # each is `visible_crops_only`. Reassembling from the visible
            # crops is phase 2; here it is refused BY NAME so the corpus run
            # counts how many papers that phase would cover.
            return "partially_visible_member"
        if panel.acquisition != EMBEDDED_STREAM or not panel.image_path:
            return "member_not_an_embedded_stream_with_pixels"
        if panel.smask and not panel.smask_opaque:
            return "member_carries_a_soft_mask"
        if panel.skip_reason not in (None, "tile_member", "tiny"):
            return f"member_withheld_as_{panel.skip_reason}"
        if pl.get("mirrored") or float(pl.get("rotation_deg") or 0.0) != 0.0:
            return "rotated_or_mirrored_member"
        visible_elsewhere = [q for q in panel.placements
                             if q.get("visible") and q is not pl]
        if visible_elsewhere:
            return "member_reused_elsewhere"
        if not panel.width or not panel.height:
            return "member_pixels_undecoded"
    if len({p.colorspace for p, _ in members}) > 1:
        return "colorspace_mismatch"
    boxes = [pl["bbox"] for _, pl in members]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _rects_overlap(boxes[i], boxes[j], _TILE_EDGE_TOL_PT):
                return "overlapping_placements"
    scales = []
    for panel, pl in members:
        w_pt = float(pl["bbox"][2] - pl["bbox"][0])
        h_pt = float(pl["bbox"][3] - pl["bbox"][1])
        if w_pt <= 0 or h_pt <= 0:
            return "degenerate_placement"
        scales.append(panel.width / w_pt)
        scales.append(panel.height / h_pt)
    median = float(np.median(scales))
    if any(abs(s / median - 1.0) > _TILE_SCALE_TOL for s in scales):
        return "scale_mismatch"
    return None


def _reassemble_tiles(ordered: list[Panel], out_dir: Path,
                      page_sizes: dict[int, tuple[float, float]],
                      figures_result, skipped: dict, warnings: list[str],
                      keep_grays: bool) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    """Paste each sliced photograph back together as one `tile_composite`.

    Runs AFTER `_classify_tiles`, which has already withheld every group of
    eligible strips. This pass looks again, this time admitting `tiny`
    members too (a 390x21 px strip is below the tiny gate, so a Springer
    figure sliced into 38 of them was invisible: never grouped, never
    compared -- MEASURED 2026-09-11, `10.1007--s007020070015`, three
    micrograph figures, n_eligible 0). For each group it (1) refuses by a
    named reason, (2) refuses a full-page union without touching a pixel,
    (3) measures the seam-continuity ratio, and (4) only then writes
    `tile_p{page}_g{n}.png` and a record.

    NO COVERAGE LOSS: a member's `skip_reason` changes only when a composite
    replaces it. A group discovered only because tiny members were admitted
    leaves its eligible member eligible if the group is refused or reads as
    discontinuous -- otherwise a flush sliver under a real image would turn
    this flag into a loss. Groups `_classify_tiles` withheld stay withheld.

    Returns the composite records, each eligible composite's gray when
    `keep_grays` (for the montage-segmentation pass), and the pass's counts
    (`n_tile_composites`, `n_tile_groups_discontinuous`,
    `n_tile_groups_full_page`, `tile_groups_refused` by reason). Only
    `tile_composite_full_page` -- a withheld RECORD -- joins `skipped`:
    every consumer of `n_skipped` sums its values as withheld-panel counts.
    """
    from PIL import Image

    counts = {"n_tile_composites": 0, "n_tile_groups_discontinuous": 0,
              "n_tile_groups_full_page": 0, "tile_groups_refused": {}}
    records: list[dict] = []
    grays: dict[str, np.ndarray] = {}
    by_page: dict[int, list[tuple[Panel, dict]]] = {}
    for panel in ordered:
        # `visible_crops_only` members and partial placements are admitted to
        # GROUPING so that `_tile_group_refusal` can name and count them;
        # they never reach a composite.
        if panel.skip_reason not in (None, "tile_member", "tiny",
                                     "visible_crops_only"):
            continue
        for pl in panel.placements:
            if pl.get("visibility") in ("visible", "partial"):
                by_page.setdefault(int(pl["page"]), []).append((panel, pl))

    for page in sorted(by_page):
        entries = by_page[page]
        if len(entries) < 2:
            continue
        n_on_page = 0
        for idx in _adjacent_groups([pl["bbox"] for _, pl in entries]):
            if len(idx) < 2:
                continue
            members = [entries[i] for i in idx]
            boxes = [pl["bbox"] for _, pl in members]
            if _fill_fraction(boxes) < _TILE_FILL_MIN:
                continue
            if len({id(p) for p, _ in members}) < 2:
                continue
            n_on_page += 1
            gid = f"tile_p{page}_g{n_on_page}"
            reason = _tile_group_refusal(members)
            if reason:
                counts["tile_groups_refused"][reason] = \
                    counts["tile_groups_refused"].get(reason, 0) + 1
                for p, _ in members:
                    p.warnings.append(f"tile_group_refused:{reason} ({gid}, "
                                      f"{len(members)} strips); not reassembled")
                continue
            ubox = _union_bbox(boxes)
            pw, ph = page_sizes.get(page, (0.0, 0.0))
            cover = ((ubox[2] - ubox[0]) * (ubox[3] - ubox[1])
                     / max(float(pw) * float(ph), 1e-9))
            width_frac = (ubox[2] - ubox[0]) / max(float(pw), 1e-9)
            base = dict(paper_id=members[0][0].paper_id, panel_id=gid,
                        source=members[0][0].source, acquisition=TILE_COMPOSITE,
                        ext="png", colorspace=members[0][0].colorspace,
                        content_sha256="",
                        occurrence_revision=members[0][0].occurrence_revision)
            if cover >= _FULL_PAGE_COVER_FRAC or width_frac >= _TILE_PAGE_WIDTH_FRAC:
                # The pages themselves are the rasters: a scanned sheet sliced
                # into strips. Reassembling it yields a page image the
                # furniture rule would withhold anyway, at 2550 px wide per
                # page -- so the verdict is recorded and no pixel is touched.
                counts["n_tile_groups_full_page"] += 1
                rec = Panel(**base, skip_reason="tile_composite_full_page")
                rec.warnings.append(
                    f"{len(members)} strips jointly cover {cover:.0%} of page "
                    f"{page} and span {width_frac:.0%} of its width: the page "
                    "itself is the raster (a scan); no composite was built "
                    "and nothing is cleared")
                d = rec.as_dict()
                d.update(member_panel_ids=[p.panel_id for p, _ in members],
                         n_members=len(members), union_bbox=ubox,
                         page_cover_frac=round(cover, 3),
                         page_width_frac=round(width_frac, 3))
                records.append(d)
                for p, _ in members:
                    p.warnings.append(f"strip of a full-page scan ({gid}); "
                                      "not reassembled")
                continue

            # Pixels. Every member's scale agrees within _TILE_SCALE_TOL, so
            # one median scale places them all; a member whose decoded size
            # differs from its placed size at that scale by a pixel or two
            # is resampled nearest-neighbour, never blended.
            scale = float(np.median(
                [p.width / (pl["bbox"][2] - pl["bbox"][0]) for p, pl in members]
                + [p.height / (pl["bbox"][3] - pl["bbox"][1]) for p, pl in members]))
            W = max(1, int(round((ubox[2] - ubox[0]) * scale)))
            H = max(1, int(round((ubox[3] - ubox[1]) * scale)))
            mode = "L" if members[0][0].colorspace == "DeviceGray" else "RGB"
            canvas = Image.new(mode, (W, H), 255 if mode == "L" else (255, 255, 255))
            arrays: list[np.ndarray] = []
            try:
                for p, pl in members:
                    with Image.open(p.image_path) as im:
                        im = im.convert(mode)
                        tw = max(1, int(round((pl["bbox"][2] - pl["bbox"][0]) * scale)))
                        th = max(1, int(round((pl["bbox"][3] - pl["bbox"][1]) * scale)))
                        if (im.width, im.height) != (tw, th):
                            im = im.resize((tw, th), Image.NEAREST)
                        x = int(round((pl["bbox"][0] - ubox[0]) * scale))
                        y = int(round((pl["bbox"][1] - ubox[1]) * scale))
                        canvas.paste(im, (x, y))
                        arrays.append(_luma_gray(np.asarray(im)))
            except Exception as exc:  # noqa: BLE001 -- a member PNG we wrote and cannot read back
                reason = f"member_png_unreadable:{type(exc).__name__}"
                counts["tile_groups_refused"][reason] = \
                    counts["tile_groups_refused"].get(reason, 0) + 1
                for p, _ in members:
                    p.warnings.append(f"tile_group_refused:{reason} ({gid}); "
                                      "not reassembled")
                continue

            ratios: list[float] = []
            too_thin = False
            for i in range(len(members)):
                for j in range(len(members)):
                    if i == j:
                        continue
                    a, b = boxes[i], boxes[j]
                    t = _TILE_EDGE_TOL_PT
                    if abs(a[3] - b[1]) <= t and min(a[2], b[2]) - max(a[0], b[0]) > t:
                        axis = 0          # i above j
                    elif abs(a[2] - b[0]) <= t and min(a[3], b[3]) - max(a[1], b[1]) > t:
                        axis = 1          # i left of j
                    else:
                        continue
                    ga, gb = arrays[i], arrays[j]
                    if ga.shape[axis] < _TILE_MIN_SEAM_PX or gb.shape[axis] < _TILE_MIN_SEAM_PX:
                        too_thin = True
                        continue
                    ratios.append(_seam_ratio(ga, gb, axis))
            if too_thin or not ratios:
                reason = "member_too_thin_for_a_seam_test"
                counts["tile_groups_refused"][reason] = \
                    counts["tile_groups_refused"].get(reason, 0) + 1
                for p, _ in members:
                    p.warnings.append(f"tile_group_refused:{reason} ({gid}); "
                                      "not reassembled")
                continue
            median = float(np.median(ratios))
            peak = float(max(ratios))
            seam_text = (f"seam ratio median={median:.2f} max={peak:.2f} "
                         f"over {len(ratios)} seam(s)")
            if median > _TILE_SEAM_MAX_RATIO:
                # Flush but not continuous: separate images laid edge to
                # edge (a column of blot strips). Eligibility is UNCHANGED
                # -- this pass only ever adds a composite -- and the ratio
                # is on the record for the corpus run that will decide
                # whether such groups should be released.
                counts["n_tile_groups_discontinuous"] += 1
                for p, _ in members:
                    p.warnings.append(
                        f"tile_group_discontinuous ({gid}, {len(members)} "
                        f"strips, {seam_text}): edge-adjacent images whose "
                        "pixels do not continue across the joint; not one "
                        "photograph, not reassembled")
                continue

            gray = _luma_gray(np.asarray(canvas))
            png_path = out_dir / f"{gid}.png"
            canvas.save(png_path)
            rec = Panel(**base, width=W, height=H,
                        rendered_pixel_sha256=hashlib.sha256(
                            np.ascontiguousarray(np.asarray(canvas)).tobytes()).hexdigest(),
                        phash=phash64(gray),
                        entropy_bits=round(shannon_entropy_bits(gray), 3),
                        image_path=str(png_path), n_visible_placements=1)
            if _is_tiny(W, H):
                rec.skip_reason = "tiny"
            label, basis = _map_placement_to_figure(page, tuple(ubox), figures_result)
            if label is None:
                # Strips labelled by an adjacent-page pointer (opt-in) hand
                # the label to the photograph they compose. With the flag
                # off no member carries that basis, so this is a no-op.
                member_labels = {pl.get("figure_label") for _, pl in members}
                if (len(member_labels) == 1 and None not in member_labels
                        and all(pl.get("label_basis") == LABEL_BASIS_ADJACENT
                                for _, pl in members)):
                    label, basis = member_labels.pop(), LABEL_BASIS_INHERITED
            rec.placements.append({
                "page": page, "bbox": [round(v, 2) for v in ubox],
                "occurrence_id": None,
                "transform": [round(ubox[2] - ubox[0], 3), 0.0, 0.0,
                              round(ubox[3] - ubox[1], 3),
                              round(ubox[0], 3), round(ubox[1], 3)],
                "visibility": "visible", "visible_bbox": [round(v, 2) for v in ubox],
                "mirrored": False, "rotation_deg": 0.0,
                "placed_w_pt": round(ubox[2] - ubox[0], 2),
                "placed_h_pt": round(ubox[3] - ubox[1], 2),
                "margin_band": bool(ph and (ubox[3] <= _MARGIN_BAND_FRAC * ph
                                            or ubox[1] >= (1.0 - _MARGIN_BAND_FRAC) * ph)),
                "first_page_header": bool(
                    ph and page == 1 and ubox[3] <= _FIRST_PAGE_HEADER_FRAC * ph),
                "page_cover_frac": round(cover, 3),
                "visible": True,
                "figure_label": label,
                "label_basis": basis,
                "note": f"union of {len(members)} member placements",
            })
            rec.warnings.append(
                f"reassembled from {len(members)} sliced strips ({seam_text}): "
                "perceptual evidence only -- no stream bytes, no xref; "
                "byte-identity tiers must never see this record")
            d = rec.as_dict()
            d.update(member_panel_ids=[p.panel_id for p, _ in members],
                     n_members=len(members), n_seams=len(ratios),
                     seam_ratio_median=round(median, 3),
                     seam_ratio_max=round(peak, 3),
                     scale_px_per_pt=round(scale, 4))
            records.append(d)
            counts["n_tile_composites"] += 1
            if keep_grays and rec.skip_reason is None and _montage_sized(W, H):
                grays[gid] = gray
            for p, _ in members:
                was = p.skip_reason
                p.skip_reason = "tile_member"
                p.warnings.append(
                    f"reassembled into {gid}; withheld as a strip of that "
                    "composite" + (f" (was also {was})" if was and was != "tile_member" else ""))

    skipped["tile_composite_full_page"] = counts["n_tile_groups_full_page"]
    skipped["tiny"] = sum(1 for p in ordered if p.skip_reason == "tiny")
    skipped["tile_member"] = sum(1 for p in ordered if p.skip_reason == "tile_member")
    if counts["n_tile_composites"] or counts["n_tile_groups_discontinuous"] \
            or counts["n_tile_groups_full_page"] or counts["tile_groups_refused"]:
        warnings.append(
            f"tile reassembly: {counts['n_tile_composites']} composite(s) built, "
            f"{counts['n_tile_groups_discontinuous']} flush group(s) discontinuous, "
            f"{counts['n_tile_groups_full_page']} full-page scan group(s), "
            f"refused by reason {counts['tile_groups_refused'] or '{}'}")
    return records, grays, counts


#: A soft mask whose samples are (almost) all 0 or 255 is a CUT-OUT: it
#: hides some pixels entirely and shows the rest exactly. At most this share
#: of samples may sit strictly between the two levels (anti-aliased edges).
_SMASK_CUTOUT_MAX_SOFT_FRAC = 0.01
#: ... and at least this share of the image must be shown, or the "figure" is
#: mostly the page and the decoded stream says little about what a reader saw.
_SMASK_CUTOUT_MIN_OPAQUE_FRAC = 0.25


def _soft_mask_verdict(doc, smask_xref: int) -> tuple[str, Any, float | None, str]:
    """`(kind, mask, opaque_frac, note)` for one soft mask.

    `kind` is one of `opaque` (every sample 255: the mask hides nothing),
    `cutout` (samples are 0 or 255 -- a transparency cut-out, the way a
    figure with a white surround is dropped onto a page: the opaque pixels are
    shown EXACTLY and the rest not at all; `mask` is the boolean shown-array),
    `blend` (intermediate alpha: the reader sees pixels the stream does not
    contain, withheld) or `undecodable` (the note names the failure; unknown
    is withheld, never cleared). MEASURED 2026-09-14 on `10.1038--nn.3070`'s
    supplement: every one of its ten figure streams carries a cut-out mask
    (opaque 67-99.9%), and all ten -- two of them holding the reuses PubPeer
    documents against the paper -- were withheld as `masked or undecoded
    image`; the whole supplement was compared by nobody, with no caveat.
    """
    try:
        import fitz
        pix = fitz.Pixmap(doc, int(smask_xref))
        samples = np.frombuffer(pix.samples, dtype=np.uint8)
        if pix.n != 1:
            samples = samples.reshape(-1, pix.n)[:, 0]
        mask = samples.reshape(pix.height, pix.width)
    except Exception as exc:  # noqa: BLE001
        return "undecodable", None, None, (
            f"soft mask xref {smask_xref} could not be decoded "
            f"({type(exc).__name__}: {exc}); whether it hides pixels "
            "is unknown, so the image stays withheld")
    if not samples.size:
        return "undecodable", None, None, f"soft mask xref {smask_xref} is empty"
    if int(samples.min()) == 255:
        return "opaque", None, 1.0, ""
    opaque_frac = float((samples == 255).mean())
    soft_frac = float(((samples > 8) & (samples < 247)).mean())
    if soft_frac <= _SMASK_CUTOUT_MAX_SOFT_FRAC and opaque_frac >= _SMASK_CUTOUT_MIN_OPAQUE_FRAC:
        return "cutout", (mask >= 128), opaque_frac, ""
    return "blend", None, opaque_frac, ""


def _blank_hidden(pix, mask) -> tuple[Any, bool]:
    """The decoded image with every pixel the cut-out mask hides set to
    white: what the reader sees, and nothing a reader never saw can match."""
    import fitz
    if mask is None or mask.shape != (pix.height, pix.width):
        return pix, False
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    arr[~mask] = 255
    return fitz.Pixmap(pix.colorspace, pix.width, pix.height, arr.tobytes(), False), True


def _gray_from_png_path(path: str):
    """Grey pixels of a PNG this module wrote, for segmenting a visible crop."""
    import fitz
    try:
        pix = fitz.Pixmap(str(path))
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
        if pix.colorspace is None:
            return None
        if pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
            pix = fitz.Pixmap(fitz.csRGB, pix)
        return _gray_from_pixmap(pix)
    except Exception as exc:  # noqa: BLE001
        import warnings
        warnings.warn(f"Visible crop cannot be decoded for segmentation: {path}: {type(exc).__name__}: {exc}", stacklevel=2)
        return None


def extract_panels(
    pdf_path: str | Path,
    out_dir: str | Path | None = None,
    figures_result: dict | list | None = None,
    max_panels: int = 200,
    segment_montages: bool = False,
    panel_detector: str = GUTTER,
    panel_detector_onnx: str | Path | None = None,
    reassemble_tiles: bool = False,
    adjacent_caption_labels: bool = False,
    stencil_art: bool = False,
) -> dict[str, Any]:
    """Harvest every embedded raster stream in one PDF, with placements.

    Every placement carries `figure_label` and `label_basis` (see
    `LABEL_BASES`). `adjacent_caption_labels=True` (OPT-IN; the default
    leaves every `figure_label` byte-identical to before the key existed)
    additionally lets a "(see figure on previous page)" caption on page p+1
    label page p's unlabelled placements when they form ONE candidate
    region (`_adjacent_pointer_label`; refused by name otherwise). With or
    without it, a page whose figure-sized rasters all lack a label is named
    in `warnings` (`figure_label_unassigned`) and counted in
    `n_pages_unlabelled`.

    Writes one normalized PNG per DISTINCT stream (not per placement) into
    `out_dir` (default: `<paper_dir>/panels/`), and returns the panel records
    described in the module docstring. Purely local; no network, no model.

    `segment_montages=True` (OPT-IN; the default changes nothing in the
    output) additionally runs tier-7 segmentation on each eligible stream
    panel decoded larger than 400x400 px: montages that split into >= 2
    confident sub-panels contribute `crop_segment` records appended to
    `panels` and counted under `n_segments`. Stream-panel records and
    `n_panels` are unaffected -- panel COUNTS always come from stream tiers.

    `reassemble_tiles=True` (OPT-IN; the default changes nothing) pastes each
    strip-sliced photograph back into one `tile_composite` record
    (`_reassemble_tiles`): a PNG under `tile_p{page}_g{n}.png`, perceptual
    tiers only, counted under `n_tile_composites`, its strips withheld as
    `tile_member`. With both flags on, a composite larger than 400x400 px is
    segmented like any other montage.

    `panel_detector` chooses the splitter for that pass: `"gutter"` (the
    projection-profile splitter, `segment_gray`) or `"learned"` (the ONNX
    detector, `panel_detector.py`, which also TYPES every eligible panel).
    Learned mode with no usable model is a REFUSAL (`unavailable_result`),
    never a silent fall-back to gutters under the same flags.

    `stencil_art=True` (OPT-IN; the default output is byte-identical to a
    run without it) harvests a 1-bit `/ImageMask` stream whose shorter
    decoded side is >= `_STENCIL_ART_MIN_SIDE` as a `stencil_art` panel
    (channel `STENCIL_ART`, perceptual/keypoint tiers only, counted under
    `n_skipped["stencil_art"]`); smaller masks stay `stencil` either way.
    """
    try:
        import fitz
    except ImportError:
        return unavailable_result(f"{Path(pdf_path).name}")
    from .figure_sources import raw_stream_proof
    refused = _learned_refusal(segment_montages, panel_detector,
                               panel_detector_onnx, Path(pdf_path).name)
    if refused is not None:
        return refused

    pdf_path = Path(pdf_path)
    paper_id = pdf_path.parent.name or pdf_path.stem
    out_dir = Path(out_dir) if out_dir else pdf_path.parent / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    panels: dict[int, Panel] = {}
    cutout_masks: dict[int, Any] = {}
    skipped = {"tiny": 0, "stencil": 0, "undecodable": 0,
               "page_furniture": 0, "scanned_page": 0, "tile_member": 0,
               "never_displayed": 0, "inline_image": 0}
    if stencil_art:
        skipped["stencil_art"] = 0
    # Coverage levers under measurement (`image_analysis.EXPERIMENTS`); each
    # adds its own summary key to the result ONLY when active, so the
    # default output is byte-identical to a run without them.
    strips_on = _experiment("strip_panels")
    hairline_on = _experiment("hairline_identity")
    scan_on = _experiment("scan_crops")
    strips: dict[str, Any] = {"admitted": [], "suppressed": {}}
    strip_ids = strips["admitted"]
    hairlines: list[str] = []
    warnings: list[str] = []
    truncated = False
    truncated_by = ""
    truncated_page = 0
    #: decoded grays retained for tier-7 segmentation, only when opted in
    #: (they are dropped with the doc otherwise -- no memory cost by default).
    montage_grays: dict[int, np.ndarray] = {}
    #: (width, height) in PDF points per 1-based page, for the full-page
    #: test in `_reassemble_tiles`; filled only when that pass will run.
    page_sizes: dict[int, tuple[float, float]] = {}

    _mute_mupdf()
    fitz.TOOLS.reset_mupdf_warnings()

    # A byte stream that is not a PDF at all makes `fitz.open` RAISE
    # (FileDataError) before the page_count/is_repaired guard below can run.
    # Guard paths return, never raise (house rule) -- and this refusal must
    # be the same shape as the repaired-document one, because "we could not
    # read it" is one fact however the reader failed.
    try:
        doc_cm = fitz.open(pdf_path)
    except Exception as exc:  # noqa: BLE001 -- any unreadable input, one shape
        unread_warnings = [
            f"UNREADABLE PDF: {pdf_path.name}; do not report "
            "n_panels: 0 as a property of this paper"]
        _attach_mupdf_notes(unread_warnings)
        return {
            "success": False,
            "error": (
                f"cannot read {pdf_path.name}: {type(exc).__name__}: {exc}. "
                "It is corrupt, truncated, or not a PDF. NOTHING was "
                "harvested, so this paper's panels are UNKNOWN, not absent."
            ),
            "paper_id": paper_id, "pdf": str(pdf_path),
            "unreadable": True, "panels": [], "n_panels": 0,
            "n_skipped": skipped,
            "warnings": unread_warnings,
            "output_dir": str(out_dir),
        }

    with doc_cm as doc:
        # Same refusal as `extract_figures`: a document MuPDF had to rebuild
        # is a reconstruction, and "we could not read it" must never look
        # like "it embeds no images".
        if doc.page_count == 0 or doc.is_repaired:
            reason = ("has no pages" if doc.page_count == 0 else
                      "had to be repaired to open at all")
            repaired_warnings = [
                f"UNREADABLE PDF: {pdf_path.name} {reason}; do "
                "not report n_panels: 0 as a property of this "
                "paper"]
            _attach_mupdf_notes(repaired_warnings)
            return {
                "success": False,
                "error": (
                    f"cannot read {pdf_path.name}: the file {reason}. It is "
                    "corrupt, truncated, or not a PDF. NOTHING was harvested, "
                    "so this paper's panels are UNKNOWN, not absent."
                ),
                "paper_id": paper_id, "pdf": str(pdf_path),
                "unreadable": True, "panels": [], "n_panels": 0,
                "n_skipped": skipped,
                "warnings": repaired_warnings,
                "output_dir": str(out_dir),
            }

        from .pdf_occurrences import REVISION, page_inventory
        n_doc_pages = doc.page_count

        #: Streams first read on the current page, and every MuPDF line
        #: drained while that page was being read: attributed together once
        #: the page is done (`_attribute_decode_errors`).
        page_new: list[Panel] = []
        page_lines: list[str] = []

        def _finish_page() -> None:
            page_lines.extend(_attach_mupdf_notes(warnings))
            _attribute_decode_errors(page_new, page_lines, skipped)
            page_new.clear()
            page_lines.clear()

        for page_index, page in enumerate(doc, start=1):
            _finish_page()
            inventory = page_inventory(page)
            page_lines.extend(_attach_mupdf_notes(warnings))
            if reassemble_tiles:
                page_sizes[page_index] = (float(page.rect.width),
                                          float(page.rect.height))
            inline_rows, inline_error = _inline_image_rows(page)
            if inline_rows is None:
                skipped['inline_inventory_failed'] = skipped.get('inline_inventory_failed', 0) + 1
                warnings.append(
                    f"page {page_index}: image inventory unreadable "
                    f"({inline_error}), so any inline (BI/ID/EI) image there "
                    "is UNCOUNTED, not absent")
            elif inline_rows:
                skipped["inline_image"] += len(inline_rows)
                warnings.append(
                    f"{len(inline_rows)} inline (BI/ID/EI) image(s) on page "
                    f"{page_index} not harvested: no xref, no stream identity")
            for entry in page.get_images(full=True):
                xref = entry[0]
                if max_panels > 0 and xref not in panels:
                    # THE BUDGET COUNTS WHAT COULD BE COMPARED. It used to
                    # count every distinct xref, icons included, so a paper
                    # whose pages carry dozens of tiny glyph images stopped
                    # early. MEASURED 2026-10-01: 10.1038/ncb2090 (Masliah
                    # positive) hit 200 at page 8 with 71 `tiny` streams
                    # counted, and the PubPeer-alleged S1D/S2D/S2F/S5A/S7F
                    # on pages 16-22 were never harvested (2 of 157 masliah,
                    # 2 of 572 internal-reviewed papers truncated). A tiny stream
                    # still costs a decode, so the TOTAL stays bounded by
                    # `_STREAM_HARD_CAP_FACTOR` x the budget; either stop is
                    # named in `warnings` with the page it stopped on.
                    # An admitted strip (`strip_panels`) costs what a tiny
                    # stream costs, so it is budgeted like one: admitting
                    # blot strips must not push a later page's figures out.
                    n_budgeted = sum(1 for p in panels.values()
                                     if p.skip_reason != "tiny"
                                     and p.panel_id not in strip_ids)
                    stop = ("panel_budget" if n_budgeted >= max_panels else
                            "stream_hard_cap"
                            if len(panels) >= max_panels * _STREAM_HARD_CAP_FACTOR
                            else "")
                    if stop:
                        truncated = True
                        truncated_by = truncated_by or stop
                        truncated_page = truncated_page or page_index
                        continue
                if xref not in panels:
                    panel = Panel(
                        paper_id=paper_id,
                        panel_id=f"xref{xref}",
                        source=pdf_path.name,
                        acquisition=EMBEDDED_STREAM,
                        xref=xref,
                    )
                    page_new.append(panel)
                    proof = raw_stream_proof(doc, xref)
                    panel.raw_stream_sha256 = proof.get("raw_stream_sha256")
                    panel.passthrough = proof.get("passthrough")
                    panel.stream_filter = str(proof.get("filter") or "")
                    codec = _filter_codec(panel.stream_filter)
                    for note in proof.get("notes") or []:
                        # "repacked-to-png" / "cmyk-jpeg-reencoded-lossy" /
                        # "raw stream unreadable: X": what content_sha256
                        # is a hash OF, on the record that carries it.
                        panel.warnings.append(f"stream {xref}: {note}")
                    try:
                        raw = doc.extract_image(xref)
                        panel.ext = raw.get("ext", "")
                        panel.smask = raw.get("smask") or None
                        if panel.smask:
                            kind, cutout_mask, frac, note = _soft_mask_verdict(doc, panel.smask)
                            panel.smask_opaque = kind == "opaque"
                            panel.smask_kind = kind
                            panel.smask_opaque_frac = None if frac is None else round(frac, 3)
                            if kind == "cutout":
                                cutout_masks[xref] = cutout_mask
                            if note:
                                panel.warnings.append(note)
                        panel.content_sha256 = hashlib.sha256(
                            raw["image"]).hexdigest()
                    except Exception as exc:  # noqa: BLE001
                        # OUR failure to read a stream, named as ours.
                        panel.decode_caveat = (
                            f"{codec} stream {xref} could not be extracted "
                            f"({type(exc).__name__}: {exc}); this panel is "
                            "UNREAD, not absent")
                        panel.skip_reason = "undecodable"
                        skipped["undecodable"] += 1
                        skipped[f"undecoded_{codec}"] = skipped.get(
                            f"undecoded_{codec}", 0) + 1
                        panels[xref] = panel
                        continue
                    gray = None
                    try:
                        pix = fitz.Pixmap(doc, xref)
                        panel.decoded_digest = pix.digest.hex()
                        panel.occurrence_revision = REVISION
                        if pix.colorspace is None:
                            if not (stencil_art and min(pix.width, pix.height)
                                    >= _STENCIL_ART_MIN_SIDE):
                                panel.skip_reason = "stencil"
                                skipped["stencil"] += 1
                                panels[xref] = panel
                                continue
                            # A figure-sized mask drawn as artwork (module
                            # docstring, `stencil_art`): rendered grey, a
                            # channel of its own, outside ORIGINAL_BYTES.
                            gray = _stencil_art_gray(pix)
                            panel.acquisition = STENCIL_ART
                            panel.width, panel.height = pix.width, pix.height
                            panel.colorspace = "ImageMask"
                            panel.rendered_pixel_sha256 = hashlib.sha256(
                                gray.tobytes()).hexdigest()
                            panel.phash = phash64(gray)
                            panel.entropy_bits = round(shannon_entropy_bits(gray), 3)
                            panel.warnings.append(
                                "1-bit stencil harvested as artwork "
                                "(stencil_art); perceptual/keypoint tiers only")
                            skipped["stencil_art"] += 1
                            if segment_montages and _montage_sized(pix.width, pix.height):
                                montage_grays[xref] = gray
                            png_path = out_dir / f"xref{xref}.png"
                            fitz.Pixmap(fitz.csGRAY, pix.width, pix.height,
                                        gray.tobytes(), 0).save(png_path)
                            panel.image_path = str(png_path)
                        else:
                            if pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
                                pix = fitz.Pixmap(fitz.csRGB, pix)
                            if pix.alpha:
                                pix = fitz.Pixmap(pix, 0)
                            if xref in cutout_masks:
                                pix, blanked = _blank_hidden(pix, cutout_masks[xref])
                                panel.warnings.append(
                                    f"soft mask xref {panel.smask} is a cut-out "
                                    f"({100 * (panel.smask_opaque_frac or 0):.0f}% of the image shown): "
                                    + ("the hidden pixels are blanked to white before "
                                       "hashing and comparison, so only what a reader "
                                       "saw can match" if blanked else
                                       "its size does not match the image, so it was NOT applied"))
                                if not blanked:
                                    panel.smask_kind = "blend"
                            panel.rendered_pixel_sha256 = hashlib.sha256(pix.samples).hexdigest()
                            panel.width, panel.height = pix.width, pix.height
                            panel.colorspace = pix.colorspace.name
                            gray = _gray_from_pixmap(pix)
                            panel.phash = phash64(gray)
                            panel.entropy_bits = round(shannon_entropy_bits(gray), 3)
                            if segment_montages and _montage_sized(pix.width, pix.height):
                                montage_grays[xref] = gray
                            png_path = out_dir / f"xref{xref}.png"
                            pix.save(png_path)
                            panel.image_path = str(png_path)
                    except Exception as exc:  # noqa: BLE001
                        panel.decode_caveat = (
                            f"{codec} stream {xref} extracted but not "
                            f"decodable ({type(exc).__name__}: {exc}); "
                            "byte-identity checks still apply, perceptual "
                            "checks do not")
                        skipped["undecodable"] += 1
                        skipped[f"undecoded_{codec}"] = skipped.get(
                            f"undecoded_{codec}", 0) + 1
                        # sha256 exists, so the exact tiers still work; only
                        # the perceptual tiers lose this panel.
                    # A decode that FAILED WITHOUT RAISING (JBIG2, CCITT)
                    # is recognised from the page's MuPDF messages once the
                    # page is done: `_attribute_decode_errors`.
                    page_lines.extend(_attach_mupdf_notes(warnings))
                    if (panel.skip_reason is None and panel.width
                            and _is_tiny(panel.width, panel.height)):
                        if not (strips_on and _admit_strip(panel, gray, strips)):
                            panel.skip_reason = "tiny"
                            skipped["tiny"] += 1
                    panels[xref] = panel

                panel = panels[xref]
                panel.occurrence_revision = REVISION
                if (not inventory["success"] or not panel.decoded_digest
                        or (panel.smask and not (panel.smask_opaque
                                                 or panel.smask_kind == "cutout"))):
                    panel.visibility_unresolved = True
                    panel.warnings.append(
                        f"page {page_index}: visible occurrences unresolved: "
                        + (inventory.get("error") or "masked or undecoded image"))
                    continue
                for xref, why in (inventory.get("opacity_unread") or {}).items():
                    note = (f"page {page_index}: occlusion not applied for covering xref "
                            f"{xref}: its opacity could not be read ({why})")
                    if note not in panel.warnings:
                        panel.warnings.append(note)
                for draw in inventory["by_digest"].get(panel.decoded_digest, []):
                    rect = fitz.Rect(draw["bbox"])
                    matrix = fitz.Matrix(*draw["transform"])
                    mirrored, rotation = _placement_geometry(matrix)
                    bbox = [round(rect.x0, 2), round(rect.y0, 2),
                            round(rect.x1, 2), round(rect.y1, 2)]
                    already = any(pl.get("occurrence_id") == draw["occurrence_id"]
                                  for pl in panel.placements)
                    if already:
                        continue
                    ph = float(page.rect.height) or 1.0
                    visibility = draw["visibility"]
                    if (visibility == "unknown"
                            and (panel.smask_opaque or panel.smask_kind == "cutout")
                            and draw.get("self_mask_only")
                            and draw.get("visibility_if_mask_opaque")):
                        visibility = draw["visibility_if_mask_opaque"]
                        note = ((f"soft mask xref {panel.smask} decodes fully opaque "
                                 "(every sample 255): it hides nothing, so the "
                                 "placement is read as unmasked")
                                if panel.smask_opaque else
                                (f"soft mask xref {panel.smask} is a cut-out: the shown "
                                 "pixels are the stream's own, the hidden ones are "
                                 "blanked, so the placement is read as unmasked"))
                        if note not in panel.warnings:
                            panel.warnings.append(note)
                    label, basis = _map_placement_to_figure(
                        page_index, bbox, figures_result)
                    hairline = {}
                    if hairline_on and visibility == "partial":
                        frac = _visible_area_frac(draw["bbox"], draw.get("visible_bbox"))
                        trim = _hairline_trim_px(draw.get("transform"), draw.get("visible_bbox"),
                                                 panel.width, panel.height)
                        hairline = {"visible_frac": frac, "hidden_edge_px": trim}
                        if ((frac is not None and frac >= _HAIRLINE_MIN_VISIBLE_FRAC)
                                or (trim is not None and trim <= _HAIRLINE_MAX_TRIM_PX)):
                            hairline["hairline_clip"] = True
                    panel.placements.append({
                        "page": page_index,
                        "bbox": bbox,
                        "occurrence_id": draw["occurrence_id"],
                        "transform": draw["transform"],
                        "visibility": visibility,
                        "visible_bbox": draw["visible_bbox"],
                        # Later opaque images painted over this draw
                        # (pdf_occurrences REVISION 4); absent when none.
                        **({"occluded_by": draw["occluded_by"]}
                           if draw.get("occluded_by") else {}),
                        "mirrored": mirrored,
                        "rotation_deg": rotation,
                        # Placed SIZE, not decoded size: a 412x411 px masthead
                        # laid down at 41 pt is decoration whatever its pixel
                        # dimensions say.
                        "placed_w_pt": round(bbox[2] - bbox[0], 2),
                        "placed_h_pt": round(bbox[3] - bbox[1], 2),
                        # Wholly inside the top or bottom margin band, where
                        # running heads and end-page marks live.
                        "margin_band": bool(
                            bbox[3] <= _MARGIN_BAND_FRAC * ph
                            or bbox[1] >= (1.0 - _MARGIN_BAND_FRAC) * ph),
                        # Wholly inside page 1's title/masthead block.
                        "first_page_header": bool(
                            page_index == 1
                            and bbox[3] <= _FIRST_PAGE_HEADER_FRAC * ph),
                        "page_cover_frac": round(
                            ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                            / max(float(page.rect.width) * ph, 1e-9), 3),
                        # `hairline_identity`: a placement with >= 99.5% of
                        # its area visible is SHOWN, for tier 1's purposes.
                        "visible": (visibility == "visible"
                                    or bool(hairline.get("hairline_clip"))),
                        "figure_label": label,
                        "label_basis": basis,
                        **hairline,
                    })
        # Every page is harvested; the pointer pass needs page p+1's text
        # layer, so it runs here, while the document is still open.
        n_pages_unlabelled = _label_unlabelled_pages(
            doc, panels, adjacent_caption_labels, warnings)

        _finish_page()

    ordered = [panels[x] for x in sorted(panels)]
    # A decoded bitmap has one renderer inventory even if many resource IDs
    # reference it. Keep one canonical panel with all its actual occurrences.
    # Resource enumeration is page-local; the first alias can be unused on its
    # page while another alias paints the bitmap on a later page. Union actual
    # occurrences BEFORE choosing a canonical resource, never erase that draw.
    aliases = {}
    for panel in ordered:
        if panel.decoded_digest:
            aliases.setdefault(panel.decoded_digest, []).append(panel)
    for members in aliases.values():
        appearances = {pl["occurrence_id"]: pl for p in members for pl in p.placements}
        ambiguous = (any(p.visibility_unresolved for p in members)
                     or len({p.rendered_pixel_sha256 for p in members}) > 1)
        for p in members:
            p.placements = [dict(pl) for pl in appearances.values()]
            p.visibility_unresolved = ambiguous
    canonical = {}
    canonical_panel: dict[str, Panel] = {}
    visible_crops = []
    # Furniture first: a picture repeated on several pages is a publisher
    # mark even inside a scan; what is left of a scan's page images is named.
    _classify_furniture(ordered)
    skipped["scanned_page"] = _classify_scanned_pages(ordered, n_doc_pages)
    scan_crops: list[dict[str, Any]] = []
    scan_summary: dict[str, Any] | None = None
    if scan_on and skipped["scanned_page"]:
        scan_crops, scan_summary = _scan_crop_records(
            [p for p in ordered if p.skip_reason == "scanned_page"],
            figures_result, panel_detector_onnx, warnings)
    for _p in ordered:
        vis = [pl for pl in _p.placements if pl.get("visible")]
        _p.n_visible_placements = len(vis)
        unresolved = _p.visibility_unresolved or any(
            pl.get("visibility") == "unknown" for pl in _p.placements)
        partial = any(pl.get("visibility") == "partial" and not pl.get("hairline_clip")
                      for pl in _p.placements)
        if _p.decoded_digest and _p.skip_reason is None and not unresolved:
            if _p.decoded_digest in canonical:
                _p.skip_reason = "same_visible_occurrence"
                _p.warnings.append("Resource alias of " + canonical[_p.decoded_digest]
                                   + "; the same renderer occurrences are counted once.")
                # The canonical record names every xref it absorbed, so a
                # reader of the index can see that ONE bitmap sits under
                # several object numbers without opening the PDF.
                if _p.xref is not None:
                    canonical_panel[_p.decoded_digest].alias_xrefs.append(int(_p.xref))
                continue
            canonical[_p.decoded_digest] = _p.panel_id
            canonical_panel[_p.decoded_digest] = _p
        if (not partial and any(pl.get("hairline_clip") for pl in _p.placements)
                and _p.skip_reason is None and not unresolved):
            # `hairline_identity`: every clip on this stream hides under
            # 0.5% of its placed area, so the STREAM is compared -- tiers
            # 1-2 included -- instead of its visible crops.
            hairlines.append(_p.panel_id)
            worst = min(pl["visible_frac"] for pl in _p.placements
                        if pl.get("hairline_clip"))
            _p.warnings.append(
                f"hairline clip: every partial placement shows >= "
                f"{_HAIRLINE_MIN_VISIBLE_FRAC:.1%} of its area or hides <= "
                f"{_HAIRLINE_MAX_TRIM_PX:g} source px per edge (worst area "
                f"{worst:.2%}); the whole stream is compared, keeping stream "
                "identity (hairline_identity experiment)")
        if partial and not unresolved and _p.skip_reason is None:
            try:
                visible_crops.extend(_visible_crop_records(
                    _p, out_dir, strips if strips_on else None))
                _p.skip_reason = "visible_crops_only"
                _p.warnings.append("Only verified visible crops are compared; hidden pixels are excluded.")
                continue
            except Exception as exc:
                unresolved = True
                _p.warnings.append(f"Visible crop reconstruction failed: {type(exc).__name__}: {exc}")
        if unresolved:
            _p.skip_reason = _p.skip_reason or "visibility_unresolved"
            _p.warnings.append("Renderer could not verify the complete visible image; "
                               "excluded from comparisons, not cleared.")
            warnings.append(f"{_p.panel_id}: image visibility unresolved; comparison coverage is partial")
        elif not vis and not partial:
            # A PARTIAL placement is displayed. This branch is reached by a
            # partial placement only when the panel already carries a skip
            # reason (an eligible one became visible crops above), and it
            # used to call that panel "shown on no page" and count it a
            # second time: every page image of the masliah scans overhangs
            # its sheet by 0.24 pt, and run_track printed "11 raster(s) ...
            # (22 page_furniture, 11 never_displayed)" -- 33 reasons for 11
            # rasters (2026-10-01). The counter counts SKIP REASONS, so it
            # moves only when this is the reason the panel is withheld.
            _p.never_displayed = True
            if _p.skip_reason is None:
                _p.skip_reason = "never_displayed"
                skipped["never_displayed"] += 1
            covered = sorted({x for pl in _p.placements for x in (pl.get("occluded_by") or [])})
            _p.warnings.append(
                ("Every placement is painted over by a later opaque image (xref "
                 + ", ".join(str(x) for x in covered) + "); no reader sees it.")
                if covered else
                "No visible renderer occurrence: unused resource or fully clipped image; no reader sees it.")
    # `_classify_furniture` ran ONCE, above, before visibility: a second call
    # here re-grouped only the still-eligible streams and could reach a
    # different verdict about the same picture than the first (a content
    # group with an alias withheld meanwhile). Removed 2026-10-01; on the
    # masliah_subset main PDFs it changed no panel's skip reason.
    _classify_tiles(ordered, frozenset(hairlines) | frozenset(strip_ids))
    skipped["page_furniture"] = sum(
        1 for p in ordered if p.skip_reason == "page_furniture")
    skipped["tile_member"] = sum(
        1 for p in ordered if p.skip_reason == "tile_member")
    #: `tile_composite` records and their grays (opt-in; empty otherwise, and
    #: the default output shape is untouched -- no new keys in `n_skipped`).
    composites: list[dict[str, Any]] = []
    composite_grays: dict[str, np.ndarray] = {}
    tile_counts: dict[str, Any] | None = None
    if reassemble_tiles:
        composites, composite_grays, tile_counts = _reassemble_tiles(
            ordered, out_dir, page_sizes, figures_result, skipped, warnings,
            keep_grays=segment_montages)

    if truncated:
        warnings.append(
            (f"panel budget: only the first {max_panels} non-tiny streams were "
             if truncated_by == "panel_budget" else
             f"stream hard cap: only the first {len(panels)} distinct streams "
             f"(of which {sum(1 for p in panels.values() if p.skip_reason == 'tiny')} "
             f"tiny; cap {max_panels * _STREAM_HARD_CAP_FACTOR}) were ")
            + f"harvested, stopping on page {truncated_page}; the exclusion and "
            "duplication counts UNDER-count and this harvest is PARTIAL")

    n_eligible = (sum(1 for p in ordered if p.skip_reason is None)
                  + sum(1 for p in visible_crops if p["skip_reason"] is None)
                  + sum(1 for p in composites if p["skip_reason"] is None)
                  + sum(1 for p in scan_crops if p["skip_reason"] is None))
    if not ordered:
        warnings.append(
            "this PDF embeds no raster images at all -- its figures, if any, "
            "are vector-drawn or text. Coverage of the image-duplication "
            "check is therefore ZERO for this document: nothing was compared, "
            "and nothing is cleared.")

    result = {
        "success": True,
        "paper_id": paper_id,
        "pdf": str(pdf_path),
        "n_panels": len(ordered),
        "n_eligible": n_eligible,
        "n_skipped": skipped,
        "n_pages_unlabelled": n_pages_unlabelled,
        "truncated": truncated,
        "panels": ([p.as_dict() for p in ordered] + visible_crops + composites
                   + scan_crops),
        "warnings": warnings,
        "output_dir": str(out_dir),
        "methodology": (
            "PyMuPDF doc.extract_image per xref (original stream bytes, "
            "sha256), fitz.Pixmap decode normalized to RGB for a 64-bit DCT "
            "perceptual hash and entropy; placements joined to MuPDF renderer "
            "events with rectangular clip verification. Resource aliases count "
            "once; unresolved visibility excludes comparisons and is not clearance. "
            "Local computation only."
        ),
    }
    if tile_counts is not None:
        result["tile_reassembly"] = tile_counts

    if segment_montages:
        # Tier-7 opt-in pass. Eligibility is re-checked AFTER classification:
        # a stream later marked page_furniture/tile_member is withheld from
        # matching, so its crops must be too.
        segments: list[dict[str, Any]] = []
        for panel in ordered:
            if panel.skip_reason is not None or panel.xref is None:
                continue
            # A gray is retained only for montage-sized streams; in learned
            # mode a smaller panel still gets TYPED from its PNG (no split).
            segments.extend(_segment_one(
                panel, montage_grays.get(panel.xref), panel_detector,
                panel_detector_onnx, warnings, what="montage"))
        # THE RENDERER-VERIFIED VISIBLE CROP of a partially visible stream
        # takes the same pass. A CMYK JPEG figure placed under a hairline clip
        # is `visible_crops_only`: the stream is withheld, the crop is
        # compared -- and until 2026-09-14 the crop was never split, so a
        # 3x5 montage of micrographs was ONE panel that could match nothing
        # inside itself. MEASURED on `10.1038--nn.3070`: Figures 1a, 4a, 4c
        # and 5a (1742x819 down to 994x179 px) all took this path, and six
        # of the fourteen reuses PubPeer documents sit between sub-panels of
        # those figures. The crops re-crop from the visible PNG via
        # `parent_panel_id`/`crop_box` exactly as an embedded montage's do.
        # Only MONTAGE-SIZED crops are attempted: the learned detector is
        # about one second per call on a CPU, and a paper whose every
        # figure is a hairline-clipped raster (`10.1038--sj.emboj.7600845`:
        # 35 of them, none a montage) went 1 s -> 29 s when each crop was
        # typed. A small crop stays untyped, exactly as before.
        for rec in visible_crops:
            if rec.get("skip_reason") is not None or not rec.get("image_path"):
                continue
            if not _montage_sized(int(rec.get("width") or 0), int(rec.get("height") or 0)):
                continue
            proxy = Panel(**{k: rec[k] for k in Panel.__dataclass_fields__ if k in rec})
            gray = _gray_from_png_path(rec["image_path"])
            segments.extend(_segment_one(
                proxy, gray, panel_detector, panel_detector_onnx, warnings,
                what="visible crop"))
            rec["warnings"] = list(proxy.warnings)
            for k in ("segmenter", "detection", "panel_type", "panel_type_confidence"):
                rec[k] = getattr(proxy, k)
        # A reassembled figure is usually itself a multi-panel figure, so it
        # takes the same pass; its crops re-crop from the composite PNG via
        # `parent_panel_id`/`crop_box` exactly as an embedded montage's do.
        for rec in composites:
            if rec["skip_reason"] is not None or rec["panel_id"] not in composite_grays:
                continue
            proxy = Panel(**{k: rec[k] for k in Panel.__dataclass_fields__})
            segments.extend(_segment_one(
                proxy, composite_grays[rec["panel_id"]], panel_detector,
                panel_detector_onnx, warnings, what="reassembled figure"))
            rec["warnings"] = list(proxy.warnings)
            for k in ("segmenter", "detection", "panel_type", "panel_type_confidence"):
                rec[k] = getattr(proxy, k)
        # Rebuilt, not appended to: the loop above may have added warnings to
        # a panel after its dict was made.
        result["panels"] = ([p.as_dict() for p in ordered] + visible_crops
                            + composites + scan_crops + segments)
        result["n_segments"] = len(segments) + len(visible_crops)
        result["methodology"] += _segmentation_methodology(panel_detector)

    # Coverage experiments: a summary key each, ONLY when the lever is on.
    if strips_on:
        admitted = _mark_strips(result["panels"], strips)
        result["strip_panels"] = {"n_admitted": len(admitted), "admitted": admitted,
                                  "suppressed": dict(strips["suppressed"])}
    if hairline_on:
        result["hairline_identity"] = {
            "min_visible_frac": _HAIRLINE_MIN_VISIBLE_FRAC,
            "max_hidden_edge_px": _HAIRLINE_MAX_TRIM_PX,
            "n_by_area": sum(1 for p in ordered for pl in p.placements
                             if (pl.get("visible_frac") or 0) >= _HAIRLINE_MIN_VISIBLE_FRAC),
            "n_by_edge_px_only": sum(
                1 for p in ordered for pl in p.placements if pl.get("hairline_clip")
                and (pl.get("visible_frac") or 0) < _HAIRLINE_MIN_VISIBLE_FRAC),
            "n_streams_kept": len(hairlines), "streams_kept": list(hairlines),
            "n_hairline_placements": sum(
                1 for p in ordered for pl in p.placements if pl.get("hairline_clip")),
            "n_partial_placements": sum(
                1 for p in ordered for pl in p.placements
                if pl.get("visibility") == "partial")}
    if scan_on:
        result["scan_crops"] = scan_summary or {"status": "not_a_scan"}
    _attach_mupdf_notes(warnings)
    return result


def _visible_crop_records(panel: Panel, out_dir: Path,
                          strips: dict[str, Any] | None = None) -> list[dict]:
    """Decode only the rectangular visible source pixels, with parent provenance.

    Crops are derived pixels, so byte-identity tiers must not see them. The
    ordinary perceptual tiers and evidence renderer already understand this
    crop representation. Each distinct source crop keeps only its own draws.
    """
    import math
    import fitz
    from PIL import Image

    by_crop = {}
    for placement in panel.placements:
        if placement["visibility"] == "hidden":
            continue
        a, b, c, d, e, f = placement["transform"]
        if not ((abs(b) < 1e-6 and abs(c) < 1e-6)
                or (abs(a) < 1e-6 and abs(d) < 1e-6)):
            raise ValueError("non-axis-aligned clipped image")
        matrix = fitz.Matrix(a, b, c, d, e, f)
        if abs(a*d-b*c) < 1e-9:
            raise ValueError("singular image transform")
        unit = fitz.Rect(placement["visible_bbox"]) * ~matrix
        c0 = max(0, math.ceil(unit.x0*panel.width-1e-4))
        r0 = max(0, math.ceil(unit.y0*panel.height-1e-4))
        c1 = min(panel.width, math.floor(unit.x1*panel.width+1e-4))
        r1 = min(panel.height, math.floor(unit.y1*panel.height+1e-4))
        if c1 <= c0 or r1 <= r0:
            raise ValueError("no fully visible source pixels")
        by_crop.setdefault((r0, c0, r1, c1), []).append(placement)
    records = []
    with Image.open(panel.image_path) as image:
        for i, (box, placements) in enumerate(sorted(by_crop.items()), start=1):
            r0, c0, r1, c1 = box
            crop = image.crop((c0, r0, c1, r1)).convert("RGB")
            gray = np.asarray(crop.convert("L"))
            rec = Panel(paper_id=panel.paper_id, panel_id=f"{panel.panel_id}-visible{i}",
                        source=panel.source, acquisition=CROP_SEGMENT, ext="png",
                        width=c1-c0, height=r1-r0, phash=phash64(gray),
                        entropy_bits=round(shannon_entropy_bits(gray), 3),
                        occurrence_revision=panel.occurrence_revision)
            if _is_tiny(rec.width, rec.height) and not (
                    strips is not None and _admit_strip(rec, gray, strips)):
                rec.skip_reason = "tiny"
            target = out_dir / f"{rec.panel_id}.png"
            crop.save(target)
            rec.image_path = str(target)
            rec.placements = [dict(pl, visible=True, visibility="visible",
                                  label_basis=(LABEL_BASIS_INHERITED
                                               if pl.get("figure_label") else None),
                                  note="placement of parent; crop_box contains only verified visible pixels")
                              for pl in placements]
            rec.n_visible_placements = len(placements)
            rec.warnings.append("Renderer-clipped source crop; perceptual evidence only, not original stream identity.")
            record = rec.as_dict()
            record.update(parent_panel_id=panel.panel_id, crop_box=list(box))
            records.append(record)
    return records


def extract_panels_pdfplumber(pdf_path: str | Path,
                              max_panels: int = 200) -> dict[str, Any]:
    """Tier-2 emergency harvest when PyMuPDF cannot open a PDF.

    pdfplumber (a declared hard dependency) exposes each page image's raw
    stream; we take sha256 of those bytes and the placement bbox, and DECODE
    NOTHING -- pdfminer's decoders are weaker than MuPDF's, and a wrong decode
    is worse than an absent one. Panels from this path carry a
    `decode_caveat`, no phash, and support byte-identity tiers only.
    """
    try:
        import pdfplumber
    except ImportError:
        return unavailable_result(f"{Path(pdf_path).name}")

    pdf_path = Path(pdf_path)
    paper_id = pdf_path.parent.name or pdf_path.stem
    panels: dict[str, Panel] = {}
    warnings: list[str] = ["harvested by the pdfplumber fallback: byte-identity "
                           "evidence only; perceptual tiers have no pixels to "
                           "compare on this document"]
    truncated = False
    skipped = {"unread_stream": 0}
    unread_pages: set[int] = set()
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                for img in page.images:
                    stream = img.get("stream")
                    raw = None
                    if stream is not None:
                        try:
                            raw = stream.get_rawdata()
                        except Exception:  # noqa: BLE001
                            raw = None
                    if raw is None:
                        # A stream whose bytes pdfminer will not hand over is
                        # an image NO tier covers -- and this fallback is the
                        # only harvest running on such a document, so a silent
                        # `continue` would delete the panel from the record.
                        skipped["unread_stream"] += 1
                        unread_pages.add(page_index)
                        continue
                    sha = hashlib.sha256(raw).hexdigest()
                    if sha not in panels:
                        if max_panels > 0 and len(panels) >= max_panels:
                            truncated = True
                            continue
                        panels[sha] = Panel(
                            paper_id=paper_id,
                            panel_id=f"stream:{sha[:12]}",
                            source=pdf_path.name,
                            acquisition=EMBEDDED_STREAM,
                            content_sha256=sha,
                            occurrence_revision=1,
                            visibility_unresolved=True,
                            skip_reason="visibility_unresolved",
                            width=int(img.get("srcsize", (0, 0))[0] or 0),
                            height=int(img.get("srcsize", (0, 0))[1] or 0),
                            decode_caveat=(
                                "raw stream harvested via pdfplumber; pixels "
                                "NOT decoded, so perceptual tiers cannot see "
                                "this panel"),
                        )
                    panels[sha].placements.append({
                        "page": page_index,
                        "bbox": [round(float(img["x0"]), 2),
                                 round(float(img["top"]), 2),
                                 round(float(img["x1"]), 2),
                                 round(float(img["bottom"]), 2)],
                        "mirrored": False,
                        "rotation_deg": 0.0,
                        "figure_label": None,
                        "label_basis": None,
                        "visible": False,
                        "visibility": "unknown",
                    })
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "error": (f"cannot read {pdf_path.name} with either engine "
                      f"({type(exc).__name__}: {exc}); panels are UNKNOWN, "
                      "not absent"),
            "paper_id": paper_id, "unreadable": True,
            "panels": [], "n_panels": 0, "n_skipped": {}, "warnings": [],
        }

    ordered = list(panels.values())
    if ordered:
        warnings.append("pdfplumber cannot verify renderer clipping; visible occurrences "
                        "are unknown and all comparisons are withheld, not cleared.")
    if unread_pages:
        warnings.append(
            f"{skipped['unread_stream']} image stream(s) on page(s) "
            + ", ".join(str(p) for p in sorted(unread_pages))
            + " would not yield raw bytes; those images are UNREAD, not "
            "absent, and no tier covers them")
    if truncated:
        warnings.append(f"panel budget: only the first {max_panels} distinct "
                        "streams were harvested; this harvest is PARTIAL")
    return {
        "success": True, "paper_id": paper_id, "pdf": str(pdf_path),
        "n_panels": len(ordered),
        "n_eligible": 0,
        "n_skipped": skipped, "truncated": truncated,
        "panels": [p.as_dict() for p in ordered],
        "warnings": warnings,
        "output_dir": "",
        "methodology": ("pdfplumber raw-stream harvest (sha256 of stream "
                        "bytes, placement bboxes); pixels not decoded."),
    }


# ---------------------------------------------------------------------------
# Supplement-container harvest (tier 3)
# ---------------------------------------------------------------------------


def _is_lfs_stub(data: bytes) -> bool:
    return data.startswith(_LFS_PREFIX)


#: Subdirectories a fetcher may drop supplements into. An ALLOWLIST, not a
#: recursive walk, and the restraint is the point: this harvest's own output
#: lives in `panels/` inside the same directory, so a general walk would
#: re-ingest every PNG it just wrote and hand the duplication tiers a
#: guaranteed byte-identical match against the panel it was derived from.
_SUPPLEMENT_SUBDIRS = ("supplementary", "supplement", "supplemental",
                       "supplementary_material", "si")


#: Zip containers whose members are read directly: Office Open XML keeps
#: its pictures under `word/media/`, `ppt/media/` and `xl/media/`, EPUB
#: under whatever its manifest says; every image-suffixed member is read.
_ZIP_CONTAINER_SUFFIXES = frozenset({".docx", ".pptx", ".xlsx", ".epub"})
#: A one-level archive: image members plus the containers above INSIDE it
#: are read; an archive or .doc nested inside it is named, not opened.
_ARCHIVE_SUFFIXES = frozenset({".zip"})
#: Legacy binary Word: readable only through a LibreOffice conversion
#: (`_convert_doc_to_docx`); refused BY NAME when `soffice` is absent.
_LEGACY_DOC_SUFFIXES = frozenset({".doc"})
_CONTAINER_SUFFIXES = _ZIP_CONTAINER_SUFFIXES | _ARCHIVE_SUFFIXES | _LEGACY_DOC_SUFFIXES
#: Where a converted .doc lands: INSIDE the paper directory (so it travels
#: with the paper and is rebuilt only once) but under a dot-directory the
#: supplement allowlist never scans -- at the top level, `_supplement_files`
#: would re-ingest the conversion as a second supplement.
_DOC2DOCX_CACHE_REL = Path(".extraction_cache") / "doc2docx"
_SOFFICE_TIMEOUT_S = 180


def _supplement_files(paper_dir: Path):
    """Files this harvest would read, top level first then supplement dirs.

    The corpus fetcher writes supplements to the paper directory itself
    today, but records its manifest under `supplementary/`; a layout change
    that moved the files there too would otherwise empty the highest-yield
    image channel in the pipeline SILENTLY, which reads as a clean paper.
    """
    roots = [paper_dir]
    roots += [d for name in _SUPPLEMENT_SUBDIRS
              if (d := paper_dir / name).is_dir()]
    for root in roots:
        for path in sorted(root.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() in _IMAGE_SUFFIXES or \
                    path.suffix.lower() in _CONTAINER_SUFFIXES:
                yield path


def _convert_doc_to_docx(path: Path, paper_dir: Path, rel: str
                         ) -> tuple[Path | None, str]:
    """`(docx_path, refusal)`: a legacy .doc read through LibreOffice.

    The conversion is keyed by the source's sha256 under
    `<paper>/.extraction_cache/doc2docx/<sha256>.docx` and reused when
    present. Each call runs `soffice` with its OWN user profile
    (`-env:UserInstallation`), because two concurrent conversions -- one
    per paper in a sweep -- otherwise contend for the default profile lock
    and one of them exits without writing anything. Exactly one of the two
    return values is truthy.
    """
    soffice = shutil.which("soffice")
    if not soffice:
        return None, (f"{rel}: .doc needs LibreOffice (soffice) to read; "
                      "not harvested")
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, f"{rel}: .doc could not be read ({type(exc).__name__}); not harvested"
    sha = hashlib.sha256(data).hexdigest()
    cache = paper_dir / _DOC2DOCX_CACHE_REL
    target = cache / f"{sha}.docx"
    if target.is_file():
        return target, ""
    try:
        cache.mkdir(parents=True, exist_ok=True)
        staged = cache / f"{sha}.doc"
        staged.write_bytes(data)
        profile = tempfile.mkdtemp(prefix="soffice_profile_", dir=str(cache))
        try:
            proc = subprocess.run(
                [soffice, "--headless", "--norestore",
                 f"-env:UserInstallation=file://{profile}",
                 "--convert-to", "docx", "--outdir", str(cache), str(staged)],
                capture_output=True, text=True, timeout=_SOFFICE_TIMEOUT_S)
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            detail = detail[-1] if detail else f"exit {proc.returncode}"
        finally:
            shutil.rmtree(profile, ignore_errors=True)
            staged.unlink(missing_ok=True)
    except subprocess.TimeoutExpired:
        return None, (f"{rel}: LibreOffice conversion timed out after "
                      f"{_SOFFICE_TIMEOUT_S}s; not harvested")
    except Exception as exc:  # noqa: BLE001 -- OUR failure, named
        return None, (f"{rel}: LibreOffice conversion failed "
                      f"({type(exc).__name__}: {exc}); not harvested")
    if target.is_file():
        return target, ""
    return None, (f"{rel}: LibreOffice conversion produced no docx "
                  f"({detail}); not harvested")


def harvest_supplement_media(paper_dir: str | Path,
                             out_dir: str | Path | None = None,
                             max_files: int = 200) -> dict[str, Any]:
    """Original image bytes out of supplement containers and loose files.

    Covers: media members of `.docx`/`.pptx`/`.xlsx`/`.epub` (all zips:
    `word/media/`, `ppt/media/`, `xl/media/`), a one-level `.zip` (its
    image members and the members of any docx/pptx/xlsx/epub inside it; an
    archive or .doc nested deeper is named under
    `nested_container_skipped`, never opened), a legacy `.doc` through a
    LibreOffice conversion when `soffice` is on this machine (else
    `unreadable_container`, worded), and standalone image files sitting in
    the paper directory or in a supplement subdirectory
    (`_SUPPLEMENT_SUBDIRS`). Each file's ORIGINAL bytes are hashed;
    decoding (for the perceptual tiers) is attempted via PyMuPDF if it is
    present and skipped with a named caveat if not -- byte identity never
    depends on a decoder.

    Git-LFS pointer stubs (a corpus hazard with its own memory note) are
    REFUSED by name: a 130-byte text pointer where a corpus record claims an
    image means the image is NOT HERE, which is a different fact from "the
    supplement contains no images".

    A `paper_dir` that does not exist (or is not a directory) returns the
    refusal shape -- `success: False, unreadable: True` -- never an exception
    and never the zero-media success shape.
    """
    paper_dir = Path(paper_dir)
    out_dir = Path(out_dir) if out_dir else paper_dir / "panels"
    panels: list[Panel] = []
    warnings: list[str] = []
    skipped = {"lfs_stub": 0, "tiny": 0, "undecodable": 0, "unreadable_container": 0,
               "nested_container_skipped": 0}
    paper_id = paper_dir.name

    # Guard paths return, never raise (house rule): `iterdir` on a missing or
    # non-directory path raises, and the caller pools this result beside PDF
    # harvests where a raised error would take the whole run with it.
    if not paper_dir.is_dir():
        return {
            "success": False,
            "error": (
                f"{paper_dir} does not exist or is not a directory; its media "
                "is UNKNOWN, not absent. NOTHING was harvested."),
            "unreadable": True,
            "paper_id": paper_id,
            "n_panels": 0, "n_eligible": 0,
            "n_skipped": skipped,
            "panels": [],
            "warnings": [
                f"UNREADABLE supplement directory: {paper_dir}; do not report "
                "n_panels: 0 as a property of this paper"],
            "output_dir": str(out_dir),
        }

    try:
        import fitz
    except ImportError:
        fitz = None

    def _add(bytes_data: bytes, panel_id: str, source: str) -> None:
        if _is_lfs_stub(bytes_data):
            skipped["lfs_stub"] += 1
            warnings.append(
                f"{source}: Git-LFS pointer stub, not an image -- the real "
                "file was never fetched. This supplement image is MISSING, "
                "not empty.")
            return
        panel = Panel(
            paper_id=paper_id, panel_id=panel_id, source=source,
            acquisition=SUPPLEMENT_MEDIA,
            content_sha256=hashlib.sha256(bytes_data).hexdigest(),
            ext=Path(panel_id).suffix.lstrip(".").lower(),
        )
        if fitz is not None:
            try:
                pix = fitz.Pixmap(bytes_data)
                if pix.colorspace is not None:
                    if pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    if pix.alpha:
                        pix = fitz.Pixmap(pix, 0)
                    panel.width, panel.height = pix.width, pix.height
                    panel.colorspace = pix.colorspace.name
                    gray = _gray_from_pixmap(pix)
                    panel.phash = phash64(gray)
                    panel.entropy_bits = round(shannon_entropy_bits(gray), 3)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    safe = panel_id.replace("/", "__").replace(":", "_")
                    png_path = out_dir / f"{safe}.png"
                    pix.save(png_path)
                    panel.image_path = str(png_path)
            except Exception as exc:  # noqa: BLE001
                panel.decode_caveat = (
                    f"could not decode ({type(exc).__name__}); byte-identity "
                    "checks still apply, perceptual checks do not")
                skipped["undecodable"] += 1
        else:
            panel.decode_caveat = ("PyMuPDF absent: pixels not decoded; "
                                   "byte-identity checks only")
        if panel.width and _is_tiny(panel.width, panel.height):
            panel.skip_reason = "tiny"
            skipped["tiny"] += 1
        panels.append(panel)

    n_seen = 0
    truncated = False

    def _read_container(zf: zipfile.ZipFile, rel: str, *, nested: bool) -> bool:
        """Harvest one zip's image members; True when the budget ran out.

        `nested` names the ONE level of descent a `.zip` gets: its own
        docx/pptx/xlsx/epub members are opened from bytes, an archive or
        .doc inside it is counted and named, and nothing goes deeper.
        """
        nonlocal n_seen, truncated
        for member in zf.namelist():
            msuffix = Path(member).suffix.lower()
            if msuffix in _IMAGE_SUFFIXES:
                n_seen += 1
                if max_files > 0 and n_seen > max_files:
                    truncated = True
                    return True
                # A .zip member keeps its path inside the archive (two
                # folders can each hold a `fig1.png`); Office containers
                # keep the basename convention the index already uses.
                leaf = member if nested else Path(member).name
                _add(zf.read(member), f"media:{rel}/{leaf}", f"{rel}/{member}")
            elif nested and msuffix in _ZIP_CONTAINER_SUFFIXES:
                try:
                    with zipfile.ZipFile(io.BytesIO(zf.read(member))) as inner:
                        if _read_container(inner, f"{rel}/{member}", nested=False):
                            return True
                except zipfile.BadZipFile:
                    skipped["unreadable_container"] += 1
                    warnings.append(
                        f"{rel}/{member}: not a readable zip container; "
                        "its media, if any, is UNREAD")
            elif nested and msuffix in (_ARCHIVE_SUFFIXES | _LEGACY_DOC_SUFFIXES):
                skipped["nested_container_skipped"] += 1
                warnings.append(
                    f"{rel}/{member}: container nested inside an archive is "
                    "not opened (one level only); its media, if any, is UNREAD")
        return False

    for path in _supplement_files(paper_dir):
        suffix = path.suffix.lower()
        # Flagged only on a file this harvest WOULD have read, so `truncated`
        # never claims partiality that did not happen.
        if max_files > 0 and n_seen >= max_files:
            truncated = True
            break
        # Relative, not `.name`: a file in `supplementary/` and one beside it
        # at the top level can share a basename, and two panels sharing a uid
        # would be one panel as far as every downstream map is concerned.
        rel = path.relative_to(paper_dir).as_posix()
        if suffix in _IMAGE_SUFFIXES:
            n_seen += 1
            _add(path.read_bytes(), f"media:{rel}", rel)
            continue
        # A container that is a Git-LFS pointer is MISSING, not unreadable:
        # the same refusal `_add` gives a stub image, before any zip probe.
        try:
            with path.open("rb") as fh:
                head = fh.read(len(_LFS_PREFIX))
        except OSError:
            head = b""
        if _is_lfs_stub(head):
            skipped["lfs_stub"] += 1
            warnings.append(
                f"{rel}: Git-LFS pointer stub, not a container -- the real "
                "file was never fetched. This supplement is MISSING, not empty.")
            continue
        source = path
        if suffix in _LEGACY_DOC_SUFFIXES:
            converted, refusal = _convert_doc_to_docx(path, paper_dir, rel)
            if converted is None:
                skipped["unreadable_container"] += 1
                warnings.append(refusal)
                continue
            source = converted
            warnings.append(
                f"{rel}: read through a LibreOffice conversion to docx "
                f"({converted.relative_to(paper_dir).as_posix()}); member "
                "bytes are what LibreOffice exported from the .doc")
        try:
            with zipfile.ZipFile(source) as zf:
                if _read_container(zf, rel, nested=suffix in _ARCHIVE_SUFFIXES):
                    break
        except zipfile.BadZipFile:
            skipped["unreadable_container"] += 1
            warnings.append(
                f"{rel}: not a readable zip container; its media, "
                "if any, is UNREAD")

    if truncated:
        warnings.append(
            f"media budget: only the first {max_files} supplement images were "
            "harvested; the exclusion and duplication counts UNDER-count and "
            "this harvest is PARTIAL")

    return {
        "success": True,
        "paper_id": paper_id,
        "n_panels": len(panels),
        "n_eligible": sum(1 for p in panels if p.skip_reason is None),
        "n_skipped": skipped,
        "truncated": truncated,
        "panels": [p.as_dict() for p in panels],
        "warnings": warnings,
        "output_dir": str(out_dir),
        "methodology": ("supplement-container media harvest: zip members of "
                        ".docx/.pptx/.xlsx/.epub, one-level .zip archives, "
                        ".doc via LibreOffice conversion when present, plus "
                        "standalone image files; sha256 of original bytes; "
                        "decode via PyMuPDF when present."),
    }


def harvest_pmc_figures(paper_dir: str | Path,
                        out_dir: str | Path | None = None,
                        segment_montages: bool = False,
                        max_files: int = 200,
                        panel_detector: str = GUTTER,
                        panel_detector_onnx: str | Path | None = None,
                        ) -> dict[str, Any]:
    """Panels from the PMC figure renders `pmc_figures.py` fetched.

    Same result shape as `harvest_supplement_media`, channel `PMC_RENDER`.
    Each render is one figure, so each panel carries ONE placement with the
    figure label from the manifest (`page: None` -- there is no page), which
    is what makes figure-level scoring and `spans_figures` work for a paper
    that has no PDF. With `segment_montages`, each render is split on its
    gutters into `crop_segment` records exactly as an embedded montage is;
    without it a render is one panel and only cross-figure reuse is visible.

    Refusals are returned, never raised: no manifest is `success: False,
    unreadable: True` (the fetch was never attempted or wrote nothing).
    """
    from .pmc_figures import MANIFEST_NAME, SUBDIR, read_manifest  # noqa: PLC0415
    return _harvest_manifest_renders(
        paper_dir, out_dir=out_dir, segment_montages=segment_montages,
        max_files=max_files, panel_detector=panel_detector,
        panel_detector_onnx=panel_detector_onnx,
        subdir=SUBDIR, manifest_name=MANIFEST_NAME, read_manifest=read_manifest,
        channel=PMC_RENDER, pid_prefix="pmc", what="PMC figure",
        fetch_verb="metascience image-fetch-pmc-figures",
        extra_keys=("pmcid",))


def harvest_publisher_figures(paper_dir: str | Path,
                              out_dir: str | Path | None = None,
                              segment_montages: bool = False,
                              max_files: int = 200,
                              panel_detector: str = GUTTER,
                              panel_detector_onnx: str | Path | None = None,
                              ) -> dict[str, Any]:
    """Panels from the publisher renders `publisher_figures.py` fetched
    (Elsevier `IMAGE-HIGH-RES` / `gr<n>_lrg`, Springer `full/`, Silverchair
    signed URLs), channel `PUBLISHER_RENDER`.

    The `PUBLISHER_RENDER` channel existed from 2026-09-02 and nothing built
    panels from it -- the highest-resolution copies in the system were
    fetched and never compared (LESSONS.md 3). Same contract as the PMC
    harvest: one placement per render carrying the manifest's figure label,
    `page: None`, perceptual/keypoint tiers only. With an identified main
    PDF the analysis still files these as `alternate_source_ignored`; they
    are the coverage channel for PDF-less papers and the pixel source the
    `hires_pixels` flag may draw on.
    """
    from .publisher_figures import MANIFEST_NAME, SUBDIR, read_manifest  # noqa: PLC0415
    return _harvest_manifest_renders(
        paper_dir, out_dir=out_dir, segment_montages=segment_montages,
        max_files=max_files, panel_detector=panel_detector,
        panel_detector_onnx=panel_detector_onnx,
        subdir=SUBDIR, manifest_name=MANIFEST_NAME, read_manifest=read_manifest,
        channel=PUBLISHER_RENDER, pid_prefix="pub", what="publisher figure",
        fetch_verb="metascience image-fetch-publisher-figures",
        extra_keys=("publisher", "publishers_run"))


def _harvest_manifest_renders(paper_dir: str | Path, *, out_dir, segment_montages,
                              max_files, panel_detector, panel_detector_onnx,
                              subdir: str, manifest_name: str, read_manifest,
                              channel: str, pid_prefix: str, what: str,
                              fetch_verb: str, extra_keys: tuple = ()) -> dict[str, Any]:
    """The one harvest behind `harvest_pmc_figures` and
    `harvest_publisher_figures`: a manifest of fetched whole-figure renders
    becomes one panel per render. `tests/test_pmc_figures.py` pins the PMC
    output byte-identical across this factoring."""
    refused = _learned_refusal(segment_montages, panel_detector,
                               panel_detector_onnx, f"the {what} renders")
    if refused is not None:
        return refused

    paper_dir = Path(paper_dir)
    out_dir = Path(out_dir) if out_dir else paper_dir / "panels"
    paper_id = paper_dir.name
    manifest = read_manifest(paper_dir)
    skipped = {"tiny": 0, "undecodable": 0, "missing_file": 0}
    if manifest is None:
        return {"success": False, "unreadable": True, "paper_id": paper_id,
                "error": f"no {subdir}/{manifest_name}: {what}s were "
                         f"never fetched for this paper ({fetch_verb})",
                "n_panels": 0, "n_eligible": 0, "n_skipped": skipped,
                "panels": [], "warnings": [], "output_dir": str(out_dir)}
    warnings: list[str] = []
    if manifest.get("refusal"):
        r = manifest["refusal"]
        warnings.append(f"{what} fetch refused ({r.get('kind')}): {r.get('detail')}")
    try:
        import fitz
    except ImportError:
        fitz = None
    panels: list[Panel] = []
    montage_grays: dict[str, np.ndarray] = {}
    n_seen = 0
    truncated = False
    for rec in manifest.get("figures") or []:
        if rec.get("status") != "ok" or not rec.get("file"):
            continue
        if max_files > 0 and n_seen >= max_files:
            truncated = True
            break
        n_seen += 1
        path = paper_dir / subdir / str(rec["file"])
        try:
            data = path.read_bytes()
        except OSError:
            skipped["missing_file"] += 1
            warnings.append(f"{subdir}/{rec['file']}: listed in the manifest "
                            "but not on disk; this figure is MISSING, not empty")
            continue
        pid = f"{pid_prefix}:{rec['file']}"
        panel = Panel(
            paper_id=paper_id, panel_id=pid, source=f"{subdir}/{rec['file']}",
            acquisition=channel,
            content_sha256=hashlib.sha256(data).hexdigest(),
            ext=Path(str(rec["file"])).suffix.lstrip(".").lower(),
            placements=[{"page": None, "bbox": None, "mirrored": False,
                         "rotation_deg": 0.0,
                         "figure_label": rec.get("figure_label"),
                         "label_basis": (LABEL_BASIS_MANIFEST
                                         if rec.get("figure_label") else None),
                         # The manifest's own label was absent and the fetcher
                         # numbered the figure by position (`normalise_label`'s
                         # fallback_index). An ordinal is not an identity: it
                         # shifts whenever one source omits a figure.
                         **({"label_ordinal": True}
                            if rec.get("figure_label") and not rec.get("raw_label")
                            else {}),
                         "doc": f"{subdir}/{rec['file']}",
                         "note": f"{what} render: the whole figure, no page"}],
            n_visible_placements=1,
        )
        panel.warnings.append(
            f"{what} render, not the article's embedded stream: perceptual and "
            "keypoint tiers only; byte identity says nothing here")
        if fitz is None:
            panel.decode_caveat = "PyMuPDF absent: pixels not decoded"
        else:
            try:
                pix = fitz.Pixmap(data)
                if pix.colorspace is not None:
                    if pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    if pix.alpha:
                        pix = fitz.Pixmap(pix, 0)
                    panel.width, panel.height = pix.width, pix.height
                    panel.colorspace = pix.colorspace.name
                    gray = _gray_from_pixmap(pix)
                    panel.phash = phash64(gray)
                    panel.entropy_bits = round(shannon_entropy_bits(gray), 3)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    png_path = out_dir / f"{pid.replace(':', '_')}.png"
                    pix.save(png_path)
                    panel.image_path = str(png_path)
                    montage_grays[pid] = gray
            except Exception as exc:  # noqa: BLE001
                panel.decode_caveat = (
                    f"could not decode ({type(exc).__name__}); this render "
                    "enters no tier")
                skipped["undecodable"] += 1
                panel.skip_reason = "undecodable"
        if (panel.skip_reason is None and panel.width
                and _is_tiny(panel.width, panel.height)):
            panel.skip_reason = "tiny"
            skipped["tiny"] += 1
        panels.append(panel)
    if truncated:
        warnings.append(f"media budget: only the first {max_files} {what}s "
                        "were harvested; this harvest is PARTIAL")
    records = [p.as_dict() for p in panels]
    n_segments = 0
    if segment_montages:
        segments: list[dict[str, Any]] = []
        for panel in panels:
            if panel.skip_reason is not None:
                continue
            segments.extend(_segment_one(
                panel, montage_grays.get(panel.panel_id), panel_detector,
                panel_detector_onnx, warnings, what="figure"))
        records = [p.as_dict() for p in panels] + segments
        n_segments = len(segments)
    out = {
        "success": True, "paper_id": paper_id,
        "n_panels": len(panels),
        "n_eligible": sum(1 for p in panels if p.skip_reason is None),
        "n_skipped": skipped, "truncated": truncated,
        "n_segments": n_segments,
        "panels": records, "warnings": warnings, "output_dir": str(out_dir),
        "methodology": (f"{what} renders from {subdir}/{manifest_name}; "
                        "sha256 of the fetched file; decode via PyMuPDF; "
                        f"channel {channel} (perceptual tiers only)"
                        + (_segmentation_methodology(panel_detector)
                           if segment_montages else "")),
    }
    for k in extra_keys:
        out[k] = manifest.get(k)
    return out

def harvest_rendered_regions(paper_dir: str | Path,
                             figures_result: dict | None,
                             out_dir: str | Path | None = None,
                             covered: set | None = None,
                             segment_montages: bool = False,
                             max_files: int = 200,
                             panel_detector: str = GUTTER,
                             panel_detector_onnx: str | Path | None = None,
                             ) -> dict[str, Any]:
    """Panels from the caption-anchored WHOLE-FIGURE crops, for the figures
    the embedded harvest cannot see.

    `extraction/figures.py` already renders each figure's page region at 150
    dpi with its label and caption attached, and the track already runs it to
    build the figure-label map -- 3,255 high-confidence crops sat on this
    corpus with no consumer (measured 2026-09-02). Meanwhile 625 figures had
    no harvested panel at all, and the harvest withheld 5,252 panels as
    `tile_member`: one photograph sliced into strips by the producer, with no
    reassembly. The page-region crop recovers that photograph as one image.

    GAP-FILLING ONLY. `covered` is the set of figure labels that already have
    an eligible embedded panel; those figures get no render, because there
    the render only re-finds the same pixels resampled, doubles the group
    count and spends the transform-pair budget. Always-on is a separate,
    measured question.

    Channel `RENDERED_REGION`, outside `ORIGINAL_BYTES`: a re-render is not
    the authors' bytes, so byte identity says nothing. The caller admits it
    to the KEYPOINT tier only -- a whole-figure crop carries the caption
    band, panel letters and margins, so a 32x32 perceptual hash measures the
    layout rather than the content.

    Refusals are returned, never raised.
    """
    paper_dir = Path(paper_dir)
    refused = _learned_refusal(segment_montages, panel_detector,
                               panel_detector_onnx, "the rendered figure regions")
    if refused is not None:
        return refused
    out_dir = Path(out_dir) if out_dir else paper_dir / "panels"
    paper_id = paper_dir.name
    skipped = {"tiny": 0, "undecodable": 0, "missing_file": 0,
               "covered_by_embedded_panels": 0, "crop_not_confident": 0,
               "crop_not_figure_specific": 0}
    figs = (figures_result or {}).get("figures")
    if not figs:
        why = ("no figure map was supplied" if figures_result is None else
               "the figure pass found no figures in this document")
        return {"success": False, "unreadable": True, "paper_id": paper_id,
                "error": f"no rendered regions: {why}",
                "n_panels": 0, "n_eligible": 0, "n_skipped": skipped,
                "panels": [], "warnings": [], "output_dir": str(out_dir)}
    covered = {str(c) for c in (covered or set())}
    warnings: list[str] = []
    # A CROP THAT DOES NOT DISTINGUISH ITS FIGURE IS NOT A FIGURE CROP.
    # MEASURED 2026-09-03 on `10.1007--bf00688209`: five figures on page 4
    # all carry bbox [0, 0, 597, 785] -- the whole sheet -- so their "crops"
    # are five copies of one page image, and comparing them produced 42
    # groups of a page against itself. 65 of the first 66 render groups on
    # this corpus were same-page pairs of exactly this kind. When two or
    # more figures on a page share a region, none of them gets a render:
    # the region names the page, not the figure.
    seen_region: dict[tuple, int] = {}
    for rec in figs:
        box = rec.get("bbox")
        if box and len(box) == 4:
            key = (rec.get("page"), tuple(round(float(v), 1) for v in box))
            seen_region[key] = seen_region.get(key, 0) + 1
    shared = {k for k, n in seen_region.items() if n > 1}
    panels: list[Panel] = []
    montage_grays: dict[str, np.ndarray] = {}
    n_seen = 0
    truncated = False
    try:
        import fitz
    except ImportError:
        fitz = None
    for rec in figs:
        label = str(rec.get("label") or "").strip()
        if not label:
            continue
        if label in covered:
            skipped["covered_by_embedded_panels"] += 1
            continue
        # A whole-page render of a scan is not a figure, and a header sliver
        # is not one either; both are named rather than silently dropped.
        if str(rec.get("crop_confidence") or "") not in ("high", "partial"):
            skipped["crop_not_confident"] += 1
            continue
        box = rec.get("bbox")
        if box and len(box) == 4 and (
                rec.get("page"),
                tuple(round(float(v), 1) for v in box)) in shared:
            skipped["crop_not_figure_specific"] += 1
            continue
        if max_files > 0 and n_seen >= max_files:
            truncated = True
            break
        n_seen += 1
        raw = str(rec.get("image_path") or "")
        if not raw:
            skipped["missing_file"] += 1
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = paper_dir / path
        try:
            data = path.read_bytes()
        except OSError:
            skipped["missing_file"] += 1
            warnings.append(f"{label}: the figure map names {path.name} but it "
                            "is not on disk; this figure is MISSING, not empty")
            continue
        pid = f"render:{path.stem}"
        page = rec.get("page")
        panel = Panel(
            paper_id=paper_id, panel_id=pid, source=str(path),
            acquisition=RENDERED_REGION,
            content_sha256=hashlib.sha256(data).hexdigest(),
            ext=path.suffix.lstrip(".").lower(),
            placements=[{"page": page, "bbox": rec.get("bbox"),
                         "mirrored": False, "rotation_deg": 0.0,
                         "visible": True,
                         "figure_label": label,
                         "label_basis": LABEL_BASIS_MANIFEST if label else None,
                         "crop_confidence": rec.get("crop_confidence"),
                         "doc": str(path.name),
                         "note": "page-region render at 150 dpi; not the "
                                 "authors' bytes"}],
            n_visible_placements=1,
        )
        panel.warnings.append(
            "rendered region, not the article's embedded stream: keypoint "
            "tier only; byte identity says nothing here")
        panel.image_path = str(path)
        if fitz is None:
            panel.decode_caveat = "PyMuPDF absent: pixels not decoded"
        else:
            try:
                pix = fitz.Pixmap(data)
                if pix.colorspace is None:
                    panel.decode_caveat = "1-bit stencil: no colorspace"
                    panel.skip_reason = "stencil"
                    skipped["undecodable"] += 1
                else:
                    if pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    if pix.alpha:
                        pix = fitz.Pixmap(pix, 0)
                    panel.width, panel.height = pix.width, pix.height
                    panel.colorspace = pix.colorspace.name
                    gray = _gray_from_pixmap(pix)
                    panel.phash = phash64(gray)
                    panel.entropy_bits = round(shannon_entropy_bits(gray), 3)
                    montage_grays[pid] = gray
            except Exception as exc:  # noqa: BLE001
                panel.decode_caveat = (
                    f"could not decode ({type(exc).__name__}); this render "
                    "enters no tier")
                skipped["undecodable"] += 1
                panel.skip_reason = "undecodable"
        if (panel.skip_reason is None and panel.width
                and _is_tiny(panel.width, panel.height)):
            panel.skip_reason = "tiny"
            skipped["tiny"] += 1
        panels.append(panel)
    if truncated:
        warnings.append(f"media budget: only the first {max_files} figures "
                        "were rendered; this harvest is PARTIAL")
    records = [p.as_dict() for p in panels]
    n_segments = 0
    if segment_montages:
        segments: list[dict[str, Any]] = []
        for panel in panels:
            if panel.skip_reason is not None:
                continue
            segments.extend(_segment_one(
                panel, montage_grays.get(panel.panel_id), panel_detector,
                panel_detector_onnx, warnings, what="figure"))
        records = [p.as_dict() for p in panels] + segments
        n_segments = len(segments)
    return {
        "success": True, "paper_id": paper_id,
        "n_panels": len(panels),
        "n_eligible": sum(1 for p in panels if p.skip_reason is None),
        "n_skipped": skipped, "truncated": truncated,
        "n_segments": n_segments,
        "n_figures_covered_by_embedded": skipped["covered_by_embedded_panels"],
        "panels": records, "warnings": warnings, "output_dir": str(out_dir),
        "methodology": ("caption-anchored page-region renders from "
                        "extraction/figures.py at 150 dpi, for figures with "
                        "no eligible embedded panel; sha256 of the crop PNG; "
                        "channel rendered_region (keypoint tier only)"
                        + (_segmentation_methodology(panel_detector)
                           if segment_montages else "")),
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def panel_image_relpath(paper_dir: str | Path, image_path: str | Path) -> str:
    """`image_path` relative to the paper directory (POSIX), or "" when it
    lies outside it. What an index should RECORD: a run happens in a work
    copy (`.analysis_runs/work/ar_*/<paper>/`) that is deleted afterwards,
    and every absolute path written there dangles. MEASURED 2026-10-01: all
    3,012 non-empty `image_path` values in masliah_subset's panel indexes
    point into deleted work directories."""
    if not image_path:
        return ""
    try:
        return Path(image_path).resolve().relative_to(
            Path(paper_dir).resolve()).as_posix()
    except (ValueError, OSError):
        return ""


def resolve_panel_image(paper_dir: str | Path, rec: dict) -> Path | None:
    """The ONE place a panel-index record's PNG is found on disk, or None.

    Accepts every spelling an index has carried: a path RELATIVE to the paper
    directory (`panels/xref26.png`); an absolute path that still exists; an
    absolute path into a deleted work copy, re-rooted at this paper directory
    by the part after its `/<paper_dir.name>/` segment; and, last, the
    composed `panels/<panel_id>.png`. A re-rooted path is accepted only when
    the file exists, so a stale path never names a different file than the
    one the record meant. Readers that each re-derived this
    (`figure_sources._resolve_image_path`, `review_media._panel_png`) can
    share it.
    """
    paper_dir = Path(paper_dir)
    raw = str(rec.get("image_path") or "")
    if raw:
        path = Path(raw)
        if not path.is_absolute():
            cand = paper_dir / path
            if cand.is_file():
                return cand
        elif path.is_file():
            return path
        else:
            parts = path.parts
            if paper_dir.name in parts:
                k = len(parts) - 1 - parts[::-1].index(paper_dir.name)
                cand = paper_dir.joinpath(*parts[k + 1:])
                if parts[k + 1:] and cand.is_file():
                    return cand
    pid = str(rec.get("panel_id") or "")
    if pid and "/" not in pid and ":" not in pid:
        cand = paper_dir / "panels" / f"{pid}.png"
        if cand.is_file():
            return cand
    return None


def write_panels_json(result: dict, out_dir: str | Path | None = None) -> Path:
    """Write the harvest result beside the panel PNGs, like `figures.json`."""
    out_dir = Path(out_dir or result.get("output_dir") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "panels.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


# ===========================================================================
# Compound-figure panel segmentation (waterfall tier 7)
#
# Some papers ship a whole figure -- six micrographs, their gutters, their
# labels -- as ONE embedded stream. The stream tiers above see one panel
# where the reader sees six, and a duplicated sub-panel hides inside a
# stream whose sha256 and pHash are unique. This section splits such
# montages back into panel units by projection profile: a gutter is a long
# run of rows or columns that carry almost no ink, where "ink" is defined
# RELATIVE TO THE BORDER SHADE of the image -- a dark-field confocal montage
# has near-black gutters, a Western-blot figure has white ones, and both
# must read as background.
#
# THE ASYMMETRY THAT SHAPES EVERY DECISION HERE: a missed split is safe
# (the montage stays one panel, exactly what happens today), while a
# hallucinated split feeds the duplication detector crops that share
# texture because they were CUT FROM THE SAME IMAGE -- manufactured
# evidence. So every ambiguity resolves to "do not split", and a completed
# split must still pass a FigSplit-style self-check (sub-panels must cover
# most of the parent and number no more than a credible figure grid) or the
# whole segmentation is discarded and says so via `segmentation_uncertain`.
#
# Crops carry the `crop_segment` acquisition tag, deliberately OUTSIDE
# `ORIGINAL_BYTES`, and an EMPTY `content_sha256`: a crop has no stream
# identity, so the byte-identity match tiers must never see one. Perceptual
# evidence (phash/entropy) is computed per crop; everything stronger stays
# with the parent stream.
# ===========================================================================


CROP_SEGMENT = "crop_segment"


def _segmentation_methodology(panel_detector: str) -> str:
    if panel_detector == LEARNED:
        return "; montage segmentation and panel typing by the learned ONNX detector"
    return "; montage segmentation on gutters"


def _learned_refusal(segment_montages: bool, panel_detector: str,
                     panel_detector_onnx, what: str) -> dict[str, Any] | None:
    """The refusal for a learned-mode request this machine cannot honour, or
    None when the harvest may proceed. Unknown mode strings refuse too: a
    typo must not silently select the gutters."""
    if not segment_montages or panel_detector == GUTTER:
        return None
    if panel_detector != LEARNED:
        out = unavailable_result(what)
        out["error"] = (f"panel_detector={panel_detector!r} is not one of "
                        f"{PANEL_DETECTORS}; {what} was NOT examined.")
        return out
    from .panel_detector import panel_detector_status
    st = panel_detector_status(panel_detector_onnx)
    if st["available"]:
        return None
    out = unavailable_result(what)
    out["error"] = (
        f"The learned panel detector was requested (--panel-detector learned) "
        f"but is unavailable on this machine: {st['reason']}. {what} was NOT "
        "examined -- this is a property of this installation, NOT of the "
        "paper, and the run refuses rather than silently splitting on gutters "
        f"under the same flags. Install: {st['install']}")
    out["engine_status"]["engines"] = [
        e for e in out["engine_status"]["engines"] if e["engine"] != "panel_detector"
    ] + [st]
    out["engine_status"]["learned_panel_detector_available"] = False
    return out


def _segment_one(panel: Panel, gray: np.ndarray | None, panel_detector: str,
                 panel_detector_onnx, warnings: list[str], *,
                 what: str = "montage") -> list[dict[str, Any]]:
    """Run ONE segmentation pass on one eligible panel; crop records or [].

    The body every harvest used to duplicate. The splitter result is
    computed HERE, not left inside `segment_panel`, because a tripped
    self-check yields no crop records at all -- so this is the only place
    the failure can still be told. It used to vanish: the montage silently
    stayed one panel and read as "one panel, checked".

    `gray` is None for a panel below the montage-size gate. The gutter
    splitter then does nothing; the learned detector still TYPES the panel
    from its PNG (no split is attempted without a gray to cut crops from).
    In learned mode the parent records `detection` (compact), `segmenter`,
    and `panel_type` / `panel_type_confidence` (a whole-panel detection, or
    the majority class of an unsplit figure's detections). A figure the
    detector saw >= 2 boxes in but did not split falls back to the gutter
    splitter (`detection["fallback"]` says so; crops are `segmenter="gutter"`).
    """
    if panel_detector == LEARNED:
        from .panel_detector import detect_panels_png
        if not panel.image_path:
            return []
        seg = detect_panels_png(panel.image_path, panel_detector_onnx)
        panel.segmenter = LEARNED
        panel.detection = {
            "model_id": seg.get("model_id"),
            "execution": seg.get("execution"), "compute": seg.get("compute"),
            "operator_placement": seg.get("operator_placement"),
            "providers": seg.get("providers"),
            "weights_sha256": seg.get("weights_sha256"),
            "n_detections": len(seg.get("detections") or []),
            "classes": [d["class"] for d in (seg.get("detections") or [])],
            "n_overlapping_pairs": seg.get("n_overlapping_pairs"),
            "reason": seg["reason"],
        }
        if len(seg["boxes"]) < 2 and seg.get("classes"):
            panel.panel_type = seg["classes"][0]
            panel.panel_type_confidence = seg["confidences"][0]
        elif (panel.panel_type is None
              and (seg["segmentation_uncertain"] or gray is None
                   or len(seg["boxes"]) < 2)):
            # The figure stays ONE panel although the detector saw several
            # boxes in it (a refused split, a figure below the montage gate,
            # boxes too small to keep). It used to stay untyped, and MEASURED
            # on the Masliah subset (2026-09-12) 28 of the 100 panels in
            # low-texture keypoint groups were exactly these -- whole chart
            # figures the routing could not recognise as charts because the
            # class the detector had already paid for was thrown away. The
            # majority class of the detections is attached, and the record
            # says it is a majority, not a whole-panel detection.
            majority = _majority_class(seg.get("detections") or [])
            if majority is not None:
                panel.panel_type, panel.panel_type_confidence = majority
                panel.detection["type_source"] = "majority_of_detections"
        if seg.get("unavailable"):
            # Callers refuse before the loop; this is the belt for a model
            # that vanished mid-harvest. Said, per panel, never swallowed.
            message = (f"{panel.panel_id}: learned detector unavailable "
                       f"({seg['reason']}); panel-level coverage of this "
                       f"{what} is unknown")
            panel.warnings.append(message)
            warnings.append(message)
            return []
        if gray is None:
            return []                      # typed, below the montage gate
        n_dets = len(seg.get("detections") or [])
        if n_dets >= 2 and (seg["segmentation_uncertain"] or len(seg["boxes"]) < 2):
            # The detector SAW a compound figure (>= 2 boxes) but delivered
            # no split: every box under the 100-px gate on a small render, a
            # refused split, or one big box among small ones. MEASURED on
            # the Masliah subset (2026-09-12, `docs/datasets/rsiid.md`): a
            # 778x327 PMC render with 34 detections (blot strips 148x12,
            # micrographs 40x40) stayed one panel, and a rendered figure
            # that is not split is withheld from every tier by provenance --
            # the gutter splitter cut it into strips and compared them. So
            # the gutters cut it here instead, saying so on the parent; the
            # crops carry `segmenter="gutter"` and no type, the parent keeps
            # its majority class. The gutter's own self-checks still apply.
            fallback = segment_gray(gray)
            panel.detection["fallback"] = {
                "segmenter": GUTTER,
                "why": seg["reason"],
                "outcome": (f"split into {len(fallback['boxes'])} sub-panels"
                            if len(fallback["boxes"]) >= 2
                            and not fallback["segmentation_uncertain"]
                            else f"refused: {fallback['reason']}"),
            }
            if len(fallback["boxes"]) >= 2 and not fallback["segmentation_uncertain"]:
                panel.warnings.append(
                    f"{panel.panel_id}: the learned detector saw {n_dets} "
                    f"boxes but returned no split ({seg['reason']}); cut by "
                    f"the gutter splitter into {len(fallback['boxes'])} "
                    "sub-panels instead")
                recs = segment_panel(panel.as_dict(), gray, seg=fallback)
                _type_fallback_crops(recs, seg.get("detections") or [])
                return recs
            message = (f"{panel.panel_id}: the learned detector saw {n_dets} "
                       f"boxes but returned no split ({seg['reason']}), and "
                       f"the gutter fallback refused too ({fallback['reason']}); "
                       f"panel-level coverage of this {what} is unknown")
            panel.warnings.append(message)
            warnings.append(message)
            return []
    else:
        if gray is None:
            return []
        # The PARENT record is left byte-identical in gutter mode (pinned by
        # `test_flag_off_is_inert`): only the crops say who cut them.
        seg = segment_gray(gray)
    if seg["segmentation_uncertain"]:
        message = (f"{panel.panel_id}: segmentation self-check failed "
                   f"({seg['reason']}); panel-level coverage of this {what} "
                   "is unknown")
        panel.warnings.append(message)
        warnings.append(message)
        return []
    return segment_panel(panel.as_dict(), gray, seg=seg)

#: Detector classes that are charts: a panel of this class has no blot or
#: micrograph to duplicate, and what two of them share is a legend or a
#: plot template. Read by `image_analysis` (the low-texture routing gate).
CHART_PANEL_TYPES = frozenset({"Graphs"})


def _type_fallback_crops(records: list[dict[str, Any]],
                         detections: list[dict[str, Any]]) -> None:
    """Type each gutter-fallback crop from the detector boxes inside it.

    The gutter splitter knows no classes, so its crops used to enter the
    keypoint tier untyped and the chart gate could not see them. MEASURED
    on the Masliah subset (sweep `2026-09-12_G_defaults_gate_fallback`):
    the fallback re-admitted whole chart columns and the transformed tier
    tripped the format alarm (65 groups, 20.9%). A crop is a chart ONLY when
    every detection inside it is one -- a strip holding one blot beside a
    chart is typed by the blot, because that blot can be the duplication
    (`10.1186--s40478-016-0409-1` Fig. 2). A crop with no detection inside
    stays untyped. Membership is by box centre.
    """
    for rec in records:
        box = rec.get("crop_box")
        if not box:
            continue
        r0, c0, r1, c1 = box
        inside = []
        for d in detections:
            b = d.get("box")
            if not b or not d.get("class"):
                continue
            rc, cc = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            if r0 <= rc < r1 and c0 <= cc < c1:
                inside.append(d)
        if not inside:
            continue
        non_chart = [d for d in inside if d["class"] not in CHART_PANEL_TYPES]
        majority = _majority_class(non_chart or inside)
        if majority is not None:
            rec["panel_type"], rec["panel_type_confidence"] = majority
            rec["panel_type_source"] = "detections_inside_crop"


def _majority_class(detections: list[dict[str, Any]]) -> tuple[str, float] | None:
    """(class, mean confidence) of the most frequent detected class, or None.

    Ties break on total confidence, so two Graphs at 0.4 do not outvote two
    Blots at 0.9. Detections without a class are ignored.
    """
    count: dict[str, int] = {}
    conf: dict[str, float] = {}
    for d in detections:
        cls = d.get("class")
        if not cls:
            continue
        count[cls] = count.get(cls, 0) + 1
        conf[cls] = conf.get(cls, 0.0) + float(d.get("confidence") or 0.0)
    if not count:
        return None
    best = max(count, key=lambda c: (count[c], conf[c]))
    return best, round(conf[best] / count[best], 4)


#: A gutter is >= this many consecutive low-ink rows/cols. Thinner runs are
#: line spacing inside a plot, not layout.
_SEG_GUTTER_MIN_RUN = 12
#: A row/col is "low ink" when under this fraction of its pixels differ from
#: the background shade.
_SEG_GUTTER_INK_MAX = 0.01
#: A pixel is ink when it differs from the border/background shade by more
#: than this many of 255 levels -- far past compression ripple on a flat
#: gutter, far short of any real content against its own background.
_SEG_INK_DELTA = 24
#: Keep a sub-panel only if both sides are >= this many px...
_SEG_MIN_PANEL_SIDE = 100
#: ...and at least this fraction of it is ink (a kept crop must contain
#: something; empty corners of a sparse montage are not panels).
_SEG_MIN_PANEL_INK = 0.05
#: Recursion depth 2 = split rows then columns (or the reverse): any real
#: figure grid. Deeper recursion is how a texture gets shredded.
_SEG_MAX_DEPTH = 2
#: FigSplit-style self-check: kept sub-panels covering less than this
#: fraction of the parent, or numbering more than `_SEG_MAX_SUBPANELS`
#: (a 4x4 grid), mean the profile was describing texture rather than
#: layout -- the segmentation is discarded, not trusted.
_SEG_MIN_COVERAGE = 0.60
_SEG_MAX_SUBPANELS = 16
#: If the border ring's 10th-90th percentile spread exceeds this many
#: levels, there is no single background shade to define a gutter against
#: (a gradient, or panels flush to the edge) -- profiles are ambiguous and
#: nothing is split.
_SEG_BG_SPREAD_MAX = 32
#: `extract_panels(segment_montages=True)` only attempts panels decoded
#: larger than this on BOTH sides: two 100 px panels, a gutter and margins
#: do not fit in less, and single micrographs in this corpus are smaller.
_SEG_MIN_MONTAGE_SIDE = 400
#: ... except that a montage can be ONE ROW: `10.1038--nn.3070` Figure 5a
#: is 6 x 2 micrographs in 1420 x 371 px and Figure 4c is 1 x 4 in
#: 994 x 179, both under the square gate and both never split (2026-09-14;
#: two of the reuses PubPeer documents sit between their sub-panels). A
#: panel is attempted when its LONG side clears the gate and its short
#: side clears this: one 100-px row of panels with margins.
_SEG_MIN_MONTAGE_SHORT_SIDE = 150


def _montage_sized(w: int, h: int) -> bool:
    return (max(w, h) > _SEG_MIN_MONTAGE_SIDE
            and min(w, h) > _SEG_MIN_MONTAGE_SHORT_SIDE)


def _border_shade(gray: np.ndarray) -> tuple[float, float]:
    """(background shade, spread) from the image's 3-px border ring.

    The MARGIN defines the background: gutters of a montage continue the
    shade its outer margin shows, whether that is paper-white or dark-field
    black. The spread (p90 - p10 of ring pixels) says whether one shade
    exists at all.
    """
    ring = np.concatenate([
        gray[:3, :].ravel(), gray[-3:, :].ravel(),
        gray[:, :3].ravel(), gray[:, -3:].ravel(),
    ])
    return (float(np.median(ring)),
            float(np.percentile(ring, 90) - np.percentile(ring, 10)))


def _low_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal [start, end) runs of True in a 1-D boolean array."""
    runs: list[tuple[int, int]] = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _split_spans(low: np.ndarray) -> list[tuple[int, int]]:
    """Content spans after cutting at interior gutters; [] means no split.

    Runs touching either end are MARGINS (any length) and only shrink the
    content; an interior run must reach `_SEG_GUTTER_MIN_RUN` to count as a
    gutter. Shorter interior runs stay part of the content -- resolving
    ambiguity toward not splitting.
    """
    n = len(low)
    start, end = 0, n
    gutters: list[tuple[int, int]] = []
    for a, b in _low_runs(low):
        if a == 0:
            start = b
        elif b == n:
            end = a
        elif b - a >= _SEG_GUTTER_MIN_RUN:
            gutters.append((a, b))
    if start >= end or not gutters:
        return []
    spans: list[tuple[int, int]] = []
    pos = start
    for a, b in gutters:
        if a > pos:
            spans.append((pos, a))
        pos = b
    if pos < end:
        spans.append((pos, end))
    return spans if len(spans) >= 2 else []


def _segment_region(ink: np.ndarray, box: tuple[int, int, int, int],
                    depth: int) -> list[tuple[int, int, int, int]]:
    """Recursive projection split of one region; rows first, then columns."""
    r0, c0, r1, c1 = box
    if depth >= _SEG_MAX_DEPTH:
        return [box]
    sub = ink[r0:r1, c0:c1]
    spans = _split_spans(sub.mean(axis=1) < _SEG_GUTTER_INK_MAX)
    if spans:
        out: list[tuple[int, int, int, int]] = []
        for a, b in spans:
            out.extend(_segment_region(ink, (r0 + a, c0, r0 + b, c1),
                                       depth + 1))
        return out
    spans = _split_spans(sub.mean(axis=0) < _SEG_GUTTER_INK_MAX)
    if spans:
        out = []
        for a, b in spans:
            out.extend(_segment_region(ink, (r0, c0 + a, r1, c0 + b),
                                       depth + 1))
        return out
    return [box]


#: A row/column is a gutter when at least this share of it is background.
#: Not 100%: a caption glyph or an arrow tip poking into the gutter must not
#: abolish it.
_SEG_GUTTER_PURITY = 0.97

#: Band widths may differ by at most this fraction of the largest before the
#: grid stops being a grid. THIS is the guard that keeps the fallback honest:
#: a figure's panels are near-equal by construction, while texture stripes are
#: not, so regularity -- not the presence of white lines -- is what licenses a
#: split when the background test could not run.
_SEG_BAND_REGULARITY = 0.25


def _gutter_bands(mask: np.ndarray) -> list[tuple[int, int]]:
    """Runs of non-gutter along one axis, each long enough to be a panel."""
    bands, start = [], None
    for i, is_gutter in enumerate(mask):
        if not is_gutter and start is None:
            start = i
        elif is_gutter and start is not None:
            if i - start >= _SEG_MIN_PANEL_SIDE:
                bands.append((start, i))
            start = None
    if start is not None and len(mask) - start >= _SEG_MIN_PANEL_SIDE:
        bands.append((start, len(mask)))
    return bands


def _regular(bands: list[tuple[int, int]]) -> bool:
    """Are these bands equal enough to be a figure's panel row/column?"""
    if len(bands) < 2:
        return True                      # one band cannot be irregular
    sizes = [b - a for a, b in bands]
    return (max(sizes) - min(sizes)) / max(sizes) <= _SEG_BAND_REGULARITY


def _gutter_grid(gray: np.ndarray) -> list[tuple[int, int, int, int]] | None:
    """Split on white gutters alone, for montages with no single background.

    `_border_shade` samples the image's border ring, so a figure carrying a
    coloured banner or coloured panel labels around its edge reports a
    background spread far too wide to threshold against, and the whole
    montage stays one panel. MEASURED on `10.1007--s12035-017-0742-9`: a
    six-panel figure whose sub-panels hide three duplications between them
    refused to split with `border shade spans 68 levels`.

    The gutters themselves are unambiguous in exactly that case -- the panels
    are separated by pure white -- so this asks a narrower question that does
    not need a background estimate: which whole rows and columns are
    background, and do the bands between them form a REGULAR grid? Returns
    None whenever the answer is not clearly yes, preserving the module's
    standing bias that a missed split is safe and an invented one is not.
    """
    h, w = gray.shape
    light = int(np.percentile(gray, 99)) - 20
    thresh = max(200, min(245, light))
    pale = gray >= thresh
    rows = _gutter_bands(pale.mean(axis=1) >= _SEG_GUTTER_PURITY)
    if not rows:
        return None
    # Columns are measured INSIDE the row bands, never over the whole image.
    # A banner or a footer spans the full width, so every column contains its
    # dark pixels and no column can reach the purity threshold -- the grid
    # then collapses to its rows and a 2x3 figure reads as 2 panels. The
    # header is exactly the thing that broke background estimation in the
    # first place, so it must not be allowed to break the fallback too.
    body = np.vstack([pale[r0:r1] for r0, r1 in rows])
    cols = _gutter_bands(body.mean(axis=0) >= _SEG_GUTTER_PURITY)
    if not cols or len(rows) * len(cols) < 2:
        return None
    if len(rows) * len(cols) > _SEG_MAX_SUBPANELS:
        return None
    if not (_regular(rows) and _regular(cols)):
        return None
    boxes = [(r0, c0, r1, c1) for r0, r1 in rows for c0, c1 in cols]
    coverage = sum((r1 - r0) * (c1 - c0)
                   for r0, c0, r1, c1 in boxes) / float(h * w)
    return boxes if coverage >= _SEG_MIN_COVERAGE else None


def segment_gray(gray: np.ndarray) -> dict[str, Any]:
    """Split one grayscale image into sub-panel boxes, or refuse to.

    Returns `{"boxes": [(r0, c0, r1, c1), ...], "segmentation_uncertain":
    bool, "reason": str}` in PIXEL coordinates of `gray`. Three outcomes:

      * a confident split: >= 2 boxes, `segmentation_uncertain` False;
      * a confident NON-split (no gutters, ambiguous background, image too
        small): the single unsplit box, `segmentation_uncertain` False --
        "this is one panel" is a result, not a failure;
      * a FAILED split (self-check tripped): the single unsplit box with
        `segmentation_uncertain` True and the reason -- the profile found
        structure it could not turn into a credible panel grid, so
        downstream must treat panel-level coverage of this image as
        unknown, not as "one panel, checked".
    """
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.size == 0:
        return {"boxes": [], "segmentation_uncertain": True,
                "reason": "input is not a non-empty 2-D grayscale array; "
                          "nothing was segmented"}
    h, w = int(gray.shape[0]), int(gray.shape[1])
    whole = [(0, 0, h, w)]
    min_extent = 2 * _SEG_MIN_PANEL_SIDE + _SEG_GUTTER_MIN_RUN
    if h < min_extent and w < min_extent:
        return {"boxes": whole, "segmentation_uncertain": False,
                "reason": f"smaller than {min_extent} px on both axes -- too "
                          "small to hold two panels and a gutter"}
    bg, spread = _border_shade(gray)
    if spread > _SEG_BG_SPREAD_MAX:
        grid = _gutter_grid(gray)
        if grid is not None:
            return {"boxes": grid, "segmentation_uncertain": False,
                    "reason": (f"border shade spans {spread:.0f} levels, so "
                               "no background could be estimated, but the "
                               f"white gutters alone give a regular "
                               f"{len(grid)}-panel grid")}
        return {"boxes": whole, "segmentation_uncertain": False,
                "reason": (f"border shade spans {spread:.0f} levels -- no "
                           "single background to define a gutter against, "
                           "and the gutters alone do not form a regular "
                           "grid; NOT split (a missed split is safe, an "
                           "invented one is not)")}
    ink = np.abs(gray.astype(np.int16) - int(round(bg))) > _SEG_INK_DELTA
    leaves = _segment_region(ink, (0, 0, h, w), 0)
    if len(leaves) == 1:
        return {"boxes": whole, "segmentation_uncertain": False,
                "reason": "no gutters found; one panel"}
    kept = [
        (r0, c0, r1, c1) for r0, c0, r1, c1 in leaves
        if (r1 - r0 >= _SEG_MIN_PANEL_SIDE and c1 - c0 >= _SEG_MIN_PANEL_SIDE
            and float(ink[r0:r1, c0:c1].mean()) >= _SEG_MIN_PANEL_INK)
    ]
    if len(kept) < 2:
        return {"boxes": whole, "segmentation_uncertain": False,
                "reason": "split collapsed to fewer than 2 keepable "
                          "sub-panels; one panel"}
    if len(kept) > _SEG_MAX_SUBPANELS:
        return {"boxes": whole, "segmentation_uncertain": True,
                "reason": (f"{len(kept)} sub-panels exceeds any credible "
                           f"figure grid ({_SEG_MAX_SUBPANELS}); the profile "
                           "is describing texture, not layout -- returned "
                           "UNSPLIT, panel-level coverage of this image is "
                           "unknown")}
    coverage = sum((r1 - r0) * (c1 - c0) for r0, c0, r1, c1 in kept) / (h * w)
    if coverage < _SEG_MIN_COVERAGE:
        return {"boxes": whole, "segmentation_uncertain": True,
                "reason": (f"kept sub-panels cover {coverage:.0%} of the "
                           f"parent (< {_SEG_MIN_COVERAGE:.0%}); a split that "
                           "discards most of its input is not trusted -- "
                           "returned UNSPLIT, panel-level coverage of this "
                           "image is unknown")}
    return {"boxes": kept, "segmentation_uncertain": False,
            "reason": f"split into {len(kept)} sub-panels"}


def segment_panel(panel: dict, gray: np.ndarray,
                  seg: dict | None = None) -> list[dict[str, Any]]:
    """Crop records for one harvested panel's sub-panels; [] if unsplittable.

    Each record matches `Panel.as_dict()` plus `parent_panel_id` and
    `crop_box` ([r0, c0, r1, c1] in the parent's pixel space -- pixels are
    re-croppable from the parent's saved PNG, so no crop PNG is written).
    `content_sha256` is EMPTY and `acquisition` is `crop_segment`: a crop
    has no stream identity, and the byte-identity tiers must never see one.
    The parent's placements are carried with a note saying they place the
    PARENT stream, not the crop. A `segmentation_uncertain` result yields no
    records at all (the parent stands unsplit); if a flagged-but-accepted
    split ever exists, the flag propagates into each record's warnings.
    `seg` may carry an already-computed `segment_gray` result (the caller that
    needs to REPORT a tripped self-check has to compute it anyway).
    """
    if seg is None:
        seg = segment_gray(gray)
    if len(seg["boxes"]) < 2:
        return []
    parent_id = str(panel.get("panel_id", ""))
    segmenter = str(seg.get("segmenter") or GUTTER)
    classes = list(seg.get("classes") or [])
    confidences = list(seg.get("confidences") or [])
    typed = len(classes) == len(seg["boxes"]) and len(confidences) == len(classes)
    records: list[dict[str, Any]] = []
    for i, (r0, c0, r1, c1) in enumerate(seg["boxes"], start=1):
        crop = gray[r0:r1, c0:c1]
        rec = Panel(
            paper_id=str(panel.get("paper_id", "")),
            panel_id=f"{parent_id}-seg{i}",
            source=str(panel.get("source", "")),
            acquisition=CROP_SEGMENT,
            width=int(c1 - c0),
            height=int(r1 - r0),
            content_sha256="",
            phash=phash64(crop),
            entropy_bits=round(shannon_entropy_bits(crop), 3),
            segmenter=segmenter,
            panel_type=classes[i - 1] if typed else None,
            panel_type_confidence=confidences[i - 1] if typed else None,
        )
        rec.warnings.append(
            f"cropped from a compound figure by the {segmenter} splitter: "
            "perceptual evidence only -- no stream bytes, no xref; "
            "byte-identity tiers must never see this record")
        if seg["segmentation_uncertain"]:
            rec.warnings.append(f"segmentation_uncertain: {seg['reason']}")
        for pl in panel.get("placements") or []:
            carried = dict(pl)
            carried["note"] = (
                f"placement of the PARENT stream {parent_id}; this crop "
                "occupies only its crop_box region")
            carried["label_basis"] = (LABEL_BASIS_INHERITED
                                      if carried.get("figure_label") else None)
            rec.placements.append(carried)
        d = rec.as_dict()
        d["parent_panel_id"] = parent_id
        d["crop_box"] = [int(r0), int(c0), int(r1), int(c1)]
        records.append(d)
    return records

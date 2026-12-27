"""The figure source ledger: every rendition of every figure, measured and
linked to the PDF stream by pixels.

WHY
---
Dan, 2026-09-14: "we want original images when available and highest
resolution versions". Measured the same day on the Dickendesher corpus, Fig 1
width in pixels:

    Cell 2015 (Elsevier)      PDF stream 1743 | PMC 800 | publisher _lrg 2905
    Nat Neurosci 2012         PDF stream 1742 | PMC 669 | Nature full/    946
    Development 2016          PDF stream 1067 | PMC 800 | Silverchair    1004

No single source wins, so "prefer the publisher image" is not a rule that
can be written down -- it has to be MEASURED per figure. That is what this
ledger is: for each figure key of a paper, every rendition on disk (the
embedded PDF stream(s), `pmc_figures/`, `publisher_figures/`, fetchpdf's
`<stem>_figures/`, supplement copies) with its decoded pixel size, hashes and
provenance, and a pixel-level LINK from each rendition to a PDF stream.

THE LINK IS THE POINT. Figure numbers are not paper-global: an accepted
manuscript on PMC and the version of record can renumber the same picture,
and `image_analysis.py` refuses to compare renders to the PDF for exactly
that reason (`alternate_source_ignored`). A rendition therefore never joins a
figure by its label alone. It is matched to the PDF streams with the same
keypoint machinery the transformed tier uses, and the link is one of:

    verified_keypoint   RANSAC match through every gate to a stream whose
                        figure label agrees (or is unknown)
    contradicted        its best match is a stream carrying a DIFFERENT
                        figure label -- the renumbering case, refused by name
    phash_only          no keypoint engine on this machine; perceptual hash
                        within 10 bits of a stream
    unverified          nothing matched

`best_pixels` for a figure is the largest `verified_keypoint`, whole-frame
rendition. A `contradicted` rendition is never chosen, whatever its size,
and the PDF stream itself is always a candidate (it is trivially linked).

WHAT THIS IS NOT. Identity stays with the PDF stream: uids, `content_sha256`,
placements and the byte-identity tiers never take anything from here (Dan's
decision, 2026-09-14). Since `hires_pixels` reads this ledger in the perceptual
and keypoint tiers, this module is part of `retain.FINGERPRINT_FILES`; it also
stamps its own `code_sha` and the hashes of what it was built from, and a
reader refuses a ledger whose inputs moved.

Absence is a named state throughout. "No PMC rendition" and "PMC was never
asked" are different facts and are recorded as different strings.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCHEMA_VERSION = "1.0"
LEDGER_NAME = "figure_sources.json"
PANELS_DIR = "panels"
PANEL_INDEX = "panel_index.json"

#: Perceptual-hash distance that counts as "the same picture" when no
#: keypoint engine is available. 10 of 64 bits: `image_analysis` uses <= 10
#: for its near-duplicate tier on whole panels.
PHASH_LINK_MAX = 10
#: Prefilter before the keypoint match: a rendition is matched against the
#: streams within this many bits first, then against the rest only if
#: nothing linked. 20 is loose on purpose -- a downscale or a re-encode moves
#: a pHash by a few bits, a different picture by ~32.
PHASH_PREFILTER_MAX = 20
#: A rendition is `whole_frame` when the matched extent covers at least this
#: share of BOTH frames. Below it the rendition shows a sub-region (or the
#: stream does), and Phase 2 must not substitute its pixels whole.
WHOLE_FRAME_MIN_FRAC = 0.80
#: Largest side, in px, a rendition is downscaled to before keypoints are
#: detected. The publisher copies run to 7,500 px; SIFT on that is slow and
#: adds nothing to a "same picture?" verdict.
MATCH_MAX_SIDE = 1600

#: A rendition's best match must cover at least this share of the rendition
#: before a DISAGREEING figure label counts as a contradiction. Measured
#: 2026-09-14 on `10.1016/s0002-9440(10)65186-3`: Figures 3 and 4 matched
#: Figure 1's stream with 61-69 inliers over 5-12% of the frame -- a shared
#: element, not the same figure -- and were wrongly called contradicted.
CONTRADICTION_MIN_FRAC = 0.5
#: Page-render link targets are rasterised at this resolution. They exist
#: for the figures the harvest holds no usable stream for -- 1-bit CCITT
#: stencils (JBC/AJP 1998-2003), figures assembled from dozens of tiny
#: streams, vector figures -- and are TARGETS only, never candidates for
#: `best_pixels`.
PAGE_RENDER_DPI = 150
PAGE_RENDER_DIR = "ledger_renders"
#: Extra downscales of the rendition tried when the first match fails and the
#: rendition is far larger than the target: SIFT's scale gate in
#: `_match_once` is 0.2-5.0, and a 1,800-px render against a 200-px
#: sub-panel stream is outside it at scale 1.
MATCH_SCALES = (1.0, 0.5, 0.25)

SOURCE_PDF_STREAM = "pdf_stream"
SOURCE_PAGE_RENDER = "page_render"
SOURCE_PMC = "pmc_figures"
SOURCE_PUBLISHER = "publisher_figures"
SOURCE_FETCHPDF_FIGURES = "fetchpdf_figures"
SOURCE_SUPPLEMENT = "supplement_media"

LINK_VERIFIED = "verified_keypoint"
LINK_CONTRADICTED = "contradicted"
LINK_PHASH = "phash_only"
LINK_UNVERIFIED = "unverified"
LINK_SELF = "self"


def code_sha() -> str:
    """sha256 of this module's source, stored on every ledger so a reader
    knows whether the numbers were produced by the code now on disk."""
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        return "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Pixels
# ---------------------------------------------------------------------------


def _gray_of(path: Path) -> tuple[Optional[np.ndarray], str]:
    """(grayscale uint8, "") for any raster fitz can open, or (None, why)."""
    try:
        import fitz
    except ImportError:
        return None, "PyMuPDF not installed"
    try:
        pix = fitz.Pixmap(str(path))
        if pix.colorspace is None:
            return None, "stencil mask, no colorspace"
        if pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
            pix = fitz.Pixmap(fitz.csRGB, pix)
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n)
        if pix.n == 1:
            return np.ascontiguousarray(arr[:, :, 0]), ""
        gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1]
                + 0.114 * arr[:, :, 2]).astype(np.uint8)
        return gray, ""
    except Exception as exc:  # noqa: BLE001 -- the reason travels, never raises
        return None, f"{type(exc).__name__}: {exc}"


def _size_of(path: Path) -> tuple[Optional[int], Optional[int], str]:
    """(width, height, "") without decoding the pixels, or (None, None, why)."""
    try:
        import fitz
        pix = fitz.Pixmap(str(path))
        return int(pix.width), int(pix.height), ""
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {exc}"
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.width), int(im.height), ""
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {exc}"


def _shrink(gray: np.ndarray, max_side: int = MATCH_MAX_SIDE) -> tuple[np.ndarray, float]:
    """Area-average a large image down for matching; returns (image, scale)."""
    h, w = gray.shape
    side = max(h, w)
    if side <= max_side:
        return gray, 1.0
    factor = int(np.ceil(side / max_side))
    h2, w2 = (h // factor) * factor, (w // factor) * factor
    small = gray[:h2, :w2].reshape(h2 // factor, factor, w2 // factor, factor)
    return small.mean(axis=(1, 3)).astype(np.uint8), 1.0 / factor


# ---------------------------------------------------------------------------
# Raw-stream proof for embedded PDF images
# ---------------------------------------------------------------------------


def raw_stream_proof(doc, xref: int) -> dict[str, Any]:
    """Is what PyMuPDF hands us the bytes the authors embedded?

    Ported from fetchpdf `retrieval/extract_images.py:_record_for` (not
    imported: this package must stand alone). `passthrough` is the only
    honest originality claim: sha256 of the extracted image equals sha256 of
    the raw xref stream. A PNG whose bytes differ means fitz repacked a
    Flate/CCITT/JBIG2 stream; a CMYK JPEG that differs was re-encoded lossily
    at q95 while `ext` still says "jpeg" -- the trap CHANGELOG 920-922 names
    (`content_sha256` was never proven to be the raw stream).
    """
    out: dict[str, Any] = {"xref": int(xref), "raw_stream_sha256": None,
                           "passthrough": None, "filter": "", "ext": None,
                           "width": None, "height": None, "colorspace_n": None,
                           "notes": []}
    try:
        kind, value = doc.xref_get_key(xref, "Filter")
        if kind not in ("null", "none") and value and value != "null":
            out["filter"] = str(value).strip().strip("/")
    except Exception as exc:  # noqa: BLE001 -- an unreadable /Filter is a note, not ""
        out["notes"].append(f"filter unreadable: {type(exc).__name__}")
    try:
        extracted = doc.extract_image(xref) or {}
        data = extracted.get("image") or b""
        raw = doc.xref_stream_raw(xref) or b""
        sha = hashlib.sha256(data).hexdigest()
        raw_sha = hashlib.sha256(raw).hexdigest()
        out.update(extracted_sha256=sha, raw_stream_sha256=raw_sha,
                   passthrough=bool(data) and sha == raw_sha,
                   ext=extracted.get("ext") or "bin",
                   width=int(extracted.get("width") or 0) or None,
                   height=int(extracted.get("height") or 0) or None,
                   colorspace_n=int(extracted.get("colorspace") or 0) or None)
        if out["ext"] == "png" and not out["passthrough"]:
            out["notes"].append("repacked-to-png")
        if out["ext"] == "jpeg" and out["colorspace_n"] == 4 and not out["passthrough"]:
            out["notes"].append("cmyk-jpeg-reencoded-lossy")
    except Exception as exc:  # noqa: BLE001
        out["notes"].append(f"raw stream unreadable: {type(exc).__name__}")
    return out


# ---------------------------------------------------------------------------
# Renditions from each source. Each reader returns
#   {"status": "ok" | "not_fetched" | "refused:<kind>" | "unreadable",
#    "renditions": [...]}
# so an empty list is never mistaken for a source nobody asked.
# ---------------------------------------------------------------------------


def _figure_key(label: Optional[str]) -> Optional[str]:
    from .figure_context import figure_key
    return figure_key(label)


def _read_json(path: Path) -> tuple[Optional[dict], str]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return None, "not_fetched"
    except ValueError as exc:
        return None, f"unreadable ({type(exc).__name__})"
    return (obj, "ok") if isinstance(obj, dict) else (None, "unreadable (not an object)")


def _resolve_image_path(paper_dir: Path, rec: dict) -> Optional[Path]:
    """A panel index written inside `.analysis_runs/work/...` records an
    absolute `image_path` that may no longer exist; the same PNG also lives
    at `panels/<panel_id>.png` beside the index. One resolver decides
    (`panels.resolve_panel_image`), relative paths included."""
    from .panels import resolve_panel_image
    rel = rec.get("image_relpath")
    if rel:
        found = resolve_panel_image(paper_dir, {**rec, "image_path": rel})
        if found is not None:
            return found
    return resolve_panel_image(paper_dir, rec)


def pdf_stream_renditions(paper_dir: Path, index: dict) -> dict[str, Any]:
    """One rendition per embedded stream in the panel index, with its
    decoded size, hashes, raw-stream proof and the figure labels its
    placements carry. Aliases skipped as `same_visible_occurrence` are
    listed too (they are the same pixels under another xref)."""
    renditions: list[dict] = []
    docs: dict[str, Any] = {}
    for rec in index.get("panels") or []:
        pid = rec.get("panel_id") or ""
        is_visible_crop = (rec.get("acquisition") == "crop_segment"
                           and "-visible" in pid and rec.get("crop_box"))
        if rec.get("acquisition") != "embedded_stream" and not is_visible_crop:
            continue
        doc_name = rec.get("doc") or ""
        pdf = paper_dir / doc_name if doc_name else None
        proof: dict[str, Any] = {}
        if pdf is not None and pdf.is_file() and pid.startswith("xref") and not is_visible_crop:
            try:
                xref = int(pid[4:].split("-")[0])
            except ValueError:
                xref = None
            if xref is not None:
                if doc_name not in docs:
                    try:
                        import fitz
                        docs[doc_name] = fitz.open(str(pdf))
                    except Exception as exc:  # noqa: BLE001
                        docs[doc_name] = f"unreadable: {type(exc).__name__}"
                handle = docs[doc_name]
                if not isinstance(handle, str):
                    proof = raw_stream_proof(handle, xref)
        image_path = _resolve_image_path(paper_dir, rec)
        width = proof.get("width")
        height = proof.get("height")
        if is_visible_crop:
            # The VISIBLE region of a stream the page shows only part of
            # (`visible_crops_only`): its own PNG, its own size. The parent's
            # full frame stays listed but is not what the paper displays.
            r0, c0, r1, c1 = (int(v) for v in rec["crop_box"])
            width, height = max(0, c1 - c0), max(0, r1 - r0)
        if (width is None or height is None) and image_path is not None:
            w, h, _ = _size_of(image_path)
            width, height = width or w, height or h
        labels = sorted({pl.get("figure_label") for pl in (rec.get("placements") or [])
                         if pl.get("figure_label")})
        renditions.append({
            "rendition_id": rec.get("uid"),
            "source": SOURCE_PDF_STREAM,
            "document": doc_name,
            "doc_role": rec.get("doc_role"),
            "panel_id": rec.get("panel_id"),
            "xref": proof.get("xref"),
            "file": str(image_path.relative_to(paper_dir)) if image_path and
            image_path.is_relative_to(paper_dir) else (str(image_path) if image_path else None),
            "width": width, "height": height,
            "content_sha256": rec.get("content_sha256") or None,
            "raw_stream_sha256": proof.get("raw_stream_sha256"),
            "passthrough": proof.get("passthrough"),
            "filter": proof.get("filter", ""),
            "ext": proof.get("ext"),
            "notes": proof.get("notes", []),
            "phash": rec.get("phash"),
            "figure_labels": labels,
            "pages": rec.get("pages") or [],
            "skip_reason": rec.get("skip_reason"),
            "provenance": "visible_crop_of_embedded_stream" if is_visible_crop else "embedded_stream",
            "kind": "visible_crop" if is_visible_crop else "stream",
            "parent_panel_id": rec.get("parent_panel_id"),
            "crop_box": rec.get("crop_box") if is_visible_crop else None,
        })
    close_failures: list[str] = []
    for name, handle in docs.items():
        if not isinstance(handle, str):
            try:
                handle.close()
            except Exception as exc:  # noqa: BLE001 -- the proofs are already taken; say it anyway
                close_failures.append(f"{name}: {type(exc).__name__}")
    unreadable = {k: v for k, v in docs.items() if isinstance(v, str)}
    return {"status": "ok" if not unreadable else f"partial ({', '.join(unreadable)})",
            "renditions": renditions, "n_documents": len(docs),
            **({"close_failures": close_failures} if close_failures else {})}


def _manifest_renditions(paper_dir: Path, subdir: str, source: str,
                         label_key: str = "figure_label") -> dict[str, Any]:
    path = paper_dir / subdir / "manifest.json"
    obj, status = _read_json(path)
    if obj is None:
        return {"status": status, "renditions": [], "manifest": str(path.relative_to(paper_dir))}
    refusal = obj.get("refusal")
    if refusal:
        kind = refusal.get("kind") if isinstance(refusal, dict) else str(refusal)
        return {"status": f"refused:{kind}", "renditions": [],
                "manifest": str(path.relative_to(paper_dir)),
                "manifest_sha256": _sha256_file(path)}
    out: list[dict] = []
    for f in obj.get("figures") or []:
        if not isinstance(f, dict) or not f.get("file"):
            continue
        fpath = paper_dir / subdir / f["file"]
        w, h, why = _size_of(fpath) if fpath.is_file() else (None, None, "missing_file")
        rend = {
            "rendition_id": f"{source}:{f['file']}",
            "source": source,
            "file": f"{subdir}/{f['file']}",
            "width": w, "height": h,
            "declared_width": f.get("pixel_width") or f.get("declared_width"),
            "declared_height": f.get("pixel_height") or f.get("declared_height"),
            "sha256": f.get("sha256"),
            "figure_label": f.get(label_key),
            "raw_label": f.get("raw_label"),
            "caption": f.get("caption"),
            "provenance": f.get("provenance") or f.get("route") or obj.get("source") or source,
            "status": f.get("status"),
            "notes": ([] if not why else [why]),
        }
        if rend["declared_width"] and w and int(rend["declared_width"]) != w:
            rend["notes"].append(
                f"declared {rend['declared_width']}x{rend['declared_height']} "
                f"but decoded {w}x{h}")
        out.append(rend)
    return {"status": "ok", "renditions": out,
            "manifest": str(path.relative_to(paper_dir)),
            "manifest_sha256": _sha256_file(path)}


def pmc_renditions(paper_dir: Path) -> dict[str, Any]:
    return _manifest_renditions(paper_dir, "pmc_figures", SOURCE_PMC)


def publisher_renditions(paper_dir: Path) -> dict[str, Any]:
    return _manifest_renditions(paper_dir, "publisher_figures", SOURCE_PUBLISHER)


def fetchpdf_figure_renditions(paper_dir: Path) -> dict[str, Any]:
    """fetchpdf `--pull-figures` output: `<stem>_figures.json` beside a
    `<stem>_figures/` directory. The first consumer this manifest has ever
    had (`screening.py` stats it for a freshness hash; nothing read it).
    Its `provenance: original` means "unre-encoded PMC file", NOT the
    authors' original -- measured 669-800 px on the Dickendesher corpus --
    which is why the ledger measures rather than trusts."""
    stem = paper_dir.name
    path = paper_dir / f"{stem}_figures.json"
    obj, status = _read_json(path)
    if obj is None:
        return {"status": status, "renditions": [], "manifest": path.name}
    if obj.get("refusal"):
        r = obj["refusal"]
        kind = r.get("kind") if isinstance(r, dict) else str(r)
        return {"status": f"refused:{kind}", "renditions": [], "manifest": path.name,
                "manifest_sha256": _sha256_file(path)}
    out: list[dict] = []
    for f in obj.get("figures") or []:
        if not isinstance(f, dict) or not f.get("file"):
            continue
        fpath = paper_dir / f"{stem}_figures" / f["file"]
        w, h, why = _size_of(fpath) if fpath.is_file() else (None, None, "missing_file")
        out.append({
            "rendition_id": f"{SOURCE_FETCHPDF_FIGURES}:{f['file']}",
            "source": SOURCE_FETCHPDF_FIGURES,
            "file": f"{stem}_figures/{f['file']}",
            "width": w, "height": h,
            "sha256": f.get("sha256"),
            "figure_label": f.get("figure_label"),
            "raw_label": f.get("raw_label"),
            "caption": f.get("caption"),
            # fetchpdf's own vocabulary, kept verbatim and NOT read as a
            # resolution claim: "original" = the PMC S3 object, "render" =
            # the article-page blob.
            "provenance": f"fetchpdf:{f.get('provenance') or obj.get('figures_from') or 'unknown'}",
            "status": f.get("status"),
            "notes": ([] if not why else [why]),
        })
    return {"status": "ok", "renditions": out, "manifest": path.name,
            "manifest_sha256": _sha256_file(path),
            "pmcid": obj.get("pmcid"), "figures_from": obj.get("figures_from")}


def fetchpdf_image_records(paper_dir: Path) -> dict[str, Any]:
    """fetchpdf `--extract-images` records, keyed by xref, for agreement
    with our own raw-stream proof. Read for the check only; the pixels
    they describe are the same streams `pdf_stream_renditions` reads."""
    stem = paper_dir.name
    path = paper_dir / f"{stem}_images.json"
    obj, status = _read_json(path)
    if obj is None:
        return {"status": status, "by_xref": {}, "manifest": path.name}
    by_xref = {}
    for im in obj.get("images") or []:
        if isinstance(im, dict) and im.get("xref") is not None:
            by_xref[int(im["xref"])] = {
                "width": im.get("width"), "height": im.get("height"),
                "passthrough": im.get("passthrough"),
                "raw_stream_sha256": im.get("raw_stream_sha256")}
    return {"status": "ok", "by_xref": by_xref, "manifest": path.name,
            "manifest_sha256": _sha256_file(path)}


def supplement_renditions(paper_dir: Path, index: dict) -> dict[str, Any]:
    out: list[dict] = []
    for rec in index.get("panels") or []:
        if rec.get("acquisition") != "supplement_media":
            continue
        image_path = _resolve_image_path(paper_dir, rec)
        w, h = (None, None)
        if image_path is not None:
            w, h, _ = _size_of(image_path)
        out.append({
            "rendition_id": rec.get("uid"),
            "source": SOURCE_SUPPLEMENT,
            "document": rec.get("doc"),
            "panel_id": rec.get("panel_id"),
            "file": str(image_path.relative_to(paper_dir)) if image_path and
            image_path.is_relative_to(paper_dir) else (str(image_path) if image_path else None),
            "width": w, "height": h,
            "content_sha256": rec.get("content_sha256") or None,
            "phash": rec.get("phash"),
            "figure_labels": rec.get("figure_labels") or [],
            "provenance": "supplement_media",
            "notes": [],
        })
    return {"status": "ok", "renditions": out}


# ---------------------------------------------------------------------------
# Linking a rendition to a PDF stream by pixels
# ---------------------------------------------------------------------------


class _Matcher:
    """Lazily built keypoint engine plus a per-path feature cache."""

    def __init__(self) -> None:
        from .image_analysis import _make_detector
        self.engine = _make_detector()
        self._feats: dict[str, tuple] = {}
        self._gray: dict[str, tuple] = {}

    @property
    def available(self) -> bool:
        return self.engine is not None

    def gray(self, path: Path, scale: float = 1.0) -> tuple[Optional[np.ndarray], float, str]:
        key = (str(path), scale)
        if key not in self._gray:
            base = self._gray.get((str(path), 1.0))
            if base is None:
                g, why = _gray_of(path)
                if g is None:
                    base = (None, 1.0, why)
                else:
                    small, s0 = _shrink(g)
                    base = (small, s0, "")
                self._gray[(str(path), 1.0)] = base
            if scale == 1.0 or base[0] is None:
                self._gray[key] = base
            else:
                f = int(round(1.0 / scale))
                g = base[0]
                h, w = (g.shape[0] // f) * f, (g.shape[1] // f) * f
                if h < 64 or w < 64:
                    self._gray[key] = (None, scale, "too small at this scale")
                else:
                    small = g[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3)).astype(np.uint8)
                    self._gray[key] = (small, base[1] * scale, "")
        return self._gray[key]

    def features(self, path: Path, scale: float = 1.0) -> Optional[tuple]:
        key = (str(path), scale)
        if key not in self._feats:
            g, _, _ = self.gray(path, scale)
            if g is None or self.engine is None:
                self._feats[key] = None
            else:
                _, det, _, _ = self.engine
                kps, des = det.detectAndCompute(g, None)
                pts = np.float32([kp.pt for kp in kps]) if kps else np.empty((0, 2), np.float32)
                self._feats[key] = (pts, des)
        return self._feats[key]

    def match(self, a: Path, b: Path) -> Optional[dict]:
        """Directed a->b through every transformed-tier gate, or None.

        Tried at scale 1, then with `a` downscaled by `MATCH_SCALES` while
        `a` is still at least twice `b`'s size -- the only way a whole-figure
        render can reach a sub-panel stream through the 0.2-5.0 scale gate."""
        if self.engine is None:
            return None
        from .image_analysis import _match_once
        gb, _, _ = self.gray(b)
        fb = self.features(b)
        if fb is None or gb is None:
            return None
        _, _, norm, cv2 = self.engine
        for scale in MATCH_SCALES:
            ga, _, _ = self.gray(a, scale)
            if ga is None:
                continue
            if scale < 1.0 and max(ga.shape) < 2 * max(gb.shape) / 2:
                # No point shrinking `a` below `b`'s own size.
                if max(ga.shape) < max(gb.shape):
                    continue
            fa = self.features(a, scale)
            if fa is None:
                continue
            m = _match_once(fa, fb, (ga.shape[1], ga.shape[0]),
                            (gb.shape[1], gb.shape[0]), norm, cv2, ga, gb)
            if m is not None:
                m["rendition_match_scale"] = scale
                return m
        return None


def _phash_of(matcher: _Matcher, path: Path) -> tuple[Optional[str], str]:
    """(hash, "") or (None, why): a hash that could not be taken is named, so
    "no pHash link" is never mistaken for "pHash disagreed"."""
    from .panels import phash64
    g, _, why = matcher.gray(path)
    if g is None:
        return None, why or "pixels unavailable"
    try:
        return phash64(g), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"phash failed: {type(exc).__name__}"


def _loose(key: Optional[str]) -> Optional[str]:
    """`Figure S3` and `Figure 3` compare equal HERE and only here.

    Until 2026-09-14 the PDF caption parser and `figure_key` reduced
    `Supplementary Figure 3` to `Figure 3` (the prefix was consumed), while a
    publisher manifest said `Figure S3` for the same picture. All three
    normalisers now emit `Figure S3` (`extraction.figures.SUPPLEMENTARY_PREFIX`),
    but every panel index harvested before that fingerprint bump still
    carries the old spelling, so this tolerance stays: two spellings of one
    number are not a renumbering, and a whole-frame match across them is a
    verified link, not a contradiction. A genuine S3-vs-3 swap is the price.
    """
    if not key:
        return key
    parts = key.rsplit(" ", 1)
    if len(parts) == 2 and parts[1][:1] in ("S", "s") and parts[1][1:2].isdigit():
        return f"{parts[0]} {parts[1][1:]}"
    return key


def link_to_stream(rendition: dict, streams: list[dict], paper_dir: Path,
                   matcher: _Matcher) -> dict[str, Any]:
    """The pixel link from one non-PDF rendition to the PDF streams.

    Order: streams sharing the rendition's figure label first (cheap and
    usually right), then the pHash prefilter, then everything. The FIRST
    stream that passes the keypoint gates decides; if that stream's label
    disagrees with the rendition's, the link is `contradicted`, which is the
    accepted-manuscript renumbering case and is refused by name.
    """
    out: dict[str, Any] = {"link": LINK_UNVERIFIED, "stream": None,
                           "framing": None, "n_inliers": None,
                           "matched_frac_rendition": None, "matched_frac_stream": None,
                           "scale": None, "phash_distance": None, "detail": ""}
    rel = rendition.get("file")
    if not rel:
        out["detail"] = "no file on disk"
        return out
    rpath = paper_dir / rel if not Path(rel).is_absolute() else Path(rel)
    if not rpath.is_file():
        out["detail"] = "file missing"
        return out
    label = _figure_key(rendition.get("figure_label"))
    from .panels import hamming64
    rphash, phash_why = _phash_of(matcher, rpath)
    if phash_why:
        out["phash_note"] = phash_why
    candidates: list[tuple[int, dict]] = []
    for s in streams:
        spath = paper_dir / s["file"] if s.get("file") and not Path(s["file"]).is_absolute() \
            else (Path(s["file"]) if s.get("file") else None)
        if spath is None or not spath.is_file():
            continue
        dist = 99
        if rphash and s.get("phash"):
            try:
                dist = hamming64(rphash, s["phash"])
            except ValueError:
                dist = 99
        same_label = bool(label) and label in {_figure_key(x) for x in s.get("figure_labels") or []}
        rank = (0 if same_label else 1, 0 if dist <= PHASH_PREFILTER_MAX else 1, dist)
        candidates.append((rank, {**s, "_path": spath, "_dist": dist, "_same_label": same_label}))
    candidates.sort(key=lambda t: t[0])
    best_phash = min((c["_dist"] for _, c in candidates), default=None)
    out["phash_distance"] = None if best_phash is None or best_phash == 99 else best_phash
    if not matcher.available:
        # No engine: the perceptual hash is all we have, and it is not a
        # keypoint verdict, so it is named as such.
        for _, c in candidates:
            if c["_dist"] <= PHASH_LINK_MAX:
                out.update(link=LINK_PHASH, stream=c["rendition_id"],
                           detail="no keypoint engine on this machine")
                return out
        out["detail"] = "no keypoint engine on this machine; pHash beyond the link distance"
        return out
    for _, c in candidates:
        m = matcher.match(rpath, c["_path"])
        if m is None:
            continue
        fa = m.get("matched_frac_a")
        fb = m.get("matched_frac")
        framing = ("whole_frame" if fa is not None and fb is not None
                   and fa >= WHOLE_FRAME_MIN_FRAC and fb >= WHOLE_FRAME_MIN_FRAC
                   else "sub_region")
        s_labels = {_figure_key(x) for x in c.get("figure_labels") or []} - {None}
        disagrees = (bool(label) and bool(s_labels) and label not in s_labels
                     and _loose(label) not in {_loose(x) for x in s_labels})
        if disagrees and (fa is None or fa < CONTRADICTION_MIN_FRAC):
            # A shared element (scale bar, lettering, a re-used panel) is a
            # sub-region match to another figure; it neither verifies nor
            # contradicts this rendition. Keep looking.
            out["detail"] = (f"sub-region match ({fa:.0%} of the rendition) to "
                             f"{sorted(s_labels)}; not a whole-figure link")
            continue
        contradicted = disagrees
        scale = None
        scale_note = ""
        try:
            aff = np.array(m["affine"], dtype=float)
            scale = float(np.hypot(aff[0, 0], aff[1, 0]))
        except Exception as exc:  # noqa: BLE001 -- the link stands; the scale is unknown, and says so
            scale_note = f"scale unreadable from affine: {type(exc).__name__}"
        out.update(link=LINK_CONTRADICTED if contradicted else LINK_VERIFIED,
                   stream=c["rendition_id"], framing=framing,
                   n_inliers=m.get("n_inliers"),
                   matched_frac_rendition=fa, matched_frac_stream=fb,
                   scale=None if scale is None else round(scale, 4),
                   **({"scale_note": scale_note} if scale_note else {}),
                   match_scale=m.get("rendition_match_scale"),
                   detail=("best match carries figure label(s) "
                           f"{sorted(s_labels)} but this rendition is labelled {label!r}"
                           if contradicted else ""))
        return out
    if not out["detail"]:
        out["detail"] = "no stream passed the keypoint gates"
    return out


def page_render_targets(paper_dir: Path, main_doc: Optional[str]) -> dict[str, Any]:
    """One 150-dpi render per captioned figure region of the main PDF, as a
    LINK TARGET for renditions of figures the harvest holds no usable stream
    for. Measured 2026-09-14 on the 58 Elsevier Masliah papers: 52 of 383
    publisher renditions were `unverified`, and in every one the figure was a
    1-bit CCITT stencil (skipped as a mask), a mosaic of sub-panel streams
    under 250 px, or absent from the harvest -- there was nothing to link to.
    The figure regions come from `figures/figures.json` (caption-anchored,
    so a region carries its label); a render is never a `best_pixels`
    candidate, because it is our rasterisation of the page, not a delivery
    of the authors' image."""
    out: dict[str, Any] = {"status": "ok", "targets": []}
    if not main_doc:
        out["status"] = "no_main_pdf"
        return out
    figs_path = paper_dir / "figures" / "figures.json"
    obj, status = _read_json(figs_path)
    if obj is None:
        out["status"] = f"figures.json {status}"
        return out
    try:
        import fitz
        doc = fitz.open(str(paper_dir / main_doc))
    except Exception as exc:  # noqa: BLE001
        out["status"] = f"main PDF unreadable ({type(exc).__name__})"
        return out
    render_dir = paper_dir / PANELS_DIR / PAGE_RENDER_DIR
    try:
        render_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        out["status"] = f"render dir unwritable ({type(exc).__name__})"
        doc.close()
        return out
    for f in obj.get("figures") or []:
        if not isinstance(f, dict):
            continue
        key = _figure_key(f.get("label"))
        page = f.get("page")
        bbox = f.get("bbox")
        if not key or not isinstance(page, int) or not bbox or len(bbox) != 4:
            continue
        name = f"{key.replace(' ', '_')}_p{page:03d}.png"
        path = render_dir / name
        try:
            if not path.is_file():
                pg = doc[page - 1]
                clip = fitz.Rect(*bbox) & pg.rect
                if clip.is_empty or clip.width < 20 or clip.height < 20:
                    continue
                pix = pg.get_pixmap(dpi=PAGE_RENDER_DPI, clip=clip, alpha=False)
                pix.save(str(path))
            w, h, _ = _size_of(path)
        except Exception as exc:  # noqa: BLE001 -- one figure's render is one row
            out.setdefault("errors", []).append(f"{key} p{page}: {type(exc).__name__}")
            continue
        out["targets"].append({
            "rendition_id": f"{SOURCE_PAGE_RENDER}:{key}:p{page}",
            "source": SOURCE_PAGE_RENDER, "document": main_doc,
            "file": str(path.relative_to(paper_dir)), "width": w, "height": h,
            "figure_labels": [key], "pages": [page], "phash": None,
            "crop_confidence": f.get("crop_confidence"),
        })
    doc.close()
    return out


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------


def _pixels(r: dict) -> int:
    w, h = r.get("width"), r.get("height")
    return int(w) * int(h) if w and h else 0


def best_pixels(renditions: list[dict]) -> tuple[Optional[dict], str]:
    """The largest rendition whose pixels are proven to be this figure.

    The PDF stream(s) are always candidates. A `contradicted` rendition is
    never chosen; a `sub_region` link is not a whole-figure substitute;
    `phash_only` is not proof. When nothing qualifies the reason says which
    refusals applied, so "no best" is never read as "no renditions".
    """
    eligible = []
    refused: dict[str, int] = {}
    for r in renditions:
        link = (r.get("link") or {}).get("link")
        if r.get("source") == SOURCE_PDF_STREAM:
            if r.get("skip_reason") in (None, "same_visible_occurrence") and _pixels(r):
                eligible.append(r)
            elif r.get("kind") == "visible_crop" and _pixels(r):
                eligible.append(r)
            else:
                refused[f"stream_{r.get('skip_reason') or 'unsized'}"] = \
                    refused.get(f"stream_{r.get('skip_reason') or 'unsized'}", 0) + 1
            continue
        if link == LINK_VERIFIED and (r.get("link") or {}).get("framing") == "whole_frame" \
                and _pixels(r):
            eligible.append(r)
        else:
            key = (link or "unlinked") if link != LINK_VERIFIED else "sub_region"
            refused[key] = refused.get(key, 0) + 1
    if not eligible:
        return None, "no rendition qualifies: " + (
            ", ".join(f"{k}={v}" for k, v in sorted(refused.items())) or "none on disk")
    best = max(eligible, key=_pixels)
    return {"rendition_id": best["rendition_id"], "source": best["source"],
            "file": best.get("file"), "width": best.get("width"),
            "height": best.get("height")}, ""


def _captions_for(paper_dir: Path, main_doc: Optional[str], wanted: set[str]) -> dict[str, dict]:
    if not wanted:
        return {}
    try:
        from .figure_context import resolve_document_captions
        role = "main" if main_doc else "unknown"
        recs, _tried = resolve_document_captions(
            paper_dir, {"role": role, "path": main_doc or ""}, wanted)
    except Exception as exc:  # noqa: BLE001 -- captions are context, not the answer
        return {k: {"caption": None, "source": f"unavailable ({type(exc).__name__})"}
                for k in wanted}
    out = {}
    for k in wanted:
        rec = recs.get(k)
        out[k] = ({"caption": rec.caption, "source": rec.source, "page": rec.page}
                  if rec else {"caption": None, "source": "none found"})
    return out


def build_ledger(paper_dir: str | Path, *, link: bool = True) -> dict[str, Any]:
    """Every rendition of every figure of one paper, measured and linked.

    Needs a `panels/panel_index.json` (the sweep's own output); without it
    the ledger is a named refusal, because the PDF streams are what every
    other rendition is linked TO.
    """
    paper_dir = Path(paper_dir)
    index_path = paper_dir / PANELS_DIR / PANEL_INDEX
    index, status = _read_json(index_path)
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "code_sha": code_sha(),
        "built_at": _now(), "paper_id": paper_dir.name,
        "built_from": {"panel_index": str(index_path.relative_to(paper_dir)),
                       "panel_index_sha256": _sha256_file(index_path),
                       "documents": {}, "manifests": {}},
        "sources": {}, "figures": {}, "unlabelled_renditions": [],
        "engine": None, "refusal": None,
    }
    if index is None:
        base["refusal"] = {"kind": "no_panel_index",
                           "detail": f"{index_path.name} {status}: the sweep has not run "
                                     "on this paper, so there are no PDF streams to link to"}
        return base

    streams = pdf_stream_renditions(paper_dir, index)
    docs = sorted({r["document"] for r in streams["renditions"] if r.get("document")})
    for d in docs:
        base["built_from"]["documents"][d] = _sha256_file(paper_dir / d)
    main_doc = next((d for d in docs if d == f"{paper_dir.name}.pdf"), None) or \
        next((r["document"] for r in streams["renditions"] if r.get("doc_role") == "main"), None)

    sources = {
        SOURCE_PDF_STREAM: streams,
        SOURCE_PMC: pmc_renditions(paper_dir),
        SOURCE_PUBLISHER: publisher_renditions(paper_dir),
        SOURCE_FETCHPDF_FIGURES: fetchpdf_figure_renditions(paper_dir),
        SOURCE_SUPPLEMENT: supplement_renditions(paper_dir, index),
    }
    fp_images = fetchpdf_image_records(paper_dir)
    for name, src in sources.items():
        base["sources"][name] = {k: v for k, v in src.items() if k != "renditions"}
        base["sources"][name]["n_renditions"] = len(src["renditions"])
        if src.get("manifest_sha256"):
            base["built_from"]["manifests"][src["manifest"]] = src["manifest_sha256"]
    base["sources"]["fetchpdf_images"] = {"status": fp_images["status"],
                                          "n_records": len(fp_images["by_xref"])}
    if fp_images.get("manifest_sha256"):
        base["built_from"]["manifests"][fp_images["manifest"]] = fp_images["manifest_sha256"]

    # fetchpdf's independent proof, when it exists, against ours.
    for r in streams["renditions"]:
        rec = fp_images["by_xref"].get(r.get("xref") or -1)
        if rec is None:
            r["fetchpdf_agrees"] = "absent"
        else:
            r["fetchpdf_agrees"] = bool(
                rec.get("raw_stream_sha256") == r.get("raw_stream_sha256")
                and rec.get("passthrough") == r.get("passthrough"))

    matcher: Optional[_Matcher] = None
    if link:
        try:
            matcher = _Matcher()
            base["engine"] = matcher.engine[0] if matcher.engine else "none"
        except Exception as exc:  # noqa: BLE001
            base["engine"] = f"unavailable ({type(exc).__name__})"
            matcher = None
    stream_list = [r for r in streams["renditions"] if r.get("file")]
    renders = page_render_targets(paper_dir, main_doc) if link else {"status": "linking disabled", "targets": []}
    base["sources"][SOURCE_PAGE_RENDER] = {"status": renders["status"],
                                           "n_targets": len(renders["targets"]),
                                           **({"errors": renders["errors"]} if renders.get("errors") else {})}
    # Streams first (a link to the authors' bytes is the stronger claim),
    # then the page renders for figures the streams cannot answer for.
    targets = stream_list + renders["targets"]
    by_target = {t["rendition_id"]: t for t in targets}
    for r in streams["renditions"]:
        r["link"] = {"link": LINK_SELF, "stream": r["rendition_id"], "framing": "whole_frame"}
    for name in (SOURCE_PMC, SOURCE_PUBLISHER, SOURCE_FETCHPDF_FIGURES, SOURCE_SUPPLEMENT):
        for r in sources[name]["renditions"]:
            if matcher is None:
                r["link"] = {"link": LINK_UNVERIFIED, "stream": None, "framing": None,
                             "detail": "linking disabled" if not link else "matcher unavailable"}
            else:
                r["link"] = link_to_stream(r, targets, paper_dir, matcher)

    # Group by figure key. A non-PDF rendition belongs to the figure of the
    # STREAM it linked to when it linked; its own label only when it did not
    # (and then it is listed, never chosen). Contradicted renditions are
    # filed under their OWN label with the contradiction in view.
    figures: dict[str, dict] = {}

    def slot(key: str) -> dict:
        return figures.setdefault(key, {"renditions": [], "pdf_streams": [], "pages": set()})

    by_id = by_target
    for r in streams["renditions"]:
        keys = {_figure_key(x) for x in r.get("figure_labels") or []} - {None}
        if not keys:
            base["unlabelled_renditions"].append(r)
            continue
        for k in keys:
            s = slot(k)
            s["renditions"].append(r)
            s["pdf_streams"].append(r["rendition_id"])
            s["pages"].update(r.get("pages") or [])
    for name in (SOURCE_PMC, SOURCE_PUBLISHER, SOURCE_FETCHPDF_FIGURES, SOURCE_SUPPLEMENT):
        for r in sources[name]["renditions"]:
            lk = r.get("link") or {}
            key = None
            if lk.get("link") == LINK_VERIFIED and lk.get("stream") in by_id:
                keys = {_figure_key(x) for x in by_id[lk["stream"]].get("figure_labels") or []} - {None}
                key = sorted(keys)[0] if keys else None
                lk["target_source"] = by_id[lk["stream"]].get("source")
            if key is None:
                key = _figure_key(r.get("figure_label")) or \
                    (sorted({_figure_key(x) for x in r.get("figure_labels") or []} - {None}) or [None])[0]
            if key is None:
                base["unlabelled_renditions"].append(r)
            else:
                slot(key)["renditions"].append(r)

    wanted = set(figures)
    captions = _captions_for(paper_dir, main_doc, wanted)
    for key, s in sorted(figures.items()):
        best, why = best_pixels(s["renditions"])
        s["best_pixels"] = best
        s["best_pixels_reason"] = why
        s["pages"] = sorted(s["pages"])
        s["caption"] = captions.get(key, {"caption": None, "source": "not resolved"})
        s["n_renditions"] = len(s["renditions"])
        s["links"] = {}
        for r in s["renditions"]:
            l = (r.get("link") or {}).get("link") or "unlinked"
            s["links"][l] = s["links"].get(l, 0) + 1
    base["figures"] = dict(sorted(figures.items()))
    base["summary"] = summarise(base)
    return base


def summarise(ledger: dict) -> dict[str, Any]:
    """Counts a reader (or the gate) needs, with the denominators stated."""
    figs = ledger.get("figures") or {}
    n_fig = len(figs)
    non_pdf = [r for f in figs.values() for r in f["renditions"]
               if r.get("source") != SOURCE_PDF_STREAM]
    links: dict[str, int] = {}
    for r in non_pdf:
        l = (r.get("link") or {}).get("link") or "unlinked"
        links[l] = links.get(l, 0) + 1
    beats_pdf = 0
    for f in figs.values():
        b = f.get("best_pixels")
        if b and b.get("source") != SOURCE_PDF_STREAM:
            beats_pdf += 1
    return {"n_figures": n_fig,
            "n_non_pdf_renditions": len(non_pdf),
            "links": links,
            "figures_where_a_non_pdf_rendition_is_best": beats_pdf,
            "figures_with_best_pixels": sum(1 for f in figs.values() if f.get("best_pixels")),
            "n_unlabelled_renditions": len(ledger.get("unlabelled_renditions") or [])}


def ledger_path(paper_dir: str | Path) -> Path:
    return Path(paper_dir) / PANELS_DIR / LEDGER_NAME


def write_ledger(paper_dir: str | Path, ledger: Optional[dict] = None, **kw) -> Path:
    paper_dir = Path(paper_dir)
    if ledger is None:
        ledger = build_ledger(paper_dir, **kw)
    path = ledger_path(paper_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ledger, indent=1, default=_json_default), encoding="utf-8")
    tmp.replace(path)
    return path


def _json_default(o: Any):
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"not serialisable: {type(o).__name__}")


def read_ledger(paper_dir: str | Path) -> tuple[Optional[dict], str]:
    """(ledger, "current") or (ledger, why it is stale) or (None, why absent).

    A ledger is stale when the panel index, a document or a manifest it was
    built from has changed, or the code has. A stale ledger is still returned
    -- the caller decides -- but never silently as current.
    """
    paper_dir = Path(paper_dir)
    obj, status = _read_json(ledger_path(paper_dir))
    if obj is None:
        return None, status
    if obj.get("code_sha") != code_sha():
        return obj, "stale:code"
    bf = obj.get("built_from") or {}
    if bf.get("panel_index_sha256") != _sha256_file(paper_dir / PANELS_DIR / PANEL_INDEX):
        return obj, "stale:panel_index"
    for d, sha in (bf.get("documents") or {}).items():
        if _sha256_file(paper_dir / d) != sha:
            return obj, f"stale:document:{d}"
    for m, sha in (bf.get("manifests") or {}).items():
        if _sha256_file(paper_dir / m) != sha:
            return obj, f"stale:manifest:{m}"
    return obj, "current"


# ---------------------------------------------------------------------------
# Corpus run
# ---------------------------------------------------------------------------


def _worker(args: tuple) -> dict:
    paper, force = args
    p = Path(paper)
    try:
        if not force:
            existing, state = read_ledger(p)
            if existing is not None and state == "current":
                return {"paper": p.name, "skipped": "current",
                        "summary": existing.get("summary")}
        ledger = build_ledger(p)
        write_ledger(p, ledger)
        if ledger.get("refusal"):
            return {"paper": p.name, "refused": ledger["refusal"]["kind"]}
        return {"paper": p.name, "summary": ledger.get("summary"),
                "engine": ledger.get("engine")}
    except Exception as exc:  # noqa: BLE001 -- one paper's failure is one row
        return {"paper": p.name, "error": f"{type(exc).__name__}: {exc}"}


def run_ledgers(corpus: str | Path, *, papers=None, workers: int = 1,
                force: bool = False, progress=None) -> dict:
    """Build (or refresh) the ledger for every swept paper of a corpus.
    Free, local, idempotent; the sweep stamp is untouched."""
    from concurrent.futures import ProcessPoolExecutor

    corpus = Path(corpus)
    dirs = [d for d in sorted(corpus.iterdir()) if d.is_dir()
            and (d / PANELS_DIR / PANEL_INDEX).exists()
            and (papers is None or d.name in papers)]
    items = [(str(d), force) for d in dirs]
    rows: list[dict] = []
    if workers > 1 and len(items) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(_worker, items):
                rows.append(row)
                if progress:
                    progress(_line(row))
    else:
        for it in items:
            row = _worker(it)
            rows.append(row)
            if progress:
                progress(_line(row))
    totals: dict[str, int] = {}
    for r in rows:
        for k, v in ((r.get("summary") or {}).get("links") or {}).items():
            totals[k] = totals.get(k, 0) + v
    return {"papers": len(dirs),
            "built": sum(1 for r in rows if "summary" in r and not r.get("skipped")),
            "skipped_current": sum(1 for r in rows if r.get("skipped")),
            "refused": sum(1 for r in rows if r.get("refused")),
            "errors": sum(1 for r in rows if r.get("error")),
            "links": totals,
            "figures_where_a_non_pdf_rendition_is_best": sum(
                (r.get("summary") or {}).get("figures_where_a_non_pdf_rendition_is_best", 0)
                for r in rows),
            "rows": rows}


def _line(row: dict) -> str:
    if row.get("error"):
        return f"{row['paper']}: ERROR {row['error']}"
    if row.get("refused"):
        return f"{row['paper']}: refused ({row['refused']})"
    if row.get("skipped"):
        return f"{row['paper']}: skipped ({row['skipped']})"
    s = row.get("summary") or {}
    return (f"{row['paper']}: {s.get('n_figures', 0)} figure(s), "
            f"{s.get('n_non_pdf_renditions', 0)} non-PDF rendition(s) {s.get('links')}, "
            f"non-PDF best on {s.get('figures_where_a_non_pdf_rendition_is_best', 0)}")

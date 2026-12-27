"""
Tier-5 layout regions: docling figure bboxes + caption binding, and NOTHING else.

This is the CONDITIONAL region adapter of the image-track waterfall: it runs
only when caption anchoring fails or a full-page scan is detected, and it
answers exactly one question -- "where on this page does the layout model see
a figure, and what caption does it bind to?" The answer is geometry (PDF
points) plus a caption string. Pixels inside those regions are then re-cropped
from the NATIVE page raster or the embedded streams by the caller, never taken
from docling.

TWO PROHIBITIONS, both measured on the smoke paper `10.1007--s004010051012`
(2026-08-17), both enforced by this module returning geometry only:

  1. NEVER use docling for pixels. docling's parse backend discards the
     original bitmap bytes (`include_bitmap_bytes=False`,
     docling_parse_backend.py:78) and any image it hands back is a
     doubly-resampled re-render. The duplication detector's strongest tiers
     rest on ORIGINAL stream bytes (xref identity, stream sha256) and its
     perceptual tiers on a faithful decode -- a re-render destroys the former
     outright and degrades the latter. Panel pixels come from
     `image_forensics/panels.py`, full stop.

  2. NEVER count panels from docling regions. docling merges montages: the
     nine-JPEG Fig. 3 montage on page 4 of the smoke paper (xrefs 22-30, nine
     separate original streams) came back as ONE picture region; paper-wide,
     10 regions vs 22 embedded rasters. A panel count taken from regions
     would report "one panel" where the paper ships nine, and every
     per-panel statistic downstream would silently be about the wrong units.
     Panel counts come from the stream tiers.

Regions produced here carry the `layout_region` acquisition channel
(`panels.LAYOUT_REGION`): perceptual match tiers only, never byte identity.

OFFLINE AND PINNED. `HF_HUB_OFFLINE=1` is set before docling is imported, the
device is forced to CPU, and OCR / table structure / picture-image generation
/ enrichments are all off -- enrichment models are not in the local cache, so
enabling them would trigger a network fetch, which the agent loop bans by
design. The docling version is PINNED to 2.115.0: the docling API churns
weekly, and every numeric fact in this module (coordinate origin, prov shape,
caption binding, the default layout repo) was verified against 2.115.0 only.
A different installed version is REFUSED as untested, not trusted as
probably-compatible.

THE REFUSAL CONTRACT (same seam discipline as `panels.py` / `ocr.py`):
"docling is not usable on this machine" and "the layout model saw no figures
in this paper" are OPPOSITE facts and never share a shape. Unavailability
returns `success: False, regions_unavailable: True` with an error naming the
installation; an unreadable file returns `success: False, unreadable: True`
naming the file; a clean run that found nothing returns `success: True,
regions: []` WITH a warning that a model's silence is not evidence of no
figures. Nothing here raises at the caller.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..image_forensics.panels import LAYOUT_REGION

#: MEASURED 2026-09-03, and the reason this module is still wired to nothing.
#: `examples/measure_figure_regions.py` scored both figure routes against the
#: publisher's own `<fig>` labels on the Masliah corpus. The question was
#: whether the layout model finds figures the caption-anchored route cannot,
#: which is the only thing that would justify ~8 s/paper against its 0.28 s.
#:
#:   60 papers WITH a text layer, 313 published figures:
#:     caption route  278 found (recall 0.888), median 0.28 s/paper
#:     docling        252 found (recall 0.805), label agreement 0.897,
#:                    median 8.43 s/paper
#:   19 papers the image track REFUSED (scanned_pages / all_panels_withheld /
#:   no_rasters), 58 published figures -- the hard set:
#:     caption route   20 found (recall 0.345)
#:     docling         21 found (recall 0.362), label agreement 0.808
#:
#:   Where both found a figure they agree on WHERE it is: median bbox IoU
#:   0.98 on the text set, 0.879 on the hard set.
#:
#: So docling is slower, no better, and -- the decisive part -- it FAILS ON
#: THE SAME DOCUMENTS. On the hard set both routes returned zero on the same
#: LWW/Ovid papers. It is not a second instrument pointed at the cases the
#: first one misses; it is the same instrument, slower.
#:
#: The rule fixed before the run ("wire it if, on the scan set, recall >=
#: 0.50 and label agreement >= 0.80 at a median <= 10 s/paper") could not
#: even be evaluated: NO paper in either sample had a genuinely empty text
#: layer AND a publisher XML to score against, so the scan bucket was empty
#: both times. On this corpus a true scan with ground truth is not a
#: population, it is an anecdote.
#: The docling versions this adapter's facts have been verified against, each
#: by re-running the smoke paper below and comparing the numbers in
#: `figure_regions`'s docstring. A version that is not on this list is
#: REFUSED: the docling API churns weekly and the coordinate and caption
#: contract is hardcoded here.
#:
#: 2.115.0 -- verified 2026-08-17 (the original measurement).
#: 2.119.0 -- verified 2026-09-03 on `10.1007--s004010051012`: SUCCESS, 10
#:            pages, 10 pictures, CoordOrigin.BOTTOMLEFT, page 4 sized
#:            595x785 and its picture mapping to top-left
#:            [46.9, 49.2, 548.7, 387.9] -- identical to the figure in the
#:            docstring -- with `caption_text` binding "Fig. 3a-i ...".
DOCLING_VERIFIED = ("2.115.0", "2.119.0")
#: The newest verified version, for messages and for the layout-model note.
DOCLING_PIN = DOCLING_VERIFIED[-1]

#: Default layout model of every verified docling (read from
#: `PdfPipelineOptions().layout_options.model_spec.repo_id` on this
#: installation, 2026-08-17). Hardcoded rather than read at probe time so the
#: status probe never has to import docling (a multi-second torch import);
#: the pin makes the constant safe -- any version where it could differ is
#: refused before the constant is used.
LAYOUT_REPO = "docling-project/docling-layout-heron"

#: A real layout checkpoint is tens of MB (the cached heron blob is 164 MB).
#: Anything under 1 MB where `model.safetensors` should be is a stub or a
#: truncated download -- the corpus LFS-stub lesson applied to the model
#: cache: a pointer-sized file where content is claimed means MISSING.
_MIN_MODEL_BYTES = 1_000_000


# ---------------------------------------------------------------------------
# Probe seams (each independently monkeypatchable; none imports docling)
# ---------------------------------------------------------------------------


def _installed_version() -> str | None:
    """Installed docling version string, or None when not installed."""
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - stdlib since 3.8
        return None
    try:
        return version("docling")
    except PackageNotFoundError:
        return None


def _hf_cache_dir() -> Path:
    """The HF hub cache directory, resolved WITHOUT importing torch-heavy code.

    `huggingface_hub.constants` computes the HF_HUB_CACHE / HF_HOME / default
    precedence at import time and is a light import; the manual fallback
    mirrors the same precedence for machines without huggingface_hub.
    """
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except ImportError:
        if os.environ.get("HF_HUB_CACHE"):
            return Path(os.environ["HF_HUB_CACHE"])
        if os.environ.get("HF_HOME"):
            return Path(os.environ["HF_HOME"]) / "hub"
        return Path.home() / ".cache" / "huggingface" / "hub"


def _model_cached(repo_id: str = LAYOUT_REPO) -> tuple[bool, str]:
    """(cached?, detail) for the layout model -- a FILESYSTEM probe only.

    Scans the HF cache directory directly; it cannot trigger a download by
    construction, which is the property the offline contract needs from a
    probe (a `snapshot_download`-style check would fetch on a cache miss).
    """
    cache = _hf_cache_dir()
    repo_dir = cache / f"models--{repo_id.replace('/', '--')}"
    if not repo_dir.is_dir():
        return False, (
            f"layout model {repo_id} is not in the HF cache ({cache}); this "
            "probe is filesystem-only and never downloads -- pre-cache the "
            "model once on a networked machine")
    weights = sorted((repo_dir / "snapshots").glob("*/model.safetensors"))
    if not weights:
        return False, (
            f"{repo_dir.name} exists but holds no model.safetensors snapshot; "
            "the cache is incomplete, not merely cold")
    try:
        size = weights[0].resolve().stat().st_size
    except OSError as exc:
        return False, (f"cached weights unreadable ({type(exc).__name__}); "
                       "treat the model as absent")
    if size < _MIN_MODEL_BYTES:
        return False, (
            f"cached model.safetensors resolves to {size} bytes -- a stub or "
            "truncated download, not a checkpoint; treat the model as absent")
    return True, f"{weights[0].resolve()} ({size // (1024 * 1024)} MB)"


def _import_docling() -> dict[str, Any]:
    """The one place docling is actually imported (monkeypatchable seam)."""
    from docling.datamodel.accelerator_options import (AcceleratorDevice,
                                                       AcceleratorOptions)
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    return {
        "DocumentConverter": DocumentConverter,
        "PdfFormatOption": PdfFormatOption,
        "InputFormat": InputFormat,
        "PdfPipelineOptions": PdfPipelineOptions,
        "AcceleratorOptions": AcceleratorOptions,
        "AcceleratorDevice": AcceleratorDevice,
    }


# ---------------------------------------------------------------------------
# Status probe
# ---------------------------------------------------------------------------


def docling_status() -> dict[str, Any]:
    """Is the pinned docling usable HERE, without network -- and if not, why.

    Same contract as `panels.panel_engine_status()`: returned, never raised,
    and reported verbatim in refusals, so "no engine here" can never be read
    as "no figure regions there". Three checks, each a distinct fact:
    installed at all; installed at the PINNED version (any other version is
    untested against the facts this adapter hardcodes, and is refused); and
    the layout model present in the local HF cache (probed on the filesystem,
    never by a call that could download).
    """
    version = _installed_version()
    installed = version is not None
    version_ok = installed and version in DOCLING_VERIFIED
    if not installed:
        version_detail = "the version pin of an absent package is uncheckable"
    elif version_ok:
        version_detail = f"docling=={version} is a verified version"
    else:
        version_detail = (
            f"installed docling=={version} is not one of the verified "
            f"versions {', '.join(DOCLING_VERIFIED)}; the docling API churns "
            "weekly and this adapter's coordinate/caption facts were verified "
            "against those only -- REFUSED as untested, not trusted as "
            "probably-compatible")
    model_ok, model_detail = _model_cached()
    checks = [
        {"check": "installed", "ok": installed,
         "detail": version or "docling is not installed"},
        {"check": "version_pinned", "ok": version_ok, "detail": version_detail},
        {"check": "layout_model_cached", "ok": model_ok, "detail": model_detail},
    ]
    available = installed and version_ok and model_ok
    reason = "" if available else "; ".join(
        c["detail"] for c in checks if not c["ok"])
    return {
        "engine": "docling",
        "available": available,
        "installed_version": version,
        "pinned_version": DOCLING_PIN,
        "version_ok": version_ok,
        "layout_repo": LAYOUT_REPO,
        "model_cached": model_ok,
        "checks": checks,
        "reason": reason,
        "cost_of_absence": (
            "the tier-5 region fallback is unavailable: pages where caption "
            "anchoring fails, and scanned pages, get no model-proposed figure "
            "regions. Stream harvest and caption-anchored figures still run."),
        "install": (f"pip install docling=={DOCLING_PIN}  (then run one "
                    "conversion on a networked machine to cache "
                    f"{LAYOUT_REPO})"),
    }


def _unavailable_result(pdf_path: Path, status: dict[str, Any]) -> dict[str, Any]:
    """The refusal shape for a machine where docling cannot be used.

    DISTINCT from an empty region list: `regions_unavailable: True`, an error
    naming the INSTALLATION, and the sentence saying the paper was not
    examined -- so a missing/mispinned engine can never be read as "this
    paper has no figures"."""
    return {
        "success": False,
        "error": (
            f"docling layout regions are unavailable on this machine "
            f"({status['reason']}), so {pdf_path.name} was NOT examined for "
            "figure regions. This is a property of this installation, NOT of "
            "the paper: it says nothing about what figures the paper "
            "contains. Do not record it as 'no regions found'."),
        "regions_unavailable": True,
        "engine_status": status,
        "regions": [],
        "n_regions": 0,
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# Region extraction
# ---------------------------------------------------------------------------


def figure_regions(pdf_path: str | Path) -> dict[str, Any]:
    """Model-proposed figure regions of one PDF: page, bbox, caption. No pixels.

    Returns bboxes as `[x0, y0, x1, y1]` in PDF POINTS with a TOP-LEFT origin
    (y grows downward) -- the same space `panels.py` placements and
    `extract_figures` bboxes live in, so regions join against placements with
    plain interval arithmetic.

    COORDINATE FACTS, verified on the smoke paper `10.1007--s004010051012`
    (2026-08-17, docling 2.115.0): PictureItem prov bboxes arrive in PDF
    points with `CoordOrigin.BOTTOMLEFT` (y grows upward, so numerically
    t > b). The page-4 picture came back (l=46.9, t=735.8, r=548.7, b=397.1)
    on a page docling sizes at 595.0 x 785.0 -- identical to the fitz page
    rect, so points are the shared unit and no rescaling is needed.
    `bbox.to_top_left_origin(785.0)` maps it to [46.9, 49.2, 548.7, 387.9],
    which tightly contains the nine fitz placement rects of the Fig. 3
    montage, spanning [48.2, 51.0, 547.5, 387.3] (xrefs 22-30). That one
    region covering nine original streams is also the panel-counting
    prohibition, observed live.
    """
    pdf_path = Path(pdf_path)
    status = docling_status()
    if not status["available"]:
        return _unavailable_result(pdf_path, status)

    # Before the first docling import, so huggingface_hub freezes its
    # constants with offline already set. If some earlier import in this
    # process beat us to it, the cache probe above still guarantees no
    # download is NEEDED; this line guarantees none is ATTEMPTED.
    os.environ["HF_HUB_OFFLINE"] = "1"
    # And torch dynamo off, as `docling_tables` already does. MEASURED
    # 2026-09-03: without these, on Python 3.13 (no distutils) the layout
    # model's compile step fails and the conversion returns SUCCESS with
    # ZERO regions -- our broken toolchain rendered as "this paper has no
    # figures", which is the absence-as-evidence failure this codebase is
    # organised against. Four tests in test_regions_docling.py failed
    # exactly that way in a plain pytest process and pass with them set.
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

    try:
        d = _import_docling()
    except Exception as exc:  # noqa: BLE001 - a broken install must refuse, not raise
        status = dict(status)
        status["reason"] = (f"docling=={DOCLING_PIN} is installed but failed "
                            f"to import: {type(exc).__name__}: {exc}")
        return _unavailable_result(pdf_path, status)

    warnings: list[str] = []
    try:
        opts = d["PdfPipelineOptions"]()
        opts.do_ocr = False
        opts.do_table_structure = False
        opts.generate_picture_images = False
        opts.accelerator_options = d["AcceleratorOptions"](
            device=d["AcceleratorDevice"].CPU)
        converter = d["DocumentConverter"](
            allowed_formats=[d["InputFormat"].PDF],
            format_options={
                d["InputFormat"].PDF: d["PdfFormatOption"](
                    pipeline_options=opts)})
        result = converter.convert(str(pdf_path))
        doc = result.document
        status_name = getattr(result.status, "name", str(result.status))
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "error": (f"cannot read {pdf_path.name} with docling "
                      f"({type(exc).__name__}: {exc}); its figure regions are "
                      "UNKNOWN, not absent"),
            "unreadable": True,
            "regions": [],
            "n_regions": 0,
            "warnings": [],
        }

    if status_name not in ("SUCCESS", "PARTIAL_SUCCESS"):
        return {
            "success": False,
            "error": (f"docling conversion of {pdf_path.name} ended "
                      f"{status_name}; its figure regions are UNKNOWN, not "
                      "absent"),
            "unreadable": True,
            "regions": [],
            "n_regions": 0,
            "warnings": [],
        }
    if status_name == "PARTIAL_SUCCESS":
        warnings.append(
            "docling reported PARTIAL_SUCCESS: some pages failed to convert, "
            "so this region list UNDER-covers the document and is PARTIAL")

    regions: list[dict[str, Any]] = []
    for pic in doc.pictures:
        caption = ""
        try:
            caption = pic.caption_text(doc) or ""
        except Exception:  # noqa: BLE001 - a caption join must not cost the region
            warnings.append("a caption lookup failed; the region is reported "
                            "with an empty caption")
        for prov in pic.prov:
            page = doc.pages.get(prov.page_no)
            if page is None or not getattr(page, "size", None):
                warnings.append(
                    f"a picture on page {prov.page_no} had no page-size "
                    "record; its bbox could not be normalized and the region "
                    "is OMITTED (an unplaceable region is worse than a "
                    "missing one)")
                continue
            tl = prov.bbox.to_top_left_origin(page.size.height)
            regions.append({
                "page": int(prov.page_no),
                "bbox": [round(tl.l, 2), round(tl.t, 2),
                         round(tl.r, 2), round(tl.b, 2)],
                "caption": caption,
            })

    if not regions:
        warnings.append(
            "the layout model proposed no figure regions in this document. A "
            "model's silence is not evidence of no figures -- vector "
            "diagrams and unusual layouts can be missed; the stream harvest "
            "is the authority on what rasters the paper embeds.")

    return {
        "success": True,
        "pdf": str(pdf_path),
        "engine": f"docling=={DOCLING_PIN}",
        "acquisition": LAYOUT_REGION,
        "n_regions": len(regions),
        "regions": regions,
        "warnings": warnings,
        "methodology": (
            "docling layout model (heron) figure-region detection with "
            "caption binding; CPU, HF_HUB_OFFLINE=1, OCR/table-structure/"
            "picture-image generation/enrichments off. Bboxes converted to "
            "top-left-origin PDF points. Geometry and captions only: pixels "
            "are re-cropped from native rasters by the caller, and panel "
            "counts come from the stream tiers, never from these regions."),
    }

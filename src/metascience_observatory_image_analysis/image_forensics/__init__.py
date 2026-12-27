"""Image forensics: the deterministic panel-duplication track and everything
that serves it, in one place.

    pipeline.py                 independent detection + AI screening orchestration
    panels.py                   harvest: embedded streams -> Panel records, pHash,
                                furniture/tile classification, montage segmentation
    image_analysis.py           the four-tier within-paper detector (quarantined)
    chrome_mask.py              axis/frame/label masking so furniture cannot carry a match
    image_track.py              per-paper driver, run as a CHILD SUBPROCESS
                                (`python -m metascience_observatory_image_analysis.image_forensics.image_track`)
    image_corpus.py             cross-paper reuse sweep and its adjudication
    review_media.py             exhibits the workbench and bundle render
    copy_move.py                intra-panel clone search (tier 5, opt-in `copy_move=`)
    copy_move_adjudicate.py     vision-LLM verdict on a copy-move overlay
    duplication_review_figure.py side-by-side review composites

The older modules moved here from `tools/`, `extraction/` or the package
root; their old paths remain as sys.modules aliases (see each shim's docstring).
`extraction/figures.py` (the provenance vocabulary) and `tools/quarantine.py`
deliberately stay where they are: both serve the numeric pipeline too.

Attribute access is LAZY on purpose: `registry` imports `analyze_paper_images`
at import time, and an eager package init would drag `image_corpus` (and with
it `progress`, CrossRef code) into every `import forensic_metascience_ai_toolkit.registry`.
"""
from __future__ import annotations

from importlib import import_module

#: Fire-rate ceiling above which a tier is describing the file format, not
#: the data (image_analysis module docstring: "HARD STOP if any tier fires on
#: more than 20-30% of the corpus"). One number, read by the sweep summary and
#: the benchmark scorecard.
FORMAT_ALARM_RATE = 0.20

_EXPORTS = {
    "analyze_paper_images": "image_analysis",
    "materialise_crops": "image_analysis",
    "PANEL_INDEX": "image_analysis",
    "extract_panels": "panels",
    "panel_engine_status": "panels",
    "segment_gray": "panels",
    "run_track": "image_track",
    "screen_corpus_furniture": "image_corpus",
    # NOT `sweep`: that name is the corpus-sweep MODULE (`image_forensics.sweep`),
    # and a lazy export of `image_corpus.sweep` shadowed it -- `from
    # image_forensics import sweep` returned the cross-paper function.
    "render_review_media": "review_media",
    "chrome_mask": "chrome_mask",
    "detect_copy_move": "copy_move",
    "render_review_figure": "duplication_review_figure",
}

__all__ = sorted(_EXPORTS) + ["FORMAT_ALARM_RATE"]


def __getattr__(name: str):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{mod}"), name)

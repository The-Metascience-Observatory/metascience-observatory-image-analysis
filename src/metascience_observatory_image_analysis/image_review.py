"""Items for the image review system: one record per thing a human judges.

THE UNIT IS A PAIR OF PANELS, NEVER A PAPER. The workbench's paper page is
built around numeric findings and a PDF; an image reviewer's job is a
two-second visual judgement repeated a few hundred times, ranked, with the
caption beside the pixels. Cross-paper pairs do not even belong to one
paper. So this module builds *items*:

    within:<paper dir>:IMGDUP-<n>          one detector group, one paper
    cross:<paper A>:<paper B>:<hash>        one verified pair across papers

Each item carries everything the item page needs and nothing it has to go
and fetch: both panels (image relpaths, placements with page + bbox), one
`pdf_bbox` target per placement so the PDF pane can open ON the panel, the
recovered transform and measurements, the captions of every figure named
(verbatim, from `figure_context.resolve_captions`), the detector's
sentence, the adjudicator's verdict / category / explanation, the shared
rank with its reasons, and the human decision already on file.

PERSISTENCE IS SHARED ON PURPOSE. A within-paper decision goes through
`review_io.write_review` into that paper's `review.json` as
`image:IMGDUP-<n>`, which is what `image-benchmark --precision` already
reads -- a second store would split the ground truth. A cross-paper
decision has two homes, so it is written to BOTH papers' `review.json` as
`image:XPAPER-<hash>` and appended to the corpus ledger
`.image_track/image_review.jsonl`, last record per item winning.

What this module does NOT do: rank by any rule but `triage_rank` (the one
the folder builder uses), invent a page for a PMC render (its target says
`confidence: "page"`-less "no page"), or read a decision from anywhere but
`review.json` and the ledger.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from .image_forensics.triage_rank import rank_group, sort_key
from .review_io import IMAGE_DECISIONS, load_review, write_review

LEDGER = Path(".image_track") / "image_review.jsonl"
#: The built feed, cached beside the ledger: 1,166 items take ~7.5 s to
#: build on the discovery corpus, which is too slow behind a blocking bridge
#: on every page load. Decisions patch it in place; a rebuild refreshes it.
CACHE = Path(".image_track") / "image_review_items.json"
#: Group kinds that are reported as context, never as candidates.
CONTEXT_KINDS = frozenset({"repeated_element", "chart_furniture", "layout_ghost",
                           "hidden_image_never_shown", "shared_plot_template",
                           "repeated_template", "same_field_independent_capture",
                           "same_xref_outside_figures", "chart_template",
                           "channel_overlay_reshow", "document_redelivery", "explained_zoom",
                           "supplement_reshow", "parent_level_restatement", "typed_chart_pair",
                           "reprinted_publication", "splice_seam_candidate"})


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# Paper facts
# ---------------------------------------------------------------------------

def _paper_head(paper_dir: Path) -> dict[str, Any]:
    meta = _read_json(paper_dir / "metadata.json") or {}
    if not isinstance(meta, dict):
        meta = {}
    doi = meta.get("doi") or paper_dir.name.replace("--", "/", 1)
    pdf = None
    try:
        from .image_forensics.image_track import _find_pdfs
        main = _find_pdfs(paper_dir)[0]
        if main is not None:
            pdf = Path(main).resolve().relative_to(paper_dir.resolve()).as_posix()
    except Exception:  # noqa: BLE001 -- a paper without a PDF has no pane
        pdf = None
    return {"dir": paper_dir.name, "path": paper_dir.as_posix(),
            "doi": doi, "title": meta.get("title"), "journal": meta.get("journal"),
            "year": meta.get("year") or meta.get("publication_year"), "pdf": pdf}


def _captions(paper_dir: Path, labels: Iterable[str], notes: list[str]) -> dict[str, dict]:
    """`{figure key: {caption, source, page}}` for the labels named, verbatim.
    An absent caption is an absent key, never an empty string. A resolver
    that cannot run is written to `notes` -- the item still stands without
    captions, but "no caption found" and "the caption reader crashed" must
    not arrive in the same shape."""
    try:
        from .image_forensics.figure_context import figure_key, resolve_captions
    except Exception as exc:  # noqa: BLE001
        notes.append(f"{paper_dir.name}: caption reader unavailable ({type(exc).__name__}: {exc})")
        return {}
    wanted = {k for k in (figure_key(lab) for lab in labels if lab) if k}
    if not wanted:
        return {}
    try:
        recs, _tried = resolve_captions(paper_dir, wanted)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"{paper_dir.name}: captions failed for {sorted(wanted)} ({type(exc).__name__}: {exc})")
        return {}
    return {k: {"caption": r.caption, "source": r.source, "page": r.page,
                "path": r.path, "raw_label": r.raw_label, "truncated": r.truncated}
            for k, r in recs.items() if getattr(r, "caption", None)}


def _panel_image(paper_dir: Path, uid: str, materialise: bool) -> tuple[Optional[str], Optional[str]]:
    """`(relpath, reason)`: the panel's PNG under the paper dir, materialising
    a segment crop when asked. When nothing can be drawn the relpath is None
    and the reason says WHY -- no file on disk, or the drawer crashed -- and
    the item carries it as `image_unavailable_reason`."""
    try:
        from .image_forensics.review_media import _panel_png
        png = _panel_png(paper_dir / "panels", uid)
        if png is None and materialise and "-seg" in uid:
            from .image_forensics.review_media import materialise_crops
            materialise_crops(paper_dir, [uid])
            png = _panel_png(paper_dir / "panels", uid)
        if png is None:
            return None, ("segment crop could not be materialised" if "-seg" in uid
                          else "no PNG for this panel under panels/")
        return Path(png).resolve().relative_to(paper_dir.resolve()).as_posix(), None
    except Exception as exc:  # noqa: BLE001
        return None, f"panel image failed ({type(exc).__name__}: {exc})"


def _read_figure_sources(paper_dir: Path, notes: list[str]) -> tuple[Optional[dict], str]:
    """The paper's figure source ledger, with its freshness state.

    `(ledger, "current")`, `(ledger, "stale:<why>")`, or `(None, "absent")`.
    A stale ledger is still shown -- the numbers are real measurements of an
    earlier index -- but the state travels with it so the viewer can say so.
    """
    try:
        from .image_forensics.figure_sources import read_ledger
        ledger, state = read_ledger(paper_dir)
    except Exception as exc:  # noqa: BLE001 -- a reader crash is a note, not a gap in the item
        notes.append(f"{paper_dir.name}: figure source ledger unreadable ({type(exc).__name__}: {exc})")
        return None, "unreadable"
    return ledger, ("absent" if ledger is None else state)


def _figure_sources_for(ledger: Optional[dict], state: str, key: Optional[str]) -> dict:
    """What the ledger knows about one figure, for the item page: every
    rendition with its pixel size, source and link verdict, and which one
    holds the most verified pixels. `state` says whether the ledger is
    current; "absent" means `metascience image-figure-sources` has not run,
    which is not the same as "the PDF is the only copy"."""
    out: dict[str, Any] = {"state": state, "best_pixels": None, "renditions": [], "links": {}}
    if not ledger or not key:
        return out
    fig = (ledger.get("figures") or {}).get(key)
    if not fig:
        out["state"] = f"{state}; figure not in ledger"
        return out
    out["best_pixels"] = fig.get("best_pixels")
    out["best_pixels_reason"] = fig.get("best_pixels_reason")
    out["links"] = fig.get("links") or {}
    for r in fig.get("renditions") or []:
        lk = r.get("link") or {}
        out["renditions"].append({
            "rendition_id": r.get("rendition_id"), "source": r.get("source"),
            "file": r.get("file"), "width": r.get("width"), "height": r.get("height"),
            "provenance": r.get("provenance"), "passthrough": r.get("passthrough"),
            "link": lk.get("link"), "framing": lk.get("framing"),
            "n_inliers": lk.get("n_inliers"), "detail": lk.get("detail") or ""})
    return out


def _placements_of(group: dict, uid: str) -> list[dict]:
    pl = group.get("placements")
    recs: list = []
    if isinstance(pl, dict):
        recs = list(pl.get(uid) or [])
    elif isinstance(pl, list):
        recs = [r for r in pl if isinstance(r, dict) and (
            r.get("panel_id") in (uid, uid.split(":")[-1])
            or len(group.get("panels", [])) == 1)]
    out = []
    for r in recs:
        if not isinstance(r, dict):
            continue
        page = r.get("page")
        if page is not None and (isinstance(page, bool) or not isinstance(page, (int, float)) or int(page) < 1):
            continue
        bbox = r.get("bbox")
        out.append({**r, "page": int(page) if page is not None else None,
                    "bbox": [float(v) for v in bbox] if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None,
                    "figure_label": r.get("figure_label")})
    return out


def _targets(item_id: str, panels: list[dict]) -> list[dict]:
    """One `pdf_bbox` target per placement, the shape `locators.py` emits and
    `PdfPane.tsx` jumps to. A panel with no page gets NO target: the pane
    then says so rather than inventing page 1."""
    out = []
    for side, p in enumerate(panels):
        for k, pl in enumerate(p.get("placements") or []):
            if not pl.get("page"):
                continue  # publisher images have identity, but no PDF page
            tid = f"{item_id}:{'ab'[side] if side < 2 else side}:{k}"
            boxes = []
            if pl.get("bbox"):
                x0, y0, x1, y1 = pl["bbox"]
                if pl.get("page_size") and pl.get("page_rotation"):
                    # PdfPane lays boxes over the displayed (rotated) page.
                    # Retain unrotated source geometry on the placement.
                    w, h = pl["page_size"]
                    r = pl["page_rotation"] % 360
                    points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                    points = [((h-y, x) if r == 90 else (w-x, h-y) if r == 180
                               else (y, w-x) if r == 270 else (x, y)) for x, y in points]
                    x0, y0 = min(x for x, y in points), min(y for x, y in points)
                    x1, y1 = max(x for x, y in points), max(y for x, y in points)
                boxes = [{"page": pl["page"], "x0": x0, "y0": y0, "x1": x1, "y1": y1, "tid": tid}]
            out.append({
                "id": tid, "passage_key": f"{item_id}:pg{pl['page']}",
                "kind": "pdf_bbox", "label": f"{'AB'[side] if side < 2 else side} p. {pl['page']}",
                "page": pl["page"], "boxes": boxes,
                "confidence": "bbox" if boxes else "page",
                "method": "placement_bbox" if boxes else "placement_page",
                "paper_dir": p.get("paper_dir"),
                "document_path": pl.get("document_path"),
                "bbox_kind": pl.get("bbox_kind"),
                "coordinate_system": "displayed_page_points",
                "polygon": pl.get("polygon"),
            })
    return out


_XREF_RE = re.compile(r"xref(\d+)")


def fill_bboxes_from_pdf(items: list[dict], notes: list[str]) -> int:
    """Give a page-only placement its box from the PDF itself.

    The cross-paper index records where a panel is PRINTED only as a page:
    MEASURED 2026-09-08 on the discovery corpus, all 90 cross-paper targets
    were page-only, so the pane opened the 2012 paper at the top of page 5
    and the reviewer had to scroll to find Figure 3. The panel uid names the
    image's xref, and PyMuPDF answers `get_image_rects(xref)` in the same
    top-left PDF points the within-paper placements already use (verified
    against the Nature Medicine pair: identical to the harvest's boxes), so
    the box is recoverable without touching the index. A placement filled
    here says so (`bbox_source`), and when the same xref is placed more than
    once on the page the first rectangle is taken and the count is recorded
    -- a reviewer must be able to tell a measured box from a recovered one.
    Returns the number of placements filled; a missing PyMuPDF fills none
    and writes one note, never a silent zero."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        notes.append("PyMuPDF absent: page-only placements keep no box")
        return 0
    docs: dict[tuple, Any] = {}
    filled = 0
    try:
        for it in items:
            touched = False
            heads = {pp.get("dir"): pp for pp in it.get("papers") or [] if isinstance(pp, dict)}
            for p in it.get("panels") or []:
                m = _XREF_RE.search(str(p.get("uid") or ""))
                head = heads.get(p.get("paper_dir"))
                if not m or not head or not head.get("pdf") or not head.get("path"):
                    continue
                for pl in p.get("placements") or []:
                    if pl.get("bbox"):
                        continue
                    key = (head["path"], head["pdf"])
                    doc = docs.get(key)
                    if doc is None:
                        try:
                            doc = fitz.open(Path(head["path"]) / head["pdf"])
                        except Exception:  # noqa: BLE001 -- unreadable PDF: no box, said below
                            doc = False
                        docs[key] = doc
                    if not doc:
                        continue
                    try:
                        rects = doc[int(pl["page"]) - 1].get_image_rects(int(m.group(1)))
                    except Exception:  # noqa: BLE001
                        continue
                    if not rects:
                        continue
                    r = rects[0]
                    pl["bbox"] = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
                    pl["bbox_source"] = ("pymupdf_xref" if len(rects) == 1
                                         else f"pymupdf_xref_first_of_{len(rects)}")
                    filled += 1
                    touched = True
            if touched:
                it["targets"] = _targets(it["id"], it["panels"])
    finally:
        for doc in docs.values():
            if doc:
                doc.close()
    return filled


# ---------------------------------------------------------------------------
# Within-paper items
# ---------------------------------------------------------------------------

def _within_items(paper_dir: Path, materialise: bool, notes: list[str], root: Path | None = None,
                  *, findings: dict | None = None) -> list[dict]:
    from .image_forensics.complete import detection_gaps
    from .image_forensics.evidence import enrich_panel, scope
    from .image_forensics.review_media import needs_animation
    if findings is None:
        findings = _read_json(paper_dir / "image_duplication_findings.json")
    if not isinstance(findings, dict):
        return []
    groups = [g for g in (findings.get("duplicate_groups") or []) if isinstance(g, dict)]
    if not groups:
        return []
    # The queue must expose extraction failures too, not just search limits.
    # Historical absence of clone coverage remains unknown; it does not prove
    # that a recorded search failed or that the complete profile was requested.
    explicit_gaps = [gap for gap in detection_gaps(findings)
                     if not isinstance(gap, dict) or gap.get('reason') != 'search coverage absent']
    manifest = _read_json(paper_dir / "panels" / "review" / "review_manifest.json") or {}
    exhibits = {}
    for e in (manifest.get("groups") or []) if isinstance(manifest, dict) else []:
        if not isinstance(e, dict):
            continue
        # `findings_index` is the group's position in `duplicate_groups`,
        # which is how `idx` below is numbered. `group_index` counts only
        # STANDING groups (it is the artifact filename's number) and is a
        # different sequence on any paper with a cleared group; it is the
        # fallback for manifests written before 2026-09-08 only.
        key = e.get("findings_index")
        if not isinstance(key, int):
            key = e.get("group_index")
        if isinstance(key, int):
            exhibits[key] = e
    if (paper_dir / "review.json").exists() and not isinstance(_read_json(paper_dir / "review.json"), dict):
        raise ValueError(f"review file is unreadable: {paper_dir / 'review.json'}")
    review = load_review(paper_dir)
    decisions = (review.get("issues") or {}) if isinstance(review, dict) else {}
    head = _paper_head(paper_dir)
    paper_rel = paper_dir.relative_to(root).as_posix() if root else paper_dir.name
    head["dir"] = paper_rel
    labels_all = {lab for g in groups for lab in (g.get("figure_labels") or []) if lab}
    caps = _captions(paper_dir, labels_all, notes)
    try:
        from .image_forensics.figure_context import figure_key
    except Exception:  # noqa: BLE001
        figure_key = lambda s: s  # noqa: E731

    items = []
    document_caps: dict[tuple[str, str], dict] = {}
    wanted_all = {k for k in (figure_key(label) for label in labels_all) if k}
    sources_ledger, sources_state = _read_figure_sources(paper_dir, notes)
    for i, g in enumerate(groups):
        idx = i + 1
        # Retain context candidates for mandatory AI screening. Publication is
        # decided centrally by build_items, never by detector classification.
        source_id = f"IMGDUP-{idx}"
        item_id = f"within:{paper_rel}:{source_id}"
        panels = []
        for uid in g.get("panels") or []:
            pls = _placements_of(g, uid)
            lab = next((pl.get("figure_label") for pl in pls if pl.get("figure_label")), None)
            key = figure_key(lab) if lab else None
            image, why = _panel_image(paper_dir, uid, materialise)
            panels.append({
                "uid": uid, "paper_dir": paper_rel,
                "image": image, "image_unavailable_reason": why,
                "placements": pls, "figure_label": lab, "caption_key": key,
                "caption": (caps.get(key) or {}).get("caption") if key else None,
                "caption_source": (caps.get(key) or {}).get("source") if key else None,
                "caption_locator": {k: (caps.get(key) or {}).get(k) for k in ("path", "page")},
            })
        panels = [enrich_panel(paper_dir, p) for p in panels]
        from .image_forensics.figure_context import resolve_document_captions
        for panel in panels:
            key = figure_key(panel.get("figure_label"))
            document = panel.get("document") or {}
            cache_key = (str(document.get("role") or "unknown"),
                         str(document.get("path") or ""))
            if cache_key not in document_caps:
                try:
                    document_caps[cache_key], _ = resolve_document_captions(
                        paper_dir, document, wanted_all)
                except Exception as exc:  # noqa: BLE001 -- evidence gap, not a clean caption
                    notes.append(f"{paper_dir.name}: document caption failed for "
                                 f"{panel.get('uid')} ({type(exc).__name__}: {exc})")
                    document_caps[cache_key] = {}
            scoped = document_caps[cache_key]
            cap = scoped.get(key) if key else None
            panel["caption_key"] = scope(paper_rel,
                                         (panel.get("document") or {}).get("path", ""), key)
            panel["caption"] = cap.caption if cap else None
            panel["caption_source"] = cap.source if cap else None
            panel["caption_locator"] = ({"path": cap.path, "page": cap.page}
                                          if cap else {})
        for panel in panels:
            panel["figure_sources"] = _figure_sources_for(sources_ledger, sources_state,
                                                          figure_key(panel.get("figure_label")))
        ex = exhibits.get(idx) or {}
        # The detector's stats with the manifest's review-time measurements
        # (the unaligned control) laid over them -- built BEFORE the rank,
        # because the rank has to see them. The first wiring merged them into
        # the item and ranked the raw group: the control was written, shown,
        # and never consumed by the one rule it exists to move.
        measurements = {**(g.get("match_stats") or {}),
                        **(ex.get("measurements") or {})}
        rank = rank_group({**g, "match_stats": measurements})
        rank["n_inliers"] = measurements.get("n_inliers")
        rec = decisions.get(f"image:{source_id}") or decisions.get(source_id)
        items.append({
            "id": item_id, "kind": "within", "source_id": source_id,
            "paper": head, "papers": [head],
            "group_index": idx, "detector_kind": g.get("kind"),
            "coverage_status": "incomplete" if explicit_gaps else "unknown",
            "sentence": g.get("sentence") or "",
            "figure_labels": list(g.get("figure_labels") or []),
            "spans_figures": bool(g.get("spans_figures")),
            "figure_attribution": g.get("figure_attribution", "unresolved"),
            "source_identity": g.get("source_identity"),
            "captions": {
                **{p["caption_key"]: {"caption": p["caption"], "source": p.get("caption_source"),
                                      "locator": p.get("caption_locator")}
                   for p in panels if p.get("caption")},
            },
            "panels": panels,
            "targets": _targets(item_id, panels),
            "measurements": measurements,
            "adjudication": g.get("adjudication"),
            "cleared": g.get("duplication_evidence") is False,
            "rank": rank,
            "exhibit": ex.get("exhibit_png"),
            "video": (ex.get("video_mp4") if needs_animation(g)[0] else None),
            "video_revision": (f"{ex['video_render'].get('revision')}-"
                               f"{ex['video_render'].get('citation_sha')}"
                               if ex.get("video_render") else None),
            # passed | failed | not_measured, from the manifest; None on a
            # manifest written before the control existed.
            "exhibit_gate": ex.get("exhibit_gate"),
            "decision": (dict(rec) if isinstance(rec, dict) and rec.get("decision") else None),
        })
    return items


# ---------------------------------------------------------------------------
# Cross-paper items
# ---------------------------------------------------------------------------

def _cross_hash(a_uid: str, b_uid: str) -> str:
    return hashlib.sha1("|".join(sorted((a_uid, b_uid))).encode()).hexdigest()[:10]


def _side(side: dict, materialise: bool, caps_cache: dict, notes: list[str]) -> dict:
    pdir = Path(str(side.get("paper_dir") or ""))
    labels = [x for x in (side.get("figure_labels") or []) if x]
    try:
        from .image_forensics.figure_context import figure_key
    except Exception:  # noqa: BLE001
        figure_key = lambda s: s  # noqa: E731
    key = figure_key(labels[0]) if labels else None
    cache_key = (pdir, tuple(sorted(labels)))
    if pdir.is_dir() and cache_key not in caps_cache:
        caps_cache[cache_key] = _captions(pdir, labels, notes)
    caps = caps_cache.get(cache_key) or {}
    uid = str(side.get("panel_uid") or side.get("panel_id") or "")
    image = side.get("image_relpath")
    why = None
    if not image and pdir.is_dir() and uid:
        image, why = _panel_image(pdir, uid, materialise)
    pages = [p for p in (side.get("pages") or []) if isinstance(p, int) and p >= 1]
    from .image_forensics.evidence import enrich_panel
    return enrich_panel(pdir, {
        "uid": uid, "paper_dir": pdir.name, "paper_path": pdir.as_posix(),
        "image": image,
        "placements": [{"page": p, "bbox": None, "figure_label": labels[0] if labels else None}
                       for p in pages],
        "figure_label": labels[0] if labels else None, "caption_key": key,
        "caption": (caps.get(key) or {}).get("caption") if key else None,
        "caption_source": (caps.get(key) or {}).get("source") if key else None,
        "caption_locator": {k: (caps.get(key) or {}).get(k) for k in ("path", "page")},
        "image_unavailable_reason": side.get("image_unavailable_reason") or why,
    })


def _cross_items(paper_dirs: list[Path], materialise: bool, ledger: dict, notes: list[str], root: Path | None = None) -> list[dict]:
    seen: set[str] = set()
    items = []
    caps_cache: dict = {}
    for d in paper_dirs:
        obj = _read_json(d / "panels" / "review" / "cross_paper_matches.json")
        if not isinstance(obj, dict):
            continue
        for m in obj.get("matches") or []:
            if not isinstance(m, dict):
                continue
            a, b = m.get("this_side") or {}, m.get("other_side") or {}
            a_uid, b_uid = str(a.get("panel_uid") or ""), str(b.get("panel_uid") or "")
            if not a_uid or not b_uid:
                continue
            h = _cross_hash(a_uid, b_uid)
            if h in seen:
                continue
            seen.add(h)
            pa, pb = _side(a, materialise, caps_cache, notes), _side(b, materialise, caps_cache, notes)
            if root is not None:
                try:
                    for panel in (pa, pb):
                        panel["paper_dir"] = Path(panel["paper_path"]).resolve().relative_to(root.resolve()).as_posix()
                        from .image_forensics.evidence import enrich_panel
                        panel.update(enrich_panel(Path(panel["paper_path"]), panel))
                except ValueError:
                    notes.append("cross-paper item outside this project was withheld")
                    continue
            names = sorted((pa["paper_dir"], pb["paper_dir"]))
            item_id = f"cross:{names[0]}:{names[1]}:{h}"
            source_id = f"XPAPER-{h}"
            ms = m.get("measurements") or {}
            g = {"kind": "cross_paper_image_reuse", "match_stats": ms, "spans_figures": False,
                 "duplication_evidence": m.get("reuse_evidence"),
                 "adjudication": m.get("adjudication")}
            rank = rank_group(g)
            rank["n_inliers"] = ms.get("n_inliers")
            rank["score"] += 1          # a different paper is a caption boundary and then some
            rank["reasons"].append("the same picture in two different papers")
            heads = [_paper_head(Path(pa["paper_path"])) if Path(pa["paper_path"]).is_dir() else {"dir": pa["paper_dir"]},
                     _paper_head(Path(pb["paper_path"])) if Path(pb["paper_path"]).is_dir() else {"dir": pb["paper_dir"]}]
            for head, panel in zip(heads, (pa, pb)):
                head["dir"] = panel["paper_dir"]
            rec = ledger.get(item_id)
            if rec is None:
                for hp in (pa, pb):
                    if Path(hp["paper_path"]).is_dir():
                        rv = load_review(Path(hp["paper_path"]))
                        r = ((rv.get("issues") or {}) if isinstance(rv, dict) else {}).get(f"image:{source_id}")
                        if isinstance(r, dict) and r.get("decision"):
                            rec = dict(r)
                            break
            items.append({
                "id": item_id, "kind": "cross", "source_id": source_id,
                "paper": heads[0], "papers": heads,
                "group_index": None, "detector_kind": "cross_paper_image_reuse",
                "sentence": (f"The same image in two papers: {pa['paper_dir']} "
                             f"{pa['figure_label'] or ''} and {pb['paper_dir']} "
                             f"{pb['figure_label'] or ''} ({ms.get('n_inliers')} keypoints, "
                             f"rotation {ms.get('rotation_deg')}, scale {ms.get('scale')})."),
                "figure_labels": [x for x in (pa["figure_label"], pb["figure_label"]) if x],
                "spans_figures": True,
                "direction": m.get("direction"),
                "captions": {p["caption_key"]: {"caption": p["caption"], "paper": p["paper_dir"]}
                             for p in (pa, pb) if p.get("caption_key") and p.get("caption")},
                "panels": [pa, pb],
                "targets": _targets(item_id, [pa, pb]),
                "measurements": ms,
                "adjudication": m.get("adjudication"),
                "cleared": m.get("reuse_evidence") is False,
                "rank": rank,
                "exhibit": None, "video": None,
                "decision": rec,
            })
    return items


# ---------------------------------------------------------------------------
# Ledger and decisions
# ---------------------------------------------------------------------------

def read_ledger(project_root: Path) -> dict[str, dict]:
    """Last record per item id."""
    path = Path(project_root) / LEDGER
    out: dict[str, dict] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("item"):
                out[str(rec["item"])] = rec
    except OSError:
        pass
    return out


def write_decision(project_root: str | Path, item_id: str, decision: str,
                   reviewer: str, note: str | None = None) -> dict[str, Any]:
    from .atomicio import file_lock
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError("no such project")
    # Order: image transaction -> individual review -> index. Screening
    # reconciliation starts only after the individual review lock is released.
    with file_lock(root / ".image_track" / "review.lock"):
        return _persist_decision(root, item_id, decision, reviewer, note)


def _persist_decision(project_root: str | Path, item_id: str, decision: str,
                   reviewer: str, note: str | None = None) -> dict[str, Any]:
    """Persist one human decision. Returns what was written and where."""
    project_root = Path(project_root)
    if decision not in IMAGE_DECISIONS:
        raise ValueError(f"decision must be one of {sorted(IMAGE_DECISIONS)}, not {decision!r}")
    if not str(reviewer or "").strip():
        raise ValueError("a reviewer name is required")
    parts = item_id.split(":")
    if not ((parts[0] == "within" and len(parts) == 3) or
            (parts[0] == "cross" and len(parts) == 4)):
        raise ValueError(f"not an item id: {item_id!r}")
    # Validate every destination BEFORE the first write, including symlinks.
    destinations = []
    for rel in parts[1:-1]:
        candidate = Path(rel)
        if (not rel or "\\" in rel or candidate.is_absolute()
                or any(x in ("..", ".") for x in rel.split("/"))):
            raise ValueError("item path must be inside the project")
        paper = (project_root / candidate).resolve()
        if paper == project_root or not paper.is_relative_to(project_root):
            raise ValueError("item path escapes the project")
        if not paper.is_dir():
            raise FileNotFoundError(f"no such paper directory: {paper}")
        destinations.append(paper)
    if parts[0] == "within":
        doc = _read_json(destinations[0] / "image_duplication_findings.json") or {}
        match = re.fullmatch(r"IMGDUP-([1-9][0-9]*)", parts[-1])
        if not match or int(match[1]) > len(doc.get("duplicate_groups") or []):
            raise ValueError("unknown image item")
    else:
        known = _cross_items(destinations, False, {}, [], project_root)
        if not any(it["id"] == item_id for it in known):
            raise ValueError("unknown cross-paper item")
    rec = {"decision": decision, "reviewer": reviewer, "at": _now()}
    if note and str(note).strip():
        rec["note"] = str(note).strip()
    written: list[str] = []
    if parts[0] == "within" and len(parts) == 3:
        paper_dir = project_root / parts[1]
        if not paper_dir.is_dir():
            raise FileNotFoundError(f"no such paper directory: {paper_dir}")
        write_review(paper_dir, {"issues": {f"image:{parts[2]}": rec}})
        written.append(str(paper_dir / "review.json"))
    elif parts[0] == "cross" and len(parts) == 4:
        source_id = f"XPAPER-{parts[3]}"
        for name in (parts[1], parts[2]):
            paper_dir = project_root / name
            if paper_dir.is_dir():
                write_review(paper_dir, {"issues": {f"image:{source_id}": rec}})
                written.append(str(paper_dir / "review.json"))
        path = project_root / LEDGER
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"item": item_id, **rec}) + "\n")
        written.append(str(path))
    else:
        raise ValueError(f"not an item id: {item_id!r}")
    # Best-effort mirror to the findings database, as review-write does.
    mirrored = []
    try:
        from . import db_push as _db
        for w in written:
            if w.endswith("review.json"):
                mirror = _db.mirror_review(Path(w).parent)
                mirrored.append(mirror)
                if mirror.get("error"):
                    _db.record_pending(project_root, Path(w).parent, mirror["error"])
                from .image_forensics.screening_reconcile import reconcile_paper
                mirrored.append(reconcile_paper(Path(w).parent, push=bool(_db.resolve_db_url())))
    except Exception as exc:  # noqa: BLE001 -- the file is master
        mirrored.append({"error": f"{type(exc).__name__}: {exc}"})
    _patch_cache(project_root, item_id, rec)
    return {"item": item_id, **rec, "written": written, "db_mirror": mirrored}


def _patch_cache(project_root: Path, item_id: str, rec: dict) -> bool:
    """Update one item's decision in the cached feed, if a cache exists."""
    path = Path(project_root) / CACHE
    obj = _read_json(path)
    if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
        return False
    hit = False
    for it in obj["items"]:
        if isinstance(it, dict) and it.get("id") == item_id:
            it["decision"] = dict(rec)
            hit = True
    if hit:
        obj["counts"] = dict(obj.get("counts") or {})
        obj["counts"]["decided"] = sum(1 for it in obj["items"] if it.get("decision"))
        from .atomicio import atomic_write_text
        atomic_write_text(path, json.dumps(obj, default=str))
    return hit


def manifest_stamp(project_root: str | Path) -> float:
    """The newest `review_manifest.json` mtime under the project: the one
    thing a rebuilt exhibit pass changes that the cached feed must notice.
    Until 2026-09-08 the cache had no validity key at all, so a corpus whose
    exhibits had just been re-rendered kept serving the old items."""
    newest = 0.0
    try:
        for p in Path(project_root).glob("*/panels/review/review_manifest.json"):
            try:
                newest = max(newest, p.stat().st_mtime)
            except OSError:
                continue
    except OSError:
        pass
    return newest


def write_cache(project_root: str | Path, **kw) -> dict[str, Any]:
    from .atomicio import file_lock
    with file_lock(Path(project_root) / ".image_track" / "review.lock"):
        return _build_and_publish_cache(project_root, **kw)


def _build_and_publish_cache(project_root: str | Path, **kw) -> dict[str, Any]:
    # Review lock is acquired by callers before the screening lock. Screening
    # writers release their ledger lock before asking for a feed rebuild.
    from .image_forensics.screening import ledger_lock
    with ledger_lock(Path(project_root)):
        return _build_consistent_cache(project_root, **kw)


def _build_consistent_cache(project_root: str | Path, **kw) -> dict[str, Any]:
    """Build the feed and cache it under the project. Returns the feed."""
    root = Path(project_root)
    from .image_forensics.screening import LEDGER as SCREEN_LEDGER
    for attempt in range(2):
        before = source_snapshot(root)
        reviews_before = decision_snapshot(root, before)
        ledger_before = (root / SCREEN_LEDGER).stat().st_mtime_ns if (root / SCREEN_LEDGER).exists() else None
        out = build_items(root, **kw)
        after = source_snapshot(root)
        ledger_after = (root / SCREEN_LEDGER).stat().st_mtime_ns if (root / SCREEN_LEDGER).exists() else None
        reviews_after = decision_snapshot(root, after)
        if before == after and reviews_before == reviews_after and ledger_before == ledger_after:
            break
    else:
        raise RuntimeError("image evidence changed during the rebuild; retry after the writer finishes")
    out["manifest_stamp"] = manifest_stamp(root)
    out["screening_sources"] = _snapshot_digest(after)
    out["cache_version"] = 3
    out["screening_code"] = _screening_code()
    out["paper_sources"] = {p["dir"]: after[p["dir"]]
                            for it in out["items"] for p in it["papers"]
                            if p.get("dir") in after}
    out["review_sources"] = reviews_after
    out["checked_at"] = time.time()
    path = root / CACHE
    path.parent.mkdir(parents=True, exist_ok=True)
    from .atomicio import atomic_write_text
    atomic_write_text(path, json.dumps(out, default=str))
    out["cache"] = path.as_posix()
    return out


def read_cache(project_root: str | Path) -> Optional[dict]:
    """The cached feed, or None when there is none or it predates a manifest
    on disk. A cache with no stamp is from before stamps: it is refused once
    when any manifest exists (one rebuild, never a stale item) and accepted
    when none does, since then there is nothing to be stale against."""
    obj = _read_json(Path(project_root) / CACHE)
    if not (isinstance(obj, dict) and isinstance(obj.get("items"), list)):
        return None
    from .image_forensics.screening import POLICY, LEDGER
    if (obj.get("screening_policy") != POLICY
            or obj.get("screening_policies") != _screening_policies()
            or obj.get("screening_code") != _screening_code()):
        return None
    if obj.get("screening_sources") != screening_source_stamp(Path(project_root)):
        return None
    ledger = Path(project_root) / LEDGER
    ledger_stamp = ledger.stat().st_mtime_ns if ledger.exists() else None
    if obj.get("screening_stamp") != ledger_stamp:
        return None
    if any(i.get("video") and "video_revision" not in i for i in obj["items"]):
        return None  # rebuild legacy feeds so browsers request the repaired clip
    current = manifest_stamp(project_root)
    stamp = obj.get("manifest_stamp")
    if not isinstance(stamp, (int, float)):
        # A cache from before stamps. With no manifest on disk there is
        # nothing it could be stale against; with one, refuse it once.
        return obj if current == 0.0 else None
    return None if stamp < current else _overlay_decisions(Path(project_root), obj)


def paper_source_stamp(paper: Path) -> str:
    from .image_forensics.screening import source_files
    paths = source_files(paper)
    for name in ("image_duplication_findings.json", "metadata.json", "figures/figures.json",
                 "panels/panel_index.json", "panels/image_track_status.json",
                 "panels/review/review_manifest.json", "panels/review/cross_paper_matches.json"):
        paths.add(paper / name)
    paths.update(paper.glob("panels/**/*.png"))
    rows = []
    for path in paths:
        try:
            st = path.stat()
            if path.is_file():
                rows.append((path.relative_to(paper).as_posix(), st.st_size, st.st_mtime_ns))
        except FileNotFoundError:
            rows.append((path.relative_to(paper).as_posix(), None, None))
    return hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()


def source_snapshot(root: Path) -> dict[str, str]:
    from .discovery import iter_paper_dirs
    return {p.relative_to(root).as_posix(): paper_source_stamp(p) for p in iter_paper_dirs(root)}


def _snapshot_digest(snapshot: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(snapshot.items())).encode()).hexdigest()


def screening_source_stamp(root: Path) -> str:
    return _snapshot_digest(source_snapshot(root))


def _overlay_decisions(root: Path, obj: dict) -> dict:
    """Review state is cheap, authoritative and separate from evidence freshness."""
    ledger = read_ledger(root)
    reviews = {}
    for it in obj["items"]:
        decision = ledger.get(it["id"]) if it["kind"] == "cross" else None
        for head in it["papers"]:
            rel = head["dir"]
            if rel not in reviews:
                path = root / rel / "review.json"
                if path.exists() and not isinstance(_read_json(path), dict):
                    raise ValueError(f"review file is unreadable: {path}")
                reviews[rel] = load_review(root / rel).get("issues", {})
            if decision is None:
                decision = reviews[rel].get("image:" + it["source_id"])
        it["decision"] = decision if isinstance(decision, dict) and decision.get("decision") else None
    # Preserve the publication rule: human rejection removes an accusation.
    obj["items"] = [it for it in obj["items"]
                    if not str((it.get("decision") or {}).get("decision") or "").startswith("false_positive")]
    obj["counts"] = _item_counts(obj["items"])
    return obj


def decision_snapshot(root: Path, papers: Iterable[str]) -> dict:
    out = {}
    for rel in papers:
        try:
            st = (root / rel / "review.json").stat()
            out[rel] = [st.st_size, st.st_mtime_ns]
        except FileNotFoundError:
            out[rel] = None
    return out


def refresh_cache(root: str | Path) -> dict:
    """Refresh discovery only for changed evidence; decisions reproject the
    affected papers, including a previously rejected item accepted again."""
    from .atomicio import file_lock, atomic_write_text
    from .image_forensics.screening import published_items
    root = Path(root)
    with file_lock(root / ".image_track" / "review.lock"):
        validated = read_cache(root)
        raw = _read_json(root / CACHE)
        if validated is None or not isinstance(raw.get("review_sources"), dict):
            return _build_and_publish_cache(root)
        reviews = decision_snapshot(root, raw["review_sources"])
        changed = {rel for rel in reviews if reviews[rel] != raw["review_sources"].get(rel)}
        if changed:
            sources = source_snapshot(root)
            if _snapshot_digest(sources) != raw["screening_sources"]:
                return _build_and_publish_cache(root)
            notes = []
            related = [it for it in raw["items"] if any(p["dir"] in changed for p in it["papers"])]
            for rel in sorted(changed):
                related.extend(_within_items(root / rel, False, notes, root))
            # Either side's index can contain a cross-paper item. Only cross
            # manifests are read here; unrelated within-paper groups are not built.
            related.extend(it for it in _cross_items([root / p for p in reviews], False, read_ledger(root), notes, root)
                           if any(p["dir"] in changed for p in it["papers"]))
            candidates = list({it["id"]: it for it in related}.values())
            overlay = _overlay_decisions(root, {"items": candidates})
            fresh = published_items(root, overlay["items"])
            fill_bboxes_from_pdf(fresh, notes)
            raw["items"] = [it for it in raw["items"] if not any(p["dir"] in changed for p in it["papers"])] + fresh
            raw["items"].sort(key=lambda it: sort_key(it["rank"]))
            raw["notes"] = list(dict.fromkeys([*raw.get("notes", []), *notes]))
            if sources != source_snapshot(root):
                return _build_and_publish_cache(root)
            raw["paper_sources"].update({p["dir"]: sources[p["dir"]]
                                          for it in fresh for p in it["papers"]})
        raw["review_sources"] = reviews
        raw["checked_at"] = time.time()
        raw["counts"] = _item_counts(raw["items"])
        atomic_write_text(root / CACHE, json.dumps(raw, default=str))
        return _overlay_decisions(root, raw)


def _screening_code() -> str:
    from .image_forensics.screening import (CLONE_POLICY, CLONE_SCHEMA, CLONE_SYSTEM,
                                             POLICY, SCHEMA, SYSTEM)
    from .image_forensics.evidence import code_stamp
    return hashlib.sha256(json.dumps([POLICY, SYSTEM, SCHEMA, CLONE_POLICY,
                                      CLONE_SYSTEM, CLONE_SCHEMA, code_stamp()],
                                     sort_keys=True).encode()).hexdigest()


def _screening_policies() -> dict:
    from .image_forensics.screening import CLONE_POLICY, POLICY
    return {"pair": POLICY, "clone": CLONE_POLICY}


def read_fast_cache(root: str | Path) -> Optional[dict]:
    """Check only published papers. Discovery is refreshed separately, never
    substituted for validation of the evidence currently being displayed."""
    root = Path(root)
    obj = _read_json(root / CACHE)
    from .image_forensics.screening import POLICY, LEDGER, published_items
    if not isinstance(obj, dict) or obj.get("cache_version") != 3:
        return None
    ledger_stamp = (root / LEDGER).stat().st_mtime_ns if (root / LEDGER).exists() else None
    if (obj.get("screening_policy") != POLICY
            or obj.get("screening_policies") != _screening_policies()
            or obj.get("screening_code") != _screening_code()):
        return None
    ledger_changed = obj.get("screening_stamp") != ledger_stamp
    if ledger_changed and ledger_stamp is None:
        return None
    stale = set()
    for rel, expected in obj.get("paper_sources", {}).items():
        try:
            paper = (root / rel).resolve()
            if not paper.is_relative_to(root.resolve()) or paper_source_stamp(paper) != expected:
                stale.add(rel)
        except OSError:
            stale.add(rel)
    obj["items"] = [it for it in obj["items"]
                    if all(p["dir"] not in stale and p["dir"] in obj["paper_sources"] for p in it["papers"])]
    if ledger_changed:
        # Recheck existing rows against current decisions; a revoked finding
        # must disappear immediately. Discover new rows in the background.
        obj["items"] = published_items(root, obj["items"])
    obj["refresh_needed"] = ledger_changed or bool(stale) or time.time() - obj.get("checked_at", 0) > 30
    if stale:
        obj["notes"] = [*obj.get("notes", []), "Changed or unreadable evidence was withheld while the feed refreshes."]
    return _overlay_decisions(root, obj)


def _item_counts(items: list[dict]) -> dict:
    return {
        "items": len(items), "within": sum(it["kind"] == "within" for it in items),
        "cross": sum(it["kind"] == "cross" for it in items),
        "cleared": sum(bool(it["cleared"]) for it in items),
        "unexplained": sum((it.get("adjudication") or {}).get("verdict") == "unexplained" for it in items),
        "decided": sum(bool(it.get("decision")) for it in items),
        "papers": len({p["dir"] for it in items for p in it["papers"] if p.get("dir")}),
    }


# ---------------------------------------------------------------------------
# The one-image summary (PubPeer-ready)
# ---------------------------------------------------------------------------

#: Corpus-level, not per-paper: a cross-paper item belongs to no single
#: paper directory, and the queue already keeps its corpus state here.
SUMMARY_DIR = Path(".image_track") / "summary"


def item_slug(item_id: str) -> str:
    """A filename-safe name for one item, stable across calls."""
    return re.sub(r"[^\w.\-]+", "_", str(item_id))[:120]


def summary_figure_for_item(project_root: str | Path, item_id: str,
                            *, rebuild: bool = False) -> dict:
    """Render (or reuse) the single summary PNG for one review item.

    The cache is keyed by the item slug under `.image_track/summary/` and
    reused only while it is newer than every panel PNG it was drawn from --
    a re-harvested panel must not keep serving yesterday's pixels.
    """
    root = Path(project_root)
    feed = read_cache(root)
    items = (feed or {}).get("items") or []
    item = next((it for it in items if isinstance(it, dict)
                 and it.get("id") == item_id), None)
    if item is None:
        # No cache, or an item the cache predates: build the feed (which
        # also refreshes the queue's cache) and look again.
        feed = write_cache(root)
        item = next((it for it in feed["items"] if it.get("id") == item_id), None)
    if item is None:
        return {"error": f"no such image item in this corpus: {item_id}"}
    out = root / SUMMARY_DIR / f"{item_slug(item_id)}.png"
    if not rebuild and out.exists():
        try:
            fresh = out.stat().st_mtime
            # Presentation changes must invalidate legacy summary images too.
            from .image_forensics import review_media
            renderer_fresh = Path(review_media.__file__).stat().st_mtime <= fresh
            inputs = []
            heads = {p.get("dir"): p for p in item.get("papers") or []}
            for p in item.get("panels") or []:
                base = p.get("paper_path") or (heads.get(p.get("paper_dir"))
                                               or {}).get("path")
                if base and p.get("image"):
                    inputs.append((Path(base) / p["image"]).stat().st_mtime)
                    # A rewritten manifest changes the footer (the control),
                    # not the pixels; it must invalidate the PNG too.
                    man = Path(base) / "panels" / "review" / "review_manifest.json"
                    if man.exists():
                        inputs.append(man.stat().st_mtime)
            if renderer_fresh and inputs and all(m <= fresh for m in inputs):
                return {"png": str(out), "item": item_id, "cached": True}
        except OSError:
            pass  # a vanished input: fall through and redraw
    from .image_forensics.review_media import summary_figure
    result = summary_figure(item, out, corpus_root=root)
    if "png" in result:
        result.update(item=item_id, cached=False)
    return result


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_items(project_root: str | Path, *, materialise: bool = True,
                include_cleared: bool = True, include_candidates: bool = False) -> dict[str, Any]:
    """Every reviewable image item in a project, ranked, with decisions."""
    from .discovery import iter_paper_dirs
    root = Path(project_root)
    t0 = time.monotonic()
    dirs = iter_paper_dirs(root)
    ledger = read_ledger(root)
    items: list[dict] = []
    notes: list[str] = []
    for d in dirs:
        try:
            items.extend(_within_items(d, materialise, notes, root))
        except Exception as exc:  # noqa: BLE001 -- one paper never sinks the queue
            notes.append(f"{d.name}: within-paper items failed ({type(exc).__name__}: {exc})")
    try:
        items.extend(_cross_items(dirs, materialise, ledger, notes, root))
    except Exception as exc:  # noqa: BLE001
        notes.append(f"cross-paper items failed ({type(exc).__name__}: {exc})")
    from .image_forensics.screening import (LEDGER, POLICY, input_stamp, needs_escalation,
        policy_for, published_items, read_ledger as screening_ledger,
        terminal_evidence_block)
    active_candidates = [i for i in items if not i.get("cleared")]
    candidate_count = len(active_candidates)
    screened = screening_ledger(root).get("items", {})
    awaiting = sum(not (r := screened.get(i["id"])) or r.get("policy") != policy_for(i)
                   or (needs_escalation(r) and not terminal_evidence_block(r))
                   or r.get("inputs_stamp") != input_stamp(root, i)
                   for i in active_candidates)
    if not include_candidates:
        items = published_items(root, items)
    elif not include_cleared:
        items = [it for it in items if not it["cleared"]]
    try:
        n_boxed = fill_bboxes_from_pdf(items, notes)
        if n_boxed:
            notes.append(f"{n_boxed} page-only placement(s) given a box from the PDF by xref")
    except Exception as exc:  # noqa: BLE001
        notes.append(f"box recovery failed ({type(exc).__name__}: {exc})")
    items.sort(key=lambda it: sort_key(it["rank"]))
    counts = {
        "items": len(items),
        "within": sum(1 for it in items if it["kind"] == "within"),
        "cross": sum(1 for it in items if it["kind"] == "cross"),
        "cleared": sum(1 for it in items if it["cleared"]),
        "unexplained": sum(1 for it in items if (it.get("adjudication") or {}).get("verdict") == "unexplained"),
        "decided": sum(1 for it in items if it.get("decision")),
        "papers": len({p["dir"] for it in items for p in it["papers"] if p.get("dir")}),
    }
    return {"project": root.as_posix(), "built_at": _now(),
            "screening_policy": POLICY if not include_candidates else "audit-candidates",
            "screening_policies": _screening_policies(),
            "screening_stamp": (root / LEDGER).stat().st_mtime_ns if (root / LEDGER).exists() else None,
            "screening_progress": {"candidates": candidate_count, "awaiting_review": awaiting},
            "seconds": round(time.monotonic() - t0, 2),
            "counts": counts, "items": items, "notes": notes}


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1])
    result = refresh_cache(root) if "--refresh" in sys.argv[2:] else (read_fast_cache(root) or write_cache(root))
    print(json.dumps(result, default=str))

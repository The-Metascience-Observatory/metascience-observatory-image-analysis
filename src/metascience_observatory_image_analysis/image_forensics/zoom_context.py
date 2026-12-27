"""Explicit, pair-specific enlargement explanations; geometry alone is not one."""
from __future__ import annotations

import math
import re
from pathlib import Path

REVISION = 2
_RELATION = re.compile(
    r"(?:^|(?<=[.!?;]))\s*(?:panel\s+|\()(?P<detail>[A-Za-z])\)?\s*"
    r"(?:\(inset\)\s*)?(?:is\s+|shows?\s+|[:,]\s*)?(?:an?\s+|the\s+)?"
    r"(?:higher[- ]magnification|magnified|enlarged|enlargement|zoomed[- ]in)\s+"
    r"(?:view\s+|image\s+|detail\s+)?(?:of\s+)(?:the\s+)?"
    r"(?:boxed\s+|indicated\s+|outlined\s+)?(?:region\s+|area\s+)?"
    r"(?:in\s+|from\s+)?(?:panel\s+|\()(?P<overview>[A-Za-z])\)?", re.I)


def explained_zoom(stats: dict, panels: list[dict], passages: list[dict]) -> dict:
    """Only observed labels, a concrete common document and explicit linkage qualify."""
    unknown = {"status": "unresolved", "revision": REVISION}
    if len(panels) != 2:
        return {**unknown, "reason": "not_two_identified_panels"}
    a, b = panels
    doc = a.get("document", {}).get("id")
    figure = a.get("figure_identity", {}).get("normalized")
    if not doc or doc != b.get("document", {}).get("id") or not figure or figure != b.get("figure_identity", {}).get("normalized"):
        return {**unknown, "reason": "document_or_figure_identity_unresolved"}
    labels = [p.get("subfigure", {}) for p in panels]
    if any(x.get("status") != "observed" or not x.get("normalized") for x in labels):
        return {**unknown, "reason": "panel_labels_not_observed"}
    names = [x["normalized"].upper() for x in labels]
    if names[0] == names[1]:
        return {**unknown, "reason": "panel_labels_ambiguous"}
    scale = stats.get("scale")
    fractions = [stats.get("matched_frac_a"), stats.get("matched_frac")]
    if not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0 or any(not isinstance(x, (float, int)) or not math.isfinite(x) for x in fractions):
        return {**unknown, "reason": "zoom_geometry_unmeasured"}
    matches = []
    stated_directions = set()
    for passage in passages:
        if passage.get("document_id") != doc or passage.get("figure") != figure:
            continue
        for relation in _RELATION.finditer(passage.get("text", "")):
            detail, overview = relation["detail"].upper(), relation["overview"].upper()
            if {detail, overview} != set(names):
                continue
            remainder = passage.get("text", "")[relation.end():]
            clause = re.split(r"[.;!]", remainder, maxsplit=1)[0]
            locator = passage.get("locator") or {}
            if (re.search(r"\b(?:if|whether|may|might|could|cannot|not)\b|\?", clause, re.I)
                    or not locator.get("path")):
                return {**unknown, "reason": "explanation_qualified_or_unlocated"}
            stated_directions.add((detail, overview))
            i = names.index(detail)
            ratio = scale if i == 1 else 1 / scale
            # A detail is largely explained by the matched overview region.
            # A flip or substantial rotation needs a separate explanation.
            rotation = stats.get("rotation_deg")
            if rotation is None or not math.isfinite(rotation):
                continue
            rotation = abs((rotation + 180) % 360 - 180)
            if ratio < 1.2 or fractions[i] < .65 or fractions[1-i] > .8 or stats.get("flip") is not False or rotation > 5:
                continue
            matches.append({"detail": detail, "overview": overview,
                            "passage": passage.get("raw_passage", passage["text"]), "matched_text": relation[0],
                            "locator": passage.get("locator"), "source": passage.get("source")})
    if len(stated_directions) > 1:
        return {**unknown, "reason": "contradictory_explanations"}
    if not matches:
        return {**unknown, "reason": "no_pair_specific_compatible_explanation"}
    directions = {(m["detail"], m["overview"]) for m in matches}
    if len(directions) != 1:
        return {**unknown, "reason": "contradictory_explanations"}
    return {"status": "explained_zoom", "revision": REVISION, "evidence": matches,
            "document_id": doc, "figure": figure}


def pdf_relationship_passages(paper: Path, document: dict, figure: str) -> list[dict]:
    """Read explicitly figure-scoped prose from the panel's exact source PDF.

    A generic magnification sentence or an XML version's Figure 2 cannot supply
    a relationship for a PDF's Figure 2. Captions from native publisher/PMC
    images remain supplied by their XML/HTML-derived, document-scoped manifest.
    """
    from .figure_context import figure_key
    relative = document.get('path')
    if not relative or Path(relative).suffix.lower() != '.pdf':
        return []
    path = (paper / relative).resolve()
    if not path.is_relative_to(paper.resolve()) or not path.is_file():
        return []
    import fitz
    results = []
    with fitz.open(path) as pdf:
        for page in pdf:
            for block in page.get_text('blocks'):
                if len(block) > 6 and block[6] != 0:
                    continue
                raw = block[4]
                # Require the statement itself to name its figure, followed
                # by the explicit panel relationship. Store the whole passage
                # and the source box; normalization is only for parsing.
                text = ' '.join(raw.split())
                match = re.match(r'(?:In\s+)?(Fig(?:ure)?\.?\s+[A-Za-z]?\d+(?:[.\-]\d+)?)\s*[:,]\s*(.+)', text, re.I)
                if not match or figure_key(match[1]) != figure or not _RELATION.search(match[2]):
                    continue
                results.append({'text': match[2], 'raw_passage': raw, 'document_id': document['id'],
                    'figure': figure, 'source': 'source_document_pdf',
                    'locator': {'path': relative, 'page': page.number + 1, 'bbox': list(block[:4])}})
    return results


def annotate_groups(groups: list[dict], paper: Path) -> None:
    """Connect the resolver to measured panel identity and document-scoped captions."""
    from .evidence import enrich_panel
    panels, documents, prose = {}, {}, {}
    for group in groups:
        if group.get("kind") != "transformed_match" or len(group.get("panels", [])) != 2:
            continue
        contexts, passages = [], []
        for uid in group["panels"]:
            if uid not in panels:
                placements = group.get("placements", {}).get(uid, [])
                labels = {p.get("figure_label") for p in placements if p.get("figure_label")}
                panels[uid] = enrich_panel(paper, {"uid": uid, "paper_dir": paper.name,
                    "figure_label": next(iter(labels)) if len(labels) == 1 else None,
                    "placements": placements})
            panel = panels[uid]
            contexts.append(panel)
            doc = panel.get("document", {})
            key = doc.get("id")
            fig = panel.get("figure_identity", {}).get("normalized")
            if (key, fig) not in documents:
                try:
                    documents[key, fig] = caption_passages(paper, doc, fig)
                except (OSError, RuntimeError, ValueError) as exc:
                    documents[key, fig] = []
                    group.setdefault('context_gaps', []).append(f'zoom caption unavailable: {type(exc).__name__}: {exc}')
            passages.extend(documents[key, fig])
            if (key, fig) not in prose:
                try:
                    prose[key, fig] = pdf_relationship_passages(paper, doc, fig)
                except (OSError, RuntimeError, ValueError) as exc:
                    prose[key, fig] = []
                    group.setdefault('context_gaps', []).append(f'zoom prose unavailable: {type(exc).__name__}: {exc}')
            passages.extend(prose[key, fig])
        result = explained_zoom(group.get("match_stats", {}), contexts, passages)
        group["zoom_context"] = result
        if result["status"] == "explained_zoom":
            group["kind_before_zoom_context"] = group["kind"]
            group["kind"] = "explained_zoom"
            group["duplication_evidence"] = False
            group["match_stats"]["zoom_context"] = result
            group["sentence"] += " The source caption explicitly identifies this pair as an enlarged view; retained as context."


def caption_passages(paper: Path, document: dict, figure: str) -> list[dict]:
    """Use the live PDF's caption; derived sidecars may predate a replacement."""
    if not figure:
        return []
    relative = document.get('path') or ''
    if Path(relative).suffix.lower() == '.pdf':
        from .caption_context import pdf_caption_context
        path = (paper / relative).resolve()
        if not path.is_relative_to(paper.resolve()) or not path.is_file():
            return []
        stat = path.stat()
        cap = pdf_caption_context(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, figure)
        if not cap.get('normalized'):
            return []
        return [{'text': cap['normalized'], 'raw_passage': cap['raw'],
                 'document_id': document['id'], 'figure': figure, 'source': 'source_document_pdf',
                 'locator': {'path': relative, 'pages': cap['pages'], 'page': cap['pages'][0]}}]
    from .figure_context import resolve_document_captions
    cap = resolve_document_captions(paper, document, wanted={figure})[0].get(figure)
    return [] if cap is None else [{'text': cap.caption, 'document_id': document.get('id'),
        'figure': figure, 'source': cap.source, 'locator': {'path': cap.path, 'page': cap.page}}]


# ---------------------------------------------------------------------------
# A drawn box: the overview marks the region its enlargement shows.
# ---------------------------------------------------------------------------
#
# The caption route above needs words; many figures say it with a rectangle
# instead. MEASURED 2026-10-01 on the RW-veins batch: 5 of a random 100 queue
# items were an overview beside its own enlarged inset, the region outlined
# in the overview (solid, dashed, white, black or coloured). Geometry alone
# never qualifies -- an enlarged crop of one condition shown as another is
# real misconduct and has no box -- so the outline itself must be found,
# along at least three edges of where the enlargement sits in the overview.
#
# Calibrated on that sample (search 20% of the box's side, 35% of an edge
# drawn, ΔE 35): 4 of 4 boxed insets, 0 of 7 unboxed enlargements.

BOX_MIN_RATIO = 1.2          # enlargement factor, either direction
BOX_MAX_ROTATION_DEG = 5.0
BOX_MAX_REGION_FRAC = 0.6    # the boxed region is a part of the overview
BOX_MIN_DETAIL_FRAC = 0.5    # the match covers most of the enlargement
BOX_SEARCH_FRAC = 0.20
BOX_LINE_FRAC = 0.35
BOX_CONTRAST = 35.0          # CIELAB distance from both sides of the line
BOX_MAX_SPREAD = 25.0        # one colour along the edge


def _detail_in_overview(stats: dict, shape_a, shape_b):
    """('a'|'b' = the overview side, 4x2 corners of the enlargement's frame in
    the overview's pixels), or None when this is not an enlargement."""
    import numpy as np
    aff, scale = stats.get("affine"), stats.get("scale")
    if not aff or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        return None
    M = np.vstack([np.asarray(aff, float).reshape(2, 3), [0.0, 0.0, 1.0]])
    ha, wa = shape_a[:2]
    hb, wb = shape_b[:2]
    if scale >= BOX_MIN_RATIO:            # B is the enlargement
        frame, T, side = [[0, 0], [wb, 0], [wb, hb], [0, hb]], np.linalg.inv(M)[:2], "a"
    elif scale <= 1 / BOX_MIN_RATIO:      # A is the enlargement
        frame, T, side = [[0, 0], [wa, 0], [wa, ha], [0, ha]], M[:2], "b"
    else:
        return None
    pts = np.asarray(frame, float)
    return side, pts @ T[:, :2].T + T[:, 2]


def drawn_box_around(overview_bgr, corners) -> dict:
    """Is there an outline along the edges of `corners` in the overview?"""
    import cv2
    import numpy as np
    img = overview_bgr if overview_bgr.ndim == 3 else cv2.cvtColor(overview_bgr, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_BGR2LAB).astype(float)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    x0, y0 = float(corners[:, 0].min()), float(corners[:, 1].min())
    x1, y1 = float(corners[:, 0].max()), float(corners[:, 1].max())
    bw, bh = x1 - x0, y1 - y0
    if bw < 12 or bh < 12:
        return {"boxed": False, "reason": "region_too_small", "edges": {}}
    edges = {}
    for name, c, horizontal in (("top", y0, True), ("bottom", y1, True),
                                ("left", x0, False), ("right", x1, False)):
        lim = h if horizontal else w
        lo, hi = ((x0 + 0.08 * bw, x1 - 0.08 * bw) if horizontal
                  else (y0 + 0.08 * bh, y1 - 0.08 * bh))
        along = np.arange(int(max(0, lo)), int(min(w if horizontal else h, hi)))
        if c < -2 or c > lim + 1 or len(along) < 10:
            edges[name] = None
            continue
        search = max(3, int(round(BOX_SEARCH_FRAC * (bh if horizontal else bw))))
        best = 0.0
        for off in range(-search, search + 1):
            t = int(round(c + off))
            if t - 3 < 0 or t + 3 >= lim:
                continue
            if horizontal:
                line, s1, s2 = lab[t, along], lab[t - 3, along], lab[t + 3, along]
            else:
                line, s1, s2 = lab[along, t], lab[along, t - 3], lab[along, t + 3]
            on = ((np.linalg.norm(line - s1, axis=1) > BOX_CONTRAST)
                  & (np.linalg.norm(line - s2, axis=1) > BOX_CONTRAST))
            frac = float(on.mean())
            if on.sum() >= 5:
                ref = np.median(line[on], axis=0)
                if float(np.median(np.linalg.norm(line[on] - ref, axis=1))) > BOX_MAX_SPREAD:
                    frac = 0.0
            best = max(best, frac)
        edges[name] = round(best, 3)
    measured = [v for v in edges.values() if v is not None]
    boxed = len(measured) >= 3 and sum(v >= BOX_LINE_FRAC for v in measured) >= 3
    return {"boxed": boxed, "edges": edges,
            "region": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]}


def boxed_inset(stats: dict, a_bgr, b_bgr) -> dict:
    """An overview beside its own enlargement, the region outlined in the
    overview. Tri-state like the other context measurements: `boxed` True,
    False (measured, no outline), or `status: "abstained"` with the reason."""
    out = {"status": "abstained", "boxed": None, "basis": "drawn_box", "revision": REVISION}
    if a_bgr is None or b_bgr is None:
        return {**out, "reason": "no_pixels"}
    rotation = stats.get("rotation_deg")
    if stats.get("flip") or not isinstance(rotation, (int, float)) \
            or abs((rotation + 180) % 360 - 180) > BOX_MAX_ROTATION_DEG:
        return {**out, "reason": "flipped_or_rotated"}
    located = _detail_in_overview(stats, a_bgr.shape, b_bgr.shape)
    if located is None:
        return {**out, "reason": "not_an_enlargement"}
    side, corners = located
    overview = a_bgr if side == "a" else b_bgr
    detail_frac = stats.get("matched_frac" if side == "a" else "matched_frac_a")
    if not isinstance(detail_frac, (int, float)) or detail_frac < BOX_MIN_DETAIL_FRAC:
        return {**out, "reason": "match_covers_little_of_the_enlargement"}
    oh, ow = overview.shape[:2]
    region = ((corners[:, 0].max() - corners[:, 0].min())
              * (corners[:, 1].max() - corners[:, 1].min())) / float(oh * ow)
    if region > BOX_MAX_REGION_FRAC:
        return {**out, "reason": "region_is_most_of_the_overview"}
    found = drawn_box_around(overview, corners)
    return {**out, "status": "measured", "boxed": found["boxed"], "overview": side,
            "edges": found["edges"], "region": found.get("region"),
            "region_frac": round(float(region), 3)}

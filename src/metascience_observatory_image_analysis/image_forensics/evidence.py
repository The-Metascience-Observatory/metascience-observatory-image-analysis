"""Image identity and context, independent of the detector's retained answer.

PDF coordinates are unrotated PyMuPDF points, pages are ONE based, and crop
boxes are explicitly row/column pixel bounds. Never number subfigures by crop
order. Every approximation and failed reader remains visible to consumers.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from ..atomicio import atomic_write_text

VERSION = "image-evidence-v2"
MAIN_ROLES = {"main", "pmc_render", "publisher_render"}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _stat(path: Path) -> tuple:
    try:
        s = path.stat()
        return str(path.resolve()), s.st_size, s.st_mtime_ns, s.st_ctime_ns
    except OSError:
        return str(path.resolve()), None, None, None


@lru_cache(maxsize=2048)
def _hash(stamp: tuple) -> str | None:
    if stamp[1] is None:
        return None
    h = hashlib.sha256()
    with Path(stamp[0]).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_hash(path: Path) -> str | None:
    return _hash(_stat(path)) if path.is_file() else None


def code_stamp() -> str:
    return digest({name: file_hash(Path(__file__).with_name(name)) for name in
                   ("evidence.py", "figure_context.py", "screening_visuals.py", "screening.py",
                    "channel_merge.py", "channel_validation.py", "caption_context.py", "pair_context.py")})


@lru_cache(maxsize=512)
def _json(stamp: tuple) -> dict:
    if stamp[1] is None:
        return {}
    try:
        value = json.loads(Path(stamp[0]).read_text())
        return value if isinstance(value, dict) else {"read_error": f"{stamp[0]}: expected an object"}
    except (OSError, ValueError) as exc:
        return {"read_error": f"{stamp[0]}: {exc}"}


def scope(paper: str, document: str, figure: str | None) -> str:
    # JSON tuples do not collide when identifiers contain ':' or '/'.
    return json.dumps([paper, document, figure], ensure_ascii=False)


def inventory(paper: Path) -> dict:
    """Keep fetch-time exports separate from the detector's analytical pool."""
    manifests = []
    for path in sorted(paper.glob("*_images.json")):
        obj = _json(_stat(path))
        rows = obj.get("images")
        manifests.append({"path": str(path), "sha256": file_hash(path),
                          "image_records": len(rows) if isinstance(rows, list) else None,
                          "status": "unreadable" if obj.get("read_error") else "present",
                          "gap": obj.get("read_error")})
    index_path = paper / "panels/panel_index.json"
    index = _json(_stat(index_path))
    return {"raw_exports": manifests, "raw_export_status": "present" if manifests else "not_found",
            "analytical_index": str(index_path), "analytical_index_sha256": file_hash(index_path),
            "analytical_panels": len(index["panels"]) if isinstance(index.get("panels"), list) else None,
            "note": "Raw exports and analytical panels are different inventories; counts are not interchangeable."}


def normalise_subletter(raw: str) -> str | None:
    text = raw.strip().strip("()[]")
    text = text.replace("’", "′").replace("'", "′").replace("″", "′′")
    return text if re.fullmatch(r"[A-Za-z]′{0,2}", text) else None


_ROMAN_RE = re.compile(r"(?i)(?=[ivx]{2,7}$)x{0,3}(ix|iv|v?i{0,3})")
_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def classify_panel_label(raw: str | None) -> dict:
    """What KIND of printed label a word is, beside `normalise_subletter`.

    `normalise_subletter` is deliberately narrow -- screening's
    `expected_label` depends on it answering only "bare subletter or None"
    -- but None there was read as "no label" for panels plainly labelled
    `ii`, `2a`, `A*01:01`, `R444C` or `A₂` (CHANGELOG, internal collection:
    17 of 21 measured label mismatches). This names the kind instead of
    dropping the word. Kinds: `subletter` (a, (a), A′, A′′), `roman` (ii,
    iv), `alnum` (2a, a2), `allele` (A*01:01, DRB1*04:01), `mutation`
    (R444C), `subscript` (A₂), `none`. `normalized` is the canonical text
    for that kind, or None for `none`.
    """
    if raw is None:
        return {"kind": "none", "normalized": None}
    sub = normalise_subletter(str(raw))
    if sub:
        return {"kind": "subletter", "normalized": sub}
    text = str(raw).strip().strip("()[].,:;")
    text = text.replace("’", "′").replace("'", "′").replace("″", "′′")
    if not text:
        return {"kind": "none", "normalized": None}
    if _ROMAN_RE.fullmatch(text):
        return {"kind": "roman", "normalized": text.lower()}
    if re.fullmatch(r"[A-Z]{1,4}\d?\*\d{2,3}(:\d{2,3}){0,3}[NLSQ]?", text):
        return {"kind": "allele", "normalized": text.upper()}
    if re.fullmatch(r"[A-Z]\d{1,4}[A-Z*]", text):
        return {"kind": "mutation", "normalized": text.upper()}
    if re.fullmatch(r"[A-Za-z][₀-₉]{1,2}", text):
        return {"kind": "subscript", "normalized": text.translate(_SUBSCRIPT_DIGITS)}
    if re.fullmatch(r"(\d{1,2}[A-Za-z]|[A-Za-z]\d{1,2})′{0,2}", text):
        return {"kind": "alnum", "normalized": text.lower()}
    return {"kind": "none", "normalized": None}


def crop_polygon(box: list, size: tuple, matrix: list) -> list[list[float]]:
    """Map r0,c0,r1,c1 through the PDF image's full affine (including mirror)."""
    r0, c0, r1, c1 = box
    w, h = size
    if not (w > 0 and h > 0 and 0 <= c0 < c1 <= w and 0 <= r0 < r1 <= h):
        raise ValueError(f"crop {box} is outside parent {size}")
    a, b, c, d, e, f = matrix
    return [[a*x/w + c*y/h + e, b*x/w + d*y/h + f]
            for x, y in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))]


def _bounds(poly: list) -> list:
    return [min(p[0] for p in poly), min(p[1] for p in poly),
            max(p[0] for p in poly), max(p[1] for p in poly)]


@lru_cache(maxsize=512)
def _pdf_image(stamp: tuple, page: int, xref: int) -> dict:
    try:
        import fitz
        with fitz.open(stamp[0]) as doc:
            pg = doc[page - 1]
            rects = pg.get_image_rects(xref, transform=True)
            pix = fitz.Pixmap(doc, xref)
            return {"size": (pix.width, pix.height), "page_rotation": pg.rotation,
                    "page_size": [pg.cropbox.width, pg.cropbox.height],
                    "stream_sha256": hashlib.sha256(doc.extract_image(xref)["image"]).hexdigest(),
                    "rects": [(list(r), list(m)) for r, m in rects],
                    "words": [list(w[:5]) for w in pg.get_text("words")]}
    except Exception as exc:
        return {"error": f"PDF placement unavailable: {type(exc).__name__}: {exc}"}


def _document(paper: Path, panel: dict, record: dict) -> tuple[Path | None, dict]:
    doc = record.get("doc") or panel.get("document", {}).get("path")
    if not doc:
        uid = panel.get("uid", "")
        doc = uid.split(":xref")[0] if ":xref" in uid else None
    path = (paper / doc).resolve() if doc else None
    role = record.get("doc_role", "unknown")
    if doc in ("pmc_figures", "publisher_figures"):
        path = paper / doc / "manifest.json"
        role = "pmc_render" if doc == "pmc_figures" else "publisher_render"
    elif path and not path.exists() and role not in MAIN_ROLES:
        # Older indexes kept SI basenames. Resolve only a unique on-disk match.
        matches = [p for folder in ("supplements", "supplementary", "si", "sm")
                   for p in (paper/folder).rglob(path.name) if p.is_file()]
        if len(matches) == 1:
            path = matches[0].resolve()
    if path and role == "unknown":
        if path == (paper / (paper.name + ".pdf")).resolve():
            role = "main"
        elif any(p.lower() in ("supplements", "supplementary", "si", "sm") for p in path.parts):
            role = "supplement"
    try:
        relative = path.relative_to(paper.resolve()).as_posix() if path else "unknown"
    except ValueError:
        relative = str(path)
    return path, {"id": scope(panel.get("paper_dir", paper.name), relative, None),
                  "path": relative, "role": role,
                  "status": "present" if path and path.is_file() else "unavailable"}


def _labels(words: list, bbox: list | None, source: str) -> dict:
    if not bbox:
        return {"status": "unresolved", "raw": None, "normalized": None,
                "candidates": [], "reason": "No exact panel box"}
    x0, y0, x1, y1 = bbox
    candidates = []
    for w in words:
        cls = classify_panel_label(str(w[4]))
        # A roman numeral or `2a` inside the box is a printed label too, and
        # is recorded as a CANDIDATE (never `observed`); every other kind is
        # a gene, allele or mutation name, not a panel label.
        if cls["kind"] not in ("subletter", "roman", "alnum"):
            continue
        cx, cy = (w[0]+w[2])/2, (w[1]+w[3])/2
        # Only letters physically inside this panel count. Assigning the
        # nearest word routinely borrows a neighbouring panel's label.
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            candidates.append({"raw": w[4], "normalized": cls["normalized"],
                               "kind": cls["kind"], "bbox": list(w[:4]), "source": source})
    # Subletters decide the status exactly as before; the other kinds only
    # speak when no subletter is printed in the box, and then at most as a
    # candidate -- a panel that was `observed A` beside a stray `ii` must not
    # become ambiguous.
    letters = [x for x in candidates if x["kind"] == "subletter"]
    deciding = letters or candidates
    single = len({x["normalized"] for x in deciding}) == 1
    return {"status": "observed" if single and letters and source == "pdf_text" else
                      "candidate" if single else "ambiguous" if candidates else "unresolved",
            "raw": deciding[0]["raw"] if single else None,
            "normalized": deciding[0]["normalized"] if single else None,
            "candidates": candidates, "source": source,
            "reason": "Verify against the parent figure; crop order is not a label"}


def _place(base: dict, info: dict, crop: list | None) -> list[dict]:
    """One recorded placement -> every exact occurrence of it on the page.

    Shared by `enrich_panel` (live PDF) and `panel_identity.build_identity`
    (the persisted sidecar) so the two cannot compute different polygons.
    `info` is `_pdf_image`'s shape, possibly `{"error": ...}`; `base` already
    carries `bbox_kind`, `parent_bbox` and the placement's page.
    """
    if info.get("error"):
        base["geometry_gap"] = info["error"]
    rects = info.get("rects", [])
    if rects and base["parent_bbox"]:
        # Match this placement, not the first occurrence of this xref.
        target = base["parent_bbox"]
        rects = [(r, m) for r, m in rects
                 if max(abs(a-b) for a, b in zip(r, target)) < 1.0]
    placements = []
    if not rects:
        if crop:
            base["crop_bbox"] = None
            base["geometry_gap"] = base.get("geometry_gap") or "Parent transform not recoverable"
        base["subfigure"] = _labels([], None, "unavailable")
        placements.append(base)
    for rect, matrix in rects:
        here = deepcopy(base)
        here.update(parent_bbox=rect, transform=matrix, parent_size=list(info["size"]),
                    page_size=info["page_size"],
                    page_rotation=info["page_rotation"], bbox_source="pymupdf_xref")
        box = crop or [0, 0, info["size"][1], info["size"][0]]
        try:
            poly = crop_polygon(box, info["size"], matrix)
            here.update(bbox=_bounds(poly), crop_bbox=_bounds(poly) if crop else None,
                        polygon=poly, bbox_kind="crop_exact" if crop else "stream_exact")
        except ValueError as exc:
            here.update(bbox=rect, crop_bbox=None, geometry_gap=str(exc))
        here["subfigure"] = _labels(info["words"], here.get("crop_bbox") or
                                    (here.get("bbox") if not crop else None), "pdf_text")
        placements.append(here)
    return placements


@lru_cache(maxsize=512)
def _sidecar_state(sidecar_stamp: tuple, index_stamp: tuple, pdf_stamp: tuple,
                   document_path: str) -> tuple:
    """(status, reason) for the identity sidecar against THIS PDF and index,
    computed once per (sidecar, index, PDF) triple -- every panel of a paper
    shares one answer."""
    from .panel_identity import check_identity
    paper = Path(sidecar_stamp[0]).parent.parent
    return tuple(check_identity(paper, document_path).values())


def _sidecar(paper: Path, document_path: str, source: Path) -> tuple[dict | None, str | None, dict]:
    """The usable sidecar for this document, or (None, named gap, why)."""
    from .panel_identity import identity_path, read_identity
    path = identity_path(paper)
    status, reason = _sidecar_state(_stat(path), _stat(paper / "panels/panel_index.json"),
                                    _stat(source), document_path)
    state = {"status": status, "reason": reason, "path": "panels/panel_identity.json"}
    if status == "usable":
        return read_identity(paper), None, state
    return None, {"absent": "identity_sidecar_absent",
                  "stale": "identity_sidecar_stale"}.get(status, "identity_sidecar_unreadable"), state


def enrich_panel(paper: Path, panel: dict) -> dict:
    """Cached enrichment used by both the workbench and paid screens."""
    p = deepcopy(panel)
    index = _json(_stat(paper / "panels/panel_index.json"))
    rec = next((r for r in index.get("panels", []) if r.get("uid") == p["uid"]), {})
    source, document = _document(paper, p, rec)
    p["document"] = document
    p["identity_version"] = VERSION
    if not p.get("figure_label"):
        p["figure_label"] = next(iter(rec.get("figure_labels") or []), None)
    p["acquisition"] = rec.get("acquisition") or "unknown"
    p["stream_sha256"] = rec.get("content_sha256") or None
    p["crop_box"] = rec.get("crop_box")
    p["crop_coordinate_system"] = "parent_pixels_r0_c0_r1_c1"
    # Strips a `tile_composite` was pasted from (None for every other channel).
    p["member_panel_ids"] = rec.get("member_panel_ids")
    p["parent_uid"] = (f"{'render_region' if p['uid'].startswith('render_region:') else rec.get('doc')}:{rec['parent_panel_id']}"
                       if rec.get("parent_panel_id") else None)
    p["identity_gaps"] = [index["read_error"]] if index.get("read_error") else []
    if not rec:
        p["identity_gaps"].append("Panel index record unavailable; original stream identity unknown")
    parent = next((r for r in index.get("panels", []) if r.get("uid") == p["parent_uid"]), {})
    p["parent_image"] = parent.get("image_path") or None
    meta = _json(_stat(paper / "metadata.json"))
    p["doi"] = meta.get("doi") or meta.get("DOI")
    raw = p.get("placements") or rec.get("placements") or []
    if not raw:
        raw = [{"page": pg, "bbox": None, "figure_label": p.get("figure_label")}
               for pg in rec.get("pages", [])]
    placements = []
    xref = re.search(r":xref(\d+)", p["uid"])
    pdf_backed = bool(source and source.suffix.lower() == ".pdf" and xref)
    # The persisted sidecar (`panels/panel_identity.json`) is consulted
    # FIRST, and only while it was built from the PDF and index on disk
    # now; otherwise the live PDF is read as before and the gap is named,
    # so a replaced PDF is a stated fact rather than a quiet degradation.
    sidecar, sidecar_gap, sidecar_state = (_sidecar(paper, document["path"], source)
                                           if pdf_backed else (None, None, None))
    if sidecar is not None and p["uid"] not in (sidecar.get("panels") or {}):
        sidecar, sidecar_gap = None, "identity_sidecar_no_record"
        sidecar_state = {**sidecar_state, "status": "no_record",
                         "reason": f"{p['uid']} is not in the sidecar's panels"}
    if sidecar_state is not None and sidecar_state["status"] != "absent":
        # Only when a sidecar EXISTS: with none on disk the panel is
        # byte-identical to before, plus the one named gap.
        p["identity_sidecar"] = sidecar_state
    for pl in raw:
        base = deepcopy(pl)
        base.update(document_id=document["id"], document_path=document["path"],
                    coordinate_system="pymupdf_unrotated_points", page_base=1)
        crop = p["crop_box"]
        base["bbox_kind"] = "parent_approximate" if crop else "recorded"
        base["parent_bbox"] = pl.get("parent_bbox") or pl.get("bbox")
        if sidecar is not None and pl.get("page"):
            from .panel_identity import placements_for
            hits = placements_for(sidecar, p["uid"], base)
            if hits:
                status = sidecar["panels"][p["uid"]].get("source_identity_status")
                if status:
                    p["source_identity_status"] = status
                for hit in hits:
                    here = deepcopy(base)
                    label = here.get("figure_label")
                    here.update(hit)
                    here["figure_label"] = label or hit.get("figure_label")
                    here["identity_source"] = "panels/panel_identity.json"
                    placements.append(here)
                continue
            sidecar_gap = sidecar_gap or "identity_sidecar_no_placement"
        info = (_pdf_image(_stat(source), pl["page"], int(xref[1]))
                if pdf_backed and pl.get("page") else {})
        expected_hash = parent.get("content_sha256") if crop else rec.get("content_sha256")
        if info.get("stream_sha256") and expected_hash:
            if info["stream_sha256"] != expected_hash:
                info = {"error": "Source stream differs from the retained detector input"}
                p["source_identity_status"] = "mismatch"
            else:
                p["source_identity_status"] = "verified_stream"
        placements.extend(_place(base, info, crop))
    if sidecar_gap and sidecar_gap not in p["identity_gaps"]:
        p["identity_gaps"].append(sidecar_gap)
    # A cross-paper page may name a stream printed repeatedly on the page.
    # Expand all occurrences and deduplicate, never select rects[0].
    p["placements"] = list({digest(pl): pl for pl in placements}.values())
    p["subfigure"] = (p["placements"][0]["subfigure"] if len(p["placements"]) == 1 else
                      {"status": "per_placement", "raw": None, "normalized": None})
    from .figure_context import figure_key
    p["figure_identity"] = {"raw": p.get("figure_label"),
                            "normalized": figure_key(p.get("figure_label"))}
    p["caption_key"] = scope(p.get("paper_dir", paper.name), document["path"],
                             p["figure_identity"]["normalized"])
    # Never borrow Figure 1 from the main article for Figure 1 in SI.
    if document["role"] not in MAIN_ROLES:
        p["caption"] = None
        p["caption_source"] = None
        if source and source.suffix.lower() == ".pdf" and source.is_file():
            caps, detail = _supplement_captions(_stat(source))
            cap = caps.get(p["figure_identity"]["normalized"])
            if cap:
                p["caption"], page = cap
                p["caption_source"] = "source_document_pdf"
                p["caption_locator"] = {"path": str(source), "page": page}
            else:
                p["identity_gaps"].append(f"Document caption unavailable: {detail}")
        else:
                p["identity_gaps"].append("Document-specific caption reader unavailable")
    p["caption_warnings"] = (["Letter followed by '=': possible PDF prime-glyph extraction error; "
                              "check the printed figure and caption."]
                             if re.search(r"\b[A-Za-z]=", p.get("caption") or "") else [])
    return p


@lru_cache(maxsize=128)
def _supplement_captions(stamp: tuple):
    from .figure_context import _captions_from_pdf
    return _captions_from_pdf(Path(stamp[0]))


@lru_cache(maxsize=256)
def _ocr(stamp: tuple) -> dict:
    from ..extraction.ocr import ocr_words
    answer = ocr_words(stamp[0])
    if "words" not in answer:
        return {"status": "unavailable", "error": answer.get("error", "OCR unavailable")}
    return {"status": "read", "engine": answer["engine"],
            "words": [[w.x, w.y, w.x+w.w, w.y+w.h, w.text] for w in answer["words"]]}


def add_ocr_labels(panel: dict) -> None:
    """Only unresolved crops get OCR; OCR observations are candidates, not facts."""
    if panel.get("subfigure", {}).get("status") == "observed":
        return
    path = Path(panel["path"])
    if not path.is_file():
        return
    from PIL import Image
    try:
        with Image.open(path) as im:
            w, h = im.size
        data = _ocr(_stat(path))
        panel["label_read"] = {k: v for k, v in data.items() if k != "words"}
        labels = _labels(data.get("words", []), [0, 0, w, h], "ocr_panel_pixels")
        panel["subfigure"] = labels
        panel["embedded_text"] = " ".join(w[4] for w in data.get("words", []))
    except Exception as exc:
        panel["label_read"] = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def _locator(root: Path, paper: Path, panel: dict, pl: dict, placement_index: int = 0) -> dict:
    """Render original page context with the candidate's actual region marked."""
    source = paper / panel["document"]["path"]
    key = digest([VERSION, file_hash(source), panel["uid"], pl])
    path = root / ".image_track/evidence/media" / f"{key}.png"
    if not path.exists():
        import fitz
        with fitz.open(source) as doc:
            pg = doc[pl["page"] - 1]
            # Use the same unrotated frame as the stored geometry.
            pg.set_rotation(0)
            poly = pl.get("polygon")
            if poly:
                pg.draw_polyline([fitz.Point(*x) for x in poly + [poly[0]]],
                                 color=(1, 0, 0), width=1.5, overlay=True)
            else:
                pg.draw_rect(fitz.Rect(pl["bbox"]), color=(1, 0.5, 0),
                             width=1.5, overlay=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            pg.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(path)
    return {"path": str(path.resolve()), "sha256": file_hash(path),
            "role": "placement_context", "uid": panel["uid"],
            "document_id": panel["document"]["id"], "page": pl["page"],
            "placement_index": placement_index,
            "bbox_kind": pl["bbox_kind"], "label": pl.get("figure_label"),
            "annotation": "red polygon = exact candidate; orange = approximate parent box"}


def _caption_page(root: Path, paper: Path, panel: dict, page: int | None = None) -> dict:
    """A caption on a separate PDF page must also reach the visual reviewer."""
    source = paper / panel["document"]["path"]
    page = page or panel["caption_locator"]["page"]
    key = digest([VERSION, file_hash(source), "caption_page", page])
    path = root / ".image_track/evidence/media" / f"{key}.png"
    if not path.exists():
        import fitz
        with fitz.open(source) as doc:
            pg = doc[page-1]
            pg.set_rotation(0)
            path.parent.mkdir(parents=True, exist_ok=True)
            pg.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(path)
    return {"path": str(path.resolve()), "sha256": file_hash(path),
            "role": "caption_context", "uid": panel["uid"],
            "document_id": panel["document"]["id"], "page": page,
            "label": panel.get("figure_label")}


def _parent_locator(root: Path, paper: Path, panel: dict) -> dict:
    """Mark a native publisher/SI figure when no PDF placement exists."""
    from PIL import Image, ImageDraw
    source = paper / panel["parent_image"]
    key = digest([VERSION, file_hash(source), panel["uid"], panel["crop_box"]])
    target = root / ".image_track/evidence/media" / f"{key}.png"
    with Image.open(source) as original:
        w, h = original.size
        poly = crop_polygon(panel["crop_box"], (w, h), [w, 0, 0, h, 0, 0])
        if not target.exists():
            marked = original.convert("RGB")
            ImageDraw.Draw(marked).line([tuple(p) for p in poly+[poly[0]]],
                                       fill="red", width=max(2, w//500))
            marked.thumbnail((2400, 2400))
            target.parent.mkdir(parents=True, exist_ok=True)
            marked.save(target)
    return {"path": str(target.resolve()), "sha256": file_hash(target),
            "role": "parent_context", "uid": panel["uid"], "document_id": panel["document"]["id"],
            "source_path": str(source), "source_size": [w, h], "crop_polygon_pixels": poly,
            "annotation": "red outline = candidate crop in original parent; context preview may be downscaled"}


def _document_text_context(summary: dict, paper: Path, document: dict) -> dict:
    """Keep figure citations only when their recorded file is this document.

    The paper-level resolver may prefer JATS even when the candidate came from
    the published PDF.  A Figure 1 citation from that XML is not evidence for
    the PDF's Figure 1 when an accepted manuscript was renumbered.  Methods may
    remain shared, but its own path is retained as provenance.
    """
    source = (paper / str(document.get("path") or "")).resolve()
    mentions = {}
    dropped = 0
    for key, records in (summary.get("mentions") or {}).items():
        kept = []
        for record in records:
            raw = record.get("path")
            try:
                same = bool(raw) and Path(raw).resolve() == source
            except (OSError, RuntimeError, ValueError):
                same = False
            if same:
                kept.append(record)
            else:
                dropped += 1
        if kept:
            mentions[key] = kept
    gaps = list(summary.get("gaps") or [])
    if dropped:
        gaps.append(
            f"{dropped} figure-citation mention(s) from another source document "
            "were withheld from this document's context"
        )
    return {"mentions": mentions, "methods": summary.get("methods") or {}, "gaps": gaps}


def build_packet(root: Path, item: dict, *, ocr: bool = True) -> dict:
    """The shared scientific evidence, before any model judgment is added."""
    from .figure_context import build_figure_context, figure_key, resolve_document_captions
    root = Path(root).resolve()
    panels, figures, context, captions = [], [], {}, {}
    paper_context = {}
    for name in sorted({p["paper_dir"] for p in item.get("panels", [])}):
        wanted = {figure_key(label) for p in item["panels"] if p["paper_dir"] == name
                  for label in [p.get("figure_label")] +
                  [pl.get("figure_label") for pl in p.get("placements", [])] if label}
        try:
            paper_context[name] = build_figure_context(root / name, wanted).summary()
        except Exception as exc:
            paper_context[name] = {"gaps": [f"Context unavailable: {type(exc).__name__}: {exc}"]}
    for original in item.get("panels", []):
        paper = root / original["paper_dir"]
        p = enrich_panel(paper, original)
        p["path"] = str((paper / (p.get("image") or "__missing__")).resolve())
        p["sha256"] = file_hash(Path(p["path"]))
        p["document"]["sha256"] = file_hash(paper / p["document"]["path"])
        p["figure"] = p.get("figure_label")  # existing screening_visuals contract
        doc_id = p["document"]["id"]
        key = p["figure_identity"]["normalized"]
        summary = (_document_text_context(
            paper_context[p["paper_dir"]], paper, p["document"])
            if p["document"]["role"] in MAIN_ROLES else
            {"gaps": list(p["identity_gaps"]), "mentions": {}, "methods": {}})
        try:
            doc_caps, doc_tried = resolve_document_captions(
                paper, p["document"], {key} if key else set())
        except Exception as exc:
            doc_caps, doc_tried = {}, [f"document caption resolver failed: {type(exc).__name__}: {exc}"]
        doc_caption_summary = {
            k: {"caption": rec.caption, "source": rec.source, "path": rec.path,
                "page": rec.page, "raw_label": rec.raw_label}
            for k, rec in doc_caps.items()}
        context[doc_id] = {k: summary[k] for k in
                           ("mentions", "methods", "gaps") if k in summary}
        context[doc_id]["captions"] = doc_caption_summary
        context[doc_id]["caption_sources_tried"] = doc_tried
        cap = (doc_caption_summary.get(key) or {}) if key else {}
        # The saved figure crop can outlive a replacement PDF. When the
        # selected caption came from that cache, reread the source PDF.
        if cap.get("source") in ("figures.json", "figures/figures.json"):
            source = paper / p["document"]["path"]
            if source.suffix.lower() == ".pdf" and source.is_file():
                fresh, detail = _supplement_captions(_stat(source))
                if key in fresh:
                    cap = {"caption": fresh[key][0], "page": fresh[key][1],
                           "source": "source_document_pdf", "path": str(source)}
                else:
                    p["identity_gaps"].append(f"Cached caption could not be rechecked: {detail}")
        if cap.get("caption"):
            p["caption"] = cap["caption"]
            p["caption_source"] = cap.get("source")
            p["caption_locator"] = {k: cap.get(k) for k in ("path", "page")}
            context[doc_id]["captions"] = {**context[doc_id].get("captions", {}), key: cap}
        p["caption_raw"] = p.get("caption")
        p["caption_normalized"] = " ".join((p.get("caption") or "").split()) or None
        source = paper / p["document"]["path"]
        if source.suffix.lower() == ".pdf" and source.is_file() and key:
            from .caption_context import pdf_caption_context
            st = source.stat()
            try:
                detail = pdf_caption_context(str(source), st.st_size, st.st_mtime_ns, st.st_ctime_ns, key)
            except Exception as exc:
                detail = {}
                p["identity_gaps"].append(f"Caption context failed: {type(exc).__name__}: {exc}")
            if detail:
                p.update(caption=detail["normalized"], caption_raw=detail["raw"],
                         caption_normalized=detail["normalized"],
                         caption_normalizations=detail["normalizations"],
                         caption_source="source_document_pdf",
                         caption_locator={"path": str(source), "page": detail["pages"][0],
                                         "pages": detail["pages"]})
            from .figure_context import caption_pointer
            if caption_pointer(p.get("caption") or ""):
                p.update(caption=None, caption_raw=None, caption_normalized=None)
                p["identity_gaps"].append("Caption continuation notice found, but the legend is unavailable")
        p["caption_warnings"] = (["A letter followed by '=' may be a PDF prime-glyph extraction error; "
                                  "consult the original caption and figure before interpreting channels."]
                                 if re.search(r"\b[A-Za-z]=", p.get("caption") or "") else [])
        if ocr:
            add_ocr_labels(p)
        label = p.get("subfigure", {}).get("normalized")
        p["caption_passages"] = [s for s in re.split(r"(?<=[.;])\s+", p.get("caption") or "")
                                 if label and re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w|[′'=])", s)]
        if p.get("caption"):
            captions[p["caption_key"]] = {
                "caption": p["caption_raw"], "normalized": p["caption_normalized"],
                "figure": key, "document_id": doc_id, "paper": p["paper_dir"],
                "source": p.get("caption_source"), "locator": p.get("caption_locator"),
                "warnings": p["caption_warnings"]}
        # Full figures are main-article artifacts unless their manifest
        # explicitly names another source. Never relabel them as SI.
        fj = _json(_stat(paper / "figures/figures.json"))
        wanted = {figure_key(pl.get("figure_label")) for pl in p["placements"]} | {key}
        for f in fj.get("figures", []):
            if (p["document"]["role"] != "main" or not f.get("image_path") or
                    figure_key(f.get("label")) not in wanted):
                continue
            path = paper / f["image_path"]
            if path.is_file():
                figures.append({"path": str(path.resolve()), "label": f["label"],
                                "document_id": doc_id, "role": "full_figure",
                                "sha256": file_hash(path), "page": f.get("page")})
        if p["document"]["role"] in ("pmc_render", "publisher_render"):
            manifest = _json(_stat(paper / p["document"]["path"]))
            for f in manifest.get("figures", []):
                if figure_key(f.get("figure_label") or f.get("label")) in wanted and f.get("file"):
                    path = (paper / p["document"]["path"]).parent / f["file"]
                    if path.is_file():
                        figures.append({"path": str(path.resolve()), "role": "full_figure",
                                        "document_id": doc_id, "label": f.get("figure_label"),
                                        "sha256": file_hash(path)})
        for placement_index, pl in enumerate(p["placements"]):
            if pl.get("bbox") and (paper / p["document"]["path"]).suffix.lower() == ".pdf":
                try:
                    figures.append(_locator(root, paper, p, pl, placement_index))
                except Exception as exc:
                    p["identity_gaps"].append(f"Placement context unavailable: {type(exc).__name__}: {exc}")
        locator = p.get("caption_locator") or {}
        for caption_page in locator.get("pages") or [locator.get("page")]:
            if (caption_page and source.suffix.lower() == ".pdf" and
                    caption_page not in {pl.get("page") for pl in p["placements"]}):
                try:
                    figures.append(_caption_page(root, paper, p, caption_page))
                except Exception as exc:
                    p["identity_gaps"].append(f"Caption page unavailable: {type(exc).__name__}: {exc}")
        if p.get("crop_box") and p.get("parent_image") and not any(
                pl.get("bbox_kind") == "crop_exact" for pl in p["placements"]):
            try:
                figures.append(_parent_locator(root, paper, p))
            except Exception as exc:
                p["identity_gaps"].append(f"Parent context unavailable: {type(exc).__name__}: {exc}")
        panels.append(p)
    return {"schema": VERSION, "code_sha256": code_stamp(), "id": item["id"], "panels": panels,
            "detector_kind": item.get("detector_kind"),
            "pair_scope": item.get("pair_scope") or
                          ("regions_within_one_panel"
                           if item.get("detector_kind") == "intra_panel_clone" else None),
            "source_inventory": {name: inventory(root/name) for name in paper_context},
            "captions": captions, "context": context,
            "figures": list({digest(f): f for f in figures}.values()),
            "measurements": item.get("measurements"),
            "source_identity": item.get("source_identity")}


def prepare_visuals(root: Path, packet: dict) -> dict:
    """Keep the original, parent/location and matching crops in one manifest."""
    from .screening_visuals import local_regions
    packet = deepcopy(packet)
    try:
        packet["localized_comparison"] = local_regions(
            packet, Path(root) / ".image_track/evidence/media")
    except Exception as exc:
        packet["localized_comparison"] = {"images": [], "gap": f"Local comparison unavailable: {exc}"}
    packet["attachments"] = attachments(packet)
    if packet.get("detector_kind") == "intra_panel_clone":
        packet["candidate_roles"] = [
            {"candidate": r["candidate"], "uid": packet["localized_comparison"].get("panel_uid"),
             "bbox": r["bbox"], "attachment_role": r["attachment_role"]}
            for r in packet["localized_comparison"].get("regions", [])]
    else:
        packet["candidate_roles"] = [
            {"candidate": str(i + 1), "uid": p["uid"], "path": p["path"],
             "placements": p.get("placements", [])}
            for i, p in enumerate(packet.get("panels", []))]
    return packet


def persist_packet(root: Path, packet: dict) -> dict:
    """Content-addressed packets survive reruns; no detector writes or new stamp."""
    sha = digest(packet)
    path = root / ".image_track/evidence" / f"{sha}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(packet, indent=2, ensure_ascii=False))
    return {"schema": VERSION, "path": str(path.resolve()), "sha256": sha}


def attachments(packet: dict) -> list[dict]:
    """One deduplicated delivery order, with every semantic role retained."""
    result = {}
    candidates = [(p, "candidate", p.get("uid")) for p in packet.get("panels", [])]
    candidates += [(f, f.get("role", "full_figure"), f.get("uid") or f.get("label"))
                   for f in packet.get("figures", [])]
    candidates += [(f, f.get("role", "localized_match"), f.get("uid") or f.get("role"))
                   for f in packet.get("localized_comparison", {}).get("images", [])]
    for rec, role, uid in candidates:
        path = rec.get("path")
        if not path:
            continue
        path = str(Path(path).resolve())
        asset = result.setdefault(path, {"id": f"attachment-{len(result)+1}", "path": path,
                                         "sha256": file_hash(Path(path)), "roles": []})
        asset["roles"].append({"role": role, "uid": uid, "document_id":
                                rec.get("document_id") or (rec.get("document") or {}).get("id"),
                               **{k: rec[k] for k in ("page", "placement_index", "label", "candidate",
                                                     "bbox", "boxes", "region_role") if k in rec}})
    return list(result.values())


def attach_to_command(cmd, packet: dict, backend: str) -> list[str]:
    paths = [a["path"] for a in packet.get("attachments", []) if a.get("sha256")]
    if backend == "codex":
        for path in dict.fromkeys(paths):
            cmd.argv += ["--image", path]
    return paths


def delivery(packet: dict, stage: dict, backend: str) -> dict:
    from .screening import delivered_images
    required = packet.get("attachments", [])
    read = delivered_images(stage.get("messages", []))
    missing = [a["path"] for a in required
               if not a.get("sha256") or file_hash(Path(a["path"])) != a["sha256"]
               or (backend != "codex" and str(Path(a["path"]).resolve()) not in read)]
    return {"complete": bool(required) and not missing and not stage.get("is_error", False),
            "missing": missing, "required": required, "read_paths": sorted(read),
            "method": "cli_attachments" if backend == "codex" else "successful_image_tool_results"}


def adjudication_bundle(findings: list[dict]) -> dict:
    """Load only the exact packets screened, retaining errors per finding."""
    packets, by_finding, errors = {}, {}, {}
    for f in findings:
        info = (f.get("inputs") or {}).get("ai_screening") or {}
        ref = info.get("evidence_packet")
        if not ref:
            continue
        fid = f.get("finding_id")
        try:
            packet = json.loads(Path(ref["path"]).read_text())
            if digest(packet) != ref["sha256"]:
                raise ValueError("screened evidence packet hash changed")
            packets[ref["sha256"]] = packet
            by_finding[fid] = ref["sha256"]
        except (OSError, ValueError, KeyError) as exc:
            errors[fid] = str(exc)
    assets = {}
    for packet in packets.values():
        for a in packet.get("attachments", []):
            assets[a["path"]] = a
    return {"packets": packets, "by_finding": by_finding, "errors": errors,
            "attachments": list(assets.values())}


def adjudication_receipts(bundle: dict, stage: dict, backend: str) -> dict:
    return {**{fid: delivery(bundle["packets"][key], stage, backend)
               for fid, key in bundle["by_finding"].items()},
            **{fid: {"complete": False, "error": err} for fid, err in bundle["errors"].items()}}

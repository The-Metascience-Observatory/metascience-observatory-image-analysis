"""Persisted panel identity: WHERE each harvested panel sits in its PDF.

`evidence.enrich_panel` used to recover every placement's geometry -- the
image rectangle, the affine transform, the crop polygon, the sub-panel
letter printed inside the box -- from the LIVE PDF at packet time. That is
correct while the PDF on disk is the one the detector read, and silently
wrong the moment it is replaced: a publisher re-fetch, a version-of-record
swapped for the accepted manuscript, a corrected supplement. Every crop then
degrades to `parent_approximate` with no statement of why, and a reviewer
reads "approximate parent location" as a property of the paper.

This module computes the same geometry ONCE, at build time, with the same
functions (`evidence.crop_polygon`, `evidence._bounds`, `evidence._labels`,
`evidence._place`), and writes it to `panels/panel_identity.json` keyed to
the sha256 of the PDF it was read from AND the sha256 of the panel index it
was built for. `enrich_panel` consults the sidecar first and, when either
input has changed, falls back to the live path and names the gap
(`identity_sidecar_stale` / `identity_sidecar_absent`), so a replaced PDF
is a stated fact rather than a quiet loss of precision.

NOT fingerprinted (deliberately outside `retain.FINGERPRINT_FILES`): the
sidecar changes no detector answer. It carries its own `code_sha`, like
`match_control`, so a reader can tell which code produced it. Every refusal
is a named state in the output; nothing here raises on an absent PDF, an
absent index or a mismatch.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from ..atomicio import atomic_write_text
from . import evidence as E

SCHEMA_VERSION = "1.0"
IDENTITY_NAME = "panel_identity.json"
PANEL_INDEX_NAME = "panel_index.json"

_XREF_RE = re.compile(r":xref(\d+)")


def code_sha() -> str:
    """sha256 of this module's source (16 hex chars), stored on every sidecar."""
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        return "unknown"


def identity_path(paper_dir: str | Path) -> Path:
    return Path(paper_dir) / "panels" / IDENTITY_NAME


# ---------------------------------------------------------------------------
# One open document per PDF, one `get_text("words")` per page
# ---------------------------------------------------------------------------


class _Document:
    """Per-document cache: pages are read once, xrefs decoded once."""

    def __init__(self, path: Path):
        self.path = path
        self.doc = None
        self.error: str | None = None
        self.pages: dict[int, dict] = {}
        self.xrefs: dict[int, dict] = {}
        try:
            import fitz
            self.doc = fitz.open(str(path))
        except Exception as exc:  # noqa: BLE001 -- a named state, never a crash
            self.error = f"PDF placement unavailable: {type(exc).__name__}: {exc}"

    def close(self) -> None:
        # Nothing is swallowed here: every placement has already been
        # computed by the time the handle is released, and a close that
        # raises is a real fault the caller should see.
        if self.doc is not None:
            self.doc.close()

    def _page(self, page: int) -> dict:
        if page not in self.pages:
            try:
                pg = self.doc[page - 1]
                self.pages[page] = {
                    "page_rotation": pg.rotation,
                    "page_size": [pg.cropbox.width, pg.cropbox.height],
                    "words": [list(w[:5]) for w in pg.get_text("words")],
                    "rects": {},
                }
            except Exception as exc:  # noqa: BLE001
                self.pages[page] = {"error": f"PDF placement unavailable: {type(exc).__name__}: {exc}"}
        return self.pages[page]

    def _xref(self, xref: int) -> dict:
        if xref not in self.xrefs:
            try:
                import fitz
                pix = fitz.Pixmap(self.doc, xref)
                self.xrefs[xref] = {
                    "size": (pix.width, pix.height),
                    "stream_sha256": hashlib.sha256(
                        self.doc.extract_image(xref)["image"]).hexdigest()}
            except Exception as exc:  # noqa: BLE001
                self.xrefs[xref] = {"error": f"PDF placement unavailable: {type(exc).__name__}: {exc}"}
        return self.xrefs[xref]

    def info(self, page: int, xref: int) -> dict:
        """The same shape `evidence._pdf_image` returns, from the caches."""
        if self.doc is None:
            return {"error": self.error or "PDF placement unavailable"}
        pg = self._page(page)
        if pg.get("error"):
            return {"error": pg["error"]}
        xi = self._xref(xref)
        if xi.get("error"):
            return {"error": xi["error"]}
        if xref not in pg["rects"]:
            try:
                rects = self.doc[page - 1].get_image_rects(xref, transform=True)
                pg["rects"][xref] = [(list(r), list(m)) for r, m in rects]
            except Exception as exc:  # noqa: BLE001
                return {"error": f"PDF placement unavailable: {type(exc).__name__}: {exc}"}
        return {"size": xi["size"], "page_rotation": pg["page_rotation"],
                "page_size": pg["page_size"], "stream_sha256": xi["stream_sha256"],
                "rects": pg["rects"][xref], "words": pg["words"]}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _skeleton(paper_dir: Path, status: str, **extra) -> dict:
    out = {"schema_version": SCHEMA_VERSION, "code_sha": code_sha(),
           "evidence_code_sha": (E.file_hash(Path(E.__file__)) or "unknown")[:16],
           "built_at": _now(), "paper_dir": paper_dir.name, "status": status,
           "built_from": {"panel_index_sha256": None, "pdf_sha256": {},
                          "occurrence_revision": None},
           "documents": {}, "panels": {},
           "counts": {"panels_indexed": 0, "panels_with_pdf_geometry": 0,
                      "panels_not_pdf_streams": 0, "panels_pdf_absent": 0,
                      "panels_without_placements": 0, "placements": 0,
                      "subfigure_observed": 0, "subfigure_candidate": 0,
                      "subfigure_unresolved": 0, "source_identity_mismatch": 0}}
    out.update(extra)
    return out


def build_identity(paper_dir: str | Path) -> dict:
    """Compute every PDF-backed panel's placements from the index + the PDF.

    Absent index, absent PDF and unreadable PDF are named states (in
    `status`, `documents[...]["status"]` and per-panel `status`), never
    exceptions. The polygon and label maths are `evidence`'s own functions,
    so a sidecar placement equals what `enrich_panel` would compute live.
    """
    paper_dir = Path(paper_dir)
    index_path = paper_dir / "panels" / PANEL_INDEX_NAME
    if not index_path.is_file():
        return _skeleton(paper_dir, "index_absent",
                         note=f"{index_path} does not exist; nothing to persist")
    index = E._json(E._stat(index_path))
    if index.get("read_error") or not isinstance(index.get("panels"), list):
        return _skeleton(paper_dir, "index_unreadable",
                         note=index.get("read_error") or f"{index_path}: no 'panels' list")
    out = _skeleton(paper_dir, "built")
    out["built_from"]["panel_index_sha256"] = E.file_hash(index_path)
    records = [r for r in index["panels"] if isinstance(r, dict) and r.get("uid")]
    by_uid = {r["uid"]: r for r in records}
    revisions = sorted({r.get("occurrence_revision") for r in records
                        if r.get("occurrence_revision") is not None})
    out["built_from"]["occurrence_revision"] = (
        revisions[0] if len(revisions) == 1 else revisions or None)
    counts = out["counts"]
    counts["panels_indexed"] = len(records)
    docs: dict[str, _Document | None] = {}

    def document(rel: str) -> _Document | None:
        if rel not in docs:
            path = (paper_dir / rel)
            entry = {"path": rel, "sha256": E.file_hash(path) if path.is_file() else None,
                     "status": "present" if path.is_file() else "absent"}
            out["built_from"]["pdf_sha256"][rel] = entry["sha256"]
            if path.is_file():
                d = _Document(path)
                if d.error:
                    entry["status"] = "unreadable"
                    entry["error"] = d.error
                docs[rel] = d
            else:
                docs[rel] = None
            out["documents"][rel] = entry
        return docs[rel]

    try:
        for rec in records:
            uid = rec["uid"]
            xref = _XREF_RE.search(uid)
            doc_rel = rec.get("doc") or (uid.split(":xref")[0] if ":xref" in uid else None)
            if not xref or not doc_rel or not str(doc_rel).lower().endswith(".pdf"):
                counts["panels_not_pdf_streams"] += 1
                continue
            crop = rec.get("crop_box")
            parent = (by_uid.get(f"{doc_rel}:{rec['parent_panel_id']}") or {}
                      if rec.get("parent_panel_id") else {})
            raw = rec.get("placements") or (parent.get("placements") if crop else None) or []
            if not raw:
                raw = [{"page": pg, "bbox": None,
                        "figure_label": next(iter(rec.get("figure_labels") or []), None)}
                       for pg in rec.get("pages") or []]
            entry = {"document": doc_rel, "crop_box": crop,
                     "parent_uid": f"{doc_rel}:{rec['parent_panel_id']}" if rec.get("parent_panel_id") else None,
                     "source_identity_status": None, "status": "built", "placements": []}
            if not raw:
                entry["status"] = "no_placements_recorded"
                counts["panels_without_placements"] += 1
                out["panels"][uid] = entry
                continue
            d = document(doc_rel)
            if d is None:
                entry["status"] = "pdf_absent"
                counts["panels_pdf_absent"] += 1
                out["panels"][uid] = entry
                continue
            expected_hash = parent.get("content_sha256") if crop else rec.get("content_sha256")
            for pl in raw:
                if not isinstance(pl, dict) or not pl.get("page"):
                    continue  # no page, no PDF geometry (a publisher render)
                base = {"occurrence_id": pl.get("occurrence_id"), "page": pl["page"],
                        "figure_label": pl.get("figure_label"),
                        "coordinate_system": "pymupdf_unrotated_points", "page_base": 1,
                        "bbox_kind": "parent_approximate" if crop else "recorded",
                        "parent_bbox": pl.get("parent_bbox") or pl.get("bbox")}
                info = d.info(int(pl["page"]), int(xref[1]))
                if info.get("stream_sha256") and expected_hash:
                    if info["stream_sha256"] != expected_hash:
                        info = {"error": "Source stream differs from the retained detector input"}
                        entry["source_identity_status"] = "mismatch"
                    else:
                        entry["source_identity_status"] = "verified_stream"
                entry["placements"].extend(E._place(base, info, crop))
            if entry["source_identity_status"] == "mismatch":
                counts["source_identity_mismatch"] += 1
            # A stream printed repeatedly on one page expands to every
            # occurrence; the same dedup rule as `enrich_panel`.
            entry["placements"] = list({E.digest(x): x for x in entry["placements"]}.values())
            counts["placements"] += len(entry["placements"])
            for x in entry["placements"]:
                st = (x.get("subfigure") or {}).get("status")
                key = {"observed": "subfigure_observed", "candidate": "subfigure_candidate"}.get(
                    st, "subfigure_unresolved")
                counts[key] += 1
            counts["panels_with_pdf_geometry"] += 1
            out["panels"][uid] = entry
    finally:
        for d in docs.values():
            if d is not None:
                d.close()
    return out


def write_identity(paper_dir: str | Path) -> Path:
    """Build and write `panels/panel_identity.json`; returns its path.

    Written whatever the build's `status`, so an absent PDF is a recorded
    fact on disk rather than the absence of a file that reads as
    "never built". A missing `panels/` directory is created."""
    paper_dir = Path(paper_dir)
    path = identity_path(paper_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(build_identity(paper_dir), indent=1, ensure_ascii=False))
    return path


def read_identity(paper_dir: str | Path) -> dict | None:
    """The sidecar as written, or None when absent or unreadable."""
    path = identity_path(paper_dir)
    if not path.is_file():
        return None
    data = E._json(E._stat(path))
    if not data or data.get("read_error") or "panels" not in data:
        return None
    return data


def check_identity(paper_dir: str | Path, document_path: str,
                   sidecar: dict | None = None) -> dict:
    """Is the sidecar usable for THIS document, right now?

    Returns `{"status": "usable" | "absent" | "stale" | "unreadable",
    "reason": ...}`. Stale means an input has changed since the build: the
    PDF (sha256) or the panel index (sha256) -- both are inputs, and a
    sidecar built for a previous segmentation would carry crop polygons for
    uids whose `crop_box` has since moved (LESSONS.md #10)."""
    paper_dir = Path(paper_dir)
    if sidecar is None:
        if not identity_path(paper_dir).is_file():
            return {"status": "absent", "reason": f"{identity_path(paper_dir)} does not exist"}
        sidecar = read_identity(paper_dir)
        if sidecar is None:
            return {"status": "unreadable", "reason": f"{identity_path(paper_dir)} could not be read"}
    if sidecar.get("schema_version") != SCHEMA_VERSION:
        return {"status": "stale",
                "reason": f"schema_version {sidecar.get('schema_version')!r} != {SCHEMA_VERSION!r}"}
    built = sidecar.get("built_from") or {}
    live_index = E.file_hash(paper_dir / "panels" / PANEL_INDEX_NAME)
    if built.get("panel_index_sha256") != live_index:
        return {"status": "stale", "reason": "panel index differs from the one the sidecar was built from"}
    recorded = (built.get("pdf_sha256") or {}).get(document_path)
    live_pdf = E.file_hash(paper_dir / document_path)
    if recorded is None or live_pdf is None or recorded != live_pdf:
        return {"status": "stale", "reason": (
            f"{document_path}: sidecar built from sha256 {str(recorded)[:12]}…, "
            f"live file is {str(live_pdf)[:12]}…")}
    return {"status": "usable", "reason": None}


def placements_for(sidecar: dict, uid: str, placement: dict) -> list[dict] | None:
    """The sidecar placements matching one recorded placement of `uid`.

    Matched by `occurrence_id` when both sides carry one, else by page and
    parent box (within 1 pt, the same tolerance as the live path); a
    placement with no box takes every sidecar placement on that page.
    Returns None when the sidecar has no record of this uid at all, and an
    empty list when it has the uid but not this placement -- different
    facts, and the caller names each."""
    entry = (sidecar.get("panels") or {}).get(uid)
    if entry is None:
        return None
    page = placement.get("page")
    occ = placement.get("occurrence_id")
    target = placement.get("parent_bbox") or placement.get("bbox")
    hits = []
    for x in entry.get("placements") or []:
        if x.get("page") != page:
            continue
        if occ and x.get("occurrence_id") and x["occurrence_id"] != occ:
            continue
        if target and x.get("parent_bbox") and \
                max(abs(float(a) - float(b)) for a, b in zip(x["parent_bbox"], target)) >= 1.0:
            continue
        hits.append(deepcopy(x))
    return hits


# ---------------------------------------------------------------------------
# Backfill: every paper in a corpus, free, idempotent
# ---------------------------------------------------------------------------


def _backfill_worker(item: tuple) -> dict:
    (paper_dir_str,) = item
    paper_dir = Path(paper_dir_str)
    try:
        path = write_identity(paper_dir)
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 -- one paper never stops the pass
        return {"paper": paper_dir.name, "error": f"{type(exc).__name__}: {exc}"}
    return {"paper": paper_dir.name, "status": data.get("status"),
            "counts": data.get("counts") or {},
            "documents": {k: v.get("status") for k, v in (data.get("documents") or {}).items()}}


def _backfill_line(row: dict) -> str:
    if row.get("error"):
        return f"{row['paper']}: ERROR {row['error']}"
    c = row.get("counts") or {}
    return (f"{row['paper']}: {row.get('status')} -- "
            f"{c.get('panels_with_pdf_geometry', 0)} panel(s) placed, "
            f"{c.get('placements', 0)} placement(s), "
            f"{c.get('subfigure_observed', 0)} letter(s) observed, "
            f"{c.get('panels_pdf_absent', 0)} without a PDF")


def backfill(corpus: str | Path, *, papers=None, workers: int = 1,
             progress=None) -> dict:
    """Write `panels/panel_identity.json` for every paper in `corpus` that has
    a panel index. Free, local, idempotent; touches no sweep stamp and no
    detector answer. Returns per-paper rows plus corpus counts -- every
    refusal state counted by name, because a paper whose PDF is missing is
    not a paper with no panels."""
    from concurrent.futures import ProcessPoolExecutor

    corpus = Path(corpus)
    dirs = [d for d in sorted(corpus.iterdir()) if d.is_dir()
            and (d / "panels" / PANEL_INDEX_NAME).exists()
            and (papers is None or d.name in papers)]
    items = [(str(d),) for d in dirs]
    rows: list[dict] = []
    if workers > 1 and len(items) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(_backfill_worker, items):
                rows.append(row)
                if progress:
                    progress(_backfill_line(row))
    else:
        for it in items:
            row = _backfill_worker(it)
            rows.append(row)
            if progress:
                progress(_backfill_line(row))
    statuses: dict[str, int] = {}
    totals: dict[str, int] = {}
    for r in rows:
        key = "error" if r.get("error") else str(r.get("status"))
        statuses[key] = statuses.get(key, 0) + 1
        for k, v in (r.get("counts") or {}).items():
            totals[k] = totals.get(k, 0) + int(v or 0)
    return {"papers": len(dirs),
            "written": sum(1 for r in rows if not r.get("error")),
            "built": statuses.get("built", 0),
            "index_absent": statuses.get("index_absent", 0) + statuses.get("index_unreadable", 0),
            "errors": statuses.get("error", 0),
            "statuses": statuses, "totals": totals, "rows": rows}

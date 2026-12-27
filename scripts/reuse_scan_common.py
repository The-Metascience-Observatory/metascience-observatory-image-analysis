"""Shared helpers for the cross-paper re-use TEST SCAN (scripts/reuse_scan_*.py).

Everything here reads the prepared shards and the PMC mirror; nothing writes
outside the scan's own output folder. Candidates only, never findings.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from metascience_observatory_image_analysis.image_forensics.reuse_paths import ReusePaths

PATHS = ReusePaths.configured()
SHARD_DIRS = PATHS.shards
MIRROR = PATHS.mirror
OUT = PATHS.root / "reuse_scan_v1"
STAGE0 = PATHS.root / "stage0" / "shared_files.tsv.gz"
GO_FILE = PATHS.root / "SCAN_GO"
PROBE_FLAG = 0.99
CLASS_NAMES = ["Blots", "Graphs", "Microscopy", "Body Imaging", "Flow Cytometry"]
ROUTES = ("blots", "microscopy", "sscd")
#: lowest floor = nomination floor. Read from the plan file's measured tables
#: (100k-panel pilot): wblot_overlap 0.736 admits 50% of planted blot copies;
#: micro_overlap 0.912 / 0.782 admit 50% / 80%; SSCD floors of corpus_candidates.
FLOORS = {"blots": (0.736, 0.80, 0.90), "microscopy": (0.782, 0.85, 0.912), "sscd": (0.60, 0.75, 0.90)}
KP_FLOORS = (2.0, 4.0, 8.0, 16.0)


def class_name(c: int) -> str:
    return CLASS_NAMES[c] if 0 <= c < len(CLASS_NAMES) else "untyped"


def route_of(c: int) -> str:
    return {0: "blots", 2: "microscopy"}.get(int(c), "sscd")


def confirm_rows(path: Path = None) -> list[dict]:
    """`confirm.jsonl`, one record per row: the last written (a retried
    `pixels_unavailable` row supersedes the first). Every reader goes here."""
    from metascience_observatory_image_analysis.image_forensics.reuse_scan_export import latest_per_row
    path = Path(path) if path else OUT / "confirm.jsonl"
    return latest_per_row([json.loads(line) for line in path.read_text().splitlines() if line.strip()])


def paper_of(key: str) -> int:
    return int(key.split(".", 1)[0][3:])


class Scan:
    """The collected panel table (reuse_scan_collect.py wrote it)."""

    def __init__(self, out: Path = OUT):
        self.out = out
        config = out / "shard_paths.json"
        if config.exists() and json.loads(config.read_text()) != [str(p) for p in SHARD_DIRS]:
            raise ValueError("Configured shard paths differ from the scan snapshot")
        z = np.load(out / "panels.npz")
        for k in z.files:
            setattr(self, k, z[k])
        meta = json.loads((out / "figures.json").read_text())
        self.chunks = meta["chunks"]            # [[dir index, chunk id], ...]
        self.fig_key = meta["fig_key"]
        self.fig_md5 = meta["fig_md5"]
        self.n = len(self.panel_fig)
        self.searched = self.panel_nonphoto < PROBE_FLAG

    def key(self, p: int) -> str:
        return self.fig_key[int(self.panel_fig[p])]

    def npz_path(self, p: int) -> Path:
        d, cid = self.chunks[int(self.panel_chunk[p])]
        return SHARD_DIRS[d] / f"{cid}.npz"


class ArticleKinds:
    """The KIND of a figure's article, for leaving out news items, editorials,
    commentaries, corrections, protocols and preprints (`corpus_article_kinds`).

    The shard row says it when the chunk was sealed with kinds; otherwise the
    preparation folder's `article_kinds.sqlite`
    (scripts/corpus_article_kinds_backfill.py); with neither the kind is
    UNKNOWN, the figure is kept and counted as `kind_unknown`."""

    def __init__(self, shard_dirs=SHARD_DIRS):
        import sqlite3
        self.sidecars = []
        for root in shard_dirs:
            path = Path(root).parent / "article_kinds.sqlite"
            self.sidecars.append(sqlite3.connect(f"file:{path}?mode=ro", uri=True) if path.is_file() else None)
        self.cache: dict = {}

    def of(self, d: int, row: dict) -> str:
        """`research`, an excluded kind, or `kind_unknown`."""
        if row.get("article_kind"):
            return row["article_kind"]
        article = row["key"].split("/", 1)[0]
        if (d, article) not in self.cache:
            found = None
            if self.sidecars[d] is not None:
                found = self.sidecars[d].execute("SELECT kind FROM article WHERE article = ?", (article,)).fetchone()
            self.cache[(d, article)] = found[0] if found else "kind_unknown"
        return self.cache[(d, article)]


def unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


_TAG = re.compile(r"\s+")


def _text(node) -> str:
    return _TAG.sub(" ", "".join(node.itertext())).strip() if node is not None else ""


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


XLINK = "{http://www.w3.org/1999/xlink}"


def article_info(article: str, mirror: Path = MIRROR) -> dict:
    """Front matter and figure captions of one mirrored article, from its XML.

    Missing XML gives {"xml": False}; nothing is inferred from absence."""
    from lxml import etree

    from metascience_observatory_image_analysis.image_forensics.pmc_oa_mirror import article_dir
    path = article_dir(mirror, article) / f"{article}.xml"
    try:
        root = etree.fromstring(path.read_bytes(), etree.XMLParser(
            recover=True, resolve_entities=False, huge_tree=True, no_network=True))
    except (OSError, etree.XMLSyntaxError):
        return {"xml": False}
    if root is None:
        return {"xml": False}
    info: dict = {"xml": True, "article_type": root.get("article-type") or ""}
    front = next((n for n in root.iter() if _local(n.tag) == "front"), root)
    ids, surnames, journal, title, years, related, subjects = {}, [], "", "", [], [], []
    for n in front.iter():
        t = _local(n.tag)
        if t == "article-id":
            ids.setdefault(n.get("pub-id-type") or "", (n.text or "").strip())
        elif t == "journal-title" and not journal:
            journal = _text(n)
        elif t == "article-title" and not title and _local(n.getparent().tag) == "title-group":
            title = _text(n)
        elif t == "surname" and _local(n.getparent().getparent().tag) == "contrib":
            surnames.append(_text(n))
        elif t == "pub-date":
            y = next((c.text for c in n if _local(c.tag) == "year" and c.text), None)
            if y:
                years.append(y.strip())
        elif t == "related-article":
            related.append({"type": n.get("related-article-type") or "", "href": n.get(XLINK + "href") or "",
                            "id_type": n.get("ext-link-type") or ""})
        elif t == "subject":
            subjects.append(_text(n))
    info.update({"doi": ids.get("doi", "").lower(), "pmid": ids.get("pmid", ""), "journal": journal,
                 "title": title, "surnames": surnames, "year": min(years) if years else "",
                 "related": related[:8], "subjects": subjects[:6]})
    captions: dict = {}
    for n in root.iter():
        if _local(n.tag) not in ("graphic", "inline-graphic", "media"):
            continue
        href = n.get(XLINK + "href")
        if not href:
            continue
        name = href.rsplit("/", 1)[-1].lower()
        stem = name.rsplit(".", 1)[0] if "." in name else name
        parent = n.getparent()
        while parent is not None and _local(parent.tag) not in (
                "fig", "table-wrap", "supplementary-material", "boxed-text", "disp-formula"):
            parent = parent.getparent()
        if parent is None:
            cap = {"container": "", "label": "", "caption": ""}
        else:
            label = next((c for c in parent if _local(c.tag) == "label"), None)
            capn = next((c for c in parent if _local(c.tag) == "caption"), None)
            perm = next((c for c in parent.iter() if _local(c.tag) in ("permissions", "attrib")), None)
            cap = {"container": _local(parent.tag), "label": _text(label), "caption": _text(capn)[:3000],
                   "permissions": _text(perm)[:600]}
        captions.setdefault(stem, cap)
        captions.setdefault(name, cap)
    info["captions"] = captions
    return info


def caption_for(info: dict, key: str) -> dict:
    name = key.rsplit("/", 1)[-1].lower()
    stem = name.rsplit(".", 1)[0] if "." in name else name
    caps = info.get("captions") or {}
    return caps.get(name) or caps.get(stem) or {"container": "", "label": "", "caption": ""}


def read_panel(key: str, box, cache: dict | None = None):
    """(panel BGR, whole figure BGR) decoded exactly as the preparation lane did."""
    import cv2

    from metascience_observatory_image_analysis.image_forensics import corpus_prep
    if cache is not None and key in cache:
        bgr = cache[key]
    else:
        try:
            data = np.frombuffer(corpus_prep.figure_path(MIRROR, key).read_bytes(), np.uint8)
        except OSError:
            return None, None
        bgr = corpus_prep.decode_figure(data, cv2)[0]
        if cache is not None:
            cache.clear()
            cache[key] = bgr
    if bgr is None:
        return None, None
    r0, c0, r1, c1 = (int(v) for v in box)
    return np.ascontiguousarray(bgr[r0:r1, c0:c1]), bgr

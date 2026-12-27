"""What a supplement document IS: a peer-review file, a source-data file, or other.

A peer-review file quotes the paper's figures to discuss them, and a
source-data file reproduces the uncropped scans behind them. A match between
one of those and the paper is the publication showing its own figure again,
not a second use of a result. MEASURED 2026-10-01 on the RW-veins batch:
251 of 1,394 evidence items paired a Nature "Peer Review File" with the paper
or its supplement, and the Semenza MOESM4 source-data file produced another
dozen against the SI's uncropped-blot pages.

Read from the first two pages' text, plus the file name for publishers that
name source data in it (JEM `..._sourcedataf2.pdf`). Deliberately narrow:
"other" is the default and costs nothing; a false "source_data" would clear
main-versus-SI reuse, so an ordinary supplement that merely mentions
"uncropped blots" stays "other" (measured: s41467-019-11327-1 MOESM1).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PEER_REVIEW = "peer_review"
SOURCE_DATA = "source_data"
REPORTING_SUMMARY = "reporting_summary"
OTHER = "other"

#: Documents whose figures are reproductions of the paper's own.
REPRODUCTION_KINDS = frozenset({PEER_REVIEW, SOURCE_DATA})

_PEER = re.compile(
    r"peer review file|reviewer #?\s?1\b|reviewers?'? comments|"
    r"response to (the )?reviewers?|point-by-point response|rebuttal letter",
    re.I)
_SOURCE_NAME = re.compile(r"source[_ -]?data", re.I)
_FIG_PANEL = re.compile(r"\bfig(?:ure)?\.?\s*\d+\s*[a-z]\b", re.I)


def classify_text(name: str, pages_text: list[str]) -> str:
    """The kind of a document from its name and first pages' text."""
    head = " ".join(pages_text[:2])
    lead = re.sub(r"\s+", " ", head[:400]).strip().lower()
    if "reporting summary" in lead:
        return REPORTING_SUMMARY
    if _PEER.search(head):
        return PEER_REVIEW
    if _SOURCE_NAME.search(name) or lead.startswith("source data"):
        return SOURCE_DATA
    # Uncropped-blot pages: panel references beside molecular-weight marks,
    # with no supplementary-information heading (Semenza MOESM4 opens
    # "48kDa& 35kDa& ... Fig 1e Fig 1e-g RASSF1A").
    if ("supplementary" not in lead and "supplemental" not in lead
            and len(_FIG_PANEL.findall(head)) >= 3 and head.lower().count("kda") >= 2):
        return SOURCE_DATA
    return OTHER


@lru_cache(maxsize=256)
def _classify_cached(path: str, size: int, mtime_ns: int) -> str:
    name = Path(path).name
    if not path.lower().endswith(".pdf"):
        return SOURCE_DATA if _SOURCE_NAME.search(name) else OTHER
    try:
        import fitz
        with fitz.open(path) as doc:
            pages = [doc[i].get_text() for i in range(min(2, len(doc)))]
    except Exception:  # noqa: BLE001 -- unreadable means unknown, never a reproduction
        return OTHER
    return classify_text(name, pages)


def classify(path: str | Path) -> str:
    """The kind of the document at `path`; OTHER when it cannot be read."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return OTHER
    return _classify_cached(str(p), st.st_size, st.st_mtime_ns)


def reshow_only(members: list) -> bool:
    """Is this group one picture of the paper plus its reproductions?

    `members` carry `.doc` and `.p["doc_kind"]`. True only when exactly ONE
    member is in an ordinary document and every other member is in a
    DIFFERENT peer-review or source-data document. Two copies inside one
    source-data file are one scan behind two figures, and two ordinary
    copies are the paper repeating itself: both stay evidence.
    """
    proper = [m for m in members if m.p.get("doc_kind") not in REPRODUCTION_KINDS]
    copies = [m for m in members if m.p.get("doc_kind") in REPRODUCTION_KINDS]
    if len(proper) != 1 or not copies:
        return False
    docs = [m.doc for m in copies]
    return len(set(docs)) == len(docs) and proper[0].doc not in docs

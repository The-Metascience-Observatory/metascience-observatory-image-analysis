"""Document-scoped caption evidence with reversible PDF typography repair."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache


#: A caption that opens with a pointer BACK one page: the artwork sits on the
#: previous page and the legend on this one. `figure` / `fig.` only -- a
#: "(see legend on previous page)" points the OTHER way (legend behind,
#: artwork here) and must not license a label for the page before.
PREVIOUS_PAGE_POINTER_RE = re.compile(
    r"^\s*\(\s*see\s+(?:figure|fig\.?)\s+on\s+(?:the\s+)?previous\s+page\s*\)\s*",
    re.IGNORECASE)


def previous_page_pointer_captions(page) -> list:
    """`(label, caption, block_rect)` for each caption block on `page` that
    opens with `(see figure on previous page)`, and NOTHING else.

    The one reader of the pointer's direction: `panels.extract_panels`
    (opt-in `adjacent_caption_labels`) uses these rows to label the
    previous page's unlabelled placements, and `caption_blocks` folds them
    into the document's caption set.
    """
    from ..extraction.figures import _parse_caption_block
    rows = []
    for block in page.get_text("blocks"):
        raw = block[4] if len(block) > 4 else ""
        text = unicodedata.normalize("NFKC", raw)
        prefix = PREVIOUS_PAGE_POINTER_RE.match(text)
        if prefix:
            parsed = _parse_caption_block(text[prefix.end():])
            if parsed:
                rows.append((*parsed, tuple(block[:4])))
    return rows


def caption_blocks(page):
    from ..extraction.figures import find_captions_in_blocks
    rows = find_captions_in_blocks(page)
    rows.extend(previous_page_pointer_captions(page))
    return rows


def normalize_pdf_caption(raw: str) -> tuple[str, list[dict]]:
    changes = []
    def join(match):
        before = match.group(0)
        # Only a recorded line ending licenses dehyphenation. Never alter a
        # normal in-line scientific hyphen, prime, minus, or equation.
        after = match[1] + match[2]
        changes.append({"raw": before, "normalized": after, "basis": "PDF line-end hyphen"})
        return after
    text = re.sub(r"([a-z])-[ \t]*\n[ \t]*([a-z])", join, raw)
    # Preserve a hyphen before a number, e.g. the GDF-15 antigen.
    text = re.sub(r"(?<=-)[ \t]*\n[ \t]*(?=\d)", "", text)
    return " ".join(text.split()), changes


@lru_cache(maxsize=128)
def pdf_caption_context(path: str, size: int, mtime_ns: int, ctime_ns: int, figure: str) -> dict:
    import fitz
    from .figure_context import figure_key, caption_pointer

    rows = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            for label, caption, rect in caption_blocks(page):
                if figure_key(label) != figure or caption_pointer(caption):
                    continue
                raw = page.get_textbox(fitz.Rect(rect))
                continued = bool(re.search(r"\bcont(?:inued)?\b", label, re.I)
                                 or re.match(r"^\s*\(?cont(?:inued)?\.?\)?(?:\s|$)", caption, re.I))
                if not caption and not continued:
                    continue
                if not rows or (continued and i + 1 == rows[-1]["page"] + 1):
                    rows.append({"page": i + 1, "raw": raw})
    if not rows:
        return {}
    raw = "\n".join(row["raw"] for row in rows)
    normalized, changes = normalize_pdf_caption(raw)
    return {"raw": raw, "normalized": normalized, "normalizations": changes,
            "pages": [row["page"] for row in rows], "segments": rows}


def caption_variants(panel: dict) -> list[str]:
    """Only builder-produced, source-scoped variants enter quote verification."""
    return [str(panel.get(key) or "") for key in
            ("caption", "caption_raw", "caption_normalized")]

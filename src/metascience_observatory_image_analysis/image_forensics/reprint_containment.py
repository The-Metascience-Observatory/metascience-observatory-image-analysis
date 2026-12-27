"""Is one corpus paper a PART of another? A reprint is not a second use.

Springer's *Stress Adaptation, Prophylaxis and Treatment*
(`10.1007/978-1-4615-5097-6`) is "Reprinted from Molecular and Cellular
Biochemistry, Volume 196 (1999)", and the Das corpus also holds three of that
volume's articles. Every figure of each article was then found again "in
another paper": 7 of the 10 cross-paper items in the Das complete run
(2026-09-27). The book is a RESCAN -- other xrefs, other pixels -- so the
object-number signature of `image_analysis._demote_document_redelivery`
cannot see it, and its OCR is too poor for citation lines ("Reprimed from").

The signal is text CONTAINMENT: the share of the smaller document's word
6-grams that occur in the larger. MEASURED 2026-09-27 over every paper pair
of 17 author corpora (~3,500 papers): the three reprinted articles are
0.87-0.94 contained in a document 18-24x their size; no other pair reaches
0.56 at a size ratio above 2.3, and every pair at ratio >= 5 is a < 1,000-gram
abstract fragment at <= 0.55. The SIZE RATIO is what licenses the rule:
equal-sized documents sharing most of their text are a preprint and its
publication -- or a duplicate publication, which is itself a finding
(`10.1159/000054048` vs `10.1007/bf02258371`, 0.865) -- and stay evidence.

Every failure direction keeps evidence: no PyMuPDF, no PDF, an unreadable PDF
or a missing text layer gives no relation, never a containment. This module
is deliberately outside `retain.FINGERPRINT_FILES`: it runs at export, after
every match has been computed and retained, and changes only the label.
"""
from __future__ import annotations

import re
from pathlib import Path

#: The contained paper must carry this many distinct 6-grams (an abstract
#: fragment matches anything that quotes it).
_MIN_GRAMS = 1000
#: Share of the contained paper's 6-grams found in the container.
_MIN_CONTAINMENT = 0.75
#: The container must be this many times larger (a volume or thesis, not a
#: second edition of the same article).
_MIN_RATIO = 5
_N = 6
_WORD = re.compile(r"[a-z]{3,}")


def text_grams(pdf: Path) -> tuple[set | None, str | None]:
    """Word 6-grams of a PDF's text layer, or (None, reason)."""
    try:
        import fitz
    except ImportError:
        return None, 'pymupdf_unavailable'
    if not Path(pdf).is_file():
        return None, 'pdf_absent'
    try:
        with fitz.open(pdf) as doc:
            text = ' '.join(page.get_text() for page in doc)
    except Exception:
        return None, 'pdf_unreadable'
    words = _WORD.findall(text.lower())
    grams = {' '.join(words[i:i + _N]) for i in range(len(words) - _N + 1)}
    if not grams:
        return None, 'no_text_layer'
    return grams, None


class ReprintOracle:
    """Caches each paper's grams; answers `relation(a, b)` per paper pair."""

    def __init__(self, corpus: Path):
        self.corpus = Path(corpus)
        self._grams: dict[str, tuple[set | None, str | None]] = {}
        self._pairs: dict[tuple[str, str], dict] = {}

    def _paper(self, paper: str):
        if paper not in self._grams:
            self._grams[paper] = text_grams(self.corpus / paper / f'{paper}.pdf')
        return self._grams[paper]

    def relation(self, a: str, b: str) -> dict:
        """`{'reprint': True, container, contained, ...}` or
        `{'reprint': False, 'reason' or measurements}` -- always a record."""
        key = tuple(sorted((a, b)))
        if key in self._pairs:
            return self._pairs[key]
        (ga, ra), (gb, rb) = self._paper(key[0]), self._paper(key[1])
        if ga is None or gb is None:
            out = {'reprint': False, 'reason': ra or rb}
        else:
            small, big = (key[0], key[1]) if len(ga) <= len(gb) else (key[1], key[0])
            gs, gl = (ga, gb) if small == key[0] else (gb, ga)
            containment = len(gs & gl) / len(gs)
            ratio = len(gl) / len(gs)
            out = {'reprint': (len(gs) >= _MIN_GRAMS and containment >= _MIN_CONTAINMENT
                               and ratio >= _MIN_RATIO),
                   'contained': small, 'container': big,
                   'containment': round(containment, 3), 'size_ratio': round(ratio, 1),
                   'n_grams': len(gs)}
        self._pairs[key] = out
        return out

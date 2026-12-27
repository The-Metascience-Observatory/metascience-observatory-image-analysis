"""What the PAPER says about the figures a duplication match names.

An image-duplication adjudicator is shown two panels and asked whether their
similarity is explained. Nearly every answer is in the prose and not in the
pixels: two panels are the same field photographed twice because the Methods
say one section was imaged at two magnifications; a "duplicate" is the same
control group shown in two figures because the captions say so; a repeated
western blot loading control is described as such in the sentence that cites
it. Without that text the adjudicator is guessing from geometry alone.

So this module builds, per paper, the text context for each figure:

  * its CAPTION, from every source the paper directory holds -- publisher XML
    first, then a PMC manifest, then our own PDF figure extraction, and only
    then a caption-block scan of the PDF itself for figures still missing;
  * the SENTENCES THAT CITE IT, joined through the XML's own `<xref>` /
    `<ce:cross-ref>` ids where the paper ships XML, and by regex over the
    paper's text where it does not;
  * a METHODS window, plus the imaging/staining sentences from the rest of
    Methods, which is where magnification, stain and "representative image"
    live.

THREE RULES THIS MODULE IS BUILT AROUND.

1. EVERY SENTENCE IT EMITS IS VERBATIM. A mention or an imaging sentence is a
   contiguous slice of the same string `quotes.build_haystack` searches -- the
   paper's text, or, when there is none, the PDF text layer -- with only
   whitespace collapsed (which `quotes.normalise` collapses on both sides).
   `tests/test_figure_context.py` pins that with `quotes.classify`. A quote we
   cannot certify is worse than no quote: it invites the adjudicator to rest a
   verdict on a sentence the paper may never have printed.

2. EVERY ABSENCE IS NAMED. "No caption for Figure 9" is one of at least four
   different facts -- the XML has no such figure, the XML is unreadable, there
   is no XML at all, or the PDF's text layer carries no caption block -- and
   they license different conclusions. `caption_sources_tried` records every
   source with what it gave, and `gaps` says in a sentence what could not be
   found and where we looked. Absence read as evidence is LESSONS #1.

3. NOTHING HERE RAISES ON A MISSING OR BROKEN SOURCE. `build_figure_context`
   on an empty directory returns a context whose `gaps` name the emptiness.
   Every `except` records the exception class by name in the output.

A KNOWN, DELIBERATE FALSE NEGATIVE. A sentence that `figures._parse_caption_
block` accepts is not counted as an in-text mention, because that is how a
caption reprinted in the text layer is kept out of the citation list. It also
drops a genuine sentence of the form `Figure 2A demonstrates ...` (a
figure-initial sentence whose second word is not one of that module's
cross-reference connectives). The trade is deliberate: a caption misfiled as a
citation tells the adjudicator the authors described their own figure twice.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .. import sections as _sections
from ..extraction import jats
from ..extraction.figures import (canonical_figure_number,
                                  supplementary_figure_number)

#: How much of one caption is shown before it is cut. Captions in this corpus
#: run to 2,000+ characters (a nine-panel figure describes nine panels), and
#: the caption is the single most useful piece of text here, so the cap is
#: generous and the cut is announced in the rendered line.
CAPTION_CHARS = 2500

#: One citing sentence, capped. Long enough for a full methods-bearing
#: sentence; short enough that two of them do not crowd out the caption.
SENTENCE_CHARS = 300

#: Citing sentences shown per figure. The rest are counted and the file to
#: `Read` for them is named.
MENTIONS_PER_FIGURE = 2

#: The Methods window, and the imaging sentences drawn from beyond it. Both
#: copied from `image_corpus`'s budgets rather than imported, because that
#: module will be made to delegate to this one.
METHODS_CHARS = 6000
METHODS_IMAGING_SENTENCES = 12

#: Whole-paper budgets. A 645 KB thesis is in this corpus; the caller renders
#: into a prompt, so both the assembled context and the text scanned for
#: mentions are bounded and the bound is reported.
CONTEXT_CHARS_PER_PAPER = 40_000
PAPER_TEXT_CHARS = 60_000

#: Source names, spelled exactly as `quotes.build_haystack` names them so a
#: reader is sent to the same string the verifier searched.
PAPER_TEXT = "the paper's text"
PDF_TEXT_LAYER = "the PDF text layer"


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass
class CaptionRecord:
    """One figure's caption, and where it came from."""
    figure: str
    caption: str
    source: str
    path: str
    page: int | None = None
    raw_label: str = ""
    truncated: bool = False


@dataclass
class MentionRecord:
    """One sentence of the paper, and what it is being shown for."""
    figure: str
    panels: str
    sentence: str
    section: str
    source: str
    path: str
    offset: int | None = None


@dataclass
class MethodsWindow:
    """The head of Methods, plus the imaging sentences from the rest of it."""
    text: str = ""
    note: str = ""
    heading: str = ""
    path: str = ""
    start: int | None = None
    end: int | None = None
    total_chars: int = 0
    imaging_sentences: list[MentionRecord] = field(default_factory=list)
    imaging_note: str = ""
    located: bool = False
    full_text: str = ""


@dataclass
class FigureContext:
    """Everything one paper's text says about its figures."""
    captions: dict[str, CaptionRecord] = field(default_factory=dict)
    caption_sources_tried: list[str] = field(default_factory=list)
    mentions: dict[str, list[MentionRecord]] = field(default_factory=dict)
    mention_source: str = ""
    methods: MethodsWindow = field(default_factory=MethodsWindow)
    sources: dict[str, str] = field(default_factory=dict)
    paper_text: str = ""
    paper_text_source: str = ""
    gaps: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """The JSON-able shape another surface reads. Keys are a contract."""
        return {
            "captions": {
                k: {"caption": c.caption, "source": c.source,
                    "path": c.path, "page": c.page}
                for k, c in self.captions.items()},
            "caption_sources_tried": list(self.caption_sources_tried),
            "mentions": {
                k: [{"sentence": m.sentence, "section": m.section,
                     "source": m.source, "path": m.path,
                     "offset": m.offset, "panels": m.panels} for m in ms]
                for k, ms in self.mentions.items()},
            "mention_source": self.mention_source,
            "methods": {
                "text": self.methods.text,
                "note": self.methods.note,
                "heading": self.methods.heading,
                "path": self.methods.path,
                "located": self.methods.located,
                "full_text": self.methods.full_text,
                "imaging_sentences": [
                    {"sentence": m.sentence, "source": m.source}
                    for m in self.methods.imaging_sentences],
                "imaging_note": self.methods.imaging_note,
            },
            "sources": dict(self.sources),
            "paper_text_source": self.paper_text_source,
            "paper_text_chars": len(self.paper_text),
            "gaps": list(self.gaps),
        }


# ---------------------------------------------------------------------------
# Figure keys
# ---------------------------------------------------------------------------

#: One figure reference. The `e` of `eFigure` is glued to the word, so it is
#: matched without a preceding word boundary and `Figure supplement 3` keeps
#: its keyword -- both for the reason `figures._CAPTION_RE` gives: `eFigure 4`
#: in a JAMA supplement and `Figure 4` in its main paper are DIFFERENT images,
#: and so are eLife's `Figure supplement 3` and `Figure 3`.
_KEY_RE = re.compile(
    r"""(?ix)
    (?: (?P<e> \b e (?=fig) ) | \b )
    fig (?: ure s? | s | )? \.? \s*
    (?P<sup>supplement (?:al|ary)? \s*)?
    (?P<num> (?: [A-Z] \.? \s? (?=\d) )? \d+ (?: [-\u2013.] \d+ )? )
    """)

#: A panel range or list attached to a number: `2A-C`, `2A,B`, `2 A and B`.
_PANEL_TAIL = re.compile(
    r"""(?ix) ^ \s* (?P<first>[A-Za-z]) (?![A-Za-z])
    (?P<rest> (?: \s* (?: [-–—,&] | \s and \s ) \s* [A-Za-z] (?![A-Za-z]) )* )
    """)


def _clean_num(num: str) -> str:
    """`S 3` -> `S3`, `03` -> `3`, `2.10` -> `2-10`, `A1.1` -> `A1-1`. The
    letter of a supplementary or appendix number is kept: `Figure S1`,
    `Figure A1` and `Figure 1` are three different images. One grammar,
    `extraction.figures.canonical_figure_number`, so this key and the
    caption parser's label cannot drift apart again."""
    return canonical_figure_number(num)


def figure_key(label: str | None) -> str | None:
    """The canonical key for a figure reference, or None if it names no figure.

    `Fig. 2A` -> `Figure 2`; `Figure S1` -> `Figure S1`; `eFigure 4` ->
    `eFigure 4`; `Figure 2 (cont.)` -> `Figure 2`; `Figure supplement 3` ->
    `Figure supplement 3`. PANEL LETTERS ARE DROPPED: a duplication between
    panel A and panel C is a fact about one figure, and the caption, the
    citing sentences and the Methods are shared by the whole figure.

    Agrees with `pmc_figures.normalise_label` on labels that carry no panel
    letter, which is what makes the figure-level joins in this package line up.
    """
    if not label:
        return None
    m = _KEY_RE.search(str(label))
    if not m:
        return None
    kind = ("eFigure" if m.group("e") else
            "Figure supplement" if m.group("sup") else "Figure")
    num = m.group("num")
    if kind == "Figure":
        # `Supplementary Figure 3` -> `Figure S3`: the prefix sits BEFORE the
        # figure word, outside `_KEY_RE`, and consuming it filed the
        # supplement beside the main text's Figure 3 (see
        # `extraction.figures.SUPPLEMENTARY_PREFIX` for the measured case).
        num = supplementary_figure_number(num, str(label)[:m.start()])
    return f"{kind} {_clean_num(num)}"


def _panels_after(text: str) -> str:
    """The panel letters written after a figure number, as printed."""
    m = _PANEL_TAIL.match(text)
    if not m:
        return ""
    return " ".join((m.group("first") + (m.group("rest") or "")).split())


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

#: Abbreviations whose full stop does not end a sentence. `Fig.` and `Figs.`
#: are the load-bearing ones here -- every mention this module exists to find
#: is written next to one, and splitting there cuts the sentence in half
#: exactly where the figure is named.
_NO_BREAK = re.compile(
    r"""(?ix) (?:
        \b (?: figs? | tabs? | et \s+ al | vs | ca | approx | no | nos | eqs?
              | refs? | cf | dr | prof | mr | mrs | ms | st | jr | sr
              | i\.e | e\.g | i\.p | s\.c | i\.v )
        | \b [A-Za-z]            # an initial, or the `g` of `e.g.`
    ) \.$ """)

#: A sentence ends at `.`/`?`/`!` followed by whitespace and something that
#: opens a sentence. A blank line or a markdown heading ends one too.
#:
#: THE WHITESPACE HAS TO INCLUDE A NEWLINE. A PDF text layer breaks its lines
#: wherever the column ended, so `...confocal\nmicroscope.\nRESULTS` carries no
#: space after a single full stop anywhere on the page: with `[ \t]+` the whole
#: of `pdf_paper` came back as ONE sentence, and a "citing sentence" that is
#: the entire page tells an adjudicator nothing while looking like evidence.
_BREAK = re.compile(r"(?<=[.?!])\s+(?=[\"'(\[]?[A-Z0-9])")
#: What ends a run of prose: a blank line, a markdown heading, or a line with
#: no lower-case letter in it. The last is how a PDF text layer writes
#: `RESULTS` -- no blank line, no punctuation, nothing to end the sentence
#: before it -- and without it the first citing sentence of every PDF-sourced
#: paper reads `RESULTS Plaque burden was reduced ...`, a heading presented to
#: the adjudicator as part of the authors' sentence.
#: A heading may sit behind a blank line, and the blank-line alternative
#: would otherwise consume the newline that the heading patterns need, so
#: the two heading forms are tried FIRST and allowed to eat it themselves.
_CHUNK = re.compile(
    r"\n[ \t]*\n?[ \t]*#{1,6}[ \t][^\n]*\n?"        # a markdown heading line
    r"|\n[ \t]*\n?[ \t]*[A-Z][^a-z\n]{2,60}\n"      # an all-caps heading line
    r"|\n[ \t]*\n")                                  # a paragraph break


def _sentences(text: str) -> list[tuple[int, int]]:
    """`(start, end)` of every sentence in `text`, as offsets INTO `text`.

    Offsets rather than strings so a caller can ask `sections.kind_at` where
    the sentence sits, and so the emitted string is a slice of the very text
    the quote verifier will search.
    """
    if not text:
        return []
    out: list[tuple[int, int]] = []
    pos = 0
    for chunk in _CHUNK.split(text):
        start = text.find(chunk, pos)
        if start < 0:                      # cannot happen; named, not assumed
            start = pos
        pos = start + len(chunk)
        cut = 0
        for m in _BREAK.finditer(chunk):
            if _NO_BREAK.search(chunk[cut:m.start()]):
                continue
            out.append((start + cut, start + m.start()))
            cut = m.end()
        out.append((start + cut, start + len(chunk)))
    return [(a, b) for a, b in out if text[a:b].strip()]


def _slice(text: str, a: int, b: int) -> str:
    """The sentence as one line. Whitespace is collapsed, and NOTHING else is
    touched: `quotes.normalise` collapses whitespace on both sides, so this
    stays a verbatim quote of the paper."""
    return " ".join(text[a:b].split())


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------

def _tried(name: str, detail: str) -> str:
    return f"{name}: {detail}"


def _n(count: int, singular: str) -> str:
    return f"{count} {singular}" + ("" if count == 1 else "s")


def resolve_captions(paper_dir: str | Path,
                     wanted: set[str] | None = None,
                     ) -> tuple[dict[str, CaptionRecord], list[str]]:
    """`({key: CaptionRecord}, sources_tried)` for one paper.

    Sources in order of trust, first hit per key winning: publisher XML, the
    PMC figure manifest, our own `figures/figures.json`, and -- only for
    `wanted` keys still missing, and only if a PDF is there -- a caption-block
    scan of the PDF. The scan is last because it is the one source that can
    invent a figure: `figures._parse_caption_block` reads a page's blocks and
    a cross-reference that begins a block looks like a caption.

    `sources_tried` records EVERY source with what it gave, including the ones
    that were absent or unreadable, because "no caption" is four facts.
    """
    paper_dir = Path(paper_dir)
    out: dict[str, CaptionRecord] = {}
    tried: list[str] = []
    details: dict[str, str] = {}

    def _record(name: str, detail: str) -> None:
        tried.append(_tried(name, detail))
        details[name] = detail

    def _add(key: str | None, rec: CaptionRecord) -> None:
        if key and key not in out and rec.caption:
            out[key] = rec

    # (1) publisher XML.
    xml = jats.find_xml(paper_dir)
    xml_name = "JATS <fig>"
    if xml is None:
        _record(xml_name, "absent")
    else:
        try:
            figs = jats.figure_captions(xml)
        except (OSError, ET.ParseError) as exc:
            figs = []
            _record(xml_name, f"unreadable ({type(exc).__name__})")
        else:
            flavour = figs[0]["flavour"] if figs else ""
            xml_name = ("Elsevier <ce:figure>" if flavour == jats.ELSEVIER
                        else "JATS <fig>")
            _record(xml_name, _n(len(figs), "caption") if figs
                    else "no figure elements")
            for f in figs:
                _add(figure_key(f["label"] or f["raw_label"]),
                     CaptionRecord(figure=figure_key(f["label"] or f["raw_label"]) or "",
                                   caption=f["caption"], source=xml_name,
                                   path=str(xml), page=None,
                                   raw_label=f["raw_label"]))

    # (2) a fetched figure manifest: PMC first, then a publisher's own
    # full-text service. Both carry the label and caption the publisher
    # printed, keyed the same way, so one loop reads either.
    for man_name, man_path in (
            ("pmc_figures/manifest.json",
             paper_dir / "pmc_figures" / "manifest.json"),
            ("publisher_figures/manifest.json",
             paper_dir / "publisher_figures" / "manifest.json")):
        if not man_path.is_file():
            _record(man_name, "absent")
            continue
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            manifest = None
            _record(man_name, f"unreadable ({type(exc).__name__})")
        if manifest is None:
            continue
        rows = [r for r in (manifest.get("figures") or [])
                if isinstance(r, dict) and (r.get("caption") or "").strip()]
        _record(man_name, _n(len(rows), "caption"))
        for r in rows:
            key = figure_key(r.get("figure_label") or r.get("raw_label"))
            _add(key, CaptionRecord(figure=key or "",
                                    caption=str(r.get("caption") or ""),
                                    source=man_name, path=str(man_path),
                                    page=None,
                                    raw_label=str(r.get("raw_label") or "")))

    # (3) our own PDF figure extraction.
    fj_name = "figures/figures.json"
    fj_path = paper_dir / "figures" / "figures.json"
    if not fj_path.is_file():
        _record(fj_name, "absent")
    else:
        try:
            obj = json.loads(fj_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            obj = None
            _record(fj_name, f"unreadable ({type(exc).__name__})")
        if obj is not None:
            rows = [r for r in (obj.get("figures") or [])
                    if isinstance(r, dict) and (r.get("caption") or "").strip()]
            _record(fj_name, _n(len(rows), "caption"))
            for r in rows:
                key = figure_key(r.get("label"))
                page = r.get("page")
                _add(key, CaptionRecord(figure=key or "",
                                        caption=str(r.get("caption") or ""),
                                        source=fj_name, path=str(fj_path),
                                        page=page if isinstance(page, int) else None,
                                        raw_label=str(r.get("label") or "")))

    # (4) the PDF's own caption blocks, ONLY for figures still missing.
    pdf_name = "PDF text layer"
    missing = sorted((wanted or set()) - set(out))
    pdf = jats.find_pdf(paper_dir)
    if not missing:
        _record(pdf_name, "not consulted (no wanted figure was missing)")
    elif pdf is None:
        _record(pdf_name, "absent")
    else:
        found, detail = _captions_from_pdf(pdf)
        _record(pdf_name, detail)
        for key, (caption, page) in found.items():
            if key in missing:
                _add(key, CaptionRecord(figure=key, caption=caption,
                                        source=pdf_name, path=str(pdf),
                                        page=page, raw_label=key))

    return out, tried


def resolve_document_captions(paper_dir: str | Path, document: dict,
                              wanted: set[str] | None = None,
                              ) -> tuple[dict[str, CaptionRecord], list[str]]:
    """Captions belonging to one concrete source document.

    Figure numbers are not paper-global: an accepted manuscript and the
    version of record can renumber the same image.  This resolver therefore
    never lets a PMC/JATS caption fill a PDF figure merely because both say
    ``Figure 2``.
    """
    paper_dir = Path(paper_dir)
    role = str(document.get("role") or "unknown")
    raw_path = document.get("path") or ""
    source_path = Path(raw_path)
    if not source_path.is_absolute():
        source_path = paper_dir / source_path
    out: dict[str, CaptionRecord] = {}
    tried: list[str] = []

    def add_rows(name: str, path: Path, rows: list[dict], label_key: str,
                 caption_key: str = "caption") -> None:
        tried.append(_tried(name, _n(len(rows), "caption") if rows else "no captions"))
        for row in rows:
            key = figure_key(row.get(label_key) or row.get("raw_label"))
            caption = str(row.get(caption_key) or "").strip()
            if key and caption and key not in out and (not wanted or key in wanted):
                page = row.get("page")
                out[key] = CaptionRecord(
                    figure=key, caption=caption, source=name, path=str(path),
                    page=page if isinstance(page, int) else None,
                    raw_label=str(row.get(label_key) or row.get("raw_label") or ""))

    if role == "main" and source_path.suffix.lower() == ".pdf":
        figures_path = paper_dir / "figures" / "figures.json"
        try:
            obj = json.loads(figures_path.read_text(encoding="utf-8"))
            rows = [r for r in obj.get("figures", []) if isinstance(r, dict)]
            add_rows("figures/figures.json", figures_path, rows, "label")
        except OSError:
            tried.append(_tried("figures/figures.json", "absent"))
        except ValueError as exc:
            tried.append(_tried("figures/figures.json", f"unreadable ({type(exc).__name__})"))
        missing = ((wanted or set()) - set(out)) | {
            key for key, rec in out.items() if caption_pointer(rec.caption)}
        if missing and source_path.is_file():
            found, detail = _captions_from_pdf(source_path)
            tried.append(_tried("source PDF text layer", detail))
            for key, (caption, page) in found.items():
                if key in missing:
                    out[key] = CaptionRecord(key, caption, "source PDF text layer",
                                             str(source_path), page, key)
        elif missing:
            tried.append(_tried("source PDF text layer", "absent"))
    elif role in ("pmc_render", "publisher_render"):
        rel = ("pmc_figures/manifest.json" if role == "pmc_render"
               else "publisher_figures/manifest.json")
        manifest_path = paper_dir / rel
        try:
            obj = json.loads(manifest_path.read_text(encoding="utf-8"))
            rows = [r for r in obj.get("figures", []) if isinstance(r, dict)]
            add_rows(rel, manifest_path, rows, "figure_label")
        except OSError:
            tried.append(_tried(rel, "absent"))
        except ValueError as exc:
            tried.append(_tried(rel, f"unreadable ({type(exc).__name__})"))
    elif source_path.suffix.lower() == ".pdf" and source_path.is_file():
        found, detail = _captions_from_pdf(source_path)
        tried.append(_tried("source document PDF", detail))
        for key, (caption, page) in found.items():
            if not wanted or key in wanted:
                out[key] = CaptionRecord(key, caption, "source document PDF",
                                         str(source_path), page, key)
    else:
        tried.append(_tried(f"document {role}", "no attributable caption source"))
    return out, tried


def _numbered_caption_blocks(doc) -> dict[str, tuple[str, int]]:
    """Join caption lines split by a verified manuscript line-number column.

    Numeric text is excluded only in a separate left margin with at least five
    consecutive, vertically ordered numbers. Numbers within prose stay intact.
    Blank numbered rows end paragraphs; consecutive numbering permits a caption
    to continue on the next page. This does not change figure detection.
    """
    from ..extraction.figures import _parse_caption_block, _CAPTION_RE
    out = {}
    active = None
    last_number = None

    def finish():
        nonlocal active
        if active:
            key, page, parts = active
            out.setdefault(key, (" ".join(parts), page))
        active = None

    for page_index, page in enumerate(doc):
        lines = [line for block in page.get_text("dict").get("blocks", [])
                 for line in block.get("lines", [])]
        candidates = []
        for line in lines:
            text = "".join(s["text"] for s in line["spans"]).strip()
            x0, y0, x1, y1 = line["bbox"]
            if text.isdigit() and x1 < page.rect.width * .25:
                candidates.append((int(text), x0, (y0+y1)/2, x1))
        columns = {}
        for row in candidates:
            column = next((x for x in columns if abs(x-row[1]) < 2), row[1])
            columns.setdefault(column, []).append(row)
        verified = []
        for column in columns.values():
            column.sort(key=lambda r: r[2])
            if len(column) >= 5 and all(b[0] == a[0]+1 for a, b in zip(column, column[1:])):
                verified = column
                break
        if not verified:
            finish()
            last_number = None
            continue
        for number, _x, cy, right in verified:
            if last_number is not None and number != last_number+1:
                finish()
            last_number = number
            prose = [line for line in lines if line["bbox"][0] > right+3 and
                     abs((line["bbox"][1]+line["bbox"][3])/2-cy) < 3]
            prose.sort(key=lambda line: line["bbox"][0])
            text = " ".join("".join(s["text"] for s in line["spans"]).strip()
                            for line in prose).strip()
            parsed = _parse_caption_block(text)
            if parsed:
                finish()
                key = figure_key(parsed[0])
                if key:
                    # The block parser trims trailing punctuation; a line
                    # boundary is not a caption boundary, so preserve it here.
                    body = text[_CAPTION_RE.match(text).end():].lstrip(" .:|)-–—\n\t")
                    active = (key, page_index+1, [body])
            elif not text:
                finish()
            elif active:
                active[2].append(text)
    finish()
    return out


def caption_pointer(text: str) -> bool:
    """A caption continuation notice is a locator, not scientific context."""
    return bool(re.fullmatch(r"\s*\(?see\s+(?:legend|caption)\s+on\s+(?:the\s+)?next\s+page[\s.)]*",
                             text, re.IGNORECASE))


def _captions_from_pdf(pdf: Path) -> tuple[dict[str, tuple[str, int]], str]:
    """`{key: (caption, page)}` from a PDF's caption blocks, and what happened.

    PyMuPDF is optional on this machine (`extraction/ocr.py` makes the same
    point), so its absence is reported by name and never read as "this paper
    has no captions".
    """
    try:
        import fitz
    except ImportError as exc:
        return {}, f"not read (PyMuPDF unavailable: {exc.__class__.__name__})"
    from .caption_context import caption_blocks

    out: dict[str, tuple[str, int]] = {}
    n = 0
    try:
        with fitz.open(str(pdf)) as doc:
            for i in range(doc.page_count):
                for label, caption, _rect in caption_blocks(doc[i]):
                    n += 1
                    key = figure_key(label)
                    if key and caption and (key not in out or
                            (caption_pointer(out[key][0]) and not caption_pointer(caption))):
                        out[key] = (caption, i + 1)
            # Only repair a caption the block reader already located on this
            # page; never promote an arbitrary in-text figure reference.
            for key, (caption, page) in _numbered_caption_blocks(doc).items():
                if key in out and out[key][1] == page:
                    out[key] = (caption, page)
    except Exception as exc:  # noqa: BLE001 -- fitz raises many types; named
        return out, f"unreadable ({type(exc).__name__}: {exc})"
    return out, (_n(n, "caption block") if n else "no caption block")


# ---------------------------------------------------------------------------
# In-text mentions
# ---------------------------------------------------------------------------

#: An in-text figure reference and the list of numbers after it: `Fig. 2A`,
#: `Figures 2 and 3`, `Figure 2A-C`, `eFigure 4`, `Figure S3`.
#:
#: TWO READINGS OF `Figure 2-7`, decided per DOCUMENT, never per sentence. A
#: journal paper writes `Figures 2-4` for a range; a dissertation numbers its
#: figures by chapter and `Figure 2-7` is one figure. Nothing in the sentence
#: tells them apart; the paper's own captions do -- if a caption is labelled
#: `Figure 2-7` the document uses compound numbers. `build_figure_context`
#: resolves captions first and passes that fact down as `compound`.
def _build_mention_re(compound: bool) -> re.Pattern:
    # After a dash: a panel letter (`2A-C`) in both readings; a number is a
    # range end (`2-4`, `2-10`) in the journal reading and the chapter half
    # of one label (`2-7`, `2-7A`) in the compound reading.
    # The compound reading also accepts a DOT as the chapter separator
    # (`Figure 2.10a`, Dickendesher 2013) -- glued, so `Figure 2. Ten mice`
    # is still figure 2 and a sentence end. The journal reading does not:
    # `2.10` is not a range and no journal prints it.
    dash_tail = (r"(?: (?: \s* [-\u2013\u2014] \s* | \. ) (?: \d+ (?: \s* [A-Za-z] (?![A-Za-z]) )?"
                 r" | [A-Za-z] (?![A-Za-z]) ) )?"
                 if compound else
                 r"(?: \s* [-\u2013\u2014] \s* (?: \d+ | [A-Za-z] ) (?![A-Za-z]) )?")
    # The head of a list may carry an appendix or supplement letter glued
    # to its digits (`A1.1`, `S3`); a continuation keeps the `S`-only form,
    # since `Figure 2, N2a cells` would otherwise cite a Figure N2.
    return re.compile(
        r"""(?ix)
        (?: (?P<e> \b e (?=fig) ) | \b )
        fig (?: ure s? | s | )? \.? \s*
        (?P<sup>supplement (?:al|ary)? \s*)?
        (?P<list>
            (?: (?<![A-Za-z]) [A-Z] \s? (?=\d) )? \d+
            (?: \s* [A-Za-z] (?![A-Za-z]) )?
            """ + dash_tail + r"""
            (?: \s* (?: , | ; | & | and ) \s*
                S?\s?\d* (?: \s* [A-Za-z] (?![A-Za-z]) )?
                """ + dash_tail + r""" )*
        )
        """)


def _build_item_re(compound: bool) -> re.Pattern:
    # The letter must not be the tail of a word: over the list `2 and 3`
    # the `d` of `and` would otherwise read as an appendix `D3`.
    num = (r"(?<![A-Za-z])(?:[A-Z]\s?(?=\d))?\d+(?:[-\u2013.]\d+)?" if compound
           else r"(?<![A-Za-z])(?:[A-Z]\s?(?=\d))?\d+")
    return re.compile(
        r"""(?ix) (?P<num> """ + num + r""" )
        (?P<panels> (?: \s* [A-Za-z] (?![A-Za-z]) )
                    (?: \s* [-\u2013\u2014,&] \s* [A-Za-z] (?![A-Za-z]) )* )?
        """)


_MENTION_RE = _build_mention_re(False)
_ITEM_RE = _build_item_re(False)
_MENTION_COMPOUND_RE = _build_mention_re(True)
_ITEM_COMPOUND_RE = _build_item_re(True)

#: A table-of-contents entry read as prose: dot leaders and a page number
#: (`Figure 2-7. CCRII binds MAG ........ 51`). The List of Figures names
#: every figure and cites none of them; `figures.is_contents_page` refuses
#: the PAGE for captions, and this refuses the LINE for mentions, since the
#: mention scan reads the flat text layer and has no page to refuse. The
#: LINE, not the sentence: the splitter cuts `Figure 2-6. RAP blocks ...
#: 48` at the label's period, and neither fragment carries the leaders.
_CONTENTS_LINE_RE = re.compile(r"(?m)^.*(?:[.\u2026]\s*){4,}\d{1,4}\s*$")

#: A caption key that names a chapter-compound figure: `Figure 2-7`,
#: `Figure A1-1` (keys are canonical, so a dotted caption arrives dashed).
_COMPOUND_KEY_RE = re.compile(r"Figure [A-Z]?\d+-\d+$")


def uses_compound_numbers(keys) -> bool:
    """Does this document number its figures by chapter (`Figure 2-7`)?

    Decided from the figure keys the document's own captions (or the
    duplication groups) carry, so `Figures 2-4` in a journal paper stays a
    range and `Figure 2-7` in a dissertation stays one figure.
    """
    return any(_COMPOUND_KEY_RE.match(str(k or "")) for k in keys)


#: Citation elements: JATS `<xref ref-type="fig" rid="F2">`, Elsevier
#: `<ce:cross-ref refid="fig2">` and `<ce:cross-refs refid="fig1 fig2">`.
_CITE_TAGS = ("xref", "cross-ref", "cross-refs")
_CITE_ATTRS = ("rid", "refid", "refids")

#: Where a mark is planted in reconstructed XML prose. Private-use characters,
#: so the sentence splitter and the caption test never see them as content.
_MARK_OPEN, _MARK_CLOSE = "", ""
_MARK_RE = re.compile(f"{_MARK_OPEN}(\\d+){_MARK_CLOSE}")


def _refs_of(el: ET.Element) -> list[str]:
    """The ids a citation element points at, or [] if it is not one."""
    if jats._local(el.tag) not in _CITE_TAGS:
        return []
    rt = ""
    for k, v in el.attrib.items():
        if jats._local(k) == "ref-type":
            rt = (v or "").lower()
    if rt and rt not in ("fig", "figure"):
        return []
    for k, v in el.attrib.items():
        if jats._local(k) in _CITE_ATTRS and v:
            return str(v).split()
    return []


def _para_with_marks(el: ET.Element) -> tuple[str, list[list[str]]]:
    """A paragraph's text with a mark planted at each figure citation.

    Returns `(text, refs_by_mark)`. The mark is what lets a citation be tied
    to the SENTENCE it sits in: an id alone says which figure, not which
    claim, and the claim is the part the adjudicator needs.
    """
    marks: list[list[str]] = []
    buf: list[str] = []

    def walk(node: ET.Element) -> None:
        refs = _refs_of(node)
        if refs:
            buf.append(f"{_MARK_OPEN}{len(marks)}{_MARK_CLOSE}")
            marks.append(refs)
        buf.append(node.text or "")
        for child in node:
            walk(child)
            buf.append(child.tail or "")

    walk(el)
    return "".join(buf), marks


_PARA_TAGS = ("p", "para", "simple-para")


def _locate(sentence: str, text: str) -> tuple[str, int | None]:
    """Re-find an XML-derived sentence IN `text`, returning the text's own
    copy of it.

    The point is rule 1 of this module: what we emit has to be a slice of the
    string the quote verifier searches. A direct find succeeds when the XML
    walk and `jats.paper_text` normalised the passage identically; when they
    did not (an entity repaired on one path, a superscript folded on the
    other), a whitespace-tolerant search recovers the paper's own spelling.
    Failing both, the XML sentence is returned with NO offset, and the caller
    records the gap.
    """
    if not sentence:
        return sentence, None
    i = text.find(sentence)
    if i >= 0:
        return sentence, i
    toks = [re.escape(t) for t in sentence.split()]
    if toks:
        m = re.search(r"\s+".join(toks), text)
        if m:
            return _slice(text, m.start(), m.end()), m.start()
    return sentence, None


def _is_caption(sentence: str) -> bool:
    from ..extraction.figures import _parse_caption_block
    return _parse_caption_block(sentence) is not None


def _keys_in(sentence: str, compound: bool = False) -> dict[str, str]:
    """`{key: panels}` for every figure named in a sentence.

    `compound` selects the chapter-numbered reading (`Figure 2-7` is one
    figure); see `_build_mention_re`.
    """
    out: dict[str, str] = {}
    mention_re = _MENTION_COMPOUND_RE if compound else _MENTION_RE
    item_re = _ITEM_COMPOUND_RE if compound else _ITEM_RE
    for m in mention_re.finditer(sentence):
        kind = ("eFigure" if m.group("e") else
                "Figure supplement" if m.group("sup") else "Figure")
        # `Supplementary Figures 3 and 4` cites `Figure S3` and `Figure S4`,
        # the keys their captions now carry; read as `Figure 3` the mention
        # joined the main text's figure instead (same rule as `figure_key`).
        before = sentence[:m.start()] if kind == "Figure" else ""
        for item in item_re.finditer(m.group("list")):
            num = item.group("num")
            if kind == "Figure":
                num = supplementary_figure_number(num, before)
            key = f"{kind} {_clean_num(num)}"
            panels = " ".join((item.group("panels") or "").split())
            prev = out.get(key, "")
            out[key] = prev or panels
    return out


def extract_mentions(paper_dir: str | Path, text: str, source: str,
                     xml_path: str | Path | None = None,
                     id_map: dict[str, str] | None = None,
                     compound_numbers: bool = False,
                     ) -> tuple[dict[str, list[MentionRecord]], str]:
    """`({key: [MentionRecord]}, mention_source)` for one paper.

    Two paths, and the XML one is preferred because it is the only one that
    can read a citation the prose does not spell out: Elsevier routinely
    writes `see <ce:cross-ref refid="fig2">2</ce:cross-ref>`, which renders as
    a bare `2` and which no regex over the rendered text may claim as a figure
    reference without also claiming every other number in the paper. The XML
    path is used only when the document actually carries a figure citation --
    an XML with none is not evidence that the figures are never cited, so the
    regex still runs.
    """
    paper_dir = Path(paper_dir)
    secs = _sections.map_sections(text)
    path = str(xml_path or "")

    if xml_path is not None:
        recs, n_cites = _mentions_from_xml(xml_path, id_map or {}, text, secs,
                                           source)
        if n_cites and recs:
            flavour = ("Elsevier <ce:cross-ref>"
                       if _flavour_hint(xml_path) == "cross-ref"
                       else "JATS <xref>")
            return recs, f"{flavour} citations, sentences from {source}"

    path = str(_text_path(paper_dir, source))
    return (_mentions_from_regex(text, secs, source, path,
                                 compound=compound_numbers),
            f"figure-reference regex over {source}")


def _flavour_hint(xml_path: str | Path) -> str:
    """Which citation element this document uses, for the source label."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (OSError, ET.ParseError) as exc:
        return f"unreadable ({type(exc).__name__})"
    for el in root.iter():
        if jats._local(el.tag) in ("cross-ref", "cross-refs"):
            return "cross-ref"
    return "xref"


def _text_path(paper_dir: Path, source: str) -> Path | str:
    if source == PDF_TEXT_LAYER:
        return jats.find_pdf(paper_dir) or paper_dir
    return jats.find_xml(paper_dir) or jats.find_pdf(paper_dir) or paper_dir


def _section_name(secs: list[dict], offset: int) -> str:
    for sec in secs:
        if sec["start"] <= offset < sec["end"]:
            return sec["name"] or "body text"
    return "unknown"


def _mentions_from_xml(xml_path: str | Path, id_map: dict[str, str],
                       text: str, secs: list[dict], source: str,
                       ) -> tuple[dict[str, list[MentionRecord]], int]:
    """The citation-id path. Second return value is how many citations were
    found at all -- zero means "this document cites no figure by id", which is
    what sends the caller to the regex."""
    out: dict[str, list[MentionRecord]] = {}
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (OSError, ET.ParseError):
        # Named by the caption resolver, which reads the same file and reports
        # `unreadable (<ExcName>)`; here it simply means the XML path is not
        # available and the regex path runs.
        return out, 0

    n_cites = 0
    for el in root.iter():
        if jats._local(el.tag) not in _PARA_TAGS:
            continue
        raw, marks = _para_with_marks(el)
        if not marks:
            continue
        n_cites += len(marks)
        for a, b in _sentences(raw):
            piece = raw[a:b]
            ids: list[str] = []
            for m in _MARK_RE.finditer(piece):
                ids.extend(marks[int(m.group(1))])
            if not ids:
                continue
            clean = " ".join(_MARK_RE.sub("", piece).split())
            if not clean or _is_caption(clean):
                continue
            sentence, offset = _locate(clean, text)
            if offset is not None and _sections.kind_at(secs, offset) == \
                    _sections.BACK_MATTER:
                continue
            inline = _keys_in(sentence)
            keys = {id_map[i] for i in ids if i in id_map}
            for label in sorted(keys) or []:
                key = figure_key(label)
                if not key:
                    continue
                rec = MentionRecord(
                    figure=key, panels=inline.get(key, ""), sentence=sentence,
                    section=(_section_name(secs, offset) if offset is not None
                             else "unknown"),
                    source=source, path=str(xml_path), offset=offset)
                bucket = out.setdefault(key, [])
                if not any(r.sentence == rec.sentence for r in bucket):
                    bucket.append(rec)
    return out, n_cites


def _mentions_from_regex(text: str, secs: list[dict], source: str, path: str,
                         compound: bool = False,
                         ) -> dict[str, list[MentionRecord]]:
    out: dict[str, list[MentionRecord]] = {}
    contents_lines = [(m.start(), m.end()) for m in _CONTENTS_LINE_RE.finditer(text)]
    for a, b in _sentences(text):
        sentence = _slice(text, a, b)
        if not sentence:
            continue
        keys = _keys_in(sentence, compound)
        if not keys:
            continue
        if any(a < end and b > start for start, end in contents_lines):
            continue
        if _sections.kind_at(secs, a) == _sections.BACK_MATTER:
            continue
        if _is_caption(sentence):
            continue
        for key, panels in keys.items():
            bucket = out.setdefault(key, [])
            if not any(r.sentence == sentence for r in bucket):
                bucket.append(MentionRecord(
                    figure=key, panels=panels, sentence=sentence,
                    section=_section_name(secs, a), source=source,
                    path=path, offset=a))
    return out


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

#: Methods headings. WIDER than `image_corpus._METHODS_RE`, which matched only
#: `Methods`, `Materials and methods` and `Experimental procedures`: the
#: clinical and neuroscience corpora here print `Patients and Methods`,
#: `Subjects and Methods`, `Methods and Materials` and Cell Press's `STAR
#: Methods`, and every one of those returned "Methods heading not found" and
#: showed the opening of the paper instead -- the title page, in place of the
#: staining protocol the adjudicator was asking for.
_METHODS_RE = re.compile(
    r"^#*\s*(?:\d+\.?\s*)?(star\s+methods|methods?\s+and\s+materials?|"
    r"materials?\s+and\s+methods?|patients?\s+and\s+methods?|"
    r"subjects?\s+and\s+methods?|participants?\s+and\s+methods?|"
    r"experimental\s+procedures?|experimental\s+(?:section|methods?)|"
    r"methods?|methodology)\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE)
_NEXT_SECTION_RE = re.compile(
    r"^#*\s*(?:\d+\.?\s*)?(results?|discussion|conclusions?|references?)\s*$",
    re.IGNORECASE | re.MULTILINE)

#: What an imaging sentence looks like. Everything an adjudicator needs to say
#: "these two panels are the same field at two magnifications" or "this is a
#: representative image" is written with one of these words.
_IMAGING_RE = re.compile(
    r"(?i)stain|antibod|microscop|magnif|representative|confocal|software|"
    r"template|atlas|MNI|exposure|acquisition")


def methods_window(text: str, path: str = "") -> MethodsWindow:
    """The head of Methods, and the imaging sentences from the rest of it.

    Four outcomes, and they are four different facts: no text at all, no
    heading matched (so the opening of the paper is shown, and said to be),
    a Methods section that fits, and one that had to be cut -- the cut one
    names both numbers and the file to `Read` for the rest, because a window
    presented without its size reads as the whole section.
    """
    if not (text or "").strip():
        return MethodsWindow(note="no text could be read for this paper",
                             path=path, located=False)

    m = _METHODS_RE.search(text)
    if not m:
        head = text[:METHODS_CHARS]
        return MethodsWindow(
            text=head, full_text=head, total_chars=len(head), path=path,
            start=0, end=len(head), located=False, heading="",
            note="No Methods section identified (no heading matched); "
                 "showing the opening of the paper",
            imaging_sentences=[], imaging_note="")

    heading = " ".join(m.group(0).split()).lstrip("# ").strip()
    start = m.end()
    tail = text[start:]
    nxt = _NEXT_SECTION_RE.search(tail)
    end = start + (nxt.start() if nxt else len(tail))
    body = text[start:end]
    window = body[:METHODS_CHARS]
    truncated = len(body) > METHODS_CHARS
    note = (f"Methods truncated at {METHODS_CHARS:,} of {len(body):,} chars "
            f"-- Read {path} for the rest") if truncated else ""

    pool: list[MentionRecord] = []
    for a, b in _sentences(body):
        if truncated and a < len(window):
            # Already shown in the window above; repeating it would spend the
            # budget on text the reader has.
            continue
        sentence = _slice(body, a, b)
        if _IMAGING_RE.search(sentence):
            pool.append(MentionRecord(
                figure="", panels="", sentence=sentence, section=heading,
                source="", path=path, offset=start + a))
    shown = pool[:METHODS_IMAGING_SENTENCES]
    return MethodsWindow(
        text=window, note=note, heading=heading, path=path, start=start,
        end=end, total_chars=len(body), imaging_sentences=shown,
        imaging_note=(f"{len(shown)} of {len(pool)} shown" if pool else ""),
        located=True, full_text=body)


# ---------------------------------------------------------------------------
# The whole thing
# ---------------------------------------------------------------------------

def _paper_text(paper_dir: Path) -> tuple[str, str, str, list[str]]:
    """`(text, source_name, path, gaps)`.

    `jats.paper_text` first, then the PDF text layer -- the SAME two strings,
    under the SAME names, that `quotes.build_haystack` searches. A paper whose
    PDF has never been through docling has an empty `paper_text` and a
    perfectly good text layer, and reading the first as "this paper says
    nothing" is LESSONS #1 in its purest form.
    """
    gaps: list[str] = []
    try:
        text, _src = jats.paper_text_with_source(paper_dir)
    except Exception as exc:  # noqa: BLE001 -- the loader reaches docling
        text = ""
        gaps.append(f"The paper text could not be loaded ({type(exc).__name__})")
    if (text or "").strip():
        return text, PAPER_TEXT, str(jats.find_xml(paper_dir)
                                     or jats.find_pdf(paper_dir) or paper_dir), gaps

    pdf = jats.find_pdf(paper_dir)
    if pdf is None:
        gaps.append(f"No text source in {paper_dir}: no XML text and no PDF")
        return "", "", str(paper_dir), gaps
    try:
        import fitz
    except ImportError:
        gaps.append("The paper text could not be loaded (PyMuPDF is not "
                    "installed, so the PDF text layer could not be read)")
        return "", "", str(pdf), gaps
    try:
        with fitz.open(str(pdf)) as doc:
            text = "\n".join(doc[i].get_text() for i in range(doc.page_count))
    except Exception as exc:  # noqa: BLE001 -- fitz raises many types; named
        gaps.append(f"The paper text could not be loaded ({type(exc).__name__})")
        return "", "", str(pdf), gaps
    if not text.strip():
        gaps.append(f"{pdf.name} has no text layer (its pages are pictures)")
        return "", "", str(pdf), gaps
    return text, PDF_TEXT_LAYER, str(pdf), gaps


def build_figure_context(paper_dir: str | Path,
                         wanted: Iterable[str] | None = None) -> FigureContext:
    """Everything this paper's text says about its figures. Never raises.

    `wanted` is the set of figures a caller actually cares about (the ones a
    duplication group names); it is what licenses the PDF caption scan, and
    what turns "we have no caption for Figure 9" into a listed gap rather than
    a silence.
    """
    paper_dir = Path(paper_dir)
    want: set[str] | None = None
    if wanted is not None:
        want = {k for k in (figure_key(w) for w in wanted) if k}

    text, text_source, text_path, gaps = _paper_text(paper_dir)
    truncated_text = ""
    if len(text) > PAPER_TEXT_CHARS:
        gaps.append(f"Paper text scanned for figure mentions was truncated at "
                    f"{PAPER_TEXT_CHARS:,} of {len(text):,} chars "
                    f"-- Read {text_path} for the rest")
        truncated_text = text[:PAPER_TEXT_CHARS]
    else:
        truncated_text = text

    captions, tried = resolve_captions(paper_dir, want)

    xml = jats.find_xml(paper_dir)
    id_map: dict[str, str] = {}
    if xml is not None:
        try:
            id_map = jats.figure_id_map(xml)
        except (OSError, ET.ParseError) as exc:
            gaps.append(f"{xml.name} could not be parsed for figure ids "
                        f"({type(exc).__name__}); citations fall back to the "
                        f"figure-reference regex")

    if truncated_text.strip():
        # Chapter-numbered figures (`Figure 2-7`) are read as one figure only
        # when the document's captions or the wanted groups say so.
        compound = uses_compound_numbers(list(captions) + sorted(want or ()))
        mentions, mention_source = extract_mentions(
            paper_dir, truncated_text, text_source,
            xml_path=xml if id_map else None, id_map=id_map,
            compound_numbers=compound)
    else:
        mentions, mention_source = {}, "no text could be read for this paper"

    methods = methods_window(truncated_text, text_path)
    if methods.note and not methods.located:
        gaps.append(methods.note)

    sources: dict[str, str] = {"paper directory": str(paper_dir.resolve())}
    for label, p in (("XML", xml), ("PDF", jats.find_pdf(paper_dir))):
        if p is not None:
            sources[label] = str(Path(p).resolve())
    for label, p in (("figures/figures.json", paper_dir / "figures" / "figures.json"),
                     ("pmc_figures/manifest.json",
                      paper_dir / "pmc_figures" / "manifest.json")):
        if p.is_file():
            sources[label] = str(p.resolve())

    for key in sorted(want or set()):
        if key not in captions:
            gaps.append(f"Caption NOT FOUND for {key} -- tried: "
                        + _tried_phrase(tried, key))
        if not mentions.get(key):
            gaps.append(f"no in-text mention of {key} found in "
                        f"{mention_source or 'any source'}")

    for ms in mentions.values():
        for rec in ms:
            if rec.offset is None:
                gaps.append(f"a citing sentence for {rec.figure} was rebuilt "
                            f"from the XML and could not be located in "
                            f"{text_source or 'the paper text'}")

    return FigureContext(
        captions=captions, caption_sources_tried=tried, mentions=mentions,
        mention_source=mention_source, methods=methods, sources=sources,
        paper_text=truncated_text, paper_text_source=text_source, gaps=gaps)


def _tried_phrase(tried: list[str], key: str) -> str:
    """`JATS <fig> (9 captions, none labelled Figure 9); ...` -- the sources
    tried, said per figure rather than per paper."""
    parts = []
    for row in tried:
        name, _, detail = row.partition(": ")
        if detail.endswith("captions") or detail.endswith("caption"):
            detail = f"{detail}, none labelled {key}"
        parts.append(f"{name} ({detail})")
    return "; ".join(parts) or "no source was available"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _capped(text: str, limit: int, what: str) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f" [{what} truncated at {limit:,} chars]"


def _mention_order(rec: MentionRecord) -> int:
    name = (rec.section or "").lower()
    for i, word in enumerate(("result", "method", "discussion")):
        if word in name:
            return i
    return 3


def render_group_context(ctx: FigureContext, figure_labels: Iterable[str],
                         seen: dict[str, int]) -> list[str]:
    """The context lines for ONE duplication group.

    `seen` maps a figure key to the group index that first printed it in full,
    and is UPDATED here. A figure named by three groups gets its caption once
    and a pointer twice: repeating a 2,000-character caption three times
    spends the prompt on text the reader already has, and -- worse -- makes
    two groups look like independent evidence about different figures.
    """
    keys: list[str] = []
    for label in figure_labels:
        key = figure_key(label)
        if key and key not in keys:
            keys.append(key)

    index = max(seen.values(), default=0) + 1
    lines: list[str] = []
    for key in keys:
        first = seen.get(key)
        cap = ctx.captions.get(key)
        if first is not None:
            if cap:
                lines.append(f'- {key} -- caption: '
                             f'"{cap.caption[:SENTENCE_CHARS]}..." '
                             f'(full caption and citing sentences at '
                             f'Group {first})')
            else:
                lines.append(f'- {key} -- caption: NOT FOUND '
                             f'(already reported at Group {first})')
            continue
        seen[key] = index

        if cap:
            lines.append(f'- {key} -- caption ({cap.source}): '
                         f'"{_capped(cap.caption, CAPTION_CHARS, "caption")}"')
        else:
            lines.append(f"- {key} -- caption: NOT FOUND (sources tried: "
                         f"{'; '.join(ctx.caption_sources_tried) or 'none'})")

        ms = sorted(ctx.mentions.get(key) or [], key=_mention_order)
        if not ms:
            lines.append(f"    cited in text: none found (sources tried: "
                         f"{ctx.mention_source or 'no text could be read'})")
            continue
        for rec in ms[:MENTIONS_PER_FIGURE]:
            lines.append(
                f'    cited in text: '
                f'"{_capped(rec.sentence, SENTENCE_CHARS, "sentence")}" '
                f'({rec.section}; {rec.source})')
        if len(ms) > MENTIONS_PER_FIGURE:
            rest = len(ms) - MENTIONS_PER_FIGURE
            lines.append(f"    {rest} further mention(s) not shown "
                         f"-- Read {ms[0].path}")
    return lines


def render_paper_context(ctx: FigureContext,
                         seen: dict[str, int]) -> tuple[list[str], list[str]]:
    """`(header_lines, tail_lines)` -- what goes above the groups, and below.

    The header names every file by ABSOLUTE path, because the adjudicator can
    `Read` them and a relative path resolves against whatever directory the
    agent happens to be in.
    """
    head: list[str] = ["## Where the paper is (absolute paths; `Read` any of them)",
                       ""]
    for label, path in ctx.sources.items():
        head.append(f"- {label}: {path}")
    head.append(f"- captions: {'; '.join(ctx.caption_sources_tried) or 'no source available'}")
    head.append(f"- in-text mentions: {ctx.mention_source or 'no text could be read'}")
    head.append(f"- paper text: {ctx.paper_text_source or 'none'} "
                f"({len(ctx.paper_text):,} chars)")
    head.append("")

    m = ctx.methods
    if not m.located and not m.text:
        head.append(f"## Methods ({m.note or 'not located'})")
    elif not m.located:
        head.append(f"## Methods (not located -- {m.note}; Read {m.path})")
    elif m.note:
        head.append(f"## Methods ({m.heading}; first {METHODS_CHARS:,} of "
                    f"{m.total_chars:,} chars -- Read {m.path} for the rest)")
    else:
        head.append(f"## Methods ({m.heading}; {m.total_chars:,} chars, "
                    f"complete)")
    head.append("")
    if m.text:
        head.append(m.text)
        head.append("")
    if m.imaging_sentences:
        head.append("### Imaging/staining sentences from the rest of Methods "
                    f"({m.imaging_note})")
        head.append("")
        for rec in m.imaging_sentences:
            head.append(f'- "{_capped(rec.sentence, SENTENCE_CHARS, "sentence")}"')
        head.append("")

    tail: list[str] = []
    others = [k for k in ctx.captions if k not in seen]
    if others:
        tail += ["## Other figures (not involved in any group)", ""]
        for key in others:
            cap = ctx.captions[key]
            tail.append(f'- {key} -- caption ({cap.source}): '
                        f'"{_capped(cap.caption, CAPTION_CHARS, "caption")}"')
        tail.append("")
    return head, tail


def render_context(ctx: FigureContext,
                   groups: Iterable[Iterable[str]]) -> str:
    """Header, one block per group, then the figures no group named.

    Bounded by `CONTEXT_CHARS_PER_PAPER`, and the cut is announced: a prompt
    silently truncated is a prompt whose reader believes it saw everything.
    """
    seen: dict[str, int] = {}
    body: list[str] = []
    for i, group in enumerate(groups, start=1):
        block = render_group_context(ctx, group, seen)
        if block:
            body += [f"### Group {i}", ""] + block + [""]
    head, tail = render_paper_context(ctx, seen)
    out = "\n".join(head + body + tail)
    if len(out) > CONTEXT_CHARS_PER_PAPER:
        out = (out[:CONTEXT_CHARS_PER_PAPER]
               + f"\n\n[figure context truncated at "
                 f"{CONTEXT_CHARS_PER_PAPER:,} chars -- Read the files listed "
                 f"above for the rest]")
    return out

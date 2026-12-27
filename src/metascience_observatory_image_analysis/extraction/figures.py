"""Figure extraction, and the provenance every extracted value must carry.

WHY FIGURES MATTER HERE, IN BOTH DIRECTIONS
-------------------------------------------
The pipeline has been figure-blind: it reads PDF-converted markdown, and docling
drops every figure, leaving a bare `<!-- image -->` marker. Across the 95-paper
corpus that is 703 dropped figures in 90 papers, with 184 captions surviving as
text.

Those 703 markers are docling's count of every GRAPHIC, not of figures: they
include journal logos, ORCID icons and rendered equations. Counting captioned
figures instead gives about 1.9 per paper (~180 corpus-wide), and two
independent methods agree on that -- 184 captions found in the converted text,
and 1.9/paper found by walking PDF text blocks. The smaller number is the real
target; the larger one would have had us extracting mastheads.

That blindness costs in two ways, and they pull in opposite directions.

1. COVERAGE. Papers frequently report an outcome ONLY in a figure -- the group
   means and SD/SEM needed to compute an effect size appear nowhere in the text
   or tables. Those outcomes are currently invisible to every check, and worse,
   they are invisible to the `not_checked` accounting too, so the report's
   denominator is silently wrong. "12 statistics not checked" reads as though 12
   were the number left over, when outcomes that were never enumerated are not
   in the count at all.

2. PRECISION. A number read off a chart carries real error. Measured on the
   figure-extractor benchmark (Fitzgerald, MIT, github figure-extractor), with
   1-pixel click jitter: central tendency ~0.44% median error, but DISPERSION
   3.89% median and 27.7% worst case. Error-bar caps are only a few pixels
   tall, so a one-pixel slip barely moves the mean and wrecks the spread -- a
   b% cap error is roughly a 2b% variance error, which mis-weights a study by
   about sqrt(n) in a pooled model.

   THE DISPERSION FIGURES CHANGED UNDER US, 2026-08-29. They read 4.15% median
   / 37.3% worst until the benchmark discovered its own sweep was seeded via
   Python's `hash()` on a string -- which CPython salts per process, so the
   table "changed on every run and could not be reproduced by anyone,
   including its author" (the benchmark's README). Re-seeded on crc32 it
   reproduces exactly. The medians barely moved; the WORST-case column was the
   part that was noise. A measured claim in this file, falsified by a fix in
   another repository, with nothing here failing.

The consequence is not "avoid figures". It is that a figure-derived value is a
DIFFERENT KIND of value from a printed one, and the system has to know which it
is holding. GRIM, GRIMMER, SPRITE and DEBIT ask whether a number is possible to
its last printed digit; handing them a 4%-error SD manufactures impossibilities
out of correctly-reported data. The same value is perfectly good for asking
whether a plotted mean agrees with a tabulated one.

So every extracted value carries `Provenance`, and the taint PROPAGATES: anything
computed from a figure-derived value is itself figure-derived, and no chain of
arithmetic launders it back into a printed number.

WHY CAPTION-ANCHORED CROPPING
-----------------------------
The obvious approach -- `page.get_images()` -- misses most scientific charts.
Measured over 25 corpus PDFs: 144 embedded raster images, but 56 pages carrying
more than 40 vector drawing operations each. Journal charts are frequently
vector linework, which is not an "image" to the PDF at all. Anchoring on the
caption catches both kinds, because a figure has a caption whether its marks are
pixels or paths.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------

#: Where a number came from, ordered by how much the arithmetic can be trusted.
#: The ordering is the point: it is what lets a check say "I need tier <= 0".
# THE SPLIT IS NOT text-vs-figure. IT IS AS-PRINTED vs MEASURED.
#
# A numeral printed INSIDE a figure -- a data label above a bar, "n = 32" in a
# panel, an axis annotation, an exact p in a legend -- is a number the authors
# asserted. It happens to live in a figure, which says nothing about its
# precision, and it licenses the full severity ladder like any other printed
# value. Only a value we MEASURED off the marks is different in kind.
#
# Getting this wrong in the other direction is expensive: a taxonomy organised
# by medium would refuse to run GRIM on an n printed in a panel, which is both
# wrong and throws away most of what figures uniquely contain.
PRINTED_TEXT = "printed_text"        # stated in the body text
PRINTED_TABLE = "printed_table"      # a table cell
PRINTED_FIGURE = "printed_figure"    # a numeral printed IN the figure or caption
DERIVED = "derived"                  # computed by us from other values
MEASURED_VECTOR = "measured_vector"  # read from the figure's vector path geometry
MEASURED_RASTER = "measured_raster"  # read off a rendered image (click or CV)
IMPUTED = "imputed"                  # supplied by us from convention; never as-printed

# A THIRD KIND, neither as-printed nor measured: TRANSCRIBED BY MACHINE.
#
# An OCR'd table cell is a number the authors printed -- so the as-printed
# semantics hold, and the value has a genuine last printed digit. What is
# missing is not the digit; it is our knowledge of WHICH digit it was. Calling
# it `printed_table` asserts a transcription we cannot vouch for, and one
# misread `8` turns an honest paper's SD into an `impossible` GRIMMER verdict.
# Calling it `measured_raster` states the wrong reason for the refusal -- nothing
# was measured, and an operator told "no last printed digit" will try to
# re-measure a value that only needs re-reading.
#
# The error shapes differ too, which is why they cannot share a channel. A
# measured value's error is CONTINUOUS and has a computable sigma
# (`sigma_from_geometry`), so a tolerance-aware check can still use it. An OCR
# error is DISCRETE and unbounded in effect: 48.90 or 43.90, with nothing in
# between and no sigma that describes it. The `uncertainty` stamp is therefore
# the wrong instrument, and these get a plain refusal of the exact family plus a
# manual promotion path -- a human who confirms the cell against the image
# re-stamps it `printed_table` and the full ladder returns.
OCR_TABLE = "ocr_table"              # transcribed by OCR from a table image
OCR_TEXT = "ocr_text"                # transcribed by OCR from body/figure text

#: Back-compat alias. Retained because `figure_pixels` reads naturally in a
#: report, but it is the RASTER case specifically.
FIGURE_PIXELS = MEASURED_RASTER

#: As-printed channels license the full ladder. Everything else does not.
AS_PRINTED = frozenset({PRINTED_TEXT, PRINTED_TABLE, PRINTED_FIGURE})
MEASURED = frozenset({MEASURED_VECTOR, MEASURED_RASTER})
#: Machine-transcribed: printed in kind, unverified in channel. Disjoint from
#: both of the above, deliberately -- see the block comment.
TRANSCRIBED = frozenset({OCR_TABLE, OCR_TEXT})

RELIABILITY_TIER: dict[str, int] = {
    PRINTED_TEXT: 0,
    PRINTED_TABLE: 0,
    PRINTED_FIGURE: 0,
    DERIVED: 1,
    MEASURED_VECTOR: 2,
    MEASURED_RASTER: 2,
    # Tier 2 with the measured values, so every gate that already refuses tier 2
    # refuses these with no new gate to remember. The tier is about what the
    # ARITHMETIC may rest on; the reason differs and is reported separately.
    OCR_TABLE: 2,
    OCR_TEXT: 2,
    IMPUTED: 3,
}

#: Back-compat: the old names.
COMPUTED = DERIVED
FIGURE_CAPTION = PRINTED_FIGURE

#: Median relative error by quantity, measured on the figure-extractor benchmark
#: at 1-pixel click jitter. Dispersion is an order of magnitude worse than
#: central tendency because error-bar caps are only a few pixels tall.
FIGURE_ERROR_BUDGET: dict[str, float] = {
    "central": 0.0044,      # group mean, median: 0.44% median
    "dispersion": 0.0389,   # SD, SEM, CI half-width: 3.89% median, 27.7% worst
}


def sigma_from_geometry(
    axis_range: float, axis_px: float, jitter_px: float = 1.0
) -> float:
    """Uncertainty of a measured value, IN DATA UNITS, from the pixel geometry.

    Expressing this as a percentage of the value is wrong: pixel error is
    absolute in data units, so a percent-of-value figure blows up near zero and
    misstates any bar with a non-zero baseline.

    And it must be computed per value, not assumed globally. The 3.89% median
    dispersion error implies error-bar caps of roughly 36 px; the 27.7% worst
    case implies caps of about 5 px -- which is exactly the stated cause ("caps
    are only a few pixels tall"). (4 px was the cap implied by the RETRACTED
    37.3%; it survived the constant update and yields 35.4%, not 27.7%.) A single global 4% is simultaneously far too
    lenient for a 4-px cap and too strict for a 200-px one, and it discards the
    only information that lets a downstream check gate itself correctly.
    """
    if axis_px <= 0:
        return float("nan")
    return abs(jitter_px * axis_range / axis_px)


def dispersion_relative_error(cap_height_px: float, jitter_px: float = 1.0) -> float:
    """Relative uncertainty of an error bar, from its measured cap height.

    ~= sqrt(2) * jitter / cap_height. This is why the dispersion cross-check
    must be gated on cap height rather than run unconditionally: below about
    30 px the check has no power at all.
    """
    if cap_height_px <= 0:
        return float("inf")
    return (2 ** 0.5) * jitter_px / cap_height_px


@dataclass(frozen=True)
class Provenance:
    """Where a value came from, and how much that costs it.

    Attached to every extracted number. `tier` is what checks gate on; the rest
    is what a human needs in order to audit a finding back to its source.
    """

    source: str
    method: str = ""                      # docling | pymupdf_crop | human_click | cv_autoreader
    locator: str = ""                     # "Figure 3B", "Table 2 row 4", "p. 7"
    relative_error: float | None = None   # expected, from the error budget
    note: str = ""

    @property
    def tier(self) -> int:
        return RELIABILITY_TIER.get(self.source, 2)

    @property
    def is_as_printed(self) -> bool:
        """Did the paper actually assert this numeral?

        This is the predicate every gate keys off. `impossible` is a claim about
        the paper's own printed digits -- "no dataset produces that mean". A
        measured value was never asserted by the paper; it is OUR measurement of
        the authors' rendering of a number they did not print. That is a
        SEMANTIC bar, not merely a precision one, and it would hold even if
        digitization error went to zero.
        """
        return self.source in AS_PRINTED

    @property
    def is_measured(self) -> bool:
        """True only for values read off the MARKS -- geometry, not numerals."""
        return self.source in MEASURED

    @property
    def is_figure_derived(self) -> bool:
        """Back-compat alias for `is_measured`."""
        return self.is_measured

    def derive(self, note: str = "") -> "Provenance":
        """Provenance for a value computed FROM this one.

        Taint propagates. A mean digitized from a chart, converted to an effect
        size, is still figure-derived -- no amount of downstream arithmetic
        launders it into a printed number, and a conclusion resting on it is
        inherently weaker than the same conclusion resting on a table.
        """
        if self.is_measured or self.source == IMPUTED:
            return Provenance(
                source=self.source,
                method=self.method,
                locator=self.locator,
                relative_error=self.relative_error,
                note=("; ".join(x for x in (self.note, note, "computed downstream") if x)),
            )
        return Provenance(
            source=DERIVED,
            method=self.method,
            locator=self.locator,
            note="; ".join(x for x in (self.note, note) if x),
        )


def combine(*provenances: Provenance, note: str = "") -> Provenance:
    """Provenance for a value computed from several others: the WEAKEST wins.

    An effect size built from a tabulated n and a digitized mean is only as
    trustworthy as the digitized mean.
    """
    if not provenances:
        return Provenance(source=DERIVED, note=note)
    worst = max(provenances, key=lambda p: p.tier)
    return worst.derive(note=note)


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

#: Caption openers. Anchored at a block start, so an in-text mention ("as shown
#: in Figure 3") sitting mid-paragraph is never seen. Supplementary, appendix
#: ("Fig. A.1") and unnumbered ("Figure. Study Cohort Selection") figures count.
#:
#: THE NUMBER IS OPTIONAL, and that is a measured decision. Requiring one lost
#: 43 caption-shaped blocks across the 405-PDF corpus, of which the real
#: captions were JAMA's single-figure style -- a paper with exactly one figure
#: labels it `Figure.` with no number -- and appendix figures numbered `A.1`.
#: `10.1001--jamanetworkopen.2023.51752` is the whole class in one paper: a
#: six-panel figure on p8, ground truth 1 figure in the JATS, 0 found.
#: Unnumbered openers are re-checked below and only survive when a `.` or `:`
#: and a capitalised title follow, which is what separates `Figure. Distribution
#: of Nurse-Family Partnership Treatment Effects` (a caption) from `Figure; the
#: additional outcomes are reported in eTables 5 and 6` (a sentence fragment) --
#: both on that same paper.
#: A figure NUMBER as papers print it, in ONE place because four readers
#: (this caption parser, `figure_context._KEY_RE`, the prose-mention grammar
#: and `pmc_figures._FIG_LABEL_RE`) each carried their own copy and each
#: drifted: `3`, `03`, `S1`, `2-7` / `2\u20137` (a chapter, dashed),
#: `2.10` (a chapter, dotted), `A1` (an appendix), `A1.1` (an appendix
#: chapter). MEASURED 2026-09-14 on the Dickendesher (U Michigan 2013)
#: thesis, 314 pages: the caption parser accepted `Figure 2.10` but every
#: key normaliser read it as `Figure 2`, and `Figure A1.1` matched nothing
#: at all, so the three appendix figures were not figures. The letter must
#: be GLUED to a digit: `Figure legends` and `Figure shows` carry no number.
FIGURE_NUMBER = r"(?:[A-Za-z](?=\d))?\d+(?:[.\-\u2013]\d+)?"


def canonical_figure_number(num: str) -> str:
    """The one spelling of a figure number every join in this package uses.

    `S 1` -> `S1`, `03` -> `3`, `2\u20137` -> `2-7`, `2.10` -> `2-10`,
    `A1.1` -> `A1-1`, `A. 1` -> `A1`. A leading letter is kept (`Figure S1`
    and `Figure 1` are two images; so are `Figure A1` and `Figure 1`); the
    chapter separator is normalised to a hyphen; each numeric part loses
    its leading zeros. Raises ValueError on text that carries no digits, so
    a caller that got here with a non-number finds out.
    """
    txt = "".join(str(num).split()).upper().replace("\u2013", "-")
    i = 0
    while i < len(txt) and txt[i].isalpha():
        i += 1
    prefix, rest = txt[:i], txt[i:]
    parts = [p for p in re.split(r"[.\-]+", rest) if p]
    if not parts or not all(p.isdigit() for p in parts):
        raise ValueError(f"not a figure number: {num!r}")
    return prefix + "-".join(str(int(p)) for p in parts)


#: The supplementary-figure PREFIX family, in ONE place for the same reason
#: `FIGURE_NUMBER` is: three normalisers (this caption parser,
#: `figure_context.figure_key`, `pmc_figures.normalise_label`) each consumed
#: the prefix and emitted `Figure N`, while `publisher_figures.figure_label`
#: emitted `Figure SN` for the same picture. MEASURED 2026-09-14 on
#: `10.1016--j.jalz.2018.02.017`: six figures filed under three labels, a
#: manufactured cross-figure match waiting to happen. `Extended Data`,
#: `Online` and `Appendix` are NOT in this family: they keep today's
#: behaviour (prefix consumed, plain number) until a corpus case shows
#: otherwise. eLife's `Figure supplement N` is a different thing again
#: (the `sup` group below) and is never folded into this.
SUPPLEMENTARY_PREFIX = r"Supplement(?:al|ary)?|Supp\.?|Supporting"
_SUPPLEMENTARY_BEFORE_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z])(?:" + SUPPLEMENTARY_PREFIX + r")\s*$")


def supplementary_figure_number(num: str, preceding: str) -> str:
    """`3` written after `Supplementary` -> `S3`; any letter already glued
    to the digits (`S1`, `A1`) is the authors' own and is kept as is.

    `preceding` is the raw text BEFORE the figure word, so a caller that
    matched `Fig. 3` inside `Supplementary Fig. 3` passes `Supplementary `.
    The canonical spelling is then `canonical_figure_number`'s: this only
    decides whether the S belongs there.
    """
    txt = "".join(str(num).split())
    if not txt or not txt[0].isdigit():
        return num
    if _SUPPLEMENTARY_BEFORE_RE.search(preceding or ""):
        return "S" + txt
    return num


_CAPTION_RE = re.compile(
    r"""^\s*
    (?:(?:(?P<supp>Supplementary|Supplemental|Supp\.?|Supporting)|Extended\s+Data|Online|Appendix)\s+)?
    # `eFigure 4` is how JAMA and NEJM label EVERY figure in their online
    # supplements, and it matched none of the prefixes above -- the `e` is
    # glued to the word, not a separate token. MEASURED on the 909-paper
    # Masliah sweep: main-document findings carried a figure label 97.4% of
    # the time (747/767) against 79.4% in supplements (460/579), and 119 of
    # the 139 unlabelled findings were supplementary. `eFigure` appears 17
    # times in the first six pages of 10.1001--jamaneurol.2023.2560's
    # supplement alone. A reviewer then gets "page 12" and no figure, on
    # exactly the material where the pointer matters most.
    (?P<epref>[eE])?
    (?:Figure|FIGURE|Figs?\.?|FIGS?\.?|fig\.?)\s*
    (?P<sup>(?:supplement|Supplement|SUPPLEMENT)\s*)?
    # A dissertation numbers figures by chapter: `Figure 2-7`, `Figure 3.4`,
    # and its appendices by letter: `Figure A1.1`. MEASURED 2026-09-14 on
    # the Stiles (UCSD 2013) thesis: without the dashed form every chapter-2
    # figure parsed as `Figure 2` and the screening model was handed seven
    # captions under one label. Same day, Dickendesher (U Michigan 2013):
    # without the letter form `Figure A1.1` was not a caption and three
    # appendix figures were not figures. The grammar is `FIGURE_NUMBER`.
    (?P<num>(?:[A-Z]\.\s?)?""" + FIGURE_NUMBER + r""")?
    (?P<panels>[A-Za-z]?(?:\s*(?:,|&|and)\s*[A-Za-z](?![A-Za-z]))*)
    """,
    re.VERBOSE,
)


@dataclass
class Figure:
    """One located figure, with everything needed to audit a claim about it."""

    paper_id: str
    label: str                      # "Figure 3", "Figure S1"
    page: int                       # 1-based
    caption: str = ""
    image_path: str = ""
    bbox: tuple[float, float, float, float] | None = None
    ordinal: int | None = None      # position in reading order
    error_bar_meaning: str | None = None   # SD | SEM | CI | None if unstated
    #: Did the crop actually capture the WHOLE figure? `high` = artwork located
    #: by geometry, grown out to its text furniture, and nothing figure-shaped
    #: left outside. `partial` = a real crop, but growth hit a wall with more
    #: figure on the far side, so a panel may be missing. `low` = cropped, but
    #: the result holds too little ink to be a chart. `none` = no crop;
    #: `image_path` is the whole page. The extractor used to report `success:
    #: true, n_figures: 6` with no signal at all while three of the six crops
    #: were running-header slivers.
    crop_confidence: str = "none"
    provenance: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox) if self.bbox else None
        return d


#: What an error bar MEANS is almost never in the pixels -- it is in the caption.
#: Without it a digitized bar is unusable for an effect size, because SD, SEM and
#: a 95% CI half-width differ by factors of sqrt(n) and ~1.96*sqrt(n).
_ERROR_BAR_PATTERNS = [
    (r"\bstandard\s+deviations?\b|\bS\.?D\.?\b", "SD"),
    (r"\bstandard\s+error(?:s)?(?:\s+of\s+the\s+mean)?\b|\bS\.?E\.?M?\.?\b", "SEM"),
    (r"\b9[05]\s*%\s*(?:confidence\s+interval|CI)\b|\bconfidence\s+intervals?\b", "CI"),
    (r"\binterquartile\b|\bIQR\b", "IQR"),
    (r"\brange\b", "range"),
]


def error_bar_meaning(caption: str) -> str | None:
    """Read what the error bars represent out of the caption, or admit not knowing.

    Returning None is a real result: a figure whose error bars are unlabelled
    cannot yield an effect size, and saying so is more useful than assuming SEM.
    """
    for pattern, meaning in _ERROR_BAR_PATTERNS:
        if re.search(pattern, caption, re.IGNORECASE):
            return meaning
    return None


#: A caption is a sentence; a cross-reference caught mid-paragraph is not.
#: `(Figure 2a,b). For comparison...` breaks across a block boundary, so the
#: NEXT block begins `,b). For comparison` -- it starts a block, matches the
#: caption opener, and is long enough to look like a caption. It produced
#: `Figure_2a_p005.png` on `10.1002--hbm.26595`: a crop of body prose, filed
#: as a figure.
#:
#: The old test was "the tail begins with a comma or a semicolon", and it was
#: too blunt: across 405 PDFs it fired 3 times, and TWO of the three were real
#: captions -- `Fig. 4a,b Laser scanning confocal studies of APP and SYN
#: localization in NT2N cells` and `Fig. 7a,b Western blot synaptic protein
#: expression` on `10.1007--s004010051012`. The panel list `a,b` is part of the
#: LABEL in both the caption and the cross-reference; what distinguishes them is
#: the UNMATCHED CLOSING PAREN, whose opener was in the previous block. So the
#: panel letters are consumed by `_CAPTION_RE` and only a `)` still rejects.
_CROSS_REF_PAREN = re.compile(r"^\s*[),;]")

#: A numbered caption may be followed by a separator or by a title word. What it
#: is never followed by is a sentence continuing around the label -- `Figure 1
#: for flow and retention.` (the tail of "see Figure 1 for flow and retention")
#: and `Fig.1showsthelevelsoflipidperoxidation` are cross-references. The words
#: below are the ones that actually appeared in that position across the corpus;
#: a real caption's first word is a title, not a connective.
#:
#: NO SINGLE LETTERS IN THIS LIST, however connective they look. A lone lowercase
#: letter after the number is a PANEL, not a word: Wiley writes `FIGURE 2 (a) 3D
#: bone and cartilage mesh` and Springer writes `Fig. 1 a Overview`. Listing "a"
#: took `10.1002--jeo2.70119` from 6 figures to 2.
_CROSS_REF_WORDS = frozenset(w for w in """
    a an and are as at be below above by can compared for from gives give given
    has have illustrates in indicates is it of on or presents provides reports
    respectively see shows show showed shown summarises summarizes than that the
    these they this to versus vs was were we which while with
""".split() if len(w) > 1)

#: MDPI splits a long figure across pages and marks the continuation `Figure 1.
#: Cont.` -- measured on `10.3390--nu16193425`, which does it six times for one
#: figure. Each continuation is REAL artwork that is otherwise never cropped, so
#: it is emitted, but under its own label so it cannot be mistaken for a
#: seventh distinct figure.
_CONTINUATION = re.compile(r"^\s*(?:Cont|Continued|Contd)\b\.?\s*$", re.IGNORECASE)

# A REJECTED IDEA, RECORDED BECAUSE IT LOOKS RIGHT AND IS NOT. `10.1111--adb.70159`
# prints blocks reading `Figure 3 two-sample t-test` and `Figure 3 ANOVA` that
# are panel headings inside a chart, not captions, and the obvious geometric
# test is "a caption is never wholly contained in the figure it describes".
# Measured, that test costs far more than it buys. Journals draw a box around
# figure AND caption together, so the caption is inside artwork by construction:
# it took `10.3389--fphar.2023.1288718` from 9 figures to 0,
# `10.1093--neuonc--noaf144` from 2 to 0 (ground truth 2),
# `10.3389--fnana.2023.1090738` from 9 to 0 and four more papers to 0. And it
# did not even catch the case it was written for -- on p8 of adb.70159 those two
# headings have no containing rectangle at all, because the chart around them is
# vector paths with no enclosing box. Restricting it to artwork that extends
# past the caption on both sides fixes the damage and then catches nothing.
# The residual is left in place and reported: adb.70159 yields 6 figures against
# a ground truth of 3.


#: A block made only of `Fig. 3f`-style panel references (see the use in
#: `_parse_caption_block`).
_PANEL_REFS_ONLY = re.compile(
    r"^(?:\s*(?:Supplementary\s+)?(?:Figure|FIGURE|Figs?\.?|fig\.?)\s*"
    + FIGURE_NUMBER + r"\s*[A-Za-z](?:\s*[,&-]\s*[A-Za-z])*\s*)+$")

#: The bare label line of a title-first caption (`_title_first_caption`).
_BARE_LABEL_LINE = re.compile(
    r"^\s*(?:Figure|FIGURE|Fig\.?)\s*(?P<num>" + FIGURE_NUMBER + r")\s*$")


def _title_first_caption(text: str) -> tuple[str, str] | None:
    """BMC's 2008 layout: `Title\nFigure 1\nTitle. Body...` in ONE block.

    The title is printed above the label and then repeated as the caption's
    first sentence, so the anchored opener never matches. MEASURED
    2026-10-01 on 10.1186/1471-2202-9-109: 57 eligible panels and no figure
    label at all, Figures 1-7 all in this shape. Deliberately narrow: the
    label must be a line of its own, numbered, below at most three lines,
    and the text above it must be repeated verbatim as the start of the
    text below it -- prose that merely mentions a figure does not repeat
    itself.
    """
    lines = text.split("\n")
    for i in range(1, min(len(lines), 4)):
        if not _BARE_LABEL_LINE.match(lines[i]):
            continue
        # Compared without whitespace: the repeat wraps differently, and a
        # line-end hyphen (`LV-\nNEP`) must equal `LV-NEP`.
        above = "".join("".join(lines[:i]).split()).rstrip(".")
        below = "".join("".join(lines[i + 1:]).split())
        if len(above) < 10 or not below.startswith(above):
            return None
        return _parse_caption_block("\n".join(lines[i:]))
    return None


def _parse_caption_block(text: str) -> tuple[str, str] | None:
    """(label, caption_body) if this block OPENS a figure caption, else None.

    Structural rather than length-based. The old filters were `len(block) < 40`
    and `len(body) < 15`, and between them they discarded 111 blocks across the
    corpus -- including `Figure 1. Consort flow diagram.` (31 characters,
    `10.1002--jia2.70057`, the paper's only figure) and the bare `Figure 1` /
    `Figure 2` labels that Research Square preprints print on their figure-only
    pages (`10.21203--rs.3.rs-3977182--v1`, 4 figures, 0 found). Length was
    never the signal; sentence position is.
    """
    match = _CAPTION_RE.match(text)
    if not match:
        return _title_first_caption(text)
    num = (match.group("num") or "").strip()
    tail = text[match.end():]
    # A block of nothing but panel references -- `Fig.3f`, `Fig.7i\nFig.7d`,
    # `Fig. 2d` -- is a label printed INSIDE artwork, not a caption. MEASURED
    # 2026-10-01 on 10.1038/ncb2090 pp. 24-25, raw blot scans each tagged
    # with the main-text panel it supports: 24 such blocks parsed as
    # captions `Figure 1`-`Figure 8`, mostly with empty bodies, labelling the scan
    # pages as the paper's own figures. A bare `Figure 1` (Research Square's
    # figure-only pages) carries no panel letter and is unaffected.
    if num and match.group("panels") and _PANEL_REFS_ONLY.match(text):
        return None

    # An unmatched `)` means the opening paren was in the previous block, so
    # this is the back half of `(Figure 2a,b). For comparison...`.
    if _CROSS_REF_PAREN.match(tail):
        return None

    # eLife prints `Figure supplement 3. Distribution plots of ...` and keeps the
    # parent figure's number somewhere else entirely, so the block cannot say
    # which figure it supplements. Calling it `Figure 3` -- which is what
    # dropping the keyword did -- collides with the paper's actual Figure 3:
    # `10.7554--elife.96312` came back with two Figure 2s, two Figure 3s, two
    # Figure 4s and two Figure 5s, one of each being a supplement legend.
    # `eFigure 4` must NOT be rendered "Figure 4". In a JAMA supplement that
    # is the paper's own name for the figure, and the main paper has its own
    # Figure 4 -- a different image entirely. Dropping the `e` sends a
    # reviewer to the wrong figure, which is the same collision the eLife case
    # below describes, arriving through a different door.
    if match.group("epref"):
        kind = "eFigure"
    else:
        kind = "Figure supplement" if match.group("sup") else "Figure"
    # `Supplementary Figure 3` is `Figure S3`, the spelling the publisher
    # manifest already uses for the same picture (`SUPPLEMENTARY_PREFIX`,
    # above): consuming the prefix filed it beside the main text's Figure 3.
    if num and kind == "Figure" and match.group("supp"):
        num = supplementary_figure_number(num, match.group("supp") + " ")
    # An en-dash or dotted chapter separator is the same label as a hyphen
    # one, and the label must be the spelling `figure_context.figure_key`
    # produces, or the caption never joins to its panels.
    label = (kind + " " + canonical_figure_number(num)) if num else kind
    body = tail.strip(" .:|)-\u2013\u2014\n\t")

    if not num:
        # Unnumbered openers are the risky ones, so they must look like a title:
        # a `.` or `:` and then a capital. `Figure; the additional outcomes` is
        # not a caption; `Figure. Distribution of ...` is.
        if not re.match(r"^\s*[.:]\s+[A-Z]", tail):
            return None
    elif body:
        words = body.split()
        if not words:  # e.g. a Figure label followed only by NBSP glyphs
            return None
        first = words[0].strip(".,;:()[]")
        # A separator (`.`, `:`, `|`, dash) means a caption regardless of case:
        # `Figure 1. mRNA levels ...` is a caption and starts lowercase.
        separated = bool(re.match(r"^\s*[.:|\u2013\u2014-]", tail))
        # CASE IS HALF THE TEST. `FIGURE 3 The DIRECT-PLUS dataset` opens with
        # "The" and is a caption; `see Figure 1 for flow and retention` opens
        # with "for" and is not. Matching the connective irrespective of case
        # deleted Figures 3, 4 and 5 of `10.1002--hbm.26595` -- a 5-to-2
        # regression that the paper's own test caught.
        if not separated and first.islower() and first.lower() in _CROSS_REF_WORDS:
            return None
        if not separated and not re.match(r"^\s+\S", tail):
            # Neither a separator nor whitespace: `fig 1_bestsetConverted.png`,
            # a stray converter artefact rather than prose.
            return None

    if _CONTINUATION.match(body):
        return f"{label} (cont.)", ""
    return label, " ".join(body.split())


#: A dot leader: the run of periods a table of contents draws between an entry
#: and its page number (`........ 51`, `. . . . 51`, `… 51`).
_LEADER_RE = re.compile(r"(?:[.\u2026]\s*){4,}\d{1,4}\s*$", re.M)


def is_contents_page(page) -> bool:
    """Is this page a List of Figures (or any contents page) rather than a page
    that carries figures?

    A dissertation's front matter prints every caption opener once more --
    `Figure 2-7. CCRII and CCRIV bind MAG ... ....... 51` -- and each entry
    parses as a caption. MEASURED 2026-09-14 on the Stiles (UCSD 2013) thesis:
    pages 11-12 yielded 27 caption-shaped entries, `figures.json` held 55
    figures for 28 labels, and `resolve_captions` (first hit per key, pages in
    order) handed the screening model the truncated contents line -- title,
    dot leaders and a page number -- instead of the caption under the figure.

    Two signals, both required: at least two caption openers on the page, and
    at least two lines ending in dot leaders plus a page number. A real figure
    page has the first and never the second; a contents page that lists
    tables only has the second and never the first.
    """
    # One read, the same blocks the caption finder reads; unguarded on
    # purpose, since a page that cannot be read must fail loudly there too.
    texts = [block[4] if len(block) > 4 else "" for block in page.get_text("blocks")]
    if len(_LEADER_RE.findall("\n".join(texts))) < 2:
        return False
    openers = sum(1 for text in texts if _parse_caption_block(text) is not None)
    return openers >= 2


def find_captions_in_blocks(page) -> list[tuple[str, str, Any]]:
    """(label, caption, block_rect) for each figure caption, from PDF BLOCKS.

    Matching line-by-line undercounts by about 39% on this corpus (41 captions
    vs 57), because a PDF text layer does not reliably start a caption on a new
    line -- but it does put it in its own block. Blocks also cheaply exclude
    in-text cross-references ("see Figure 1 for a general model depiction"),
    which sit mid-block inside a paragraph and would otherwise be extracted as
    captions pointing at whatever happened to be above them.

    The block's own rectangle comes back with it. The caller used to re-find the
    caption with `page.search_for(caption[:60])`, which is a second, worse
    locator: on page 6 of `10.1002--hbm.26595` it returned a rect at y=51.9 when
    the caption block is at y=460 -- the whole page has no text block above
    y=479 -- and the crop taken above that phantom was 52 points of running
    header. The block that matched already knows where it is.

    Text only, and it has to stay that way: the artwork clustering now depends
    on knowing where the captions are (see `_MAX_CAPTIONS_PER_CLUSTER`), so this
    runs first and cannot take artwork as an input.
    """
    # A List of Figures page is caption-shaped and carries no figure; every
    # consumer of this function must see NO captions there, not 16.
    if is_contents_page(page):
        return []
    out = []
    needs_split = False
    for block in page.get_text("blocks"):
        text = block[4] if len(block) > 4 else ""
        parsed = _parse_caption_block(text)
        if parsed is None:
            needs_split |= bool(re.match(r"^(?:\s*\(?[A-Za-z]\)?\s*\n)+\s*(?:Figure|Fig\.?)\s", text))
            continue
        rect = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        out.append((parsed[0], parsed[1], rect))
    if not needs_split:
        return out
    # Some producers merge the final panel letters with the caption block.
    # Only split off bare panel labels, never a preceding prose paragraph.
    for block in page.get_text("dict").get("blocks", []):
        lines = block.get("lines", [])
        texts = ["".join(span["text"] for span in line["spans"]) for line in lines]
        for i in range(1, len(lines)):
            if not all(re.fullmatch(r"\s*\(?[A-Za-z]\)?\s*", t) for t in texts[:i]):
                break
            parsed = _parse_caption_block("\n".join(texts[i:]))
            if parsed is None or any(row[0] == parsed[0] for row in out):
                continue
            rects = [l["bbox"] for l in lines[i:]]
            rect = (min(r[0] for r in rects), min(r[1] for r in rects),
                    max(r[2] for r in rects), max(r[3] for r in rects))
            out.append((parsed[0], parsed[1], rect))
            break
    return out


#: Artwork smaller than this in either dimension is a rule, a bullet or an
#: underline, not a figure.
_MIN_ART_WIDTH = 50.0
_MIN_ART_HEIGHT = 20.0

#: Two pieces of artwork this close vertically belong to the same figure --
#: a multi-panel chart arrives as several drawings stacked with hairline gaps.
#: This is the SEEDING pad only; `_figure_region` grows the seed out afterwards
#: and is what actually decides the crop.
#:
#: 12 points is much too small to be the whole answer, and the corpus says so.
#: Taking pages that carry exactly ONE caption -- where every gap between
#: consecutive artwork rectangles is by construction a gap WITHIN one figure --
#: over 615 such gaps in 405 PDFs:
#:
#:     <= 6 pt   41.5%      <= 24 pt  64.9%      <= 60 pt  83.1%
#:     <= 12 pt  50.4%      <= 30 pt  72.0%      median    12.0 pt
#:     <= 18 pt  58.7%      <= 40 pt  78.7%      p90      126.1 pt
#:
#: So HALF of all within-figure artwork gaps exceed the merge threshold, and the
#: caption then gets whichever fragment happens to be nearest. Simply raising
#: the number is not the fix: on pages carrying 2+ captions the same
#: distribution is bimodal (52.5% <= 12 pt, then a jump to 61.3% by 40 pt), and
#: those larger gaps are exactly the ones that SEPARATE two figures. Size alone
#: cannot tell the two populations apart. What can is whether anything lies
#: between them -- see `_figure_region`.
_ART_MERGE_GAP = 12.0

#: How far `_figure_region` reaches for the next piece of the figure. Generous
#: on purpose, because it is bounded by barriers rather than by distance: it
#: only ever crosses blank paper. Sized from the same measurement -- 30 points
#: reaches 72% of within-figure artwork gaps directly, and the axis labels
#: sitting in the wider gaps bridge most of the rest by chaining.
_REGION_PAD = 30.0

#: A running header or footer: wide, one line tall, and parked in the page
#: margin. It is neither figure furniture nor a barrier -- just ignored. On
#: `10.1002--hbm.26595` p6 the header `6 of 14 FINKELSTEIN ET AL.` ends 20.8
#: points above the figure, well inside `_REGION_PAD`, and it is short enough to
#: pass for a panel label; without this it would be glued to the top of the crop.
_MARGIN_BAND = 52.0
_MARGIN_LINE_HEIGHT = 16.0
_MARGIN_WIDTH_FRACTION = 0.55

#: A block of body prose. It bounds the figure: whatever is on the far side of a
#: paragraph is not part of this chart.
#:
#: LENGTH IS NOT THE TEST, and measuring it is what shows that. `Diastolic blood
#: pressure of mothers of children aged 12 years C` is a PANEL TITLE on
#: `10.1001--jamanetworkopen.2023.51752` p8 -- 10 words, 62 characters. `As
#: described above, predicted BMI was correlated with observed` is BODY TEXT on
#: `10.1002--hbm.26595` p6 -- 9 words, 62 characters. Any threshold that keeps
#: the panel title also keeps the body line. Treating the panel title as a wall
#: cut that six-panel figure down to its top two panels.
#:
#: What actually separates them is LINE STACKING. Body text arrives as a column
#: of lines on a shared left and right margin at single-line spacing -- those
#: two hbm blocks are 5 points apart with identical x0 and x1. Figure furniture
#: does not stack that way: the JAMA panel title's nearest same-x neighbour is
#: an axis label 43 points below and 168 points narrower, and a y-axis tick
#: column shares x0 but is spaced 27 points apart, well over a line.
#: A wrapped paragraph is TALL, and height is the only honest way to ask. A
#: newline count is not: PyMuPDF returns the x-axis tick row `90 10 20 30 40 50
#: 60 70 80` on `10.1001--jamanetworkopen.2023.51752` p8 as nine "lines" on one
#: 6-point baseline, so counting them called the tick labels a paragraph and
#: walled the figure off from its own axis. Two 9-point lines need ~18 points.
_PROSE_WORDS = 9
_PROSE_MIN_HEIGHT = 18.0
#: ...and prose is WIDE and made of words. A y-axis tick column is tall, narrow
#: and numeric: `100 90 80 70 60 50 40 30 20 10 0` on
#: `10.4103--1673-5374.175063` p4 is 12 points wide, 113 tall and 11 "words",
#: so height and word count alone made a figure's own y-axis a wall and cropped
#: Figure 2 to the right of its own scale.
_PROSE_MIN_WIDTH = 60.0
_PROSE_MAX_NUMERIC = 0.7
_STACK_WORDS = 5
_STACK_LINE_GAP = 7.0
_STACK_X0_SLACK = 4.0
_STACK_X1_SLACK = 12.0

#: Beyond this gap the nearest artwork is not THIS caption's artwork. Measured
#: on `10.1002--hbm.26595`, where every real caption sits 5-15 points from its
#: figure and the nearest wrong candidate is 100 points away.
_MAX_CAPTION_ART_GAP = 72.0

#: How much of a page a captionless picture must cover before it is worth
#: telling the caller about. At 15% a journal masthead or an ORCID icon does not
#: qualify and a real figure does.
_UNCAPTIONED_PAGE_FRACTION = 0.15

#: A PNG this small cannot be a chart. The three bad crops on
#: `10.1002--hbm.26595` were 4,760 / 4,812 / ~5 KB of running header; the three
#: good ones were 65 KB and up. Used only to DOWNGRADE confidence, never to
#: delete a file, because the threshold is a corpus observation, not a law.
_THIN_CROP_BYTES = 8000


#: A DRAWING this large is the page itself -- a background wash, a border box or
#: a clip path -- not a figure. Research Square preprints lay every figure page
#: over one, and `10.21203--rs.3.rs-3977182--v1` p27 also carries a drawing
#: running from y = -18,876 to y = 2,678 on a 1,056-point page. Left in, the
#: nearest artwork to every caption is the whole page, so every crop is the
#: whole page. Raster images are exempt: a scanned full-page figure is real.
_MAX_DRAWING_PAGE_FRACTION = 0.85
_OFF_PAGE_TOLERANCE = 0.10

#: Distance at which two drawing PRIMITIVES are parts of the same picture. Small
#: because it works on the raw paths -- adjacent bars in a bar chart, the axis
#: line under them -- not on figures.
_PRIMITIVE_MERGE_GAP = 12.0

#: Above this many primitives on one page the pairwise clustering is skipped:
#: its sweep is O(n^2) in the worst case and a heavily shaded page can carry
#: thousands of paths; a page that dense is not a bar chart, which is the case
#: clustering exists to rescue. WHAT HAPPENS ABOVE THE CAP MATTERS AS MUCH AS
#: THE CAP. Until 2026-09-14 the raw primitives were handed on unchanged, and
#: every one of them then entered `_figure_region`'s growth pool, which is
#: itself quadratic in the pool -- the guard protected one loop by feeding the
#: next. `10.1073--pnas.2317690121` p5 carries 299,465 paths (a vector heat
#: map); the seven seeds on that page each grew against a 299,635-entry pool,
#: and the paper timed out at 1,800 s in three consecutive sweeps, as did three
#: others (`j.cell.2016.10.019`, `j.cell.2021.11.022`, `j.immuni.2019.07.007`).
#: Above the cap the primitives are now COALESCED onto a grid of
#: `_DENSE_CELL`-point cells first (one rectangle per occupied cell, the union
#: of what fell in it), which bounds the pool by the page area, and the
#: coalesced set is clustered if it fits under the cap.
_MAX_PRIMITIVES = 1500
#: Cell size for coalescing a dense page's primitives, in points: twice the
#: primitive merge gap, so anything clustering would have joined lands in the
#: same or an adjacent cell and the clustering pass joins the cells. A US
#: letter page has at most 26 x 33 = 858 such cells, under `_MAX_PRIMITIVES`.
_DENSE_CELL = 2 * _PRIMITIVE_MERGE_GAP


#: A cluster may close around ONE caption -- that is a journal drawing a box
#: around a figure and its legend together. Closing around a SECOND one means it
#: has swallowed the next figure as well. On `10.4172--2155-9562.1000450` p6 the
#: boxes for Figures 4, 5 and 6 sit within a few points of each other, so the
#: paths of all three merged into one rectangle before anything else could
#: object, and each caption was handed a crop of all three figures.
_MAX_CAPTIONS_PER_CLUSTER = 1


def _cluster_rects(
    rects: list[tuple], pad: float, captions: list[tuple] | None = None
) -> list[tuple]:
    """Connected components of rectangles that come within `pad` of each other.

    Proximity on BOTH axes, with no horizontal-overlap requirement -- unlike
    `_merge_art`, which groups whole figures. Neighbouring bars in a bar chart
    do not overlap horizontally at all.

    `captions` caps how many caption blocks one component may enclose; see
    `_MAX_CAPTIONS_PER_CLUSTER`.
    """
    n = len(rects)
    parent = list(range(n))
    box = [list(r) for r in rects]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def n_caps(b) -> int:
        return sum(1 for c in captions if _contains(tuple(b), c)) if captions else 0

    order = sorted(range(n), key=lambda i: rects[i][1])
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if rects[j][1] > rects[i][3] + pad:
                break
            if _gap(rects[i], rects[j]) > pad:
                continue
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            union = [min(box[ri][0], box[rj][0]), min(box[ri][1], box[rj][1]),
                     max(box[ri][2], box[rj][2]), max(box[ri][3], box[rj][3])]
            if captions:
                merged_caps = n_caps(union)
                if (merged_caps > _MAX_CAPTIONS_PER_CLUSTER
                        and merged_caps > max(n_caps(box[ri]), n_caps(box[rj]))):
                    continue
            parent[ri] = rj
            box[rj] = union
    groups: dict[int, list[float]] = {}
    for i, r in enumerate(rects):
        root = find(i)
        g = groups.get(root)
        if g is None:
            groups[root] = list(r)
        else:
            g[0], g[1] = min(g[0], r[0]), min(g[1], r[1])
            g[2], g[3] = max(g[2], r[2]), max(g[3], r[3])
    return [tuple(g) for g in groups.values()]


def _page_ink(page, captions: list[tuple] | None = None
               ) -> tuple[list[tuple], list[tuple], int]:
    """(figure-sized artwork, sub-threshold ink, images we could not decode).

    The third element is the honest half: see the comment on the raster loop.


    Raster images AND vector drawings, because on this corpus vector linework
    is the common case -- `get_images` alone finds nothing on a chart drawn in
    the PDF's own graphics operators.

    THE SIZE FILTER APPLIES TO THE CLUSTER, NOT THE PATH, and that is the whole
    difference between seeing a bar chart and not seeing it. Filtering each
    drawing at 50x20 points assumes a chart arrives as one big rectangle; a bar
    chart arrives as one small rectangle per bar. Measured on
    `10.2147--jn.s50114` p6, which prints FOUR captioned charts: the bars are 30
    points wide and the axis rules are 0 points tall, so every primitive failed
    the filter and exactly ONE rectangle survived -- a raster image belonging to
    Figure 4. All four captions were then pointed at that one image, and three
    of them were confidently cropped to the wrong figure.

    AND THE UNDERSIZED CLUSTERS ARE RETURNED, NOT DISCARDED, because a figure's
    labels are frequently neither text nor big: converted to outlines they are
    drawings a few points tall, under any size floor, and invisible to
    `get_text` as well. `10.1016--j.scitotenv.2019.05.070` p6 is the whole case
    -- the chart body is a raster at 130.9,54.7-479.7,285.4 and EVERY label sits
    outside it as outlined vector: the title `Aschworth >2`, the three category
    names, the legend box and all nine data labels. Cropping to the raster cut
    off all of them. They are too small to SEED a figure, which is what the
    floor is for, but they can be absorbed once a seed exists.
    """
    art: list[tuple[float, float, float, float]] = []
    page_rect = page.rect
    page_area = page_rect.get_area()
    slack_x = _OFF_PAGE_TOLERANCE * page_rect.width
    slack_y = _OFF_PAGE_TOLERANCE * page_rect.height
    # AN IMAGE WE COULD NOT DECODE IS NOT A PAGE WITHOUT ARTWORK. Swallowing
    # this exception silently turned a failure of OUR decoder into the claim
    # "no artwork found on the page" -- a statement about the paper. MuPDF
    # raises here on a damaged colour profile ("cmsOpenProfileFromMem failed",
    # observed in a 300-document sweep), and the crop then reported a reason
    # that was simply untrue. The count is carried out so the caller can say
    # which of the two happened.
    unreadable_images = 0
    for img in page.get_images(full=True):
        try:
            for r in page.get_image_rects(img[0]):
                art.append((r.x0, r.y0, r.x1, r.y1))
        except Exception:
            unreadable_images += 1
            continue
    primitives: list[tuple[float, float, float, float]] = []
    for drawing in page.get_drawings():
        r = drawing.get("rect")
        if r is None:
            continue
        if (r.x0 < page_rect.x0 - slack_x or r.y0 < page_rect.y0 - slack_y
                or r.x1 > page_rect.x1 + slack_x or r.y1 > page_rect.y1 + slack_y):
            continue
        if page_area and r.get_area() >= _MAX_DRAWING_PAGE_FRACTION * page_area:
            continue
        primitives.append((r.x0, r.y0, r.x1, r.y1))
    if len(primitives) > _MAX_PRIMITIVES:
        primitives = _coalesce_dense(primitives, _DENSE_CELL)
    grouped = (_cluster_rects(primitives, _PRIMITIVE_MERGE_GAP, captions)
               if len(primitives) <= _MAX_PRIMITIVES else primitives)
    small: list[tuple[float, float, float, float]] = []
    for c in grouped:
        if c[2] - c[0] >= _MIN_ART_WIDTH and c[3] - c[1] >= _MIN_ART_HEIGHT:
            art.append(c)
        else:
            small.append(c)
    return art, small, unreadable_images


def _coalesce_dense(rects: list[tuple], cell: float) -> list[tuple]:
    """One rectangle per occupied `cell`-point grid cell: the union of every
    primitive whose top-left corner falls in it. Linear in the input and
    bounded above by the page area, which is what a page of 300,000 paths
    needs before anything quadratic sees it (see `_MAX_PRIMITIVES`). A
    primitive larger than a cell still contributes its full extent, so a
    long axis rule is not shortened, only merged with its neighbours."""
    cells: dict[tuple[int, int], list[float]] = {}
    for r in rects:
        key = (int(r[0] // cell), int(r[1] // cell))
        box = cells.get(key)
        if box is None:
            cells[key] = [r[0], r[1], r[2], r[3]]
        else:
            if r[0] < box[0]:
                box[0] = r[0]
            if r[1] < box[1]:
                box[1] = r[1]
            if r[2] > box[2]:
                box[2] = r[2]
            if r[3] > box[3]:
                box[3] = r[3]
    return [tuple(b) for _, b in sorted(cells.items())]


def _art_rects(page) -> list[tuple[float, float, float, float]]:
    """Figure-sized artwork only -- the rectangles a caption may be matched to."""
    return _page_ink(page)[0]


def _merge_art(
    rects: list[tuple[float, float, float, float]],
    captions: list[tuple] | None = None,
) -> list[tuple]:
    """Group artwork rectangles into one cluster per figure.

    Merging requires the two pieces to OVERLAP HORIZONTALLY as well as sit close
    vertically, and every cluster is retested until nothing more merges. The
    original walked the list in y order and only ever compared against the
    single most recent cluster, so one tall drawing swallowed everything below
    it: on `10.2147--jn.s50114` p11, three separately captioned figures came
    back as one cluster spanning 71,28 to 558,649 -- almost the entire page --
    and all three captions were handed the same crop.

    `captions` is the page's caption rectangles, and a merge that would bring in
    a caption neither piece already held is refused. Journals that box a figure
    together WITH its caption stack those boxes with hairline gaps, so on
    `10.4172--2155-9562.1000450` p6 the boxes for Figures 4, 5 and 6 merged into
    one cluster; because each box encloses a caption, no caption could bound the
    region either, and the Figure 6 crop came back containing all three figures
    and all three captions. Counting captions is the test that survives both
    layouts: a box holding its own caption keeps it, and a merge that would
    collect a second one does not happen.
    """
    def n_captions(box) -> int:
        return sum(1 for c in (captions or []) if _contains(box, c))

    clusters = [list(r) for r in sorted(rects, key=lambda r: (r[1], r[0]))]
    merged = True
    while merged:
        merged = False
        out: list[list[float]] = []
        for c in clusters:
            for o in out:
                x_overlap = min(c[2], o[2]) - max(c[0], o[0])
                if x_overlap <= 0 or _gap(tuple(c), tuple(o)) > _ART_MERGE_GAP:
                    continue
                union = (min(o[0], c[0]), min(o[1], c[1]),
                         max(o[2], c[2]), max(o[3], c[3]))
                if captions:
                    merged_caps = n_captions(union)
                    if (merged_caps > _MAX_CAPTIONS_PER_CLUSTER
                            and merged_caps > max(n_captions(tuple(c)),
                                                  n_captions(tuple(o)))):
                        continue
                o[0], o[1], o[2], o[3] = union
                merged = True
                break
            else:
                out.append(list(c))
        clusters = out
    return [tuple(c) for c in clusters]


def _gap(a: tuple, b: tuple) -> float:
    """Separation between two rectangles in points; 0 if they touch or overlap.

    The L-infinity separation (the larger of the two axis gaps), so a piece
    offset diagonally counts as near only when it is near on BOTH axes. Using
    the smaller gap instead would let a region reach sideways along a whole page
    to grab something at an unrelated height.
    """
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return max(dx, dy)


def _overlaps(a: tuple, b: tuple, pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0]
                or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _contains(outer: tuple, inner: tuple) -> bool:
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and outer[2] >= inner[2] and outer[3] >= inner[3])


def _prose_flags(blocks: list[tuple[tuple, str]]) -> list[bool]:
    """Which of the page's text blocks are body prose -- the walls.

    Two ways to be prose, and the second one is the one that matters on real
    journal PDFs: a wrapped paragraph in a single block, or a single line that
    is part of a stack of lines sharing a margin (see `_PROSE_WORDS`).
    """
    words = [len(t.split()) for _, t in blocks]
    flags = []
    for i, (rect, text) in enumerate(blocks):
        toks = text.split()
        numeric = sum(1 for t in toks
                      if t.strip("()[].,;:%+-–−").replace(".", "", 1).isdigit())
        wordy = not toks or numeric / len(toks) <= _PROSE_MAX_NUMERIC
        prose = (wordy
                 and rect[3] - rect[1] >= _PROSE_MIN_HEIGHT
                 and rect[2] - rect[0] >= _PROSE_MIN_WIDTH
                 and words[i] >= _PROSE_WORDS)
        if not prose and wordy and words[i] >= _STACK_WORDS:
            for j, (other, _) in enumerate(blocks):
                if j == i or words[j] < _STACK_WORDS:
                    continue
                if (abs(other[0] - rect[0]) <= _STACK_X0_SLACK
                        and abs(other[2] - rect[2]) <= _STACK_X1_SLACK
                        and 0 <= _gap(rect, other) <= _STACK_LINE_GAP):
                    prose = True
                    break
        flags.append(prose)
    return flags


def _is_margin_furniture(rect: tuple, page_rect: tuple) -> bool:
    """A running header, footer or folio: wide, one line tall, in the margin."""
    width = rect[2] - rect[0]
    height = rect[3] - rect[1]
    page_w = page_rect[2] - page_rect[0]
    page_h = page_rect[3] - page_rect[1]
    in_margin = (rect[1] - page_rect[1] <= _MARGIN_BAND
                 or page_rect[3] - rect[3] <= _MARGIN_BAND)
    return (in_margin and height <= _MARGIN_LINE_HEIGHT
            and width >= _MARGIN_WIDTH_FRACTION * page_w and page_h > 0)


def _figure_region(
    seed: tuple,
    pool: list[tuple[tuple, str]],
    barriers: list[tuple],
    quiet: frozenset | set | tuple = (),
) -> tuple[tuple, list[tuple[tuple, str]]]:
    """Grow the seed artwork out to the WHOLE figure. Returns (region, blocked).

    THIS IS THE FIX FOR CLIPPED CROPS, AND IT IS THE LARGER OF THE TWO PROBLEMS.
    Cropping to the artwork's own bounding box sounds right and is not, because
    `get_drawings()` returns PATHS and a chart's axis tick labels, axis titles,
    panel letters and legend text are not paths -- they are text. Measured over
    1,042 cropped figures on the 405-PDF corpus, 20.6% had label-shaped text
    still sitting outside the crop, and 10.5% had further artwork within 40
    points that the merge gap had excluded. Inspected by eye, the results are
    not "slightly tight": `10.1016--j.lana.2024.100710` Figure 1 came back as
    six naked forest plots with every axis, every panel title and the entire
    legend cut away -- an image from which nothing can be read at all.
    `10.4103--1673-5374.175063` Figure 1 lost panel A's y-axis and every
    category label under both panels.

    WHY GROWTH IS BOUNDED BY BARRIERS RATHER THAN BY DISTANCE. Half of all
    within-figure artwork gaps exceed 12 points and a tenth exceed 126 (see
    `_ART_MERGE_GAP`), so no threshold separates "the next panel of this figure"
    from "the next figure". What separates them is not distance, it is that
    something is printed IN BETWEEN: a caption, or a paragraph of body text. So
    the region grows freely across blank paper and stops dead at a barrier. On a
    page carrying one figure there is nothing to over-merge into; on a page
    carrying two, each figure's own caption is the wall.

    THE ASYMMETRY IS DELIBERATE. This is JOB A -- produce an image a human can
    look at. A crop carrying 20 extra points of white space costs the reader
    nothing; a crop missing the y-axis costs them the figure. So where the
    evidence is ambiguous this grows rather than trims, and says `partial` when
    a barrier stopped it (`blocked`), rather than returning a confident box.

    `pool` is (rect, kind) for every candidate on the page, kind in
    {"art", "text"}. `barriers` are the rects growth may never swallow.

    `quiet` names the walls whose blocking is NORMAL and is therefore left out
    of `blocked`: the captions, and the column strips of side-by-side figures. A
    figure ends at a caption -- that is what a caption is for -- and reporting it
    as possible clipping made `partial` meaningless: it fired on 13 of the 17
    figures of `10.2147--jn.s50114`, a two-column paper where every figure abuts
    another figure's caption. What is left is the case that really is ambiguous,
    a figure walled off by a PARAGRAPH of body text, where the material beyond
    might be the rest of the figure or might be a different figure entirely.
    """
    region = tuple(seed)
    remaining = [c for c in pool if not _contains(region, c[0])]
    # A barrier already inside the seed cannot bound it -- that is a caption or
    # a paragraph printed INSIDE the figure, and refusing to grow at all would
    # be the wrong answer. Only barriers outside the seed are walls.
    walls = [b for b in barriers if not _overlaps(b, region)]
    blocked: list[tuple[tuple, str]] = []
    changed = True
    # Each pass walks the survivors in their original order and keeps only
    # the ones still out of reach; a candidate is decided at most once. This
    # used to be `for cand in list(remaining)` with `remaining.remove(cand)`,
    # an O(n) removal inside an O(n) walk -- harmless at a few hundred
    # candidates and a 1,800-second timeout at 300,000 (the pnas p5 case
    # under `_MAX_PRIMITIVES`). The decisions are identical: the walk order,
    # the region a candidate is tested against, and what is dropped or kept
    # per pass are unchanged.
    while changed:
        changed = False
        kept: list[tuple[tuple, str]] = []
        for cand in remaining:
            rect = cand[0]
            if _contains(region, rect):
                continue
            if _gap(rect, region) > _REGION_PAD:
                kept.append(cand)
                continue
            grown = (min(region[0], rect[0]), min(region[1], rect[1]),
                     max(region[2], rect[2]), max(region[3], rect[3]))
            hit = [w for w in walls if _overlaps(w, grown)]
            if hit:
                if any(w not in quiet for w in hit):
                    blocked.append(cand)
                continue
            region = grown
            changed = True
        remaining = kept
    return region, blocked


#: Two grown regions this coincident are one figure seen from two seeds. Growth
#: is not quite deterministic across seeds, because a wall that sits inside one
#: seed is not a wall for it -- so the four panel clusters of Figure 2 on
#: `10.4103--1673-5374.175063` p4 produced three near-identical regions, and the
#: caption then had three candidates for one figure.
_REGION_SAME_FRACTION = 0.5


def _absorb_overlapping(regions: list[tuple]) -> list[tuple]:
    """Union regions that substantially overlap; leave neighbours alone."""
    out: list[list[float]] = []
    for r in sorted(regions, key=lambda r: -(r[2] - r[0]) * (r[3] - r[1])):
        for o in out:
            ix = min(r[2], o[2]) - max(r[0], o[0])
            iy = min(r[3], o[3]) - max(r[1], o[1])
            small = min((r[2] - r[0]) * (r[3] - r[1]),
                        (o[2] - o[0]) * (o[3] - o[1]))
            if ix > 0 and iy > 0 and small > 0 and ix * iy >= _REGION_SAME_FRACTION * small:
                o[0], o[1] = min(o[0], r[0]), min(o[1], r[1])
                o[2], o[3] = max(o[2], r[2]), max(o[3], r[3])
                break
        else:
            out.append(list(r))
    return [tuple(o) for o in out]


def _column_walls(caption_rects: list[tuple], page_box: tuple) -> list[tuple]:
    """Full-height walls down the gutters between side-by-side captions.

    TWO CAPTIONS SIDE BY SIDE MEAN TWO COLUMNS, and nothing is printed in the
    gutter between two figures set beside each other, so no ordinary barrier
    separates them. On `10.2147--jn.s50114` p6 the two top charts are 52 points
    apart and the right one's y-axis title, `Striatal MCP-1 (pg/mL)`, reaches 18
    points into the gutter -- close enough for the left figure's region to
    absorb it and then chain onward into the right chart. Both charts became one
    region, and only one of the two captions could claim it; the other was left
    with a photomicrograph from further down the page.

    The captions themselves say where the columns are. A caption spanning the
    full measure produces no groups and no walls, which is what a single-column
    page should get.
    """
    if len(caption_rects) < 2:
        return []
    spans = sorted((c[0], c[2]) for c in caption_rects)
    groups: list[list[float]] = []
    for x0, x1 in spans:
        if groups and x0 < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], x1)
        else:
            groups.append([x0, x1])
    return [
        (mid - 0.5, page_box[1], mid + 0.5, page_box[3])
        for a, b in zip(groups, groups[1:])
        for mid in [(a[1] + b[0]) / 2.0]
    ]


def _artwork_for_caption(
    caption_rect: tuple[float, float, float, float],
    clusters: list[tuple[float, float, float, float]],
) -> tuple[tuple | None, float]:
    """The artwork cluster this caption belongs to, and its gap in points.

    Nearest cluster above OR below. Both directions are needed: on
    `10.1002--hbm.26595` Figures 1, 3 and 4 sit above their captions and
    Figures 2 and 5 sit below theirs, in the same document. The old code
    assumed "above" unconditionally, which is why the two below-captioned
    figures came back as slivers of running header.

    A cluster that overlaps the caption HORIZONTALLY always beats one that does
    not, however much closer the other one is vertically. On
    `10.2147--jn.s50114` p6 two bar charts sit side by side over side-by-side
    captions; measured on vertical distance alone, Figure 3's caption is 84.3
    points below the LEFT chart and 85.3 below its own, so a one-point
    difference across a page-width gutter picked the wrong figure. Vertical
    distance is only meaningful within a column. The fallback to non-overlapping
    clusters is not a fallback for nothing: on `10.1002--hbm.26595` p6 the
    caption is set BESIDE the figure, sharing no x at all.
    """
    cap_x0, cap_y0, cap_x1, cap_y1 = caption_rect
    best, best_gap = None, float("inf")
    best_aligned = False
    for cluster in clusters:
        x0, y0, x1, y1 = cluster
        if y1 <= cap_y0:
            gap = cap_y0 - y1          # artwork above the caption
        elif y0 >= cap_y1:
            gap = y0 - cap_y1          # artwork below the caption
        else:
            gap = 0.0                  # overlapping; treat as adjacent
        aligned = min(x1, cap_x1) - max(x0, cap_x0) > 0
        if (aligned, -gap) > (best_aligned, -best_gap):
            best, best_gap, best_aligned = cluster, gap, aligned
    return best, best_gap


# --------------------------------------------------------------------------
# WHY NOTHING IN `out_dir` IS EVER REUSED
# --------------------------------------------------------------------------
#
# THE INVARIANT: the returned `image_path` must show the region the returned
# `bbox` describes. Everything below exists to keep it, because a model told
# "here is the crop, confidence high, bbox = (...)" has no way to notice that
# the two disagree -- it will read values off whatever pixels it was handed and
# report them as a finding about the paper.
#
# Both writes used to be guarded by `if not <path>.exists()`, and that guard
# broke the invariant in TWO independent ways.
#
# 1. ACROSS CALLS. The crop RECTANGLE changed (artwork located by geometry,
#    rather than a fixed band above the caption) but the guard did not, so on
#    any paper carrying crops from the older code the new bbox was computed and
#    returned while the write was skipped and the OLD file was handed back.
#    Measured on `10.1002--hbm.26595`, a pre-existing `figures/` dir vs an empty
#    one, same commit, same bbox in both:
#
#        Figure 1   high  123,818 B   vs   high  110,298 B
#        Figure 2   low     4,760 B   vs   high  191,636 B
#        Figure 3   high  502,234 B   vs   high  763,480 B
#        Figure 4   high  126,847 B   vs   high  115,859 B
#        Figure 5   low     4,812 B   vs   high  338,673 B
#
#    All five disagree. Figures 1, 3 and 4 came back `high` with no warning
#    while pointing at the wrong region -- the silent case, and the dangerous
#    one. Four papers on disk have `figures/` dirs (16 crops) and every re-run
#    was affected. `dpi` was equally unkeyed: asking for 300 against a directory
#    rendered at 150 returned 1241x1630 px where 2481x3260 was requested.
#
# 2. WITHIN ONE CALL, in a completely empty directory. Two captions on the same
#    page can reduce to the same filename. Measured across all 144 corpus PDFs,
#    it happens on 2 of them (`10.1177--20552076241242328` p15, "Figure 5"
#    twice; `10.1186--s13012-023-01333-9` p15, "Figure 2" twice). The second
#    crop was skipped and BOTH Figure records pointed at the first file: one of
#    them reported bbox 124,514,484,672 -- 750x328 px -- against a 1008x231 px
#    image, `crop_confidence: high` on both. No staleness involved, which is why
#    a test suite of fresh temp dirs could never have caught it.
#
# WHY ALWAYS REWRITE RATHER THAN FIX THE CACHE KEY. A sound key has to encode
# the bbox and the dpi, and there are only two places to put it:
#
#   - IN THE FILENAME. `bundle.py` reads both filename shapes and I cannot
#     change them: `^page[_-]?\d+\.(png|jpg|jpeg|webp)$` is how it tells page
#     renders from figures when counting (a `page_003_300dpi.png` would be
#     counted as a figure), and `(?P<label>.+?)_p(?P<page>\d+)$` is how it
#     recovers a crop's label and page when `figures.json` is missing -- that
#     one is anchored at the end, so any suffix after the page number breaks it.
#   - IN A SIDECAR. That is a second source of truth living in a directory that
#     humans, the HTML bundle and the annotation round-trip all write to. It
#     desyncs whenever a PNG is replaced, deleted or half-written, and its own
#     staleness is undetectable by exactly the argument above.
#
# A cheaper trick -- compare the PNG header's pixel dimensions against the
# expected `round(w * zoom) x round(h * zoom)` -- catches both failures measured
# here but is a heuristic: two different bboxes of equal pixel size pass it. The
# error it lets through is silent, and the thing it buys is 1.11 seconds.
#
# THAT IS THE WHOLE COST. Cold vs warm over the four papers that have `figures/`
# dirs: 3.98s vs 2.87s, so the cache was saving 1.11s total (28%), between 0.02s
# and 0.89s per paper. It is local CPU -- PyMuPDF, no network, no API, no token
# spend -- so there is no budget being protected here, only wall-clock on a
# developer re-run, which is precisely the case where the stale read bit.
#
# Rewriting unconditionally also repairs the four on-disk `figures/` dirs on
# their next run, and heals a truncated PNG from an interrupted render, which
# the `exists()` guard would otherwise have preserved forever.
def extract_figures(
    pdf_path: str | Path,
    out_dir: str | Path | None = None,
    dpi: int = 150,
    render_pages: bool = True,
) -> dict[str, Any]:
    """Locate every figure in a PDF, crop it, and pair it with its caption.

    Approach: render each page, find caption blocks in the text layer, and crop
    the artwork nearest each caption, above it or below it. This catches vector
    charts, which `page.get_images()` does not see at all -- and on this corpus
    vector linework is the common case, not the exception.

    Every PNG this writes is written FRESH; nothing already in `out_dir` is
    reused, and the argument for that is the block comment above. Costs nothing
    but CPU: PyMuPDF is local, no network, no API.

    Clustering drawing PRIMITIVES rather than filtering them, and re-walking a
    document that produced no figures, cost 0.90 -> 1.22 seconds per paper
    measured over 30 corpus PDFs. That buys 34 more figures found across the
    corpus and the difference between a bar chart being visible and invisible;
    the budget being spent is a developer's wall clock, not tokens.
    """
    try:
        import fitz
    except ImportError:
        return {
            "success": False,
            "error": "PyMuPDF not installed. Run: pip install pymupdf",
            "figures": [],
        }

    # Same mute+drain as extract_panels: this function runs FIRST in the
    # image track, and structure-tree complaints come from walking the
    # tagged-PDF tree here, not from stream harvest. See panels._mute_mupdf
    # for why these must not select the pdfplumber fallback.
    from ..image_forensics.panels import _attach_mupdf_notes, _mute_mupdf
    _mute_mupdf()

    pdf_path = Path(pdf_path)
    paper_id = pdf_path.parent.name or pdf_path.stem
    out_dir = Path(out_dir) if out_dir else pdf_path.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    zoom = dpi / 72.0
    figures: list[Figure] = []
    warnings: list[str] = []
    contents_pages: list[int] = []
    #: Crop filenames already taken BY THIS CALL -- the only cache here, and the
    #: one that is sound by construction, because within a single call `dpi` is
    #: fixed and every entry was written by this loop. It exists to stop two
    #: same-page captions sharing one file (2 of 144 corpus PDFs; see above).
    claimed: set[str] = set()

    with fitz.open(pdf_path) as doc:
        # A DOCUMENT WE CANNOT READ IS NOT A DOCUMENT WITH NO FIGURES.
        # MEASURED on a corpus PDF truncated to half its bytes: `fitz.open`
        # SUCCEEDS, `page_count` comes back 0 and `is_repaired` True, so the
        # loop below has nothing to iterate, the `if not figures` pass has
        # nothing to walk, and this returned `success: true, n_figures: 0,
        # warnings: []` -- a confident statement that a paper with figures has
        # none. Downstream that is indistinguishable from a genuinely
        # figureless paper, and a figure the review never saw ends up neither
        # read nor recorded as unread.
        #
        # `is_repaired` alone is enough to refuse: it means MuPDF could not
        # parse the file as written and rebuilt what it could from the object
        # stream, so the page count, the text blocks and the drawing commands
        # below would describe a reconstruction rather than the paper.
        #
        # AND IT COSTS NOTHING ON REAL PAPERS. Measured across every main PDF
        # in the working corpus and the ground-truth set (97 + 68 = 165 files):
        # ZERO are repaired and ZERO are zero-page. This refusal fires only on
        # a file that is genuinely broken -- which is the standard a flag has to
        # meet here, because one that fires on correct input teaches a reader to
        # ignore it.
        if doc.page_count == 0 or doc.is_repaired:
            reason = ("has no pages" if doc.page_count == 0 else
                      f"had to be repaired to open at all; {doc.page_count} "
                      "page(s) were recovered")
            unread_warnings = [
                f"UNREADABLE PDF: {pdf_path.name} {reason}. No figure was "
                "looked for and none was ruled out; do not report "
                "`n_figures: 0` as a property of this paper."
            ]
            _attach_mupdf_notes(unread_warnings)
            return {
                "success": False,
                "error": (
                    f"cannot read {pdf_path.name}: the file {reason}. It is "
                    "corrupt, truncated, or not a PDF. NOTHING was extracted, "
                    "so this paper's figures are UNKNOWN, not absent."
                ),
                "paper_id": paper_id,
                "pdf": str(pdf_path),
                "unreadable": True,
                "page_count": doc.page_count,
                "is_repaired": bool(doc.is_repaired),
                "n_figures": 0,
                "figures": [],
                "warnings": unread_warnings,
                "output_dir": str(out_dir),
            }

        for page_index, page in enumerate(doc, start=1):
            # A List of Figures page is caption-shaped and carries no figure;
            # it is refused BY NAME below, never read as 16 captions.
            if is_contents_page(page):
                contents_pages.append(page_index)
                continue
            # Captions first: the artwork clustering needs them, because a
            # caption is the one thing that says where one figure's ink stops
            # and the next one's starts (see `_MAX_CAPTIONS_PER_CLUSTER`).
            captions = find_captions_in_blocks(page)
            if not captions:
                continue
            caption_rects = [c[2] for c in captions]
            art_rects, small_ink, bad_images = _page_ink(
                page, captions=caption_rects)

            page_png = None
            if render_pages:
                # Rendered once per page per call, unconditionally. The name
                # carries no `dpi`, so an `exists()` guard here silently served
                # a 150-dpi render to a caller who asked for 300 -- measured at
                # 1241x1630 px against the 2481x3260 px requested. The name has
                # to stay exactly `page_NNN.png`: `bundle.py` matches
                # `^page[_-]?\d+\.(png|...)$` to keep page renders out of the
                # figure count.
                page_png = out_dir / f"page_{page_index:03d}.png"
                page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(page_png)

            # Sort the page's text once into the three roles growth needs:
            # BARRIER (body prose, and every caption -- the walls a figure region
            # may not cross), FURNITURE (short label-shaped text: axis ticks,
            # axis titles, panel letters, legend entries -- the parts of the
            # figure that are text rather than paths, and the parts the old crop
            # sliced off), and ignored margin junk.
            page_box = (page.rect.x0, page.rect.y0, page.rect.x1, page.rect.y1)
            others = []
            for block in page.get_text("blocks"):
                rect = (float(block[0]), float(block[1]),
                        float(block[2]), float(block[3]))
                if rect in caption_rects or _is_margin_furniture(rect, page_box):
                    continue
                others.append((rect, block[4] if len(block) > 4 else ""))
            gutters = _column_walls(caption_rects, page_box)
            barriers: list[tuple] = list(caption_rects) + gutters
            # Captions and gutters are where a figure NORMALLY ends, so stopping
            # at one is not evidence of clipping -- see `_figure_region`.
            quiet_walls = set(caption_rects) | set(gutters)
            furniture: list[tuple] = []
            for (rect, _), prose in zip(others, _prose_flags(others)):
                (barriers if prose else furniture).append(rect)
            # `ink` is absorbable but never evidence of clipping -- see the
            # `held_back` filter below. A stray rule near a figure is not a
            # missing panel.
            #
            # The margin test applies to RULES as much as to text. On
            # `10.2147--jn.s50114` p6 the header rule runs 54,40 to 541,40 --
            # full width, zero height -- and it is within reach of both of the
            # page's top charts, so it bridged two separately captioned figures
            # into one region and the second caption lost its figure entirely.
            pool = ([(r, "art") for r in art_rects]
                    + [(r, "text") for r in furniture]
                    + [(r, "ink") for r in small_ink
                       if not _is_margin_furniture(r, page_box)])

            # A FIGURE BOX THAT ALREADY HOLDS ITS OWN CAPTION IS FINISHED.
            # Frontiers, OUP and Wiley draw a panel around artwork AND caption
            # together, and that box is a single drawing, so the caption sits
            # inside the seed and cannot bound it -- growth ran straight past
            # the caption and took in the next thing on the page. On
            # `10.3389--fphar.2023.1288718` p9 the Figure 3 crop came back
            # holding the figure, its caption, Table 4 in full and the table's
            # footnote. Nothing belonging to a figure is ever printed outside a
            # box that encloses its caption, so the seed is the answer.
            def _region_for(seed: tuple):
                if any(_contains(seed, c) for c in caption_rects):
                    return seed, []
                return _figure_region(seed, pool, barriers, quiet=quiet_walls)

            # GROW FIRST, THEN MATCH. The caption is matched against whole
            # figure regions, not against bare artwork, because the distance
            # from a caption to the paths of its own chart is not the distance
            # to the chart: the chart's axis labels are in between. On
            # `10.2147--jn.s50114` p6, Figure 1's caption sits 84.5 points below
            # the last path of its own bar chart -- past `_MAX_CAPTION_ART_GAP`
            # -- because the category labels `Vehicle`, `Rotenone`,
            # `+Cerebrolysin 21.5 mg/kg` occupy the 72 points between them. It
            # therefore matched a different figure's artwork 14.5 points away,
            # on the other side of the page. Grown, its own region reaches the
            # labels and the gap is 6.5 points.
            clusters = _merge_art(art_rects, captions=caption_rects)
            regions: list[tuple] = []
            for cluster in clusters:
                grown, _ = _region_for(cluster)
                if grown not in regions:
                    regions.append(grown)
            regions = _absorb_overlapping(regions)

            # ONE REGION PER CAPTION, ASSIGNED GLOBALLY. Nearest-first per
            # caption is not enough when two figures are stacked with a caption
            # between them: on `10.4103--1673-5374.175063` p4 the top figure's
            # region ends 12.7 points above Figure 1's caption and the bottom
            # figure's begins 12.0 points below it, so Figure 1 took the bottom
            # figure by seven tenths of a point and Figure 2 got it too. Picking
            # the shortest gaps first and letting each region be claimed once
            # settles it: Figure 2 is nearer nothing else, Figure 1 falls back
            # to the region above it, and both are right.
            #
            # Greedy is not enough either, and the same page shows why: Figure
            # 1's nearest region is the one BELOW its caption at 12.0 points,
            # and taking it strands Figure 2, whose only candidate it also is.
            # Matching with augmenting paths gives Figure 1 its second choice --
            # the region above it, 12.7 points away -- and both figures come out
            # right. Captions are tried in order of their best gap, so the
            # confident pairings claim first.
            options: dict[int, list[int]] = {}
            best_score: dict[int, tuple] = {}
            for ci, (_, _, cr) in enumerate(captions):
                scored = []
                for ri, region in enumerate(regions):
                    _, gap = _artwork_for_caption(cr, [region])
                    if gap > _MAX_CAPTION_ART_GAP:
                        continue
                    aligned = min(region[2], cr[2]) - max(region[0], cr[0]) > 0
                    scored.append((0 if aligned else 1, gap, ri))
                scored.sort()
                options[ci] = [ri for _, _, ri in scored]
                best_score[ci] = scored[0][:2] if scored else (9, float("inf"))
            owner: dict[int, int] = {}          # region index -> caption index

            def _claim(ci: int, seen: set[int]) -> bool:
                for ri in options[ci]:
                    if ri in seen:
                        continue
                    seen.add(ri)
                    if ri not in owner or _claim(owner[ri], seen):
                        owner[ri] = ci
                        return True
                return False

            for ci in sorted(options, key=lambda c: (best_score[c], c)):
                _claim(ci, set())
            assigned = {ci: ri for ri, ci in owner.items()}
            # A caption left over -- more captions than regions -- falls back to
            # its nearest region even though another caption already holds it.
            # Two figures sharing one crop is wrong, but it is a smaller wrong
            # than no crop at all, and `_artwork_for_caption` says which.

            for cap_index, (label, caption, cap_rect) in enumerate(captions):
                # Crop the ARTWORK, found by geometry, not a fixed 42% band
                # above the caption -- see `_artwork_for_caption`.
                bbox = None
                confidence = "none"
                fig_warnings: list[str] = []
                if cap_index in assigned:
                    art = regions[assigned[cap_index]]
                    _, gap = _artwork_for_caption(cap_rect, [art])
                else:
                    art, gap = _artwork_for_caption(cap_rect, regions)

                if art is not None and gap <= _MAX_CAPTION_ART_GAP:
                    # Re-grow from the raw artwork rather than from the matched
                    # region, because a wall the region already spans would be
                    # discarded as "inside the seed" and could never bound it.
                    seed, _ = _artwork_for_caption(
                        cap_rect, [c for c in clusters if _contains(art, c)] or [art]
                    )
                    region, held_back = _region_for(seed)
                    # WHAT COUNTS AS EVIDENCE THAT THIS CROP IS INCOMPLETE. Two
                    # filters, both of them measured, because a flag that fires
                    # on correct crops is worse than no flag: a reader learns to
                    # ignore it.
                    #
                    # Material inside ANOTHER figure's region is that figure. Ten
                    # of the 17 figures of `10.2147--jn.s50114` are within 30
                    # points of the next figure across a column of body text.
                    #
                    # And only ARTWORK counts, never text: a text block walled
                    # off by a paragraph is, overwhelmingly, more of that
                    # paragraph. The two that survived the first filter were a
                    # section heading (`3.4 | BMI loss prediction and group
                    # differences`, `10.1002--hbm.26595` p6) and the second line
                    # of a figure footnote (`10.1001--jamanetworkopen.2023.51752`
                    # p8) -- neither a missing piece of any figure.
                    held_back = [
                        c for c in held_back
                        if c[1] == "art"
                        and not any(_contains(o, c[0])
                                    for o in regions if o != region)
                    ]
                    crop = fitz.Rect(*region) & page.rect
                    bbox = (crop.x0, crop.y0, crop.x1, crop.y1)
                    safe = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
                    # A disambiguator has to go INSIDE the label part, before
                    # `_pNNN`: `bundle.py` recovers a crop's label and page with
                    # `(?P<label>.+?)_p(?P<page>\d+)$`, anchored at the end, so
                    # `Figure_5_p015_2` would parse as neither. `Figure_5_2_p015`
                    # still yields label "Figure 5 2", page 15.
                    stem = f"{safe}_p{page_index:03d}"
                    dup = 1
                    while stem in claimed:
                        dup += 1
                        stem = f"{safe}_{dup}_p{page_index:03d}"
                    claimed.add(stem)
                    crop_png = out_dir / f"{stem}.png"
                    page.get_pixmap(
                        matrix=fitz.Matrix(zoom, zoom), clip=crop
                    ).save(crop_png)
                    image_path = str(crop_png)
                    # stat() the file THIS ITERATION just wrote. Under the old
                    # `exists()` guard this read whatever happened to sit at the
                    # path, so the confidence described a different image from
                    # the one returned -- that is how Figure 2 came back `low`
                    # (4,760 B of stale header) when its actual crop is 191,636 B,
                    # and how Figures 1 and 3 came back `high` while pointing at
                    # the wrong region.
                    crop_bytes = crop_png.stat().st_size
                    confidence = "high"
                    if crop_bytes < _THIN_CROP_BYTES:
                        confidence = "low"
                        fig_warnings.append(
                            f"the crop is only {crop_bytes} bytes, "
                            "too little ink for a chart -- it may be a header "
                            "sliver or a blank band rather than the figure; "
                            f"check the full page image instead ({page_png})"
                        )
                    elif held_back:
                        # Growth stopped at a wall with figure-shaped material
                        # still on the far side of it. That is the honest
                        # `probably clipped` case, and it has to be SAID rather
                        # than shipped as a confident box -- a reader who is
                        # told `high` will read values off whatever pixels
                        # arrived and never notice the missing panel.
                        confidence = "partial"
                        fig_warnings.append(
                            f"POSSIBLY CLIPPED: {len(held_back)} piece(s) of "
                            f"artwork sit within {_REGION_PAD:.0f} points of "
                            "this crop, belong to no other figure on the page, "
                            "and are separated from it by a PARAGRAPH of body "
                            "text, so they were left out. This crop may be "
                            "missing a panel; check the full page "
                            f"({page_png})."
                        )
                else:
                    # "No artwork on the page" is a claim about the PAPER.
                    # "We could not decode the images" is a claim about THIS
                    # TOOL. They must not be reported in the same words: the
                    # first invites a reader to conclude the figure does not
                    # exist, and it was being printed for the second.
                    if art is None and bad_images:
                        reason = (
                            f"{bad_images} embedded image(s) on this page could "
                            "NOT BE DECODED by our reader, so whether artwork "
                            "is present here is unknown -- this is a failure of "
                            "this tool, not a fact about the paper"
                        )
                    elif art is None:
                        reason = "no artwork found on the page"
                    else:
                        reason = (f"the nearest artwork is {gap:.0f} points "
                                  "away, too far to be this caption's figure")
                    warnings.append(
                        f"{label}: not cropped on page {page_index} -- {reason}. "
                        "Page image only. The artwork may be on an adjacent "
                        "page (cross-page captions are a known limitation)."
                    )
                    fig_warnings.append(
                        f"NO CROP: {reason}. The image supplied is the whole "
                        "page, so anything read from it must be located by eye."
                    )
                    image_path = str(page_png or "")

                if confidence == "none" and art is None and not bad_images \
                        and not caption.strip():
                    # A bare numbered label, nothing after it, on a page with
                    # no artwork at all, is the widow of a cross-reference
                    # sentence -- `... as summarised in\nFigure 3.1.` -- not
                    # a figure. MEASURED 2026-09-14 on the Dickendesher
                    # (U Michigan 2013) thesis, p. 176: it filed a second
                    # `Figure 3-1`, uncropped, fourteen pages before the real
                    # one. Research Square's bare `Figure 1` labels are kept:
                    # they sit on figure-only pages, which have artwork.
                    # Undecodable images keep the record (the page may well
                    # carry the figure; that is a failure of this reader).
                    warnings[-1] = (
                        f"{label}: bare label on page {page_index} with no "
                        "caption text and no artwork on the page -- a "
                        "cross-reference widow, not a figure; not recorded."
                    )
                    continue

                meaning = error_bar_meaning(caption)
                fig = Figure(
                    paper_id=paper_id,
                    label=label,
                    page=page_index,
                    caption=caption,
                    image_path=image_path,
                    bbox=bbox,
                    ordinal=len(figures) + 1,
                    error_bar_meaning=meaning,
                    crop_confidence=confidence,
                    provenance=asdict(Provenance(
                        source=PRINTED_FIGURE,
                        method=(
                            "pymupdf_crop" if confidence != "none"
                            else "pymupdf_page_image"
                        ),
                        locator=f"{label}, p. {page_index}",
                        note="caption text is PRINTED; any value read off the marks is not",
                    )),
                    warnings=fig_warnings,
                )
                if meaning is None and re.search(r"error\s*bar|whisker|±", caption, re.I):
                    fig.warnings.append(
                        "error bars are shown but the caption does not say what they represent "
                        "(SD, SEM and a 95% CI half-width differ by sqrt(n) and ~1.96*sqrt(n)), "
                        "so no effect size can be computed from this figure"
                    )
                figures.append(fig)

        # THE ONE FAILURE THAT WAS COMPLETELY SILENT. Every other shortfall
        # surfaces as a figure carrying `none` or `low`; a paper whose captions
        # are not in the text layer at all yields no records, no warnings and
        # `n_figures: 0`, which reads as "this paper has no figures". Measured
        # against the JATS on 97 papers, 5 of the 97 are exactly that: on
        # `10.1002--mpr.70006`, `10.1111--acer.15521`, `10.1111--acer.70263` and
        # `10.1111--add.70419` the only figure-shaped strings anywhere in the
        # text layer are cross-references -- `(Figure 1). Of the 408 women` --
        # because the caption is part of the image. Nothing can be cropped, but
        # saying so costs one extra pass over a document that produced nothing.
        #
        # It is a statement of what was NOT seen, not an accusation of a bug:
        # 76 of the 141 papers that yield no figures carry page-sized artwork,
        # and most of those are legitimately figureless papers with a masthead.
        if contents_pages:
            warnings.append(
                f"Pages {contents_pages} read as a list of figures (caption "
                "openers with dot leaders and page numbers) and were not "
                "scanned for captions; the captions come from the figure "
                "pages themselves.")
        if not figures:
            uncaptioned = []
            for page_index, page in enumerate(doc, start=1):
                if find_captions_in_blocks(page):
                    continue
                page_area = page.rect.get_area()
                art, _, _ = _page_ink(page)
                if any(page_area and (c[2] - c[0]) * (c[3] - c[1])
                       >= _UNCAPTIONED_PAGE_FRACTION * page_area
                       for c in _merge_art(art)):
                    uncaptioned.append(page_index)
            if uncaptioned:
                warnings.append(
                    "NO FIGURE CAPTION was found anywhere in this PDF's text "
                    f"layer, yet pages {uncaptioned} carry figure-sized "
                    "artwork. If this paper has figures, their captions are "
                    "not machine-readable -- typically because the caption is "
                    "part of the image, or the PDF is an author manuscript "
                    "that prints its legends elsewhere. Nothing was extracted, "
                    "so treat `n_figures: 0` as UNKNOWN rather than as none."
                )
            elif not figures:
                # AN OBSERVED ZERO, AND IT USED TO BE SILENT.
                #
                # The branch above fires when there is ARTWORK but no caption --
                # a genuine unknown. When there is NEITHER, this returned
                # `n_figures: 0, warnings: []` and said nothing at all, so a
                # caller could not tell "this document has no figures" from "we
                # failed to find them". Those are the same fact here, and the
                # result simply never said which.
                #
                # MEASURED 2026-08-18 over 165 Zotero documents: extract_figures
                # explained 27 of its 38 zeros and stayed silent on 11. The
                # silent ones are mostly documents that legitimately have no
                # figures -- a Western blot protocol, a rationality checklist,
                # an ORI misconduct policy, the ASA p-value statement -- which
                # is exactly why the zero needs to SAY it was observed rather
                # than leaving the reader to guess.
                warnings.append(
                    f"Examined {len(doc)} page(s) and found NO figure captions "
                    "and no figure-sized artwork. This is an OBSERVED zero, not "
                    "a failure to look: documents that legitimately carry no "
                    "figures -- protocols, checklists, policy documents, short "
                    "commentaries -- reach this state correctly."
                )

    _attach_mupdf_notes(warnings)
    return {
        "success": True,
        "paper_id": paper_id,
        "pdf": str(pdf_path),
        "n_figures": len(figures),
        "n_cropped": sum(1 for f in figures if f.crop_confidence == "high"),
        "n_partial": sum(1 for f in figures if f.crop_confidence == "partial"),
        "n_low_confidence": sum(1 for f in figures if f.crop_confidence == "low"),
        "n_uncropped": sum(1 for f in figures if f.crop_confidence == "none"),
        "figures": [f.as_dict() for f in figures],
        "warnings": warnings,
        "output_dir": str(out_dir),
        "methodology": (
            "Caption-anchored figure extraction (PyMuPDF, local, no network). Captions are "
            "located as text BLOCKS, and the crop is the artwork -- raster images and vector "
            "drawings -- nearest that block, above it or below it. This catches VECTOR "
            "charts, which `get_images()` misses entirely; on this corpus vector linework is "
            "the common case. The crop is then GROWN outward from that artwork to take in the "
            "figure's text -- axis tick labels, axis titles, panel letters, legends -- which "
            "are not drawing paths and therefore fall outside the artwork's own bounding box; "
            "growth stops at a caption or a paragraph of body text, never at a distance "
            "threshold, because half of all within-figure artwork gaps are wider than the gap "
            "that separates two different figures. Read `crop_confidence` before trusting an "
            "image: `high` means the whole figure was located and cropped to; `partial` means "
            "the crop is real but figure-shaped material was walled off just outside it, so "
            "the image may be missing a panel; `low` means the crop holds too little ink to "
            "be a chart; `none` means no crop was possible and `image_path` is the WHOLE "
            "PAGE. Each figure's own `warnings` say which. Caption text is PRINTED and "
            "carries tier-0 provenance; anything later read off the marks is tier-2 "
            "figure_pixels and is barred from exact-arithmetic checks. `n_figures: 0` is "
            "not a claim that the paper has no figures: check `warnings` for a NO FIGURE "
            "CAPTION notice, which means the PDF carries figure-sized artwork whose captions "
            "are not in its text layer and nothing could be anchored."
        ),
    }


def write_figures_json(result: dict, out_dir: str | Path) -> Path:
    path = Path(out_dir) / "figures.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    return path


# ---------------------------------------------------------------------------
# Human verification gate: round-trip with figure-extractor
# ---------------------------------------------------------------------------
#
# The gate exists because there are TWO error classes here and they need
# different treatment.
#
#   MEASUREMENT error -- reading a value off correctly-identified marks. Bounded
#   and computable from geometry (see `sigma_from_geometry`). A human gate does
#   NOT reduce it.
#
#   EXTRACTION error -- wrong figure, caption paired with the panel above rather
#   than below, a three-panel figure treated as one, chart type misread so error
#   bars are taken for an IQR. These are not 4% errors, they are WRONG-OBJECT
#   errors, and they are unbounded. A human gate near-eliminates them.
#
# That asymmetry is why verification does not relax the exact-arithmetic refusal
# (a confirmed crop is still not a number the authors printed) but DOES make
# coverage claims publishable. "This outcome appears only in Figure 3" currently
# depends on OUR extractor having enumerated correctly; if we missed a
# supplementary table, that claim is a coverage accusation against the paper
# which is actually our bug.

UNVERIFIED = "unverified"          # nobody has looked
AI_PROPOSED = "ai_proposed"        # a model proposed bounds/caption
HUMAN_VERIFIED = "human_verified"  # a person confirmed or corrected them


def to_annotation_project(result: dict, project: str = "") -> dict:
    """Emit figures in the shape `figure-extractor.html` loads (schema v2).

    Round-tripping through the tool is the recommended path when figure
    analysis is enabled: the model proposes, a human corrects in the UI, and the
    corrections come back with `captionSource: "manual"`, which is the
    verification signal.
    """
    figures = []
    for i, f in enumerate(result.get("figures", []), start=1):
        bbox = f.get("bbox")
        bounds = (
            {"x": bbox[0], "y": bbox[1],
             "width": bbox[2] - bbox[0], "height": bbox[3] - bbox[1]}
            if bbox else {"x": 0, "y": 0, "width": 0, "height": 0}
        )
        figures.append({
            "id": f"fig{i}",
            "label": f.get("label", f"Figure {i}"),
            "pageNum": f.get("page"),
            "bounds": bounds,
            "caption": f.get("caption", ""),
            "captionSource": "textlayer",
            "captionConfidence": 0.8,
            "subfigures": [],
        })
    return {
        "schemaVersion": 2,
        "project": project or result.get("paper_id", ""),
        "article": result.get("paper_id", ""),
        "figures": figures,
        "_note": (
            "Proposed automatically. Open in figure-extractor.html, correct the "
            "bounds, split multi-panel figures into subfigures, and fix any caption "
            "paired with the wrong panel. Corrections come back as "
            "captionSource='manual' and are recorded as human-verified."
        ),
    }


def load_annotations(annotations: dict, result: dict | None = None) -> dict:
    """Consume `annotations.json` from figure-extractor and mark verification.

    A figure or subfigure whose caption came back as `manual` was corrected by a
    person; anything still `textlayer`/`ocr` was merely not contradicted, which
    is NOT the same thing and is recorded separately. Silently treating
    "untouched" as "confirmed" would let a rubber-stamped pass launder
    extraction error into apparent human confirmation -- worse than no gate,
    because the provenance record would then be false.
    """
    figures = []
    n_manual = n_subfigures = 0
    for f in annotations.get("figures", []):
        subs = f.get("subfigures", []) or []
        n_subfigures += len(subs)
        corrected = f.get("captionSource") == "manual" or any(
            s.get("captionSource") == "manual" for s in subs
        )
        n_manual += bool(corrected)
        figures.append({
            "label": f.get("label", ""),
            "page": f.get("pageNum"),
            "caption": f.get("caption", ""),
            "n_subfigures": len(subs),
            "subfigures": [
                {"label": s.get("label", ""), "caption": s.get("caption", ""),
                 "caption_source": s.get("captionSource", "")}
                for s in subs
            ],
            "caption_source": f.get("captionSource", ""),
            "verification": HUMAN_VERIFIED if corrected else AI_PROPOSED,
            "error_bar_meaning": error_bar_meaning(f.get("caption", "")),
            "provenance": asdict(Provenance(
                source=PRINTED_FIGURE,
                method="figure_extractor",
                locator=f"{f.get('label', '')}, p. {f.get('pageNum')}",
                note=("caption corrected by a human" if corrected
                      else "caption auto-detected and NOT contradicted; not the same as confirmed"),
            )),
        })

    n = len(figures)
    return {
        "success": True,
        "source": "figure-extractor annotations.json",
        "n_figures": n,
        "n_subfigures": n_subfigures,
        "n_human_verified": n_manual,
        # The honest label for the whole pass. A partially-verified set is not a
        # verified set, and the report must not round it up.
        "verification": (
            HUMAN_VERIFIED if n and n_manual == n
            else AI_PROPOSED if n else UNVERIFIED
        ),
        "figures": figures,
        "methodology": (
            f"{n_manual}/{n} figures were corrected by a person in figure-extractor; "
            "the remainder were auto-detected and merely not contradicted. Verification "
            "removes EXTRACTION error (wrong figure, mispaired caption, missed panel). It "
            "does NOT reduce MEASUREMENT error, so exact-arithmetic checks still refuse "
            "values read off the marks -- a confirmed crop is still not a number the "
            "authors printed. What it does license is the coverage claim: an outcome "
            "reported ONLY in a verified figure can be stated as such."
        ),
    }


# ---------------------------------------------------------------------------
# Blind measurement vs contextual interpretation
# ---------------------------------------------------------------------------
#
# CONTEXT HELPS INTERPRETATION. CONTEXT CONTAMINATES MEASUREMENT.
#
# The model that analysed the paper is by far the best reader of a figure's
# MEANING. It knows the hypotheses, the variable types, what the tables already
# report, and -- decisively -- what is MISSING from the text, so it knows what to
# look for. A standalone model given only the caption and legend cannot do
# cross-modal consistency at all, because that requires holding both
# representations at once.
#
# But the same context poisons MEASUREMENT. A reader who knows the text says
# "M = 4.2" will read the bar as 4.2. That is ordinary anchoring, and it
# destroys the only thing cross-modal checking is for: "does the plotted mean
# match the tabulated mean?" is informative ONLY if the reading was independent
# of the tabulated value.
#
# There is a second reason, and it is the repo's own stated rationale for the
# two-stage split: a model that has already found seven anomalies will find
# figure-anomalies that fit its narrative. Merging the roles produces a reader
# that rationalises its findings as it generates them.
#
# So: same model interprets, with everything. Measurement is BLIND -- it gets
# the crop, the axis calibration and the units, and nothing else. Vector-path
# geometry is better still, because it involves no reader at all.
#
# NOTE this is an assumption worth testing rather than trusting. Reading the
# same figures with and without text context and comparing recovered values
# would measure the anchoring effect directly. If it is negligible, this
# separation can be simplified away.

#: Fields a blind measurement request may contain. Anything else risks carrying
#: the paper's own numbers into the reading.
BLIND_MEASUREMENT_FIELDS = frozenset({
    "image_path", "figure_label", "panel", "series",
    "axis_min", "axis_max", "axis_units", "axis_log", "axis_px",
    "quantity",           # what to read: "group mean" | "error bar half-height"
    "error_bar_meaning",  # from the caption -- what the bar IS, not its value
})


def blind_measurement_brief(
    image_path: str,
    figure_label: str,
    quantity: str,
    axis_min: float | None = None,
    axis_max: float | None = None,
    axis_units: str | None = None,
    axis_px: float | None = None,
    axis_log: bool = False,
    panel: str | None = None,
    series: str | None = None,
    error_bar_meaning: str | None = None,
) -> dict:
    """Build the ONLY thing a measuring reader may see.

    Deliberately constructive rather than subtractive: it is safer to build a
    brief from an allowlist than to strip context out of the paper and hope
    nothing leaked. `assert_blind` then verifies the result.

    `error_bar_meaning` is included and is not a leak -- it says what the bar
    REPRESENTS (SD, SEM, a 95% CI), which is a fact about the chart's semantics
    and is unknowable from the pixels. It carries no information about the
    value being read.
    """
    brief = {
        "image_path": image_path,
        "figure_label": figure_label,
        "quantity": quantity,
        "axis_min": axis_min,
        "axis_max": axis_max,
        "axis_units": axis_units,
        "axis_px": axis_px,
        "axis_log": axis_log,
        "panel": panel,
        "series": series,
        "error_bar_meaning": error_bar_meaning,
    }
    return {k: v for k, v in brief.items() if v is not None}


def assert_blind(brief: dict, paper_text: str | None = None) -> dict:
    """Verify a measurement brief carries no context that could anchor the read.

    Two checks. The first is structural: no field outside the allowlist. The
    second is empirical: if the paper text is supplied, no long verbatim span of
    it may appear in the brief -- which catches a caption or a results sentence
    smuggled in through a field that is otherwise legitimate.
    """
    problems = []
    extra = sorted(set(brief) - BLIND_MEASUREMENT_FIELDS)
    if extra:
        problems.append(
            f"fields outside the blind allowlist: {extra}. A measuring reader must not "
            "see the paper's own numbers, or it will read the plot as agreeing with them."
        )
    if paper_text:
        blob = " ".join(str(v) for v in brief.values())
        for chunk in (paper_text[i:i + 60] for i in range(0, max(0, len(paper_text) - 60), 60)):
            if len(chunk) == 60 and chunk in blob:
                problems.append(f"verbatim paper text leaked into the brief: {chunk[:45]!r}...")
                break
    return {
        "blind": not problems,
        "problems": problems,
        "methodology": (
            "Blind-measurement gate. Context helps interpretation and contaminates "
            "measurement: a reader who knows the text says M = 4.2 reads the bar as 4.2, "
            "which destroys the only thing cross-modal checking is for. The brief is built "
            "from an allowlist rather than by stripping the paper down, because building up "
            "is verifiable and stripping is hopeful."
        ),
    }

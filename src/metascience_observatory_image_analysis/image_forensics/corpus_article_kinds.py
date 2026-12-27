"""What KIND of article a PMC article is, read from its own front matter.

The corpus re-use search asks whether one image appears in two papers that
should not share it. Some kinds of article repeat another article's figure BY
DESIGN, whoever wrote them: a news or "In This Issue" item about a paper, an
editorial or commentary on it, a correction or retraction notice for it, the
protocol a paper was built on, and the preprint of a published paper. Those
pairs are not re-use questions (Dan, 2026-11-22), so such articles are left out
of the search altogether: `EXCLUDED`.

`article_kind(xml) -> (kind, basis)`. Three signals in a FIXED order; the first
that fires wins and `basis` names it:

1. the root `<article article-type="...">` (`ARTICLE_TYPES`), then the
   article's `<article-version article-version-type="status">preprint` (how PMC
   marks the bioRxiv/medRxiv/Research Square preprints it holds: MEASURED, they
   are tagged `article-type="research-article"`);
2. an `<article-categories>` subject HEADING, exact match after normalisation
   (`HEADINGS`), read only from heading-like subject groups: the discipline
   taxonomies ("Discipline-v3" is 55% of all subjects) are topics, not kinds;
3. the journal: protocol journals and preprint servers (`JOURNALS`).

Never a substring test and never a title: "Protocol for ..." in a title, or
"Editor's Choice" as a heading, decides nothing.

Everything else is `research` and is searched, including reviews, case
reports, letters, book reviews and meeting reports: they are not on Dan's
list. For those the basis records the article type (`article-type:letter`), so
a later decision about them needs no second read of the XML. An article whose
XML is absent, empty or unreadable is `research` with basis `no_xml`: absence
never excludes.

The maps were fixed on 2026-11-22 from what the mirror holds: a seeded sample
of 2,869 articles with figures (60 shard folders), the 332 papers of the
`pmc_reuse_v1` review project and 592 articles found by figure file name
(`nihpp-`, `resprot_`, `BioProtoc-`, `cpz1-`), plus six retraction and
expression-of-concern notices followed from the papers they name. Entries
marked "not seen" are JATS-defined or publisher-standard names that did not
occur in those sets. The original local audit is recorded in
`article_kinds_check/report.md` beside the research index.

Acquisition-side bookkeeping: not fingerprinted, no stamp flag.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from . import corpus_roles

VERSION = "v2"   # v2: `in-brief` / "In Brief" no longer news (2026-11-28)
RESEARCH = "research"
EXCLUDED = frozenset({"news", "editorial", "commentary", "correction", "protocol", "preprint"})
NO_XML = "no_xml"

#: Root `article-type` -> kind. Counts are articles in the 2,869-article sample.
ARTICLE_TYPES = {
    "news": "news",                         # 4; J Cell Biol "In This Issue" (PMC2733761.1)
    # NOT `in-brief` (v2, Dan 2026-11-28): 63 mirror articles carry it, most of
    # them short original reports (Saudi Med J brief communications, JPGN Reports
    # case reports, Genome Biol Evol), so it is searched as research.
    "editorial": "editorial",               # 20
    "article-commentary": "commentary",     # 8
    "correction": "correction",             # 9; Nat Commun erratum (PMC5645595.1)
    "retraction": "correction",             # the NOTICE, not the retracted article (PMC10233986.1)
    "partial-retraction": "correction",     # JATS list; not seen
    "addendum": "correction",               # 1
    "expression-of-concern": "correction",  # PMC12352010.1
    "protocol": "protocol",                 # 1; BMJ Open (PMC5722094.1)
    "preprint": "preprint",                 # not seen: PMC marks preprints by article-version
}

#: `subj-group-type` values whose subjects are section headings. MEASURED: every
#: kind heading found sat under `heading` (3,618 subjects), `overline` (196) or
#: an untyped group (118). A group such as `allowCommenting` ("Comments") or a
#: discipline taxonomy is not a heading.
HEADING_GROUPS = frozenset({"", "heading", "overline", "article-type", "toc-heading"})

#: Normalised subject heading -> kind (`_norm`: lower case, runs of anything
#: but letters and digits become one space). Counts as above; the article type
#: each heading was seen under is named where it is not already excluded.
HEADINGS = {
    "protocol": "protocol",                             # 2; STAR Protocols, tagged research-article
    "protocols": "protocol",                            # not seen (plural of the above)
    "study protocol": "protocol",                       # 13, all tagged research-article (Trials, BMC series)
    "study protocols": "protocol",                      # not seen
    "study protocol systematic review": "protocol",     # 1; Medicine (review-article)
    "study protocol clinical trial": "protocol",        # 1; Medicine (research-article)
    "registered report protocol": "protocol",           # PLOS ONE's heading; not seen
    "correction": "correction",                         # 8
    "corrections": "correction",                        # not seen
    "author correction": "correction",                  # 1 (Springer Nature)
    "publisher correction": "correction",               # Springer Nature; not seen
    "erratum": "correction",                            # Nat Commun (PMC5645595.1)
    "errata": "correction",                             # not seen
    "corrigendum": "correction",                        # not seen
    "corrigenda": "correction",                         # not seen
    "retraction": "correction",                         # PMC12109866.1 (typed retraction as well)
    "retraction note": "correction",                    # PMC10233986.1 (Springer Nature)
    "expression of concern": "correction",              # PMC12352010.1
    "article addendum": "correction",                   # 1
    "news": "news",                                     # 6
    "in this issue": "news",                            # 3; J Cell Biol
    "in focus": "news",                                 # 2; J Cell Biol, under News
    "editorial": "editorial",                           # 13
    "editorials": "editorial",                          # not seen
    "commentary": "commentary",                         # 5; one tagged research-article (PMC2278149.1)
    "commentaries": "commentary",                       # 1
    "comment": "commentary",                            # 1; a Comment on a paper, tagged letter (PMC7321472.1)
}

#: Normalised journal title or journal-id (nlm-ta, iso-abbrev, publisher-id,
#: pmc-domain) -> kind. Every entry was seen on an article in the mirror (the
#: example is named). Every preprint seen (475) also carried the
#: article-version status, so the preprint entries are a second line; the
#: protocol entries catch what the heading does not: Bio-protocol is tagged
#: `methods-article` under "Methods Article" (39 of 39), and 3 of 74 JMIR
#: Research Protocols articles sit under "Original Paper".
#: NOT here because no example was seen: Nature Protocols, protocols.io, SSRN,
#: Preprints.org.
JOURNALS = {
    "star protocols": "protocol", "star protoc": "protocol",                    # PMC10189550.1, PMC9678759.1
    "bio protocol": "protocol", "bio protoc": "protocol",                       # PMC12304451.1
    "jmir research protocols": "protocol", "jmir res protoc": "protocol",       # PMC10182448.1, PMC4397390.1
    "current protocols": "protocol", "curr protoc": "protocol",                 # PMC12302303.1
    "biorxiv": "preprint",                                                      # PMC8020967.1
    "medrxiv": "preprint",                                                      # PMC10187326.1
    "research square": "preprint", "res sq": "preprint",                        # PMC10187370.1
    "arxiv": "preprint",                                                        # PMC10187361.1
    "chemrxiv": "preprint",                                                     # PMC7252447.2
}

_NORM = re.compile(r"[^a-z0-9]+")
_SPACE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _NORM.sub(" ", text.lower()).strip()


def _text(node) -> str:
    return _SPACE.sub(" ", "".join(node.itertext())).strip()


_local = corpus_roles._local


def _child(node, name):
    return next((c for c in node if _local(c.tag) == name), None) if node is not None else None


def front_facts(root) -> Optional[dict]:
    """What the classifier reads, from an already parsed article (or parsed
    front matter): {'article_type', 'status', 'headings', 'journals'}, or None
    when the tree holds no `<article>`.

    Only the article's OWN `<front>` is read: a `<sub-article>` or `<response>`
    (a reviewer report, a reply) has its own type and headings and says
    nothing about the article that carries it.
    """
    article = root if _local(root.tag) == "article" else next(
        (n for n in root.iter() if _local(n.tag) == "article"), None)
    if article is None:
        return None
    front = _child(article, "front")
    meta = _child(front, "article-meta")
    headings: list[str] = []
    status = ""
    if meta is not None:
        categories = _child(meta, "article-categories")
        if categories is not None:
            for group in categories:                     # top-level subject groups
                if _local(group.tag) != "subj-group":
                    continue
                if (group.get("subj-group-type") or "").strip().lower() not in HEADING_GROUPS:
                    continue
                headings += [_text(n) for n in group.iter() if _local(n.tag) == "subject"]
        for node in meta.iter():
            if _local(node.tag) == "article-version" and (
                    node.get("article-version-type") or "").strip().lower() == "status":
                status = _text(node).lower()
                break
    journals: list[str] = []
    journal_meta = _child(front, "journal-meta")
    if journal_meta is not None:
        for node in journal_meta.iter():
            tag = _local(node.tag)
            if tag == "journal-title" or (tag == "journal-id" and (node.get("journal-id-type") or "") in (
                    "nlm-ta", "iso-abbrev", "publisher-id", "pmc-domain")):
                journals.append(_text(node))
    return {"article_type": (article.get("article-type") or "").strip().lower(), "status": status,
            "headings": headings, "journals": journals}


def kind_of_facts(facts: Optional[dict]) -> tuple[str, str]:
    if facts is None:
        return RESEARCH, NO_XML
    kind = ARTICLE_TYPES.get(facts["article_type"])
    if kind:
        return kind, f"article-type:{facts['article_type']}"
    if facts["status"] == "preprint":
        return "preprint", "article-version:preprint"
    for heading in facts["headings"]:
        kind = HEADINGS.get(_norm(heading))
        if kind:
            return kind, f"subject:{heading[:80]}"
    for journal in facts["journals"]:
        kind = JOURNALS.get(_norm(journal))
        if kind:
            return kind, f"journal:{journal[:80]}"
    return RESEARCH, f"article-type:{facts['article_type'] or '(none)'}"


def kind_of_root(root) -> tuple[str, str]:
    """(kind, basis) of an already parsed article."""
    return kind_of_facts(front_facts(root))


def _front(xml: bytes) -> bytes:
    """The XML up to the end of the article's own front matter. Parsing 10 KB
    instead of the whole article is what keeps the classifier fast; the first
    `</front>` is always the article's own (sub-articles come after it)."""
    end = xml.find(b"</front>")
    return xml[:end + 8] if end >= 0 else xml


def article_kind(xml: Optional[bytes]) -> tuple[str, str]:
    """(kind, basis) of one article's XML. Never raises: XML that is absent,
    empty or unparseable is (`research`, `no_xml`)."""
    if not xml:
        return RESEARCH, NO_XML
    try:
        return kind_of_root(corpus_roles.parse(_front(xml)))
    except ValueError:
        return RESEARCH, NO_XML


def kinds_of(xml: Optional[bytes]) -> tuple[Optional[dict[str, str]], str, str]:
    """(graphic roles or None, kind, basis) from ONE parse of the article:
    `corpus_roles.graphic_roles` and `article_kind` of the same bytes."""
    if not xml:
        return None, RESEARCH, NO_XML
    try:
        root = corpus_roles.parse(xml)
    except ValueError:
        return None, RESEARCH, NO_XML
    return (corpus_roles.roles_of_root(root), *kind_of_root(root))


def read_article(article_dir: Path, article_id: str) -> tuple[Optional[dict[str, str]], str, str]:
    """`kinds_of` the article's XML on disk: one read, one parse."""
    try:
        xml = (Path(article_dir) / f"{article_id}.xml").read_bytes()
    except OSError:
        return None, RESEARCH, NO_XML
    return kinds_of(xml)

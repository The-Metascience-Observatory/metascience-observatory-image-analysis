"""Publisher figure renders, one adapter per publisher, one writer.

The sibling of `pmc_figures.py`, for the other route a paper's figures reach
us with their numbers and captions attached. Until manifest 1.1 this module
knew one publisher: an Elsevier `full-text-retrieval-response` carries both
halves and nothing in this repo read either -- `<ce:figure>` holds the label
and caption, and `<xocs:attachment>` holds a high-resolution rendering of
the same figure, joined on the locator (`<ce:link locator="gr6">` against
`<xocs:file-basename>gr6</xocs:file-basename>`).

MEASURED 2026-09-02 on the Masliah corpus: 58 papers carry `IMAGE-HIGH-RES`
attachments, 376 figures in all, 400 of 422 locators join, and 7 of the 58
are PubPeer positives. Every one of the 58 already has a PDF, so this
channel buys RESOLUTION and a clean caption join rather than coverage --
1800x1500 against a downsampled embedded stream.

**Where the bytes come from, and where they do not.** The `<xocs:ucs-locator>`
URL in the XML is a signed S3 path and answers 403. The same file is served
by the public ScienceDirect CDN under its attachment id
(`https://ars.els-cdn.com/content/image/<attachment-eid>`), which answered
200 image/jpeg with no key and a browser user agent when probed 2026-09-02.
That is the URL the `xml_attachment` route requests, and the manifest
records both so a reader can tell which one was tried.

**Adapters (manifest 1.1, 2026-09-14).** `ADAPTERS` maps a publisher name to
a `detect(paper_dir)` / `enumerate(paper_dir, get)` pair. `fetch_figures`
runs the adapters `publisher="auto"` detects (or the one named), downloads
each enumerated row through ONE injectable `get`, decodes the bytes it
kept, and writes ONE manifest. No publisher "wins" in general -- MEASURED
2026-09-14 on the Dickendesher corpus (Fig 1 width, px): Elsevier's public
`gr1_lrg.jpg` is 2905 against a 1743 PDF stream and an 800 PMC render;
Nature's `full/` is 946 against a 1742 PDF stream; Company of Biologists'
signed page image is 1004 against a 1067 PDF stream; PMC is always the
smallest. So this module FETCHES candidates honestly, with declared and
decoded dimensions and a route name, and the figure-source ledger decides
by measured pixels. Each adapter's `measured_note` is a dated sentence
carrying those numbers so the manifest says what was known when it was
written, not what a reader might assume.

Refusals are named and returned, never raised: `no_xml`, `not_elsevier_xml`,
`xml_no_figures`, `xml_no_highres_attachments`, `no_pii`, `no_figure_list`,
`no_article_html`, `network_route_unavailable`, `page_unreachable:<status>`,
`all_adapters_refused`, `unknown_publisher`; per figure `locator_unjoined`,
`entitlement:<status>`, `download_failed:<status>`, `size_mismatch`.
"""

from __future__ import annotations

import hashlib
import html as _html
import json
import re
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import quote

from .pmc_figures import USER_AGENT, Getter, http_get, normalise_label

SUBDIR = "publisher_figures"
MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = "1.1"
#: Manifests this module still reads. 1.0 rows carry `figure_label`, `caption`,
#: `status`, `file`; 1.1 adds `publisher`, `route`, `declared_*`, `decoded_*`.
READABLE_SCHEMA_VERSIONS = ("1.0", "1.1")
DEFAULT_DELAY_S = 1.5
#: The public CDN that serves an Elsevier attachment by its id. The
#: ucs-locator in the XML is signed and refuses without credentials.
CDN = "https://ars.els-cdn.com/content/image/{eid}"
#: The same CDN's per-figure "large" rendering, addressable from the PII and
#: the figure locator alone -- no XML attachment list needed. MEASURED
#: 2026-09-14: `1-s2.0-S0092867415016220-gr1_lrg.jpg` answered 2905 px wide,
#: 1.5 MB, no key, browser user agent (10.1016/j.cell.2015.11.060, Fig 1).
CDN_LRG = "https://ars.els-cdn.com/content/image/1-s2.0-{pii}-{locator}_lrg.jpg"
#: Only the full-resolution rendering. DOWNSAMPLED and THUMBNAIL are the
#: same picture with less of it, and ALTIMG/AAM-PDF are not the figure.
WANTED_TYPE = "IMAGE-HIGH-RES"
#: Springer Nature's static image host. `lw685/` is the page's inline
#: variant; `full/` is the largest served (`_HTML.png` and `_ESM.jpg` 404,
#: measured 2026-09-14 on nn.3070).
SPRINGER_MEDIA = "media.springernature.com"
SPRINGER_MEDIA_FULL = ("https://media.springernature.com/full/springer-static/image/"
                       "art%3A{doi}/MediaObjects/{name}")
#: Silverchair's signed CDN (Company of Biologists measured; OUP and others
#: share the platform but are unmeasured, so only the measured DOI prefix
#: detects by name).
SILVERCHAIR_CDN = "silverchair-cdn.com"
WILEY_HOST = "https://onlinelibrary.wiley.com"

#: DOI prefixes that name a publisher when no XML/HTML on disk does. Kept
#: SHORT and measured: a prefix here is a claim that the adapter's URL
#: pattern applies to that publisher's papers.
DOI_PREFIXES = {
    "elsevier": ("10.1016",),
    "springer": ("10.1038", "10.1007", "10.1186"),
    "silverchair": ("10.1242",),
    "wiley": ("10.1002", "10.1111"),
}

#: A DATED sentence per adapter with the numbers that were measured. These
#: are copied into every manifest so the file says what was known when it
#: was written (LESSONS 5: an undated number reads as timeless fact).
MEASURED_NOTES = {
    "elsevier": ("Elsevier ars.els-cdn.com gr1_lrg.jpg 2905 px vs PDF stream 1743 "
                 "vs PMC 800 on 10.1016/j.cell.2015.11.060 Fig 1 -- beats the PDF "
                 "1.7x, no key, browser UA (2026-09-14); IMAGE-HIGH-RES attachments "
                 "median 1,644 px, max 7,500, on 58 Masliah papers (2026-09-02)"),
    "springer": ("Nature full/ 946 px vs PDF 1742 on 10.1038/nn.3070 Fig 1 -- loses "
                 "to the PDF; lw685/ is the inline variant, _HTML.png and _ESM.jpg "
                 "404 (2026-09-14)"),
    "silverchair": ("Company of Biologists signed cob.silverchair-cdn.com URL 1004 px "
                    "vs PDF 1067 on 10.1242/dev.134627 Fig 1 -- loses to the PDF; the "
                    "article page answers Cloudflare 403 unless fetched over IPv4 from "
                    "an entitled network, which this machine is not always on "
                    "(2026-09-14)"),
    "wiley": ("unmeasured: /cms/asset/...-fig-0001-m.jpg is enumerated from the "
              "article page and every download is refused entitlement:403 by name "
              "until the route is measured; no request is sent (2026-09-14)"),
}

_LOCAL = re.compile(r"\{[^}]*\}")
#: S + ISSN (8, the last may be X) + 2-digit year + 5-digit item + check
#: digit (digit or X): `S1054-139X(13)00145-6` -> `S1054139X13001456`.
_PII_RE = re.compile(r"S\d{7}[\dX]\d{7}[\dX]")
_FIG_NUM_RE = re.compile(r"(?i)\bfig(?:ure)?\.?\s*(\d+)")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(node) -> str:
    return " ".join("".join(node.itertext()).split())


def _tag(el) -> str:
    return _LOCAL.sub("", el.tag).split(":")[-1]


# ---------------------------------------------------------------------------
# Network: one getter shape, and an IPv4-only variant for Silverchair
# ---------------------------------------------------------------------------

_GAI_LOCK = threading.Lock()


def _ipv4_addrinfo(resolver, *args, **kwargs):
    """`resolver(...)` restricted to AF_INET -- the urllib3
    `allowed_gai_family` trick, applied to whatever resolver is current."""
    if len(args) > 2:
        args = args[:2] + (socket.AF_INET,) + args[3:]
    else:
        kwargs["family"] = socket.AF_INET
    return resolver(*args, **kwargs)


@contextmanager
def ipv4_only() -> Iterator[None]:
    """Force every connection opened inside the block to resolve over IPv4.

    HOW. `urllib.request` connects through `socket.create_connection`, which
    calls `socket.getaddrinfo` with `family=AF_UNSPEC` and tries the answers
    in order; on a dual-stack host that is the IPv6 address first. There is
    no per-request family switch in the stdlib, so this swaps the module
    attribute for the duration of the block and restores WHAT IT FOUND AT
    ENTRY in `finally` (not a constant captured at import: a test or a
    peer's patch in between would otherwise be clobbered), under a lock. It
    is process-global while held -- acceptable here because the fetchers
    are serial by design and never run from the sweep.
    """
    with _GAI_LOCK:
        prev = socket.getaddrinfo

        def forced(*args, **kwargs):
            return _ipv4_addrinfo(prev, *args, **kwargs)

        socket.getaddrinfo = forced
        try:
            yield
        finally:
            socket.getaddrinfo = prev


def http_get_ipv4(url: str, timeout: float = 30.0) -> tuple[int, bytes, str]:
    """`pmc_figures.http_get` (same UA, same never-raise contract) with the
    connection forced over IPv4. See `ipv4_only`."""
    with ipv4_only():
        return http_get(url, timeout=timeout)


_CHALLENGE_MARKERS = ("just a moment", "cf-challenge", "client challenge",
                      "attention required! | cloudflare", "cf_chl_opt")


def _is_challenge(status: int, body: bytes) -> bool:
    if status == 403:
        return True
    head = (body or b"")[:20000].decode("utf-8", "replace").lower()
    return any(m in head for m in _CHALLENGE_MARKERS)


# ---------------------------------------------------------------------------
# What the paper directory already knows
# ---------------------------------------------------------------------------

def doi_of(paper_dir: str | Path) -> str | None:
    """The DOI from the fetcher's provenance record, `metadata.json`, or the
    directory-name convention (`10.1038--nn.3070` -> `10.1038/nn.3070`)."""
    paper_dir = Path(paper_dir)
    for pv in sorted(paper_dir.glob("*.provenance.json")):
        try:
            obj = json.loads(pv.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        d = ((obj.get("identifiers_resolved") or {}).get("doi") or obj.get("doi")
             or (obj.get("identifier") if str(obj.get("identifier", "")).startswith("10.") else None))
        if d:
            return str(d).strip()
    try:
        meta = json.loads((paper_dir / "metadata.json").read_text(encoding="utf-8"))
        if isinstance(meta, dict) and meta.get("doi"):
            return str(meta["doi"]).strip()
    except (OSError, ValueError):
        pass
    m = re.match(r"^(10\.\d{4,9})--(.+)$", paper_dir.name)
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _doi_prefix(paper_dir: Path) -> str:
    doi = doi_of(paper_dir) or ""
    return doi.split("/", 1)[0] if doi else ""


def _unformat_pii(raw: str) -> str | None:
    s = re.sub(r"[()\-\s]", "", raw or "").upper()
    return s if _PII_RE.fullmatch(s) else None


def pii_of(paper_dir: str | Path, xml_text: str | None = None) -> str | None:
    """The Elsevier PII from, in order: the provenance record's `elsevier_pii`
    (top level or nested), a `PII:S...` in any of its URLs, `<pii>` /
    `<xocs:pii-unformatted>` / a `pii/S...` link in the XML. The API writes
    the formatted form (`S1054-139X(13)00145-6`); the CDN wants it bare."""
    paper_dir = Path(paper_dir)
    for pv in sorted(paper_dir.glob("*.provenance.json")):
        try:
            text = pv.read_text(encoding="utf-8")
        except OSError:
            continue
        m = re.search(r'"elsevier_pii"\s*:\s*"([^"]+)"', text)
        if m and _unformat_pii(m.group(1)):
            return _unformat_pii(m.group(1))
        m = re.search(r"PII:(S[0-9X()\-]{16,22})", text, re.I)
        if m and _unformat_pii(m.group(1)):
            return _unformat_pii(m.group(1))
    if xml_text:
        m = (re.search(r"<(?:[a-z]+:)?pii(?:-unformatted)?>\s*([^<]+?)\s*<", xml_text)
             or re.search(r"pii[/:](S[0-9X()\-]{16,22})", xml_text, re.I))
        if m and _unformat_pii(m.group(1)):
            return _unformat_pii(m.group(1))
    return None


def _read(path: Path | None, limit: int | None = None) -> str | None:
    if path is None:
        return None
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return text[:limit] if limit else text


def _xml_of(paper_dir: Path) -> tuple[Path | None, str | None]:
    from ..extraction.jats import find_xml
    xml = find_xml(paper_dir)
    return (Path(xml) if xml else None), _read(xml)


def article_html_of(paper_dir: str | Path, marker: str) -> Path | None:
    """The first `*.html` in the paper directory whose text carries
    `marker` (a publisher host). Broader than `extraction.html.find_html`,
    which refuses a decoy by extracted-article length -- a decoy carries no
    publisher image URLs, so the marker is its own gate here, and the
    fulltext page fetchpdf keeps beside the PDF may be the only copy."""
    paper_dir = Path(paper_dir)
    preferred = paper_dir / f"{paper_dir.name}.fulltext.html"
    cands = ([preferred] if preferred.is_file() else []) + [
        p for p in sorted(paper_dir.glob("*.htm*"))
        if p.is_file() and p != preferred
        and "supplementary" not in p.name.lower()]
    for p in cands:
        text = _read(p)
        if text and marker in text:
            return p
    return None


def _figure_list_from_jats(xml_text: str | None) -> list[dict[str, Any]]:
    """Every `<fig>` with a label (a `<graphic>` is NOT required, unlike
    `pmc_figures.jats_figures`): label, caption, href."""
    if not xml_text:
        return []
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out: list[dict[str, Any]] = []
    n = 0
    for el in root.iter():
        if _tag(el) != "fig":
            continue
        n += 1
        label = caption = href = None
        for child in el.iter():
            t = _tag(child)
            if t == "label" and label is None:
                label = _text(child)
            elif t == "caption" and caption is None:
                caption = _text(child)
            elif t == "graphic" and href is None:
                for k, v in child.attrib.items():
                    if k.split("}")[-1] == "href":
                        href = v
        out.append({"id": el.get("id") or f"fig{n}",
                    "figure_label": figure_label(label, n),
                    "raw_label": label or "", "href": href or "",
                    "caption": (caption or "")[:1200]})
    return out


def _figure_list_from_fetchpdf(paper_dir: Path) -> list[dict[str, Any]]:
    """fetchpdf's `<stem>_figures.json` (labels + captions from the JATS it
    read), the fallback list when no XML is on disk."""
    for p in sorted(paper_dir.glob("*_figures.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = obj.get("figures") if isinstance(obj, dict) else None
        if isinstance(rows, list) and rows:
            return [{"id": r.get("id") or f"fig{i + 1}",
                     "figure_label": figure_label(
                         r.get("raw_label") or r.get("figure_label"), i + 1),
                     "raw_label": str(r.get("raw_label") or ""),
                     "href": str(r.get("href") or ""),
                     "caption": str(r.get("caption") or "")[:1200]}
                    for i, r in enumerate(rows) if isinstance(r, dict)]
    return []


def _figure_number(label: str | None) -> int | None:
    m = _FIG_NUM_RE.search(label or "")
    return int(m.group(1)) if m else None


#: The ONE prefix family that maps to `Figure S<n>`, the same family
#: `pmc_figures.normalise_label`, `figure_context.figure_key` and
#: `extraction.figures` promote since 2026-09-14 (Supplementary /
#: Supplemental / Supp. / Supporting). Extended Data, Online and Appendix
#: figures keep `Figure <n>` in every reader; promoting them here alone
#: would split one figure family across readers.
_SUPPLEMENT_PREFIX_RE = re.compile(
    r"(?i)\b(?:supplement(?:al|ary)?|supp\.?|supporting)\b")
_SUPPLEMENT_LOCATOR_RE = re.compile(r"(?i)^figs(\d+)")
_PLAIN_FIGURE_RE = re.compile(r"^Figure (\d+)(.*)$")


def figure_label(raw: str | None, index: int | None = None,
                 locator: str | None = None) -> str | None:
    """`pmc_figures.normalise_label` plus the Elsevier locator signal.

    MEASURED 2026-09-14 on 10.1016/j.jalz.2018.02.017: the shared normaliser
    of the time read `Supplementary Fig. 1` as `Figure 1`, so three appendix
    figures (`<ce:figure id="dfig1">` under a `<ce:section>` of the
    appendix, locator `figs1`) were filed under the SAME labels as main-text
    Figures 1-3 -- six figures with three labels, a manufactured
    cross-figure match waiting to happen. The shared normaliser now promotes
    the Supplementary family itself; this wrapper repeats that family (so
    the two cannot drift apart silently) and adds the one signal only
    Elsevier has: the `figs<n>` locator (main figures are `gr<n>`), which
    promotes a bare `Fig. N` to `Figure SN`. A label that already carries
    its own letter (`Fig. S1`, `Fig. A1`) is left alone, and Extended Data
    / Online / Appendix labels stay `Figure <n>` as they do everywhere else.
    """
    label = normalise_label(raw, index)
    if not label:
        return label
    m = _PLAIN_FIGURE_RE.match(label)
    if m is None:
        return label          # `Figure S1`, `Figure A1`, or not a figure label
    supplementary = bool(_SUPPLEMENT_PREFIX_RE.search(raw or ""))
    loc = _SUPPLEMENT_LOCATOR_RE.match(locator or "")
    if loc and not supplementary:
        supplementary = True
    if not supplementary:
        return label
    return f"Figure S{m.group(1)}{m.group(2)}"


# ---------------------------------------------------------------------------
# Elsevier
# ---------------------------------------------------------------------------

def is_elsevier(xml_text: str) -> bool:
    """Cheap enough to run before parsing, and it is the refusal that keeps
    the XML-attachment route off a JATS paper."""
    return "full-text-retrieval-response" in (xml_text or "")[:4000]


def elsevier_figures(xml_text: str) -> list[dict[str, Any]]:
    """Every `<ce:figure>`: id, label, caption, and the locator that names
    its image. NOT `pmc_figures.jats_figures`, which requires a `<graphic>`
    and so drops every Elsevier figure -- they use `<ce:link>`."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out: list[dict[str, Any]] = []
    n = 0
    for el in root.iter():
        if _tag(el) != "figure":
            continue
        n += 1
        label = caption = locator = None
        for child in el.iter():
            t = _tag(child)
            if t == "label" and label is None:
                label = _text(child)
            elif t in ("caption", "simple-para") and caption is None:
                caption = _text(child)
            elif t == "link" and locator is None:
                for k, v in child.attrib.items():
                    if k.split("}")[-1] == "locator":
                        locator = v
        out.append({"id": el.get("id") or f"fig{n}",
                    "figure_label": figure_label(label, n, locator),
                    "raw_label": label or "",
                    "href": locator or "",
                    "caption": (caption or "")[:1200]})
    return out


def elsevier_attachments(xml_text: str) -> dict[str, dict[str, Any]]:
    """`file-basename -> the high-resolution attachment`, the half of the
    join that names actual bytes."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for el in root.iter():
        if _tag(el) != "attachment":
            continue
        fields: dict[str, str] = {}
        for child in el:
            fields[_tag(child)] = _text(child)
        if fields.get("attachment-type") != WANTED_TYPE:
            continue
        base = fields.get("file-basename")
        eid = fields.get("attachment-eid")
        if not base or not eid:
            continue
        def _int(key: str) -> int | None:
            try:
                return int(fields[key])
            except (KeyError, ValueError):
                return None
        out.setdefault(base, {
            "eid": eid,
            "url": CDN.format(eid=eid),
            "ucs_locator": fields.get("ucs-locator", ""),
            "filename": fields.get("filename", ""),
            "filesize": _int("filesize"),
            "pixel_width": _int("pixel-width"),
            "pixel_height": _int("pixel-height"),
        })
    return out


def _elsevier_detect(paper_dir: Path) -> bool:
    _xml, text = _xml_of(paper_dir)
    if text and is_elsevier(text):
        return True
    if pii_of(paper_dir, text):
        return True
    return _doi_prefix(paper_dir) in DOI_PREFIXES["elsevier"]


def _cdn_lrg_rows(figs: list[dict[str, Any]], pii: str,
                  locator_from: str) -> list[dict[str, Any]]:
    rows = []
    for i, f in enumerate(figs):
        loc = f.get("href") if locator_from == "locator" else None
        if not (loc and re.fullmatch(r"(?:gr|figs)\d+[a-z]?", loc)):
            lab = f.get("figure_label") or ""
            n = _figure_number(lab) or _figure_number(f.get("raw_label"))
            # `Figure S3` is the appendix's third figure: Elsevier files it as
            # `figs3`, and `gr3` would fetch main-text Figure 3 under its label.
            loc = (f"figs{n}" if lab.startswith("Figure S") else f"gr{n}") if n else None
        if not loc:
            continue
        eid = f"1-s2.0-{pii}-{loc}_lrg.jpg"
        rows.append({**f, "href": loc, "eid": eid, "url": CDN_LRG.format(pii=pii, locator=loc),
                     "filename": eid, "filesize": None,
                     "declared_width": None, "declared_height": None,
                     "route": "cdn_lrg"})
    return rows


def _elsevier_enumerate(paper_dir: Path, get: Getter) -> dict[str, Any]:
    xml, text = _xml_of(paper_dir)
    pii = pii_of(paper_dir, text)
    extra = {"xml": str(xml) if xml else None, "pii": pii}
    if text and is_elsevier(text):
        figures = elsevier_figures(text)
        if not figures:
            return _enum_refusal("xml_no_figures", "no <ce:figure> in the XML", **extra)
        attachments = elsevier_attachments(text)
        if attachments:
            rows = []
            for fig in figures:
                row = dict(fig)
                att = attachments.get(fig["href"])
                if att is None:
                    row.update({"route": "xml_attachment", "url": None,
                                "declared_width": None, "declared_height": None,
                                "status": "locator_unjoined",
                                "detail": (f"<ce:link locator={fig['href']!r}> matches no "
                                           "high-resolution attachment in this XML")})
                else:
                    row.update({"url": att["url"], "ucs_locator": att["ucs_locator"],
                                "eid": att["eid"], "filename": att["filename"],
                                "filesize": att["filesize"],
                                "pixel_width": att["pixel_width"],
                                "pixel_height": att["pixel_height"],
                                "declared_width": att["pixel_width"],
                                "declared_height": att["pixel_height"],
                                "route": "xml_attachment"})
                rows.append(row)
            return {"rows": rows, "refusal": None, "route": "xml_attachment", **extra}
        if pii:
            return {"rows": _cdn_lrg_rows(figures, pii, "locator"), "refusal": None,
                    "route": "cdn_lrg", **extra}
        return _enum_refusal(
            "xml_no_highres_attachments",
            f"no <xocs:attachment> of type {WANTED_TYPE}; the XML names the "
            "figures but no full-resolution rendering of them, and no PII was "
            "found for the cdn_lrg route (no_pii)", **extra)
    # No Elsevier full text on disk. The cdn_lrg route needs a PII and a
    # list of figure numbers; a JATS author manuscript or fetchpdf's
    # `_figures.json` supplies the list.
    if pii:
        figs = _figure_list_from_jats(text) or _figure_list_from_fetchpdf(paper_dir)
        if not figs:
            return _enum_refusal(
                "no_figure_list",
                f"PII {pii} is known but nothing on disk lists the figures "
                "(no JATS <fig>, no <stem>_figures.json), so the cdn_lrg "
                "locators cannot be enumerated", **extra)
        return {"rows": _cdn_lrg_rows(figs, pii, "number"), "refusal": None,
                "route": "cdn_lrg", **extra}
    if _doi_prefix(paper_dir) in DOI_PREFIXES["elsevier"]:
        return _enum_refusal(
            "no_pii",
            "an Elsevier DOI but no PII in the provenance record or XML; the "
            "cdn_lrg route is addressed by PII", **extra)
    if xml is None:
        return _enum_refusal("no_xml", "this paper ships no publisher XML", **extra)
    return _enum_refusal(
        "not_elsevier_xml",
        "the XML is not a full-text-retrieval-response; PMC figures are "
        "fetched by image-fetch-pmc-figures instead", **extra)


# ---------------------------------------------------------------------------
# Springer Nature
# ---------------------------------------------------------------------------

_HTML_FIGURE_RE = re.compile(r"<figure\b[^>]*>(.*?)</figure>", re.I | re.S)
_SPRINGER_URL_RE = re.compile(
    r"(?:https?:)?//media\.springernature\.com/([A-Za-z0-9]+)/(springer-static/[^\"'\s<>,]+)", re.I)
_FIGCAPTION_RE = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_SPRINGER_GRAPHIC_RE = re.compile(r"_Fig\d+_(?:HTML|ESM)", re.I)


def _strip_tags(s: str) -> str:
    return " ".join(_html.unescape(_TAG_RE.sub(" ", s or "")).split())


_SIBLING_EXT = {".jpg": ".png", ".jpeg": ".png", ".png": ".jpg"}


def _sibling_extension(name: str) -> str | None:
    """`x.jpg` -> `x.png` and back; None for anything else."""
    stem, dot, ext = name.rpartition(".")
    alt = _SIBLING_EXT.get(f".{ext.lower()}") if dot else None
    return f"{stem}{alt}" if alt else None


def _label_and_caption(block: str) -> tuple[str, str]:
    cap = _FIGCAPTION_RE.search(block)
    text = _strip_tags(cap.group(1) if cap else block)
    m = re.search(r"(?i)\b(fig(?:ure)?\.?\s*\d+[A-Za-z]?)", text)
    return (m.group(1) if m else ""), text[:1200]


def springer_html_figures(html_text: str) -> list[dict[str, Any]]:
    """Every `<figure>` on a Springer Nature page carrying a
    `media.springernature.com` image, rewritten to the `full/` variant."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    n = 0
    for block in _HTML_FIGURE_RE.findall(html_text or ""):
        m = _SPRINGER_URL_RE.search(block)
        if not m:
            continue
        url = f"https://media.springernature.com/full/{m.group(2)}"
        url = _html.unescape(url)
        if url in seen:
            continue
        seen.add(url)
        n += 1
        raw, caption = _label_and_caption(block)
        rows.append({"id": f"fig{n}", "figure_label": figure_label(raw, n),
                     "raw_label": raw, "href": url.rsplit("/", 1)[-1],
                     "caption": caption, "url": url,
                     "filename": url.rsplit("/", 1)[-1], "filesize": None,
                     "declared_width": None, "declared_height": None,
                     "route": "html_full", "inline_variant": m.group(1)})
    return rows


def _springer_detect(paper_dir: Path) -> bool:
    if article_html_of(paper_dir, SPRINGER_MEDIA) is not None:
        return True
    return _doi_prefix(paper_dir) in DOI_PREFIXES["springer"]


def _springer_enumerate(paper_dir: Path, get: Getter) -> dict[str, Any]:
    page = article_html_of(paper_dir, SPRINGER_MEDIA)
    if page is not None:
        rows = springer_html_figures(_read(page) or "")
        if rows:
            return {"rows": rows, "refusal": None, "route": "html_full",
                    "html": str(page)}
        return _enum_refusal(
            "no_article_html",
            f"{page.name} names {SPRINGER_MEDIA} but no <figure> carries an image "
            "URL from it", html=str(page))
    # No page on disk: a Springer JATS names its media objects, which the
    # static host serves under the DOI.
    xml, text = _xml_of(paper_dir)
    doi = doi_of(paper_dir)
    figs = [f for f in _figure_list_from_jats(text)
            if f.get("href") and _SPRINGER_GRAPHIC_RE.search(f["href"])]
    if figs and doi:
        rows = []
        for f in figs:
            name = f["href"]
            if not re.search(r"\.(?:jpe?g|png|gif)$", name, re.I):
                name = f"{name}.jpg"
            url = SPRINGER_MEDIA_FULL.format(doi=quote(doi, safe=""), name=name)
            # MEASURED 2026-09-14 on 10.1007/s12325-024-02850-9: the JATS
            # names `..._Fig1_HTML.jpg`; that path answers 502 text/html and
            # the same path as `.png` answers 200 image/png (full/ and
            # lw685/ alike). The static host's extension is not the JATS's,
            # so the sibling is tried when the named one does not deliver.
            sibling = _sibling_extension(name)
            rows.append({**f, "url": url, "filename": name, "filesize": None,
                         "declared_width": None, "declared_height": None,
                         "route": "jats_graphic",
                         "url_alternates": ([SPRINGER_MEDIA_FULL.format(
                             doi=quote(doi, safe=""), name=sibling)] if sibling else []),
                         "alternate_note": "served as {served} where JATS named {named} "
                                           "(2026-09-14, s12325-024-02850-9)"})
        return {"rows": rows, "refusal": None, "route": "jats_graphic",
                "xml": str(xml)}
    detail = ("no article HTML on disk carries a media.springernature.com image"
              + (f"; the JATS graphics ({_figure_list_from_jats(text)[0]['href']!r}, ...) "
                 "are not Springer media-object names" if _figure_list_from_jats(text)
                 else "; no JATS <fig> to fall back on")
              + ("" if doi else "; no DOI to address the static host by"))
    return _enum_refusal("no_article_html", detail, xml=str(xml) if xml else None)


# ---------------------------------------------------------------------------
# Silverchair (Company of Biologists measured)
# ---------------------------------------------------------------------------

_SILVERCHAIR_URL_RE = re.compile(
    r"(?:data-large-src|data-src|src|href)=[\"']((?:https?:)?//[a-z0-9.\-]*silverchair-cdn\.com/"
    r"[^\"']*?content_public/[^\"']+?\.(?:jpe?g|png|gif)\?[^\"']*Expires=[^\"']*)[\"']", re.I)
_SILVERCHAIR_DL_RE = re.compile(
    r"[\"']((?:https?://[a-z0-9.\-]+)?/[^\"']*DownloadImage\.aspx\?image=[^\"']+)[\"']", re.I)
_SILVERCHAIR_NAME_RE = re.compile(
    r"/([A-Za-z0-9_\-]+?)(?:f|_f|fig)?(\d{1,2})[a-z]?\.(?:jpe?g|png|gif)(?:\?|$)", re.I)
#: `DownloadImage.aspx?image=<cdn url>&sec=..&ar=..&imagename=&siteId=..`: the
#: CDN URL is the `image=` value, whose OWN query (`Expires`, `Signature`,
#: `Key-Pair-Id`) runs until the wrapper's next parameter. MEASURED
#: 2026-09-14 on dev.134627 / jcs.113191: fetching the .aspx itself answers
#: an HTML page, not the picture (`download_failed:not_an_image`).
_DL_IMAGE_PARAM_RE = re.compile(
    r"[?&]image=(.*?)(?=&(?:sec|ar|imagename|siteId|xsltPath|multimediaId)=|$)", re.I | re.S)
#: Silverchair's size-prefixed siblings: `m_dev13462701.jpeg` is the page's
#: inline medium (520x663 measured 2026-09-14) beside `dev13462701.jpeg`
#: (1004x1280). When the unprefixed name is on the page the prefixed one is
#: the same picture with less of it.
_SIZE_PREFIX_RE = re.compile(r"^(?:m|s|t|l|xl|thumb|medium|small|large)_", re.I)
_FIG_LABEL_DIV_RE = re.compile(
    r"(?is)<(?:div|span|h\d)\b[^>]*class=[\"'][^\"']*fig-label[^\"']*[\"'][^>]*>(.*?)</(?:div|span|h\d)>")
_FIG_CAPTION_DIV_RE = re.compile(
    r"(?is)<div\b[^>]*class=[\"'][^\"']*fig-caption[^\"']*[\"'][^>]*>(.*?)</div>")


def unwrap_download_image(url: str) -> str | None:
    """The CDN URL inside a `DownloadImage.aspx?image=...` wrapper, or None
    when the wrapper carries none."""
    m = _DL_IMAGE_PARAM_RE.search(url)
    if not m:
        return None
    inner = m.group(1).strip()
    if inner.lower().startswith(("https%3a", "http%3a", "%2f")):
        from urllib.parse import unquote
        inner = unquote(inner)
    if inner.startswith("//"):
        inner = "https:" + inner
    return inner or None


def silverchair_page_figures(html_text: str, base_host: str = "") -> list[dict[str, Any]]:
    """Every signed content_public image on a Silverchair article page, with
    the label and caption printed beside it. A `DownloadImage.aspx?image=`
    link is a WRAPPER and is unwrapped to its CDN URL (and dropped when that
    URL is already listed directly); a size-prefixed sibling (`m_<name>`) of
    a listed picture is filed `skipped:smaller_variant` and never fetched.
    Signed URLs EXPIRE (`?Expires=` is a unix time), so a row from a page on
    disk is a claim about a URL that may already be dead."""
    text = html_text or ""
    labels = [(m.start(), _strip_tags(m.group(1))) for m in _FIG_LABEL_DIV_RE.finditer(text)]
    captions = [(m.start(), _strip_tags(m.group(1))) for m in _FIG_CAPTION_DIV_RE.finditer(text)]

    def _nearest(items, pos, after: bool):
        best = None
        for p, v in items:
            if (after and p >= pos) or (not after and p <= pos):
                if best is None or abs(p - pos) < abs(best[0] - pos):
                    best = (p, v)
        return best[1] if best else ""

    # 1. Collect (position, url, via), wrappers unwrapped, exact duplicates dropped.
    found: list[tuple[int, str, str | None]] = []
    seen: set[str] = set()
    hits = ([(m.start(), m.group(1), None) for m in _SILVERCHAIR_URL_RE.finditer(text)]
            + [(m.start(), m.group(1), "DownloadImage.aspx") for m in _SILVERCHAIR_DL_RE.finditer(text)])
    for pos, url, via in hits:
        url = _html.unescape(url)
        if via:
            inner = unwrap_download_image(url)
            if inner is None:
                continue   # a wrapper around nothing names no picture
            url = inner
        if url.startswith("//"):
            url = "https:" + url
        elif url.startswith("/"):
            url = (base_host or "") + url
        if "cover" in url.lower() and "content_public/journal" in url and "/issue/" in url:
            continue   # the issue cover is a picture but not a figure
        if url in seen:
            continue   # the wrapper's picture is already listed directly
        seen.add(url)
        found.append((pos, url, via))

    # 2. Size-prefixed siblings of a listed name are smaller variants.
    def _name(u: str) -> str:
        return re.sub(r"[?#].*$", "", u).rsplit("/", 1)[-1]
    names = {_name(u) for _, u, _ in found}

    rows: list[dict[str, Any]] = []
    n = 0
    for pos, url, via in found:
        n += 1
        name = _name(url) or f"figure{n}.jpg"
        expires = re.search(r"[?&]Expires=(\d+)", url)
        raw = _nearest(labels, pos, after=False)
        nm = _SILVERCHAIR_NAME_RE.search(url)
        if not _figure_number(raw) and nm:
            raw = f"Fig. {int(nm.group(2))}"
        caption = _nearest(captions, pos, after=True)[:1200]
        row = {"id": f"fig{n}", "figure_label": figure_label(raw, n),
               "raw_label": raw, "href": name, "caption": caption,
               "url": url, "filename": name, "filesize": None,
               "declared_width": None, "declared_height": None,
               "route": "page_signed_url",
               "expires_at": int(expires.group(1)) if expires else None}
        if via:
            row["via"] = via
        base = _SIZE_PREFIX_RE.sub("", name)
        if base != name and base in names:
            row["status"] = "skipped:smaller_variant"
            row["variant_of"] = base
            row["detail"] = (f"{name} is the page's size-prefixed rendering of {base}, "
                             "which is listed; not requested")
        rows.append(row)
    return rows


def _silverchair_detect(paper_dir: Path) -> bool:
    if article_html_of(paper_dir, SILVERCHAIR_CDN) is not None:
        return True
    return _doi_prefix(paper_dir) in DOI_PREFIXES["silverchair"]


def _silverchair_enumerate(paper_dir: Path, get: Getter) -> dict[str, Any]:
    """The signed URLs expire, so the page is fetched again (over IPv4 --
    `http_get_ipv4` when no getter is injected) and the on-disk copy is only
    a fallback that names its own staleness."""
    doi = doi_of(paper_dir)
    page_url = f"https://doi.org/{doi}" if doi else None
    fetched_rows: list[dict[str, Any]] = []
    route_note = None
    if page_url is None:
        route_note = "no DOI to fetch the article page by"
    else:
        status, body, _ctype = get(page_url)
        if status == 200 and not _is_challenge(status, body):
            fetched_rows = silverchair_page_figures(
                body.decode("utf-8", "replace"), base_host="")
            if fetched_rows:
                return {"rows": fetched_rows, "refusal": None,
                        "route": "page_signed_url", "page_url": page_url,
                        "page_status": status}
            route_note = f"page fetched ({status}) but carries no signed figure URL"
        elif _is_challenge(status, body):
            return _enum_refusal(
                "network_route_unavailable",
                f"{page_url} answered {status}"
                + (" with a Cloudflare challenge page" if status != 403 else "")
                + "; the site answers 403 unless the request goes out over IPv4 from "
                  "an entitled network, and this machine is not on that route now",
                page_url=page_url, page_status=status)
        else:
            return _enum_refusal(f"page_unreachable:{status}",
                                 f"{page_url} answered {status}: "
                                 f"{(body or b'')[:200].decode('utf-8', 'replace')}",
                                 page_url=page_url, page_status=status)
    page = article_html_of(paper_dir, SILVERCHAIR_CDN)
    if page is not None:
        rows = silverchair_page_figures(_read(page) or "")
        if rows:
            for r in rows:
                r["route"] = "page_signed_url_on_disk"
            return {"rows": rows, "refusal": None, "route": "page_signed_url_on_disk",
                    "html": str(page), "page_url": page_url,
                    "note": f"{route_note}; falling back to the page on disk, whose "
                            "signed URLs may have expired"}
    return _enum_refusal(
        "no_article_html",
        f"{route_note}; no article HTML on disk carries a {SILVERCHAIR_CDN} figure URL",
        page_url=page_url)


# ---------------------------------------------------------------------------
# Wiley
# ---------------------------------------------------------------------------

_WILEY_ASSET_RE = re.compile(
    r"[\"']((?:https?://onlinelibrary\.wiley\.com)?/cms/asset/[^\"']+?-fig-(\d{4})-m\.(?:jpe?g|png))[\"']", re.I)


def wiley_html_figures(html_text: str) -> list[dict[str, Any]]:
    """Every `/cms/asset/...-fig-0001-m.jpg` on a Wiley Online Library page."""
    text = html_text or ""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    figs = [(m.start(), m.end(), m.group(1)) for m in _HTML_FIGURE_RE.finditer(text)]
    for m in _WILEY_ASSET_RE.finditer(text):
        url = _html.unescape(m.group(1))
        if url.startswith("/"):
            url = WILEY_HOST + url
        if url in seen:
            continue
        seen.add(url)
        n = int(m.group(2))
        block = next((b for s, e, b in figs if s <= m.start() <= e), "")
        raw, caption = _label_and_caption(block) if block else ("", "")
        raw = raw or f"Figure {n}"
        name = url.rsplit("/", 1)[-1]
        rows.append({"id": f"fig-{m.group(2)}", "figure_label": figure_label(raw, n),
                     "raw_label": raw, "href": name, "caption": caption,
                     "url": url, "filename": name, "filesize": None,
                     "declared_width": None, "declared_height": None,
                     "route": "cms_asset_m"})
    return rows


def _wiley_detect(paper_dir: Path) -> bool:
    if article_html_of(paper_dir, "onlinelibrary.wiley.com") is not None:
        return True
    return _doi_prefix(paper_dir) in DOI_PREFIXES["wiley"]


def _wiley_enumerate(paper_dir: Path, get: Getter) -> dict[str, Any]:
    page = article_html_of(paper_dir, "/cms/asset/")
    if page is None:
        return _enum_refusal(
            "no_article_html",
            "no article HTML on disk carries a Wiley /cms/asset/ figure URL")
    rows = wiley_html_figures(_read(page) or "")
    if not rows:
        return _enum_refusal(
            "no_article_html",
            f"{page.name} carries no /cms/asset/...-fig-NNNN-m image URL",
            html=str(page))
    return {"rows": rows, "refusal": None, "route": "cms_asset_m", "html": str(page)}


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Adapter:
    name: str
    detect: Callable[[Path], bool]
    enumerate: Callable[[Path, Getter], dict[str, Any]]
    measured_note: str
    #: The getter used when the caller injects none. Silverchair's is the
    #: IPv4-forcing one.
    default_get: Getter = http_get
    #: When set, no download is attempted: every row is filed under this
    #: status by name. Wiley's route is unmeasured and assumed entitled.
    download_refusal: str | None = None


ADAPTERS: dict[str, Adapter] = {
    "elsevier": Adapter("elsevier", _elsevier_detect, _elsevier_enumerate,
                        MEASURED_NOTES["elsevier"]),
    "springer": Adapter("springer", _springer_detect, _springer_enumerate,
                        MEASURED_NOTES["springer"]),
    "silverchair": Adapter("silverchair", _silverchair_detect, _silverchair_enumerate,
                           MEASURED_NOTES["silverchair"], default_get=http_get_ipv4),
    "wiley": Adapter("wiley", _wiley_detect, _wiley_enumerate, MEASURED_NOTES["wiley"],
                     download_refusal="entitlement:403"),
}
PUBLISHERS = tuple(ADAPTERS)
PUBLISHER_CHOICES = ("auto",) + PUBLISHERS


def _enum_refusal(kind: str, detail: str, **extra) -> dict[str, Any]:
    return {"rows": [], "refusal": {"kind": kind, "detail": detail}, **extra}


def detect_publishers(paper_dir: str | Path) -> list[str]:
    """Every adapter whose `detect` fires, in registry order."""
    paper_dir = Path(paper_dir)
    return [name for name, a in ADAPTERS.items() if a.detect(paper_dir)]


def select_adapters(paper_dir: str | Path, publisher: str = "auto") -> tuple[list[str], list[str]]:
    """`(detected, to_run)`. `auto` runs every adapter that detects; when
    none does it runs `elsevier` alone, so the refusal names what the
    directory is missing (`no_xml`, `not_elsevier_xml`) as it did before
    manifest 1.1, and `detected` is `[]` so the manifest says so."""
    detected = detect_publishers(paper_dir)
    if publisher == "auto":
        return detected, (detected or ["elsevier"])
    return detected, [publisher]


# ---------------------------------------------------------------------------
# Decoding what was downloaded
# ---------------------------------------------------------------------------

_IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"II*\x00", b"MM\x00*", b"RIFF")


def _looks_like_image(body: bytes, ctype: str) -> bool:
    return (ctype or "").lower().startswith("image/") or any(
        body.startswith(m) for m in _IMAGE_MAGIC)


def decode_dimensions(body: bytes) -> tuple[int | None, int | None, str | None]:
    """`(width, height, error)` from the bytes themselves -- PIL, then
    PyMuPDF. A declared size is the publisher's claim; this is ours."""
    errors = []
    try:
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(body)) as im:
            return int(im.width), int(im.height), None
    except Exception as exc:  # noqa: BLE001 -- named below
        errors.append(f"PIL: {type(exc).__name__}: {exc}")
    try:
        import fitz
        pix = fitz.Pixmap(body)
        return int(pix.width), int(pix.height), None
    except Exception as exc:  # noqa: BLE001
        errors.append(f"fitz: {type(exc).__name__}: {exc}")
    return None, None, "; ".join(errors)


# ---------------------------------------------------------------------------
# The single writer
# ---------------------------------------------------------------------------

def read_manifest(paper_dir: str | Path) -> dict | None:
    """Any manifest in `READABLE_SCHEMA_VERSIONS` (1.0 rows lack the 1.1
    keys; readers must treat their absence as "not recorded")."""
    try:
        obj = json.loads(
            (Path(paper_dir) / SUBDIR / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _refusal(paper_dir: Path, kind: str, detail: str, **extra) -> dict:
    return {"schema_version": SCHEMA_VERSION, "paper_id": paper_dir.name,
            "source": extra.pop("source", "elsevier"), "fetched_at": _now(),
            "user_agent": USER_AGENT, "figures": [], "n_ok": 0, "n_failed": 0,
            "refusal": {"kind": kind, "detail": detail}, **extra}


def _download_rows(adapter: Adapter, rows: list[dict[str, Any]], out_dir: Path,
                   taken_names: set[str], *, delay_s: float, get: Getter,
                   sleep: Callable[[float], None], first_request: list[bool],
                   ) -> tuple[list[dict[str, Any]], int, int, int, str]:
    """Download one adapter's rows. One entitlement refusal settles the
    adapter (the CDN is answering about the account, not this figure) but
    NOT the other adapters -- a 403 from Elsevier says nothing about
    Springer."""
    out: list[dict[str, Any]] = []
    n_ok = n_failed = n_skipped = 0
    entitlement = "public"
    stop = ""
    for row in rows:
        row = {"publisher": adapter.name, **row}
        if str(row.get("status") or "").startswith("skipped:"):
            out.append(row)              # a deliberate non-request, not a failure
            n_skipped += 1
            continue
        if row.get("status"):            # enumerated as failed (locator_unjoined)
            out.append(row)
            n_failed += 1
            continue
        if adapter.download_refusal:
            row["status"] = adapter.download_refusal
            row["detail"] = ("not requested: " + adapter.measured_note)
            entitlement = f"denied:{adapter.download_refusal.split(':')[-1]} (assumed, unmeasured)"
            out.append(row)
            n_failed += 1
            continue
        if stop:
            row["status"] = stop
            out.append(row)
            n_failed += 1
            continue
        # The named URL first, then any alternate the adapter enumerated
        # (Springer's .jpg/.png sibling). A 401/403 settles the adapter; any
        # other failure -- a 502 is a CDN answer, not a 404 -- is recorded
        # per attempt and the next candidate is tried.
        candidates = [row["url"]] + list(row.get("url_alternates") or [])
        attempts: list[dict[str, Any]] = []
        body = b""
        ctype = ""
        served = None
        for cand in candidates:
            if not first_request[0]:
                sleep(delay_s)
            first_request[0] = False
            status, body, ctype = get(cand)
            if status in (401, 403):
                entitlement = f"denied:{status}"
                stop = f"entitlement:{status}"
                break
            if status == 200 and body and _looks_like_image(body, ctype):
                served = cand
                break
            attempts.append({"url": cand, "status": status, "content_type": ctype,
                             "why": ("not_an_image" if status == 200 and body
                                     else "empty_body" if status == 200 else "http")})
        note = row.pop("alternate_note", None)   # a template, never a fact on the row
        if stop:
            row["status"] = stop
            out.append(row)
            n_failed += 1
            continue
        if served is None:
            last = attempts[-1]
            row["status"] = ("download_failed:not_an_image" if last["why"] == "not_an_image"
                             else f"download_failed:{last['status']}")
            if last["why"] == "not_an_image":
                row["detail"] = (f"200 {last['content_type'] or 'no content-type'}, a body "
                                 "that is not an image (an HTML error page answered 200); "
                                 "NOT kept")
            if len(attempts) > 1:
                row["attempts"] = attempts
                row["detail"] = ((row.get("detail") + "; ") if row.get("detail") else "") + (
                    "every candidate URL failed: "
                    + ", ".join(f"{a['url'].rsplit('/', 1)[-1]} {a['status']}" for a in attempts))
            out.append(row)
            n_failed += 1
            continue
        if attempts:
            row["attempts"] = attempts
        if served != row["url"]:
            row["served_url"] = served
            named_ext = row["url"].rsplit(".", 1)[-1]
            served_ext = served.rsplit(".", 1)[-1]
            row["route_note"] = (note or "served from an alternate URL").format(
                served=f".{served_ext}", named=f".{named_ext}")
            row["filename"] = served.rsplit("/", 1)[-1].split("?")[0] or row.get("filename")
        size = row.get("filesize")
        # The LFS-stub lesson: a short body that is not the picture must not
        # be filed as the picture. A stub or an error page is a FRACTION of
        # the declared size, which is the test that works at any scale -- an
        # absolute byte tolerance alone waves through a 1-byte body whenever
        # the declared size is small.
        if size and (len(body) < size * 0.5
                     or abs(len(body) - size) > max(1024, size // 100)):
            row["status"] = "size_mismatch"
            row["detail"] = (f"the XML declares {size} bytes and the CDN sent "
                             f"{len(body)}; this file was NOT kept")
            out.append(row)
            n_failed += 1
            continue
        name = row.get("filename") or f"{row.get('href') or row['id']}.jpg"
        name = re.sub(r"[^A-Za-z0-9._\-]", "_", name)
        if name in taken_names:
            name = f"{adapter.name}__{name}"
        taken_names.add(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_bytes(body)
        w, h, err = decode_dimensions(body)
        row.update({"file": name, "bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "content_type": ctype, "status": "ok",
                    "decoded_width": w, "decoded_height": h})
        if err:
            row["decode_error"] = err
        dw, dh = row.get("declared_width"), row.get("declared_height")
        if w is not None and dw is not None and (dw, dh) != (w, h):
            row["dimension_note"] = (f"the publisher declares {dw}x{dh} and the bytes "
                                     f"decode to {w}x{h}; the decoded size is the one to use")
        out.append(row)
        n_ok += 1
    return out, n_ok, n_failed, n_skipped, entitlement


def fetch_figures(paper_dir: str | Path, *, publisher: str = "auto",
                  delay_s: float = DEFAULT_DELAY_S, force: bool = False,
                  get: Getter | None = None,
                  sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Fetch one paper's publisher figure renders; write and return the
    manifest. `publisher` is `auto` or a name in `ADAPTERS`. Refusals are
    returned and named, never raised -- an unknown publisher included,
    which is a caller error and so is NOT written to the paper directory."""
    paper_dir = Path(paper_dir)
    out_dir = paper_dir / SUBDIR
    if publisher not in PUBLISHER_CHOICES:
        return _refusal(paper_dir, "unknown_publisher",
                        f"{publisher!r} is not one of {', '.join(PUBLISHER_CHOICES)}",
                        source=publisher, publisher=publisher)
    existing = read_manifest(paper_dir)
    if existing is not None and not force:
        return existing

    detected, to_run = select_adapters(paper_dir, publisher)
    rows_all: list[dict[str, Any]] = []
    route_status: dict[str, dict[str, Any]] = {}
    measured_note: dict[str, str] = {}
    refusals: dict[str, dict[str, Any]] = {}
    extras: dict[str, Any] = {}
    n_ok = n_failed = n_skipped = 0
    entitlements: dict[str, str] = {}
    taken: set[str] = set()
    first_request = [True]
    for name in to_run:
        adapter = ADAPTERS[name]
        getter = get or adapter.default_get
        measured_note[name] = adapter.measured_note
        enum = adapter.enumerate(paper_dir, getter)
        for k in ("xml", "html", "pii", "page_url", "page_status", "note"):
            if enum.get(k) is not None:
                extras.setdefault(k, enum[k])
        if enum.get("refusal"):
            refusals[name] = enum["refusal"]
            route_status[name] = {"route": enum.get("route"),
                                  "status": f"refused:{enum['refusal']['kind']}",
                                  "detail": enum["refusal"]["detail"],
                                  "n_ok": 0, "n_failed": 0, "n_skipped": 0}
            continue
        rows, ok, failed, skipped, ent = _download_rows(
            adapter, enum["rows"], out_dir, taken, delay_s=delay_s, get=getter,
            sleep=sleep, first_request=first_request)
        rows_all.extend(rows)
        n_ok += ok
        n_failed += failed
        n_skipped += skipped
        entitlements[name] = ent
        route_status[name] = {"route": enum.get("route"),
                              "status": ("ok" if ok else
                                         adapter.download_refusal or "nothing_fetched"),
                              "entitlement": ent, "n_ok": ok, "n_failed": failed,
                              "n_skipped": skipped}

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "paper_id": paper_dir.name,
        "source": to_run[0] if len(to_run) == 1 else "auto",
        "publisher": publisher if publisher != "auto" or len(to_run) != 1 else to_run[0],
        "publishers_detected": detected, "publishers_run": to_run,
        "fetched_at": _now(), "user_agent": USER_AGENT,
        "entitlement": (entitlements.get(to_run[0]) if len(to_run) == 1
                        else entitlements or None),
        "measured_note": measured_note, "route_status": route_status,
        "figures": rows_all, "n_ok": n_ok, "n_failed": n_failed, "n_skipped": n_skipped,
        "refusal": None, **extras,
    }
    if refusals and len(refusals) == len(to_run):
        # Every adapter refused. One adapter: its refusal IS the manifest's,
        # as before 1.1. Several: name them all, never just the first.
        if len(refusals) == 1:
            manifest["refusal"] = next(iter(refusals.values()))
        else:
            manifest["refusal"] = {
                "kind": "all_adapters_refused",
                "detail": "; ".join(f"{k}: {v['kind']} ({v['detail']})"
                                    for k, v in refusals.items()),
                "by_adapter": refusals}
    elif refusals:
        manifest["adapter_refusals"] = refusals
    return _write(out_dir, manifest)


def _write(out_dir: Path, manifest: dict) -> dict:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 -- named on the manifest we return
        manifest = dict(manifest)
        manifest["write_error"] = f"{type(exc).__name__}: {exc}"
    return manifest


def run_fetch(corpus: str | Path, *, publisher: str = "auto", papers=None,
              only_positives=None, limit: int | None = None,
              delay_s: float = DEFAULT_DELAY_S, force: bool = False,
              get: Getter | None = None,
              sleep: Callable[[float], None] = time.sleep,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    """Fetch for every selected paper some adapter detects (`auto`) or the
    named adapter detects.

    Selection is the mirror of the PMC driver's, and deliberately different:
    that one takes papers WITHOUT a PDF, because a render is the only image
    they have. This one takes papers a publisher adapter recognises, because
    the win is resolution or a caption join, and those papers mostly do have
    a PDF. Serial by design.
    """
    from ..discovery import iter_paper_dirs

    corpus = Path(corpus)
    if publisher not in PUBLISHER_CHOICES:
        log(f"publisher figures: unknown publisher {publisher!r}; "
            f"choices are {', '.join(PUBLISHER_CHOICES)}")
        return {"selected": 0, "attempted": 0,
                "outcomes": {"refused:unknown_publisher": 1}, "rows": []}
    dirs = iter_paper_dirs(corpus)
    if papers is not None:
        want = set(papers)
        dirs = [d for d in dirs if d.name in want]
    if only_positives:
        from .labels import load_labels
        pos = {v["paper_dir"] for v in load_labels(only_positives)["labels"].values()
               if v.get("is_image_integrity") and v.get("paper_dir")}
        dirs = [d for d in dirs if d.name in pos]
    todo: list[tuple[Path, list[str]]] = []
    per_publisher: dict[str, int] = {}
    for d in dirs:
        detected = detect_publishers(d)
        hit = detected if publisher == "auto" else [p for p in detected if p == publisher]
        if hit:
            todo.append((d, hit))
            for p in hit:
                per_publisher[p] = per_publisher.get(p, 0) + 1
    if limit is not None:
        todo = todo[:max(0, int(limit))]
    counts: dict[str, int] = {}
    rows: list[dict] = []
    log(f"publisher figures ({publisher}): {len(dirs)} selected, {len(todo)} "
        f"detected as " + (", ".join(f"{k} {v}" for k, v in sorted(per_publisher.items()))
                           or "none")
        + f"; {delay_s}s between requests")
    for d, hit in todo:
        m = fetch_figures(d, publisher=publisher, delay_s=delay_s, force=force,
                          get=get, sleep=sleep)
        key = (f"refused:{m['refusal']['kind']}" if m.get("refusal") else
               "fetched" if m.get("n_ok") else "nothing_fetched")
        counts[key] = counts.get(key, 0) + 1
        rows.append({"paper": d.name, "outcome": key, "publishers": hit,
                     "entitlement": m.get("entitlement"),
                     "route_status": m.get("route_status"),
                     "n_ok": m.get("n_ok", 0), "n_failed": m.get("n_failed", 0)})
        log(f"  {d.name} [{'+'.join(hit)}]: {key} ({m.get('n_ok', 0)} ok, "
            f"{m.get('n_failed', 0)} failed)")
    return {"selected": len(dirs), "attempted": len(todo), "outcomes": counts,
            "per_publisher": per_publisher, "rows": rows}

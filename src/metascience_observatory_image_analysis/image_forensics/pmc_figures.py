"""Fetch a paper's figure images from PubMed Central when there is no PDF.

WHY. On the Masliah corpus (2026-09-02 baseline) 18 of 69 PubPeer
image-integrity positives were `refused:no_pdf` -- never examined -- and
every one of them has a PMCID and a JATS file on disk. Their figures exist
as publisher renders on PMC; this module fetches those into
`<paper>/pmc_figures/` with a manifest, and `panels.harvest_pmc_figures`
reads them into the detector as a channel of their own (`pmc_render`).

WHAT THE CHANNEL IS NOT. A PMC render is a re-encoded JPEG of the whole
figure, not the article PDF's embedded stream. It is therefore NOT in
`panels.ORIGINAL_BYTES`: byte identity between two renders would testify
about PMC's pipeline, not the authors' bytes, and one file per figure makes
the same-stream tier structurally inapplicable. The perceptual and keypoint
tiers (3-4) are what catch cross-panel reuse anyway, and they need montage
segmentation (a render IS the montage).

HOW THE URLS ARE FOUND. PMC serves figure images from a per-article blob
CDN (`cdn.ncbi.nlm.nih.gov/pmc/blobs/<..>/<file>`) whose paths are listed
only in the article's HTML page; the old `/articles/PMCxxx/bin/<file>`
scheme returns 404 on PMC and 520 on Europe PMC, and the OA web service
endpoint is gone (all measured 2026-09-02). So: the JATS on disk (or Europe
PMC's fullTextXML) names each `<fig>`'s `<graphic xlink:href>`; the article
page maps that basename to a CDN URL; each image is downloaded once. One
page request plus one per figure, `delay_s` apart, never in parallel, and
an explicit verb. Since 2026-11-08 the `sweep` verb also calls
`auto_fetch_missing` for XML-only papers that were never fetched (Dan);
`run_sweep` itself, the gate and `complete` never touch the network.

REFUSALS ARE NAMED, not silent: `no_pmcid`, `no_jats`, `jats_no_figures`,
`page_unreachable:<status>`, and per figure `figure_not_on_page` /
`download_failed:<status>`. A manifest with zero fetched figures is written
so the next reader knows the attempt was made and why it got nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlencode

from ..atomicio import atomic_write_text
from ..extraction.figures import canonical_figure_number, supplementary_figure_number
from ..version import __version__

SUBDIR = "pmc_figures"
MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = "1.0"
DEFAULT_DELAY_S = 1.5
PMC_PAGE = "https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
EPMC_XML = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
USER_AGENT = f"Mozilla/5.0 (compatible; metascience-agent/{__version__})"

_BLOB_RE = re.compile(r"https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^\"'\s<>]+")
#: The number may be chapter-compound (`Figure 2-7`, a dissertation); the
#: compound is one label, never figures 2 and 7. Kept in step with
#: `figure_context._KEY_RE` (test: the two normalisers agree).
#: The number grammar is `extraction.figures.FIGURE_NUMBER`, spelled out
#: here only because this pattern is case-insensitive and that one is not:
#: a letter glued to a digit (`S1`, `A1.1`), digits, an optional chapter
#: tail after a hyphen, en dash or dot.
_FIG_LABEL_RE = re.compile(
    r"(?i)\b(?:fig(?:ure)?s?\.?)\s*((?:[A-Z]\.?)?[0-9]+(?:[-\u2013.][0-9]+)?)([A-Za-z])?")


def _clean_figure_number(num: str) -> str:
    """`03` -> `3`, `2\u20137` / `2.10` -> `2-7` / `2-10`, `A1.1` -> `A1-1`:
    the same spelling `figure_context.figure_key` produces."""
    return canonical_figure_number(num)

Getter = Callable[[str], tuple[int, bytes, str]]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_get(url: str, timeout: float = 30.0) -> tuple[int, bytes, str]:
    """(status, body, content-type). Never raises on an HTTP error; a
    transport failure is status 0 with the error text as the body."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return (resp.status, resp.read(),
                    resp.headers.get("Content-Type", "") or "")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:  # noqa: BLE001
            body = b""
        return exc.code, body, exc.headers.get("Content-Type", "") if exc.headers else ""
    except Exception as exc:  # noqa: BLE001 -- transport failure, named
        return 0, f"{type(exc).__name__}: {exc}".encode(), ""


# ---------------------------------------------------------------------------
# What the paper directory already knows
# ---------------------------------------------------------------------------

def pmcid_of(paper_dir: Path) -> str | None:
    """The PMCID from, in order: the fetcher's provenance record,
    `metadata.json`, the source-upgrade record (`*.fulltext.source.json`,
    written when a PMC page replaced a PDF as the text), and the JATS file's
    own `<article-id pub-id-type="pmcid">`.

    MEASURED 2026-09-06 on the 12-paper working corpus: the first two
    sources alone returned None for six papers that carry a PMCID in the
    third or fourth -- every PNAS paper and pone.0069841 -- so the fetcher
    refused `no_pmcid` on papers PMC serves. A JATS from PMC always names
    its own id.
    """
    paper_dir = Path(paper_dir)
    for pv in sorted(paper_dir.glob("*.provenance.json")):
        try:
            obj = json.loads(pv.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pm = ((obj.get("identifiers_resolved") or {}).get("pmcid")
              or obj.get("pmcid"))
        if pm:
            return _norm_pmcid(pm)
    try:
        meta = json.loads((paper_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}   # no metadata.json is not "no PMCID": two sources remain
    for key in ("pmcid", "pmc", "pmc_id"):
        if isinstance(meta, dict) and meta.get(key):
            return _norm_pmcid(meta[key])
    return _pmcid_from_source_record(paper_dir) or _pmcid_from_jats(paper_dir)


def _pmcid_from_source_record(paper_dir: Path) -> str | None:
    for sj in sorted(paper_dir.glob("*.fulltext.source.json")):
        try:
            obj = json.loads(sj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pm = obj.get("pmcid") or (obj.get("identifiers") or {}).get("pmcid")
        if pm:
            return _norm_pmcid(pm)
    return None


_ARTICLE_ID_RE = re.compile(r'<article-id[^>]*pub-id-type="(?:pmcid|pmc)"[^>]*>\s*(PMC?\d+)\s*<', re.I)


def _pmcid_from_jats(paper_dir: Path) -> str | None:
    xp = jats_path(paper_dir)
    if xp is None:
        return None
    try:
        head = xp.read_text(encoding="utf-8", errors="replace")[:20000]
    except OSError:
        return None
    m = _ARTICLE_ID_RE.search(head)
    return _norm_pmcid(m.group(1)) if m else None


def _norm_pmcid(v: Any) -> str:
    s = str(v).strip().upper()
    return s if s.startswith("PMC") else f"PMC{s}"


def pmid_of(paper_dir: Path) -> str | None:
    """The PMID the fetcher recorded, else `metadata.json`'s -- the same two
    places `pmcid_of` reads, in the same order."""
    paper_dir = Path(paper_dir)
    for pv in sorted(paper_dir.glob("*.provenance.json")):
        try:
            obj = json.loads(pv.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pm = ((obj.get("identifiers_resolved") or {}).get("pmid") or obj.get("pmid"))
        if pm:
            return str(pm).strip()
    try:
        meta = json.loads((paper_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for key in ("pmid", "pubmed_id"):
        if meta.get(key):
            return str(meta[key]).strip()
    return None


#: NCBI's PMID<->PMCID converter. 200 ids per call is its documented cap.
IDCONV_URL = ("https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
              "?ids={ids}&format=json&tool=metascience-agent")
IDCONV_BATCH = 200


def resolve_pmcids(paper_dirs: Iterable[Path], *, delay_s: float = DEFAULT_DELAY_S,
                   get: Getter = http_get, sleep: Callable[[float], None] = time.sleep,
                   log: Callable[[str], None] = print) -> dict[str, Any]:
    """PMID -> PMCID for papers that have the first and not the second.

    MEASURED on `image_discovery_2026-09`: the fetcher's provenance carries a
    PMCID only when its resolution chain happened to pass through Europe
    PMC, so an XML-only *Medicine* paper had `PMC8322549` and a Wiley
    failure had a PMID alone -- and `fetch_figures` refuses `no_pmcid` for
    the second. Every paper in that corpus has a PMID (the builder requires
    one), so the converter closes the gap for all of them at once.

    Writes `pmcid` into `metadata.json` (merged, never clobbering), which
    `pmcid_of` already reads second. Four named outcomes per paper:
    `resolved`, `not_in_pmc` (NCBI answered, no PMC version exists -- a fact
    about the paper), `no_pmid`, and `refused` (we could not ask -- a fact
    about the network, never about the paper).
    """
    dirs = [Path(d) for d in paper_dirs]
    need: list[tuple[Path, str]] = []
    counts: dict[str, int] = {"already": 0, "no_pmid": 0, "resolved": 0,
                              "not_in_pmc": 0, "refused": 0}
    for d in dirs:
        if pmcid_of(d):
            counts["already"] += 1
            continue
        pm = pmid_of(d)
        if not pm:
            counts["no_pmid"] += 1
            continue
        need.append((d, pm))
    log(f"pmcid resolve: {len(dirs)} paper(s), {counts['already']} already have "
        f"one, {counts['no_pmid']} have no PMID, {len(need)} to ask NCBI about")
    by_pmid: dict[str, Path] = {pm: d for d, pm in need}
    pmids = list(by_pmid)
    for i in range(0, len(pmids), IDCONV_BATCH):
        chunk = pmids[i:i + IDCONV_BATCH]
        if i and delay_s:
            sleep(delay_s)
        try:
            url = IDCONV_URL.format(ids=",".join(chunk))
            if contact := os.getenv("NCBI_EMAIL", "").strip():
                url += "&" + urlencode({"email": contact})
            status, body, _ctype = get(url)
        except Exception as exc:  # noqa: BLE001 -- named, never silent
            status, body = 0, str(exc).encode()
        if status != 200:
            counts["refused"] += len(chunk)
            log(f"  idconv batch {i // IDCONV_BATCH + 1}: HTTP {status}; "
                f"{len(chunk)} paper(s) left UNRESOLVED (unknown, not absent)")
            continue
        try:
            records = json.loads(body.decode("utf-8", "replace")).get("records") or []
        except ValueError:
            counts["refused"] += len(chunk)
            log(f"  idconv batch {i // IDCONV_BATCH + 1}: unparseable; "
                f"{len(chunk)} left unresolved")
            continue
        seen: set[str] = set()
        for rec in records:
            pm = str(rec.get("pmid") or "").strip()
            d = by_pmid.get(pm)
            if d is None:
                continue
            seen.add(pm)
            pmcid = rec.get("pmcid")
            if pmcid:
                _write_metadata_pmcid(d, _norm_pmcid(pmcid), pm)
                counts["resolved"] += 1
            else:
                counts["not_in_pmc"] += 1
        # A PMID NCBI did not echo back at all is unresolved, not absent.
        counts["refused"] += sum(1 for pm in chunk if pm not in seen)
    log("pmcid resolve: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return counts


def _write_metadata_pmcid(paper_dir: Path, pmcid: str, pmid: str) -> None:
    path = paper_dir / "metadata.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    meta["pmcid"] = pmcid
    meta.setdefault("pmid", pmid)
    meta["pmcid_source"] = "ncbi_idconv"
    atomic_write_text(path, json.dumps(meta, indent=1))


def jats_path(paper_dir: Path) -> Path | None:
    paper_dir = Path(paper_dir)
    own = paper_dir / f"{paper_dir.name}.xml"
    if own.is_file():
        return own
    xs = sorted(paper_dir.glob("*.xml"))
    return xs[0] if xs else None


def normalise_label(label: str | None, fallback_index: int | None = None) -> str | None:
    """`Fig. 3` / `Figure 3.` / `FIGURE 3A` -> `Figure 3A`, the form the
    PDF harvest's caption mapping produces, so figure-level joins agree."""
    if label:
        m = _FIG_LABEL_RE.search(str(label))
        if m:
            # `Supplementary Fig. 3` -> `Figure S3`, never `Figure 3`: the
            # prefix names a different picture from the main text's Figure 3
            # (`extraction.figures.SUPPLEMENTARY_PREFIX`, measured case).
            num = supplementary_figure_number(m.group(1), str(label)[:m.start()])
            return f"Figure {_clean_figure_number(num)}{(m.group(2) or '').upper()}"
        return str(label).strip() or None
    return f"Figure {fallback_index}" if fallback_index else None


def jats_figures(xml_text: str) -> list[dict[str, Any]]:
    """Every `<fig>` with a `<graphic>`: id, normalised label, href, caption.
    Namespace-agnostic (PMC article sets and Europe PMC both vary)."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out: list[dict[str, Any]] = []
    n = 0
    for el in root.iter():
        if el.tag.split("}")[-1] != "fig":
            continue
        n += 1
        label = caption = None
        href = None
        for child in el.iter():
            tag = child.tag.split("}")[-1]
            if tag == "label" and label is None:
                label = "".join(child.itertext()).strip()
            elif tag == "caption" and caption is None:
                caption = " ".join("".join(child.itertext()).split())
            elif tag == "graphic" and href is None:
                for k, v in child.attrib.items():
                    if k.split("}")[-1] == "href":
                        href = v
        if not href:
            continue
        out.append({"id": el.get("id") or f"fig{n}",
                    "figure_label": normalise_label(label, n),
                    "raw_label": label, "href": href,
                    "caption": (caption or "")[:1200]})
    return out


_HTML_FIG_RE = re.compile(r"<figure\b([^>]*)>(.*?)</figure>", re.I | re.S)
_HTML_ID_RE = re.compile(r'\bid="([^"]+)"')
_HTML_IMG_RE = re.compile(r'<img\b[^>]*\bsrc="(https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^"]+)"', re.I)
_HTML_LABEL_RE = re.compile(r"<(?:h[1-6]|span|div|strong)\b[^>]*>\s*((?:Fig(?:ure)?\.?)\s*[0-9]+[A-Za-z]?)", re.I)
_HTML_CAPTION_RE = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def local_page(paper_dir: Path) -> Path | None:
    """The PMC article page already on disk (the source upgrade of 2026-09-06
    keeps it beside the PDF), or None. Read through `find_html`, so the decoy
    gate applies: a Cloudflare challenge page cannot supply figures."""
    from ..extraction.html import find_html
    return find_html(Path(paper_dir))


def html_figures(html: str) -> list[dict[str, Any]]:
    """Every `<figure>` on a PMC article page that carries a blob image: id,
    normalised label, href (the blob basename), caption, url. The enumeration
    for papers that have the page but no JATS -- the five PNAS papers of the
    working corpus on 2026-09-06, whose figures were one local parse away."""
    out: list[dict[str, Any]] = []
    n = 0
    for m in _HTML_FIG_RE.finditer(html or ""):
        attrs, body = m.group(1), m.group(2)
        img = _HTML_IMG_RE.search(body)
        if not img:
            continue
        n += 1
        url = img.group(1)
        fid = (_HTML_ID_RE.search(attrs) or [None, None])[1] if _HTML_ID_RE.search(attrs) else None
        lab = _HTML_LABEL_RE.search(body)
        cap = _HTML_CAPTION_RE.search(body)
        caption = " ".join(_TAG_RE.sub(" ", cap.group(1)).split()) if cap else ""
        out.append({"id": fid or f"fig{n}", "figure_label": normalise_label(lab.group(1) if lab else None, n),
                    "raw_label": lab.group(1) if lab else None, "href": url.rsplit("/", 1)[-1],
                    "caption": caption[:1200], "url": url})
    return out


#: Pauses before each retry of the article page. PMC intermittently serves a
#: 200 page without its figure section (seen live 2026-09-02 and again
#: 2026-09-06, twice in a row on one paper, then the full page 30 s later);
#: one retry was not enough.
PAGE_RETRY_PAUSES_S = (5.0, 15.0, 30.0)


def figure_urls_from_page(html: str, hrefs: Iterable[str]) -> dict[str, str]:
    """href basename -> CDN URL, from the article page's blob links."""
    urls = set(_BLOB_RE.findall(html))
    by_base: dict[str, str] = {}
    for u in urls:
        by_base.setdefault(u.rsplit("/", 1)[-1].lower(), u)
    out: dict[str, str] = {}
    for h in hrefs:
        base = Path(h).name.lower()
        cands = [base] if "." in base else [base + ext for ext in (".jpg", ".jpeg", ".png", ".gif")]
        for c in cands:
            if c in by_base:
                out[h] = by_base[c]
                break
    return out


# ---------------------------------------------------------------------------
# The fetch
# ---------------------------------------------------------------------------

def read_manifest(paper_dir: Path) -> dict | None:
    try:
        obj = json.loads((Path(paper_dir) / SUBDIR / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def fetch_figures(paper_dir: str | Path, *, delay_s: float = DEFAULT_DELAY_S,
                  force: bool = False, get: Getter = http_get,
                  sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Fetch one paper's PMC figure renders; write and return the manifest.

    Idempotent: with a manifest already on disk and `force` False, nothing
    is requested. A refusal writes a manifest with `refusal` set and no
    figures, so "attempted, got nothing, here is why" is on the record.
    """
    paper_dir = Path(paper_dir)
    out = paper_dir / SUBDIR
    existing = read_manifest(paper_dir)
    # Reuse only a manifest that GOT something, or one whose refusal cannot
    # change without new inputs (no PMCID). A manifest that fetched nothing
    # -- MEASURED on the first live run 2026-09-02: PMC served a 200 page
    # with no figure links at all for two papers, then listed them minutes
    # later -- is retried, because the last answer was PMC's, not ours.
    if existing is not None and not force:
        permanent = (existing.get("refusal") or {}).get("kind") == "no_pmcid"
        if existing.get("n_ok") or permanent:
            return {**existing, "reused": True}

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "paper_id": paper_dir.name,
        "pmcid": None, "fetched_at": _now(), "user_agent": USER_AGENT,
        "source": "pmc_article_page", "page_url": None, "jats": None,
        "figures": [], "n_ok": 0, "n_failed": 0, "refusal": None,
    }

    def _refuse(kind: str, detail: str) -> dict[str, Any]:
        manifest["refusal"] = {"kind": kind, "detail": detail}
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out / MANIFEST_NAME, json.dumps(manifest, indent=1))
        return manifest

    pmcid = pmcid_of(paper_dir)
    if not pmcid:
        return _refuse("no_pmcid", "no PMCID in the provenance record or "
                                   "metadata.json; PMC cannot be asked")
    manifest["pmcid"] = pmcid

    # THE PAGE, LOCAL FIRST. A paper whose text came from its PMC page has
    # that page on disk with every blob link in it: no request, no
    # intermittent empty page.
    html = ""
    try:
        lp = local_page(paper_dir)
        cand = lp.read_text(encoding="utf-8", errors="replace") if lp is not None else ""
    except (OSError, ValueError) as exc:
        # NAMED, NOT SWALLOWED: a page on disk that could not be read is a
        # fact about this paper, and the manifest carries it beside whatever
        # the network route then finds.
        manifest["local_page_error"] = f"{type(exc).__name__}: {exc}"
        cand = ""
    if cand:
        if _BLOB_RE.search(cand):
            html = cand
            manifest["source"] = "local_html_page"
            manifest["page_url"] = str(lp.name)

    xp = jats_path(paper_dir)
    xml_text = None
    if xp is not None:
        try:
            xml_text = xp.read_text(encoding="utf-8", errors="replace")
            manifest["jats"] = xp.name
        except OSError:
            xml_text = None
    figs: list[dict[str, Any]] = []
    if xml_text is None and html:
        # No JATS but the page itself: enumerate the figures from the page.
        figs = html_figures(html)
        manifest["jats"] = None
        manifest["figures_from"] = "local_html_page"
        if not figs:
            return _refuse("page_no_figures", "the local PMC page carries blob links but no "
                                              "<figure> with an image; nothing to fetch")
    if xml_text is None and not html:
        status, body, _ct = get(EPMC_XML.format(pmcid=pmcid))
        sleep(delay_s)
        if status != 200:
            return _refuse("no_jats", f"no XML on disk and Europe PMC "
                                      f"fullTextXML returned {status}")
        xml_text = body.decode("utf-8", errors="replace")
        manifest["jats"] = EPMC_XML.format(pmcid=pmcid)
    if xml_text is not None:
        figs = jats_figures(xml_text)
        manifest["figures_from"] = "jats"
        if not figs:
            return _refuse("jats_no_figures", "the JATS names no <fig> with a "
                                              "<graphic>; nothing to fetch")

    if not html:
        page_url = PMC_PAGE.format(pmcid=pmcid)
        manifest["page_url"] = page_url
        attempts = 0
        status = 0
        for pause in (0.0,) + PAGE_RETRY_PAUSES_S:
            if pause:
                sleep(pause)
            attempts += 1
            status, body, _ct = get(page_url)
            sleep(delay_s)
            if status != 200:
                break
            html = body.decode("utf-8", errors="replace")
            if _BLOB_RE.search(html):
                break
            html = ""
        manifest["page_attempts"] = attempts
        manifest["page_retried"] = attempts > 1
        if status != 200:
            return _refuse(f"page_unreachable:{status}",
                           f"GET {page_url} returned {status}; figure URLs are "
                           "listed only on that page")
        if not html:
            return _refuse("page_without_figure_links",
                           f"GET {page_url} returned 200 {attempts} times with no "
                           "cdn.ncbi.nlm.nih.gov/pmc/blobs links; PMC did not "
                           "list this article's figures")
    manifest["page_blob_links"] = len(set(_BLOB_RE.findall(html)))
    urls = figure_urls_from_page(html, [f["href"] for f in figs])
    for f in figs:
        if f.get("url") and f["href"] not in urls:
            urls[f["href"]] = f["url"]

    out.mkdir(parents=True, exist_ok=True)
    for f in figs:
        rec = {**f, "url": urls.get(f["href"]), "file": None, "sha256": None,
               "bytes": 0, "content_type": "", "status": None}
        if not rec["url"]:
            rec["status"] = "figure_not_on_page"
            manifest["n_failed"] += 1
            manifest["figures"].append(rec)
            continue
        status, data, ct = get(rec["url"])
        sleep(delay_s)
        if status != 200 or not data:
            rec["status"] = f"download_failed:{status}"
            manifest["n_failed"] += 1
            manifest["figures"].append(rec)
            continue
        fname = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(f["href"]).name)
        if "." not in fname:
            fname += ".jpg" if "jpeg" in ct or "jpg" in ct else ".png"
        (out / fname).write_bytes(data)
        rec.update(file=fname, sha256=hashlib.sha256(data).hexdigest(),
                   bytes=len(data), content_type=ct, status="ok")
        manifest["n_ok"] += 1
        manifest["figures"].append(rec)
    atomic_write_text(out / MANIFEST_NAME, json.dumps(manifest, indent=1))
    return manifest


def needs_auto_fetch(paper_dir: str | Path) -> bool:
    """A paper the sweep fetches for on its own: no PDF, a JATS file on disk,
    and NO fetch ever attempted (no manifest). A manifest of any kind -- a
    refusal included -- is left alone here: retrying is the explicit verb's
    job, and rewriting a refusal manifest on every sweep would change the
    paper's input digest and re-run it every time."""
    d = Path(paper_dir)
    return (not any(d.glob("*.pdf")) and jats_path(d) is not None
            and not (d / SUBDIR / MANIFEST_NAME).exists())


def auto_fetch_missing(dirs: Iterable[str | Path], *, delay_s: float = DEFAULT_DELAY_S,
                       get: Getter = http_get,
                       sleep: Callable[[float], None] = time.sleep,
                       log: Callable[[str], None] = print) -> dict[str, Any]:
    """The sweep's acquisition step (Dan, 2026-11-08: an XML-only paper's
    figures are fetched and analysed, not refused `no_pdf`). Serial, the same
    `fetch_figures` and the same delay as `fetch-pmc-figures`; every outcome
    is a manifest on disk, so a refusal stays named."""
    todo = [Path(d) for d in dirs if needs_auto_fetch(d)]
    counts: dict[str, int] = {}
    if todo:
        log(f"pmc figures: {len(todo)} XML-only paper(s) never fetched; "
            f"fetching serially, {delay_s}s between requests")
    for i, d in enumerate(todo, 1):
        try:
            m = fetch_figures(d, delay_s=delay_s, get=get, sleep=sleep)
        except Exception as exc:  # noqa: BLE001 -- one paper's fetch never stops a sweep
            key = f"error:{type(exc).__name__}"
            log(f"  [{i}/{len(todo)}] {d.name}: {key}: {exc}")
        else:
            key = (f"refused:{m['refusal']['kind']}" if m.get("refusal") else
                   "fetched" if m.get("n_ok") else "nothing_fetched")
            log(f"  [{i}/{len(todo)}] {d.name}: {key} ({m.get('n_ok', 0)} ok, "
                f"{m.get('n_failed', 0)} failed)")
        counts[key] = counts.get(key, 0) + 1
    return {"attempted": len(todo), "outcomes": counts}


def run_fetch(corpus: str | Path, *, papers: Iterable[str] | None = None,
              only_positives: str | Path | None = None,
              limit: int | None = None, delay_s: float = DEFAULT_DELAY_S,
              force: bool = False, get: Getter = http_get,
              sleep: Callable[[float], None] = time.sleep,
              log: Callable[[str], None] = print,
              resolve: bool = False, all_papers: bool = False) -> dict[str, Any]:
    """Fetch for every selected paper that has no PDF (or all selected with
    `force`). `only_positives` restricts to the PubPeer image-integrity
    positives of a labels file. Serial by design. With `resolve`, papers
    that carry a PMID but no PMCID are first sent through `resolve_pmcids`,
    so a fetch is refused `no_pmcid` only when NCBI has no PMC version."""
    from ..discovery import iter_paper_dirs
    corpus = Path(corpus)
    dirs = iter_paper_dirs(corpus)
    if papers is not None:
        want = set(papers)
        dirs = [d for d in dirs if d.name in want]
    if only_positives:
        from .labels import load_labels
        pos = {v["paper_dir"] for v in load_labels(only_positives)["labels"].values()
               if v.get("is_image_integrity") and v.get("paper_dir")}
        dirs = [d for d in dirs if d.name in pos]
    # `all_papers`: every paper, PDF or not -- the figures-as-images use
    # (Greg, 2026-09-06), not only the image-forensics fallback for PDF-less
    # papers this verb was written for.
    todo = [d for d in dirs if force or all_papers or not any(d.glob("*.pdf"))]
    if limit is not None:
        todo = todo[:max(0, int(limit))]
    resolved: dict[str, int] | None = None
    if resolve and todo:
        resolved = resolve_pmcids(todo, delay_s=delay_s, get=get, sleep=sleep, log=log)
    counts: dict[str, int] = {}
    rows: list[dict] = []
    log(f"pmc figures: {len(dirs)} selected, {len(todo)} " + ("to fetch (all papers)" if all_papers else "without a PDF")
        + (" (forced: all)" if force else "") + f"; {delay_s}s between requests")
    for d in todo:
        m = fetch_figures(d, delay_s=delay_s, force=force, get=get, sleep=sleep)
        key = ("reused" if m.get("reused") else
               f"refused:{m['refusal']['kind']}" if m.get("refusal") else
               "fetched" if m.get("n_ok") else "nothing_fetched")
        counts[key] = counts.get(key, 0) + 1
        rows.append({"paper": d.name, "pmcid": m.get("pmcid"), "outcome": key,
                     "n_ok": m.get("n_ok", 0), "n_failed": m.get("n_failed", 0)})
        log(f"  {d.name}: {key} ({m.get('n_ok', 0)} ok, {m.get('n_failed', 0)} failed)")
    return {"selected": len(dirs), "attempted": len(todo), "outcomes": counts,
            "rows": rows, "pmcid_resolution": resolved}

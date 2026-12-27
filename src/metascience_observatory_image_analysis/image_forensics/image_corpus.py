"""
Cross-paper image analysis: the same picture in two different papers.

Mode 2 of the image analysis module. Mode 1 (`tools/image_analysis.py`, driven
by `image_track.py`) asks "does this paper show the same panel twice?"; this
asks "does this panel appear in a DIFFERENT paper?", over a whole corpus, where
the reuse may be cropped, zoomed, mirrored or rotated.

WHY IT IS A SEPARATE MODULE AND NOT A FLAG. The two modes differ in every
dimension that matters: the pool is built from many papers rather than one, the
comparison budget is quadratic in the corpus rather than in one paper's panels,
the dominant false positive is publisher furniture shared BY DESIGN across a
journal's whole output, and the finding is about a RELATIONSHIP between two
documents (which came first?) rather than about one document's internal
consistency. What the two share -- the harvest, the Acuna gates, the grain
test -- is imported, not duplicated: `_match_once` already takes
`(feats, dims, gray)` tuples and is indifferent to which paper a panel came
from, so it is reused verbatim.

KEYPOINT MODE IS NOT THREADED HERE. The per-paper tier 4 takes
`keypoint_mode` (`image_analysis.KEYPOINT_MODES`: `plain`, `rootsift_g2nn`,
`heq_rootsift_g2nn`, since v1.51.0/v1.54.0); this module's descriptors are
plain SIFT under `FEATURE_VERSION` and its matches use the plain 2-NN ratio
test. Deliberate: the cached descriptors are keyed on `FEATURE_VERSION`, so
switching the corpus pass to RootSIFT means bumping that constant and
recomputing every cache, and the real-paper measurement (v1.54.1) put the
mode at one extra paper, which does not buy a corpus-wide recompute. A
sweep with `--keypoint-mode` set therefore changes the within-paper answer
only; the cross-paper answer is the same in every mode.

MEASURED BEFORE DESIGNING (this machine: 20 physical cores, 62 GB RAM;
cerebrolysin corpus, 301 directories):

  ~1,192 eligible panels          ~678k SIFT descriptors = 0.09 GB as uint8
  harvest 0.32 s/paper            SIFT 160 ms/panel
  knnMatch+ratio ~0.5 ms/pair     all cross-paper pairs ~710k = ~6 core-minutes

The consequence shapes the whole design: **exhaustive verification is
affordable at this scale** (~20 s across 19 workers), so the default path
compares every cross-paper pair and approximates nothing. A vocabulary
shortlist (BoVW/tf-idf) exists for corpora too large for that, and says so in
the report when it engages -- an approximate sweep that reads as an exhaustive
one is the failure this module must not have.

THE CACHE, AND WHY IT IS ALLOWED HERE. `extraction/figures.py` refuses to
reuse anything in its output directory, for good reasons set out at length in
its own source: a filename-keyed cache served a NEW bounding box with an OLD
PNG and nothing could detect it. This module caches too, but keys every
artifact on the SOURCE PDF's own sha256 plus `FEATURE_VERSION`, both stored
inside the artifact and verified on read. Staleness is therefore detectable by
construction rather than assumed away, and a mismatch simply recomputes. That
is the property figures.py's cache lacked, and it is what makes a 301-paper
re-sweep cost seconds instead of minutes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from ..progress import Progress

#: Bump when the descriptor pipeline changes in a way that makes old caches
#: incomparable (detector, cap, normalization). The cache key includes it, so
#: a bump invalidates every stored feature file without anyone deleting one.
FEATURE_VERSION = "5"  # 4: renderer-verified visibility and resource-alias canonicalization

CACHE_DIRNAME = ".image_corpus_cache"
PANEL_FEATURES = "panel_features.npz"

#: Per-panel descriptor cap, strongest keypoints first. 800 covers the measured
#: mean of 569 with headroom; the cap bounds both RAM and the quadratic
#: verification cost, and is reported so a truncated description is visible.
DEFAULT_MAX_DESCRIPTORS = 800

#: Beyond this many candidate pairs the sweep compares a seeded uniform random
#: sample of this size instead of every pair. 4M pairs ~ 2,800 panels ~ 35 core-minutes at the measured
#: 0.5 ms/pair, which is still minutes on 19 workers.
EXHAUSTIVE_MAX_PAIRS = 4_000_000

#: A stream present in this many DISTINCT papers is publisher furniture. Two
#: papers sharing an image is the thing we are looking for; three or more is a
#: journal template, a society logo or an advert -- and cross-paper repetition
#: is the DEFINITION of furniture, which is why the corpus screen is stricter
#: and cheaper than the per-paper one.
FURNITURE_MIN_PAPERS = 3

#: Cross-paper pHash threshold, deliberately tighter than the within-paper 4:
#: the comparison space is quadratic in the corpus, so the same threshold buys
#: proportionally more chance collisions.
DEFAULT_PHASH_MAX = 2


# ---------------------------------------------------------------------------
# Article type: which papers enter the sweep
# ---------------------------------------------------------------------------

#: Container titles that are review series by name. `bs.irn` in this corpus is
#: *International Review of Neurobiology*, a book series whose chapters reuse
#: figures from the primary literature by design.
_REVIEW_CONTAINER_RE = re.compile(
    r"\breview(s)?\b|\badvances in\b|\bprogress in\b|\bhandbook\b|"
    r"\bannual review\b|\bcurrent opinion\b|\btrends in\b",
    re.IGNORECASE)

_REVIEW_TITLE_RE = re.compile(
    r"^a review\b|:\s*a review\b|\breview of the literature\b|"
    r"\bsystematic review\b|\bmeta-analys[ie]s\b|\ban overview of\b|"
    r"\bcurrent perspectives\b|\bstate of the art\b|\bnarrative review\b",
    re.IGNORECASE)

#: CrossRef `type` values that are not primary research articles.
_NON_ARTICLE_TYPES = {"book-chapter", "reference-entry", "book", "monograph",
                      "book-section", "book-part", "editorial", "letter"}


def classify_article_type(record: dict) -> dict:
    """Is this a review? Returns the verdict AND the tier that decided it.

    Evidence order, best first: explicit PubMed publication types, then the
    CrossRef container type, then the container title, then the article title.
    A paper whose type cannot be established is `undetermined` and is
    INCLUDED -- the failure mode of a wrong classifier should be a reported
    extra match, never a silently shrunken denominator.
    """
    pub_types = [str(t).lower() for t in (record.get("publication_types") or [])]
    if pub_types:
        if any("review" in t or "meta-analysis" in t for t in pub_types):
            return {"is_review": True, "tier": "pubmed_publication_type",
                    "detail": ", ".join(pub_types)}
        return {"is_review": False, "tier": "pubmed_publication_type",
                "detail": ", ".join(pub_types)}

    ctype = (record.get("type") or "").lower()
    if ctype in _NON_ARTICLE_TYPES:
        return {"is_review": True, "tier": "crossref_type", "detail": ctype}

    container = record.get("container_title") or ""
    if container and _REVIEW_CONTAINER_RE.search(container):
        return {"is_review": True, "tier": "container_title",
                "detail": container}

    title = record.get("title") or ""
    if title and _REVIEW_TITLE_RE.search(title):
        return {"is_review": True, "tier": "article_title", "detail": title[:120]}

    if not (ctype or container or title):
        return {"is_review": False, "tier": "undetermined",
                "detail": "no bibliographic record; included by default"}
    return {"is_review": False, "tier": "crossref_type" if ctype else "title",
            "detail": ctype or container or title[:120]}


def _doi_from_dirname(name: str) -> str:
    """The corpus encodes the DOI in the directory name with `--` for `/`."""
    return name.replace("--", "/", 1)


def load_bibliography(corpus: Path, warn=None) -> dict:
    cache = corpus / CACHE_DIRNAME / "bibliography.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text())
        except Exception as exc:  # noqa: BLE001
            # A corrupt cache and an absent one produce the same empty dict,
            # and the consequence differs: the second refetches, the first
            # means something wrote garbage here. Say which.
            if warn is not None:
                warn(f"bibliography cache at {cache} is unreadable "
                     f"({type(exc).__name__}); every paper will be refetched")
    return {}


def fetch_bibliography(corpus: Path, papers: list[Path], offline: bool = False,
                       timeout: float = 20.0) -> dict:
    """Bibliographic records for the corpus, cached on disk.

    Nothing bibliographic is stored in the paper directories -- `provenance.json`
    is EXTRACTION provenance and `references.json` is the paper's own reference
    list -- so year and article type have to be fetched once and kept. This
    runs only in the user-invoked corpus sweep, never inside the agent's
    sandboxed tool loop; `offline=True` skips it and every paper then classifies
    as `undetermined` (and is therefore included).
    """
    biblio = load_bibliography(corpus)
    missing = [p for p in papers if p.name not in biblio]
    if offline or not missing:
        return biblio

    import urllib.error
    import urllib.request
    for i, paper in enumerate(missing, 1):
        # Not every directory in a corpus is a DOI-named paper: this corpus
        # holds a `new batch` folder, whose name went into a URL and raised
        # InvalidURL mid-sweep. A directory that is not a DOI has no record to
        # fetch, and a bibliography lookup must never be able to stop a sweep.
        if "--" not in paper.name or " " in paper.name:
            biblio[paper.name] = {"fetch_error": "directory name is not a DOI"}
            continue
        doi = _doi_from_dirname(paper.name)
        rec: dict = {"doi": doi}
        try:
            req = urllib.request.Request(
                f"https://api.crossref.org/works/{doi}",
                headers={"User-Agent": "metascience-agent (image-corpus sweep)"})
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                msg = json.load(fh)["message"]
            rec.update({
                "title": (msg.get("title") or [""])[0],
                "container_title": (msg.get("container-title") or [""])[0],
                "type": msg.get("type", ""),
                "year": _crossref_year(msg),
                "authors": [f"{a.get('family','')}, {a.get('given','')}".strip(", ")
                            for a in (msg.get("author") or [])],
            })
        except Exception as exc:  # noqa: BLE001 -- never stop a sweep for metadata
            rec["fetch_error"] = f"{type(exc).__name__}: {exc}"
        biblio[paper.name] = rec
        if i % 25 == 0:
            print(f"    bibliography {i}/{len(missing)}")
    out = corpus / CACHE_DIRNAME / "bibliography.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(biblio, indent=1))
    return biblio


def _crossref_year(msg: dict) -> Optional[int]:
    for key in ("published-print", "published-online", "issued", "created"):
        parts = (msg.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


# ---------------------------------------------------------------------------
# Phase 1: harvest + describe one paper (runs in a worker process)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()



def _figures_for(paper: Path, main_pdf: Path, out_dir: Path) -> dict | None:
    """The caption-anchored figure map for the label join: the paper's
    `figures/figures.json` when the track already wrote it, else a fresh
    `extract_figures` (no page renders). None -- and a placement with no
    label -- only when neither can be had; the reason is not silent, it is
    the `figures_error` key on the returned dict."""
    fj = paper / "figures" / "figures.json"
    if fj.is_file():
        try:
            return json.loads(fj.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            unreadable = f"{type(exc).__name__}: figures.json unreadable"
    else:
        unreadable = ""
    try:
        from ..extraction.figures import extract_figures
        res = extract_figures(str(main_pdf), out_dir=out_dir / "figmap",
                              render_pages=False)
        if unreadable:
            res["figures_error"] = unreadable
        return res
    except Exception as exc:  # noqa: BLE001 -- named on the result, never silent
        return {"success": False, "figures": [],
                "figures_error": f"{type(exc).__name__}: {exc}"}

def describe_paper(paper_dir: str, max_panels: int = 200,
                   max_descriptors: int = DEFAULT_MAX_DESCRIPTORS) -> dict:
    """Harvest one paper's panels and describe them with keypoints.

    Top-level and picklable: this is the ProcessPoolExecutor task. Each worker
    pins its own thread pools to ONE thread -- 19 workers each spawning 20 BLAS
    or OpenCV threads is oversubscription that runs slower than serial, and it
    is the single easiest way to make a parallel sweep pointless.

    Writes `panels/panels.json` and `panels/panel_features.npz`, both keyed on
    the source PDF's sha256 + FEATURE_VERSION. Returns a SUMMARY only; arrays
    stay on disk so nothing large crosses the process boundary.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    from .panels import extract_panels, write_panels_json
    from .image_track import _find_pdfs

    paper = Path(paper_dir)
    # `_find_pdfs` returns (main, supplements, main_identified); unpacking two
    # raised ValueError on EVERY paper, the sweep swallowed it into a report
    # note, and `image-corpus` described zero panels -- "0 matches" -- from the
    # day that third value was added until 2026-09-05. Take the first two by
    # index so a further addition cannot repeat this.
    found = _find_pdfs(paper)
    main_pdf, si_pdfs = found[0], found[1]
    if main_pdf is None:
        return {"paper": paper.name, "status": "no_pdf", "n_panels": 0}

    out_dir = paper / "panels"
    feat_path = out_dir / PANEL_FEATURES
    from .text_regions import signature, policy
    text_signature = signature()
    key = f"{_sha256_file(main_pdf)}:{FEATURE_VERSION}:{max_descriptors}:" + json.dumps(
        {'localization': text_signature, 'policy': policy('cross_paper')}, sort_keys=True)

    cache_note = ""
    if feat_path.exists():
        try:
            with np.load(feat_path, allow_pickle=False) as z:
                if str(z["cache_key"]) == key:
                    if policy('cross_paper') != 'off':
                        from .text_regions import decode_mask
                        for reference in json.loads(str(z['text_artifacts'])):
                            payload = Path(reference['path']).read_bytes()
                            if hashlib.sha256(payload).hexdigest() != reference['sha256']:
                                raise ValueError('Retained localization changed')
                            record = json.loads(payload)
                            if record.get('provenance') != text_signature:
                                raise ValueError('Retained localization configuration changed')
                            if record.get('status') != 'measured':
                                raise ValueError('Unavailable localization must be retried')
                            decode_mask(record)
                    incomplete = json.loads(str(z['incomplete'])) if 'incomplete' in z else []
                    return {"paper": paper.name, "status": "incomplete" if incomplete else "cached",
                            "cache_hit": True, "text_incomplete": incomplete,
                            "n_panels": int(z["n_panels"]),
                            "n_descriptors": int(z["descriptors"].shape[0])}
        except Exception as exc:  # noqa: BLE001
            # Recomputing is the right repair, but a cache that had to be
            # rebuilt is worth saying: silently healing it hides a disk or a
            # writer that keeps producing unreadable files.
            cache_note = (f"feature cache was unreadable and was rebuilt "
                          f"({type(exc).__name__})")

    # The figure map is what gives a placement its figure label. This writer
    # never passed one, so 0 of 13,232 placements in the corpus' panels.json
    # carried a label (measured 2026-09-02) while the sweep's index had 76%.
    figures_result = _figures_for(paper, main_pdf, out_dir)
    from .image_resources import stage_slots
    with stage_slots(1, 768*1024**2):
        harvest = extract_panels(main_pdf, out_dir=out_dir, max_panels=max_panels,
                                 figures_result=figures_result)
    if not harvest.get("success"):
        return {"paper": paper.name,
                "status": "unreadable" if harvest.get("unreadable")
                else "engine_missing",
                "n_panels": 0, "error": harvest.get("error", "")[:200]}
    write_panels_json(harvest, out_dir)

    try:
        import cv2
        cv2.setNumThreads(1)
        det = cv2.SIFT_create(nfeatures=max_descriptors)
    except Exception as exc:  # noqa: BLE001
        return {"paper": paper.name, "status": "engine_missing",
                "n_panels": harvest.get("n_panels", 0),
                "error": f"{type(exc).__name__}: {exc}"}

    from .image_analysis import _PoolPanel
    from .prepared_images import prepare, eligibility
    pool = [_PoolPanel(p['panel_id'], str(main_pdf), p) for p in harvest.get('panels', [])
            if p.get('skip_reason') is None and p.get('image_path')]
    text_summary = prepare(pool, out_dir)
    write_panels_json(harvest, out_dir)
    ids, offsets, counts, dims, all_pts, all_des = [], [], [], [], [], []
    flip_offsets, flip_counts, flip_pts, flip_des, all_sizes, flip_sizes = [], [], [], [], [], []
    incomplete = []
    total = flip_total = 0
    for pan in harvest.get("panels", []):
        if pan.get("skip_reason") is not None or not pan.get("image_path"):
            continue
        img = cv2.imread(pan["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        eligible = eligibility(pan, 'cross_paper')
        if eligible.mode == 'enforce' and eligible.reason:
            incomplete.append({'panel_id': pan['panel_id'], **eligible.ledger()})
            kps, des, reflected_keys, reflected_des = [], None, [], None
        else:
            with stage_slots(1, max(256*1024**2, img.nbytes*32)):
                kps, des = det.detectAndCompute(img, None)
                kps, des = eligible.keypoints(kps, des)
                reflected_keys, reflected_des = det.detectAndCompute(np.ascontiguousarray(img[:, ::-1]), None)
                reflected_keys, reflected_des = eligible.keypoints(reflected_keys, reflected_des, flip=True)
        reflected_order = np.argsort([-k.response for k in reflected_keys])[:max_descriptors]
        flip_offsets.append(flip_total)
        flip_counts.append(len(reflected_order))
        flip_total += len(reflected_order)
        flip_pts.append(np.float32([reflected_keys[i].pt for i in reflected_order]).reshape(-1,2))
        flip_sizes.extend(float(reflected_keys[i].size) for i in reflected_order)
        flip_des.append(reflected_des[reflected_order].astype(np.uint8) if reflected_des is not None else np.zeros((0,128),np.uint8))
        # Strongest keypoints first, then truncate: an arbitrary truncation
        # would drop the most distinctive descriptors as readily as the least.
        order = np.argsort([-k.response for k in kps])[:max_descriptors]
        pts = np.float32([kps[i].pt for i in order]).reshape(-1,2)
        all_sizes.extend(float(kps[i].size) for i in order)
        des = des[order].astype(np.uint8) if des is not None else np.zeros((0,128),np.uint8)   # SIFT descriptors are 0-255
        ids.append(pan["panel_id"])
        offsets.append(total)
        counts.append(len(order))
        dims.append((pan.get("width") or 0, pan.get("height") or 0))
        all_pts.append(pts)
        all_des.append(des)
        total += len(order)

    np.savez_compressed(
        feat_path,
        cache_key=np.array(key),
        n_panels=np.array(len(ids)),
        incomplete=np.array(json.dumps(incomplete)),
        text_artifacts=np.array(json.dumps([p.p['text_regions'] for p in pool if p.p.get('text_regions')])),
        flip_offsets=np.array(flip_offsets, dtype=np.int64),
        flip_counts=np.array(flip_counts, dtype=np.int64),
        keypoint_sizes=np.array(all_sizes, dtype=np.float32),
        flip_keypoint_sizes=np.array(flip_sizes, dtype=np.float32),
        flip_keypoints=np.vstack(flip_pts) if flip_pts else np.zeros((0,2),np.float32),
        flip_descriptors=np.vstack(flip_des) if flip_des else np.zeros((0,128),np.uint8),
        panel_ids=np.array(ids, dtype=object) if ids else np.array([], dtype=object),
        offsets=np.array(offsets, dtype=np.int64),
        counts=np.array(counts, dtype=np.int64),
        dims=np.array(dims, dtype=np.int32) if dims else np.zeros((0, 2), np.int32),
        keypoints=(np.vstack(all_pts) if all_pts
                   else np.zeros((0, 2), np.float32)),
        descriptors=(np.vstack(all_des) if all_des
                     else np.zeros((0, 128), np.uint8)),
    )
    out = {"paper": paper.name, "status": "incomplete" if incomplete else "described",
           "text_localization": text_summary, "text_incomplete": incomplete,
           "n_panels": len(ids), "n_descriptors": total,
           "n_harvested": harvest.get("n_panels", 0),
           "si_pdfs": len(si_pdfs)}
    if cache_note:
        out["cache_note"] = cache_note
    return out


# ---------------------------------------------------------------------------
# Phase 2: load the corpus store and screen furniture
# ---------------------------------------------------------------------------


def _paper_key(paper: Path, corpus: Optional[Path] = None) -> str:
    """Identity for a paper inside a corpus that has sub-collections.

    The corpus-relative path: `10.1x--y` at the top level, `done/10.1x--y`
    inside a sub-collection. The bare directory name would collide -- the same
    DOI appears both at the top level and under `done/` here -- and one would
    silently shadow the other in every per-paper dict in this module.
    """
    if corpus is not None:
        try:
            return str(paper.relative_to(corpus))
        except ValueError:
            pass
    return paper.name


def load_corpus_panels(papers: list[Path],
                       corpus: Optional[Path] = None) -> tuple[list[dict], dict]:
    """Every described panel in the corpus, with its per-paper file offsets.

    Returns (records, per-paper feature paths). Descriptor arrays are NOT
    loaded here -- workers memory-map them per paper, so the corpus store
    costs one page cache shared by every process rather than N copies.
    """
    records, feature_paths, unreadable = [], {}, []
    for paper in papers:
        pj = paper / "panels" / "panels.json"
        fp = paper / "panels" / PANEL_FEATURES
        if not (pj.exists() and fp.exists()):
            continue
        try:
            harvest = json.loads(pj.read_text())
            with np.load(fp, allow_pickle=True) as z:
                pids = [str(x) for x in z["panel_ids"]]
                offs = z["offsets"].tolist()
                cnts = z["counts"].tolist()
                dims = z["dims"].tolist()
                reflected = 'flip_offsets' in z.files and 'flip_descriptors' in z.files
                flip_offs = z['flip_offsets'].tolist() if 'flip_offsets' in z else offs
                flip_cnts = z['flip_counts'].tolist() if 'flip_counts' in z else cnts
        except Exception as exc:  # noqa: BLE001
            # A paper whose cache will not load is a paper this sweep did NOT
            # compare. Dropping it silently would shrink the denominator
            # invisibly, which for a cross-paper check means a match that
            # cannot be found is indistinguishable from one that is not there.
            unreadable.append({"paper": _paper_key(paper, corpus),
                               "error": f"{type(exc).__name__}: {exc}"})
            continue
        feature_paths[_paper_key(paper, corpus)] = str(fp)
        by_id = {p["panel_id"]: p for p in harvest.get("panels", [])}
        for pid, off, cnt, dim, flip_off, flip_cnt in zip(pids, offs, cnts, dims, flip_offs, flip_cnts):
            p = by_id.get(pid, {})
            records.append({
                "paper": _paper_key(paper, corpus),
                "panel_id": pid,
                "uid": f"{_paper_key(paper, corpus)}:{pid}",
                "offset": int(off), "count": int(cnt),
                "flip_offset": int(flip_off), "flip_count": int(flip_cnt),
                "has_reflected_features": reflected,
                "text_regions": p.get('text_regions'),
                "width": int(dim[0]), "height": int(dim[1]),
                "phash": p.get("phash"),
                "content_sha256": p.get("content_sha256", ""),
                "image_path": p.get("image_path", ""),
                "entropy_bits": p.get("entropy_bits"),
            })
    return records, feature_paths, unreadable


def apply_external_furniture(furniture: dict, path: Path, records: list[dict],
                             notes: list[str]) -> int:
    """Union a corpus-wide furniture set into this run's screen, in place.
    Returns how many of this run's panels the external set withholds. An
    unreadable file is a named note, never a silent no-op."""
    try:
        from .sweep import load_furniture
        ext = load_furniture(Path(path))
    except (OSError, ValueError) as exc:
        notes.append(f"furniture file {path} unreadable ({type(exc).__name__}); "
                     "only this run's own screen applied")
        return 0
    added = ext - furniture["sha256"]
    furniture["sha256"] |= ext
    hit = sum(1 for r in records if r.get("content_sha256") in added)
    furniture["external"] = {"path": str(path), "n": len(ext),
                             "n_added": len(added), "n_panels_withheld": hit}
    notes.append(f"corpus-wide furniture set applied from {path}: {len(ext)} "
                 f"stream(s), {hit} panel(s) in this set withheld by it")
    return hit


def screen_corpus_furniture(records: list[dict],
                            min_papers: int = FURNITURE_MIN_PAPERS) -> dict:
    """Streams shared across many papers are publisher furniture.

    The per-paper screen catches a logo repeated within one document; this
    catches the class that only becomes visible corpus-wide -- a journal
    template, society mark or advert that appears once per paper across a
    whole imprint. Measured on this corpus: five Bentham papers share one
    full-page advert, each placing it twice.

    Returns the excluded sha256 set and a report of what was excluded, so the
    exclusion is auditable rather than silent.
    """
    by_sha: dict[str, set] = {}
    for r in records:
        if r["content_sha256"]:
            by_sha.setdefault(r["content_sha256"], set()).add(r["paper"])
    excluded = {sha: sorted(ps) for sha, ps in by_sha.items()
                if len(ps) >= min_papers}
    return {
        "sha256": set(excluded),
        "report": [{"sha256": s, "n_papers": len(p), "papers": p[:8]}
                   for s, p in sorted(excluded.items(),
                                      key=lambda kv: -len(kv[1]))],
    }


# ---------------------------------------------------------------------------
# Phase 4: verification (runs in worker processes)
# ---------------------------------------------------------------------------

_WORKER_FEATURES: dict[str, Any] = {}


from .array_cache import byte_cache


@byte_cache(max_entries=8)
def _features_for(paper: str, path: str, reflected=False):
    """Bounded process-local feature arrays, including real reflected descriptors."""
    with np.load(path, allow_pickle=False) as z:
        prefix = 'flip_' if reflected else ''
        return z[prefix+'keypoints'], z[prefix+'descriptors']


def verify_pairs(task: dict) -> list[dict] | dict:
    from .image_resources import stage_slots
    with stage_slots(1, 768*1024**2):
        return _verify_pair_block(task)


def _verify_pair_block(task: dict):
    """Geometric verification of a block of candidate pairs.

    Reuses `_match_once` from the single-paper module UNCHANGED -- it takes
    `(pts, des)` tuples and knows nothing about which document a panel came
    from, which is exactly why the cross-paper mode does not need its own
    matcher. Grain is deliberately NOT computed here: it needs the decoded
    PNGs, and loading two images per candidate pair would dominate the sweep.
    Survivors are re-examined with pixels in a second, much smaller pass.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from .image_analysis import _make_detector, _match_once

    engine = _make_detector()
    if engine is None:
        raise RuntimeError('Keypoint engine unavailable; comparisons incomplete')
    _name, _det, norm, cv2 = engine
    cv2.setNumThreads(1)

    out, incomplete = [], []
    for a, b in task["pairs"]:
        from .prepared_images import eligibility
        ea, eb = eligibility(a, 'cross_paper'), eligibility(b, 'cross_paper')
        from .text_regions import TextExclusionIncomplete
        try:
            ea.require(); eb.require()
        except TextExclusionIncomplete as exc:
            if not task.get('return_status'):
                raise
            incomplete.append(dict(a=a['uid'], b=b['uid'], reason=str(exc)))
            continue
        ka, da = _features_for(a["paper"], task["paths"][a["paper"]])
        kb, db = _features_for(b["paper"], task["paths"][b["paper"]])
        fa = (ka[a["offset"]:a["offset"] + a["count"]],
              da[a["offset"]:a["offset"] + a["count"]].astype(np.float32))
        fb = (kb[b["offset"]:b["offset"] + b["count"]],
              db[b["offset"]:b["offset"] + b["count"]].astype(np.float32))
        dims_a = (a["width"] or 1, a["height"] or 1)
        dims_b = (b["width"] or 1, b["height"] or 1)
        stats = _match_once(fa, fb, dims_a, dims_b, norm, cv2)
        flip = False
        if stats is None:
            # A mirrored copy defeats SIFT descriptors outright, so the flip is
            # tried explicitly -- the same reasoning as the single-paper tier.
            if eb.mode == 'enforce' or b.get('has_reflected_features'):
                # Descriptors computed on the mirrored pixels. Every feature
                # cache written since 2026-09-24 carries them in every mode.
                kf, df = _features_for(b['paper'], task['paths'][b['paper']], True)
                off, count = b.get('flip_offset', b['offset']), b.get('flip_count', b['count'])
                fb_flip = (kf[off:off+count], df[off:off+count].astype(np.float32))
            else:
                # An older cache has no reflected descriptors. Mirroring the
                # keypoint POSITIONS while keeping the unmirrored descriptors
                # is the historical rule, and it cannot find a mirrored copy:
                # SIFT is not reflection-invariant, so the descriptors of the
                # copy are not those of the source. MEASURED 2026-10-01 on ten
                # synthetic mirrored panel pairs: reflected descriptors found
                # 10, this rule 0. Kept only as a fallback for old caches.
                fb_flip = (np.column_stack([dims_b[0]-fb[0][:,0],fb[0][:,1]])
                           if len(fb[0]) else fb[0], fb[1])
            stats = _match_once(fa, fb_flip, dims_a, dims_b, norm, cv2)
            flip = stats is not None
        if stats is not None:
            out.append({"a": a["uid"], "b": b["uid"], "flip": flip,
                        "match_stats": stats})
    return dict(matches=out, incomplete=incomplete) if task.get('return_status') else out


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------



def restrict_papers(papers: list[Path], names: Optional[set] = None
                    ) -> tuple[list[Path], set]:
    """Keep the discovered papers whose directory name is in `names`.
    Returns (kept, names_not_found). `None` means no restriction."""
    if names is None:
        return list(papers), set()
    kept = [p for p in papers if p.name in names]
    return kept, set(names) - {p.name for p in kept}


def discover_papers(corpus: Path, max_depth: int = 2,
                    warn=None) -> list[Path]:
    """Every paper directory under `corpus`, one entry PER PAPER.

    A paper is a directory holding at least one PDF. Corpora accumulate
    sub-collections -- this one has `done/`, `opus_run/` and `new batch/` --
    and a sweep that only looks one level down silently omits them, which for
    a CROSS-paper check is not a smaller sweep but a different one: the
    omitted papers are exactly the ones a match might have pointed at.

    ONE PAPER MAY SIT AT SEVERAL PATHS, AND IT IS STILL ONE PAPER. Deduping
    by resolved path -- which is what this did -- makes `10.1002--ddr.21528`
    and `done/10.1002--ddr.21528` two papers, and every panel they share is
    then reported as cross-paper reuse. MEASURED on `cerebrolysin_papers`
    before this fix: of 124 reported matches, 109 (88%) had the same DOI on
    both sides, and of the 15 that did not, two were one preprint/journal pair
    counted twice because it also appears under `new batch/`. The true yield
    was a handful of pairs under an artifact that would have filled a
    reviewer's queue.

    Deduped on the DIRECTORY NAME, which is the DOI slug by corpus
    convention, and only when it looks like one (`10.`-prefixed). A corpus
    whose directories are named some other way keeps every path: dropping a
    genuinely distinct paper to tidy a duplicate is the worse error, and this
    function cannot tell the two cases apart without the DOI.

    The shallowest path wins, so the canonical top-level copy is the one
    reported rather than whichever `done/` mirror sorted first. The collapse
    is REPORTED through `warn`, never silent -- a corpus carrying a mirror is
    a fact the operator should see, and a sweep that quietly halves its own
    denominator is the failure this module exists to catch.
    """
    found, seen = [], set()

    def walk(d: Path, depth: int) -> None:
        if depth > max_depth or d.name.startswith("."):
            return
        if any(d.glob("*.pdf")):
            if d.resolve() not in seen:
                seen.add(d.resolve())
                found.append(d)
            return                      # a paper is a leaf; do not recurse in
        for sub in sorted(x for x in d.iterdir() if x.is_dir()):
            walk(sub, depth + 1)

    for sub in sorted(x for x in corpus.iterdir() if x.is_dir()):
        walk(sub, 1)

    by_slug: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    out: list[Path] = []
    for path in found:
        slug = path.name
        if not slug.startswith("10."):
            out.append(path)            # not a DOI slug: cannot dedupe safely
            continue
        keep = by_slug.get(slug)
        if keep is None:
            by_slug[slug] = path
            continue
        # Shallower wins; a tie keeps the one already held (sorted order).
        loser, winner = (path, keep)
        if len(path.parts) < len(keep.parts):
            loser, winner = keep, path
            by_slug[slug] = path
        duplicates.setdefault(slug, []).append(loser)
        del winner

    out.extend(by_slug[s] for s in sorted(by_slug))
    if duplicates and warn is not None:
        n_extra = sum(len(v) for v in duplicates.values())
        example = sorted(duplicates)[0]
        warn(f"{len(duplicates)} paper(s) appear at more than one path "
             f"({n_extra} extra copy/copies collapsed); each is swept ONCE. "
             f"e.g. {example} also at "
             f"{', '.join(str(p) for p in duplicates[example][:2])}. "
             "Without this, a paper matches its own mirror and the result "
             "reads as cross-paper reuse.")
    return sorted(out, key=lambda p: (p.name, len(p.parts)))


def _pair_blocks(pairs: list, block: int = 400) -> list:
    return [pairs[i:i + block] for i in range(0, len(pairs), block)]


from .image_resources import managed_run


@managed_run
def sweep(corpus: Path, workers: Optional[int] = None,
          max_descriptors: int = DEFAULT_MAX_DESCRIPTORS,
          max_panels: int = 200, include_reviews: bool = False,
          offline: bool = False, limit: Optional[int] = None,
          adjudicate: bool = True, model: str = "sonnet",
          budget_usd: Optional[float] = None,
          max_pairs: Optional[int] = None, progress=print,
          backend=None, papers: Optional[Iterable[str]] = None,
          furniture_from: Optional[Path] = None) -> dict:
    from ..history_runtime import isolated_corpus_sweep
    return isolated_corpus_sweep(_sweep_impl, corpus, dict(workers=workers, max_descriptors=max_descriptors,
        max_panels=max_panels, include_reviews=include_reviews, offline=offline, limit=limit,
        adjudicate=adjudicate, model=model, budget_usd=budget_usd, max_pairs=max_pairs,
        progress=progress, backend=backend, papers=papers, furniture_from=furniture_from))


def _sweep_impl(corpus: Path, workers: Optional[int] = None,
          max_descriptors: int = DEFAULT_MAX_DESCRIPTORS,
          max_panels: int = 200, include_reviews: bool = False,
          offline: bool = False, limit: Optional[int] = None,
          adjudicate: bool = True, model: str = "sonnet",
          budget_usd: Optional[float] = None,
          max_pairs: Optional[int] = None, progress=print,
          backend=None, papers: Optional[Iterable[str]] = None,
          furniture_from: Optional[Path] = None) -> dict:
    """Find the same picture in two different papers, across a corpus.

    Phases: describe (parallel, cached) -> screen furniture -> pair -> verify
    (parallel) -> grain. Returns the full result; the caller renders it.

    `papers` restricts the sweep to those directory names -- one AUTHOR'S
    set, say, where the pair budget is small enough to be exhaustive and the
    match a lab reusing its own image across papers is exactly the shape
    PubPeer's one-paper-at-a-time readers miss. Names not on disk are
    reported, not silently dropped.
    """
    t_start = time.monotonic()
    from .image_resources import ResourceBudget
    workers = min(workers or ResourceBudget.resolve().cpus, ResourceBudget.resolve().cpus)
    timings: dict[str, float] = {}
    notes: list[str] = []
    # `notes` is built BEFORE discovery so the mirror-collapse warning has
    # somewhere to go. It is the first thing a reader of the report needs:
    # a corpus carrying a `done/` copy of its own papers was reporting 88% of
    # its matches against itself.
    # Capture the NAME restriction before the local `papers` becomes paths.
    names = set(papers) if papers is not None else None
    papers = discover_papers(corpus, warn=lambda m: notes.append(m))
    papers, missing = restrict_papers(papers, names)
    if missing:
        notes.append(f"{len(missing)} requested paper name(s) are not on disk "
                     f"and were not swept: {', '.join(sorted(missing)[:10])}"
                     + (" ..." if len(missing) > 10 else ""))
    if limit:
        papers = papers[:limit]

    # ---- scope -----------------------------------------------------------
    t0 = time.monotonic()
    biblio = fetch_bibliography(corpus, papers, offline=offline)
    if not biblio:
        load_bibliography(corpus, warn=lambda m: notes.append(m))
    excluded_reviews = []
    if not include_reviews:
        keep = []
        for p in papers:
            verdict = classify_article_type(biblio.get(p.name, {}))
            # (bibliography is keyed on the DOI directory name)
            if verdict["is_review"]:
                excluded_reviews.append({"paper": p.name, **verdict})
            else:
                keep.append(p)
        papers = keep
    timings["scope"] = time.monotonic() - t0
    progress(f"  scope: {len(papers)} paper(s) in, "
             f"{len(excluded_reviews)} review(s) excluded "
             f"({timings['scope']:.1f}s)")

    # ---- phase 1: describe ----------------------------------------------
    t0 = time.monotonic()
    status: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(describe_paper, str(p), max_panels, max_descriptors)
                for p in papers]
        with Progress(None, total=len(futs), desc="    describe",
                      every_s=15.0) as bar:
            for f in as_completed(futs):
                try:
                    r = f.result()
                except Exception as exc:  # noqa: BLE001 -- one paper never stops a sweep
                    status["crashed"] = status.get("crashed", 0) + 1
                    notes.append(f"describe crashed: {type(exc).__name__}: {exc}")
                    bar.advance()
                    continue
                status[r["status"]] = status.get(r["status"], 0) + 1
                bar.advance(str(r.get("paper", ""))[:40])
    timings["describe"] = time.monotonic() - t0
    progress(f"  describe: {timings['describe']:.1f}s on {workers} workers "
             f"-> {status}")

    # ---- phase 2: load + furniture screen --------------------------------
    t0 = time.monotonic()
    records, paths, unreadable = load_corpus_panels(papers, corpus)
    if unreadable:
        notes.append(f"{len(unreadable)} paper(s) had an unreadable feature "
                     f"cache and were NOT compared: "
                     + ", ".join(u["paper"] for u in unreadable[:5]))
    furniture = screen_corpus_furniture(records)
    # A SET OF TWO OR THREE PAPERS CANNOT SEE ITS OWN PUBLISHER'S FURNITURE:
    # the CC-BY badge, the Elsevier tree, Hindawi's cover art each sit in two
    # papers of an author set and pass the >= 3-paper rule -- MEASURED on
    # image_discovery_2026-09, where they were most of 69 "reportable"
    # cross-paper matches. The corpus-wide sweep already screened them over
    # 1,105 papers; union that set in, and say how many it added.
    if furniture_from:
        apply_external_furniture(furniture, Path(furniture_from), records, notes)
    kept = [r for r in records
            if r["content_sha256"] not in furniture["sha256"]]
    n_desc = sum(r["count"] for r in kept)
    timings["load"] = time.monotonic() - t0
    crashed = [n for n in notes if n.startswith("describe crashed")]
    if papers and not records:
        # ZERO DESCRIBED IS A FAILURE, NOT A CLEAN CORPUS. Say so where the
        # operator is looking, not only in the report file.
        progress(f"  !! 0 panels described across {len(papers)} paper(s): "
                 f"nothing was compared and nothing is cleared"
                 + (f" ({len(crashed)} describe crash(es), e.g. {crashed[0][:120]})"
                    if crashed else ""))
    elif crashed:
        progress(f"  !! {len(crashed)} paper(s) could not be described "
                 f"(e.g. {crashed[0][:120]})")
    progress(f"  panels: {len(records)} described, "
             f"{len(records) - len(kept)} screened as corpus furniture "
             f"({len(furniture['sha256'])} stream(s)), {len(kept)} compared; "
             f"{n_desc:,} descriptors "
             f"({n_desc * 128 / 1e9:.2f} GB uint8)")

    # ---- phase 3: candidate pairs ----------------------------------------
    t0 = time.monotonic()
    from itertools import combinations
    pairs = [(a, b) for a, b in combinations(kept, 2)
             if a["paper"] != b["paper"]]
    budget = EXHAUSTIVE_MAX_PAIRS if max_pairs is None else max_pairs
    exhaustive = len(pairs) <= budget
    if not exhaustive:
        # A UNIFORM SAMPLE, not the first N. `combinations` walks the panel
        # list in corpus order, so `pairs[:budget]` compared the earliest
        # papers against everything and the last papers against nothing -- a
        # POSITIONAL bias reported as "coverage is partial", which any reader
        # takes for random subsampling. A paper's position in a directory
        # listing is not a reason to screen it less.
        #
        # Seeded, so re-running the same corpus samples the same pairs and the
        # result is reproducible.
        import random as _random
        frac = budget / len(pairs)
        notes.append(
            f"{len(pairs):,} cross-paper pairs exceeds the budget "
            f"({budget:,}); this sweep is SHORTLISTED to a UNIFORM RANDOM "
            f"{frac:.1%} sample (seed 20260818) and its coverage is partial. "
            f"A match absent here may still exist in the {1 - frac:.1%} of "
            f"pairs never compared.")
        _random.Random(20260818).shuffle(pairs)
        pairs = pairs[:budget]
    timings["pairs"] = time.monotonic() - t0
    progress(f"  pairs: {len(pairs):,} cross-paper "
             f"({'exhaustive' if exhaustive else 'SHORTLISTED'})")

    # ---- phase 4: verify --------------------------------------------------
    t0 = time.monotonic()
    hits: list[dict] = []
    unfinished = []
    blocks = _pair_blocks(pairs)
    if blocks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            futs = [ex.submit(verify_pairs, {"pairs": b, "paths": paths, "return_status": True})
                    for b in blocks]
            with Progress(None, total=len(blocks), desc="    verify",
                          every_s=15.0) as bar:
                for f in as_completed(futs):
                    try:
                        value = f.result()
                        hits += value['matches']
                        unfinished += value['incomplete']
                    except Exception as exc:  # noqa: BLE001
                        notes.append(f"verify block failed: {type(exc).__name__}")
                        unfinished.append(dict(reason=f'{type(exc).__name__}: {exc}', scope='comparison_block'))
                    bar.advance(f"{len(hits)} match(es)")
    timings["verify"] = time.monotonic() - t0
    rate = timings["verify"] / max(len(pairs), 1) * 1000
    progress(f"  verify: {timings['verify']:.1f}s ({rate:.2f} ms/pair) "
             f"-> {len(hits)} match(es)")

    by_uid = {r["uid"]: r for r in kept}
    panel_meta = {}
    for paper in papers:
        pj = paper / "panels" / "panels.json"
        if not pj.exists():
            continue
        try:
            harvest = json.loads(pj.read_text())
        except Exception:  # noqa: BLE001
            continue
        for pan in harvest.get("panels", []):
            pls = pan.get("placements") or []
            if pls:
                ip = pan.get("image_path") or ""
                panel_meta[f"{_paper_key(paper, corpus)}:{pan['panel_id']}"] = {
                    "page": pls[0].get("page"),
                    "pt": max(pls[0].get("placed_w_pt") or 0,
                              pls[0].get("placed_h_pt") or 0),
                    # The chart-pair screen reads pixels; without this key it
                    # silently passed everything on its first run.
                    "image_path": ip if (not ip or os.path.isabs(ip))
                    else str(paper / "panels" / os.path.basename(ip)),
                    "figure_labels": sorted({pl.get("figure_label") for pl in pls
                                             if pl.get("figure_label")}),
                }
    for h in hits:
        for side in ("a", "b"):
            rec = by_uid.get(h[side], {})
            h[f"{side}_paper"] = rec.get("paper", "")
            h[f"{side}_image"] = rec.get("image_path", "")
        h["direction"] = _direction(h["a_paper"], h["b_paper"], biblio)

    for h in hits:
        h["a_meta"] = panel_meta.get(h["a"], {})
        h["b_meta"] = panel_meta.get(h["b"], {})
    triaged = triage_matches(hits, panel_meta)
    progress(f"  triage: {len(hits)} verified -> {len(triaged['matches'])} "
             f"reportable ({len(triaged['excluded'])} screened; "
             f"{triaged['n_promiscuous_panels']} panel(s) matched 3+ papers)")

    # ---- phase 5: LLM adjudication of what survived ----------------------
    adjudication = None
    if adjudicate and triaged["matches"]:
        t0 = time.monotonic()
        import asyncio
        try:
            adjudication = asyncio.run(adjudicate_matches(
                triaged["matches"], corpus, biblio, model=model,
                budget_usd=budget_usd, progress=progress, backend=backend))
        except Exception as exc:  # noqa: BLE001 -- fail open
            adjudication = {"error": f"{type(exc).__name__}: {exc}",
                            "stages": [], "n_verdicts": 0, "n_cleared": 0}
            notes.append(f"adjudication did not run ({type(exc).__name__}); "
                         "every match is reported un-adjudicated")
        timings["adjudicate"] = time.monotonic() - t0

    timings["total"] = time.monotonic() - t_start
    result = {
        "adjudication": adjudication,
        "corpus": str(corpus), "n_papers_swept": len(papers),
        "n_panels_described": len(records), "n_panels_compared": len(kept),
        "n_descriptors": n_desc, "n_pairs": len(pairs),
        "exhaustive": exhaustive,
        "status": "incomplete" if (unfinished or unreadable or not exhaustive
                                    or any(n for state,n in status.items() if state not in ('described','cached')))
                  else "completed",
        "unfinished_comparisons": unfinished,
        "matches": triaged["matches"],
        "excluded_matches": triaged["excluded"],
        "n_matches_verified": len(hits),
        "corpus_furniture": furniture["report"],
        "excluded_reviews": excluded_reviews,
        "describe_status": status, "timings": timings, "notes": notes,
        "unreadable_caches": unreadable,
        "workers": workers, "max_descriptors": max_descriptors,
    }

    # PERSIST, so a 73-minute verify is paid once. Nothing wrote this before,
    # which is why a finished sweep could not be re-triaged or adjudicated
    # without recomputing 10.9 million pairs: only `describe` is cached, and
    # the verify phase dominates the wall clock. The written file is also what
    # `webapp/lib/store.ts` has always documented itself as reading.
    #
    # Best-effort: a corpus on read-only media should still get its report.
    try:
        out = corpus / CACHE_DIRNAME / "sweep_result.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, default=str))
        progress(f"  wrote {out}")
    except Exception as exc:  # noqa: BLE001
        notes.append(f"could not persist sweep result: {type(exc).__name__}")

    return result


def _direction(paper_a: str, paper_b: str, biblio: dict) -> dict:
    """Which paper is later -- and an explicit refusal when it cannot be said.

    The later paper is the one that would have to explain the reuse, so this
    decides whose directory gets the report. A missing or equal year is
    `undetermined`, never a guess: naming the wrong paper as the copier is
    exactly the error this toolkit exists to avoid making about people.
    """
    ya = (biblio.get(paper_a) or {}).get("year")
    yb = (biblio.get(paper_b) or {}).get("year")
    if not ya or not yb or ya == yb:
        return {"later": None, "year_a": ya, "year_b": yb,
                "basis": "undetermined -- "
                         + ("equal publication years" if ya and yb
                            else "a publication year is missing")}
    later = paper_a if ya > yb else paper_b
    return {"later": later, "year_a": ya, "year_b": yb,
            "basis": f"{paper_a} {ya} vs {paper_b} {yb}"}


# ---------------------------------------------------------------------------
# Post-verification triage: what a cross-paper match still has to survive
# ---------------------------------------------------------------------------

#: A panel matching into this many DISTINCT other papers is a template, not a
#: reused result. This catches what the sha screen cannot: the SAME logo
#: re-encoded per publisher, so the bytes differ and only the pixels agree.
#: Measured on the cerebrolysin sweep: 17 panels reached 3+ papers (several
#: reached 10) and every one inspected was journal furniture; the screen took
#: 93 raw matches to 23.
PROMISCUOUS_MIN_PAPERS = 3

#: Page-one branding. A match where BOTH placements sit on page 1 at unit
#: scale is a masthead, cover thumbnail or society mark. Size does NOT settle
#: this -- the Spine wordmark is 348 pt wide, wider than many real figures --
#: which is why the rule keys on position and scale instead.
_UNIT_SCALE_TOL = 0.02

#: Page-one marks this small are branding whatever the recovered scale says.
_BRANDING_MAX_PT = 150.0


#: A page-furniture mesh: this many DISTINCT panels on each side, all matching
#: at identity transform, is a template stamped on every page rather than a
#: reused figure.
#:
#: Measured on the Masliah sweep, where it was 177 of 182 reportable matches --
#: two 2009 Journal of NeuroVirology papers whose per-page banner (442x143 px
#: placed at 106x34 pt, entropy 2.6 bits against ~7.5 for a micrograph, one per
#: page on pages 2..14, the same xref numbers in both PDFs) produced a 13x13
#: mesh. Every existing screen missed it for a defensible reason: the
#: corpus-furniture screen needs the stream in 3+ PAPERS and only two papers
#: from that journal are in the corpus; the promiscuous screen needs a panel to
#: reach 3+ papers and each banner reaches exactly one; and the branding screen
#: requires both placements on page 1. 24 journals in this corpus have exactly
#: two papers, so the hole is structural rather than a one-off.
_TEMPLATE_MIN_PANELS = 3

#: Identity transform, within measurement noise. The mesh test requires it
#: because a template is embedded at the same size on every page, while a
#: figure genuinely re-used across two papers is nearly always rescaled.
_TEMPLATE_ROT_TOL = 1.0
_TEMPLATE_SCALE_TOL = 0.02


#: Paper-white share above which a panel is a rendered chart -- the same
#: floor as `copy_move._RENDERED_PAPER_FRAC`, imported so the two agree.
from .copy_move import _RENDERED_PAPER_FRAC as _CHART_WHITE, _PAPER_WHITE as _CHART_WHITE_LEVEL


def _paper_white_frac(image_path) -> Optional[float]:
    """Share of a panel PNG at or above paper white; None when unreadable."""
    if not image_path:
        return None
    try:
        import fitz
        from .panels import _gray_from_pixmap
        gray = _gray_from_pixmap(fitz.Pixmap(str(image_path)))
        return float((gray >= _CHART_WHITE_LEVEL).mean())
    except Exception:  # noqa: BLE001 -- unreadable is not a chart
        return None


def _identity_transform(h: dict) -> bool:
    st = h.get("match_stats") or {}
    rot = st.get("rotation_deg")
    scale = st.get("scale")
    if rot is None or scale is None:
        return False
    return abs(rot) <= _TEMPLATE_ROT_TOL and abs(scale - 1.0) <= _TEMPLATE_SCALE_TOL


def _template_meshes(matches: list[dict]) -> set:
    """Paper pairs whose matches form a many-to-many identity-transform mesh.

    Requires BOTH the shape and the transform, which is what keeps it from
    touching a real finding: a paper re-using one figure produces one match, or
    a handful at a real scale change. It cannot produce N panels each matching
    M panels at exactly 1.00x. No entropy threshold is involved, so a
    legitimately low-entropy figure -- a schematic, a simple plot -- re-used
    once is untouched.
    """
    groups: dict = {}
    for h in matches:
        key = tuple(sorted((h["a_paper"], h["b_paper"])))
        groups.setdefault(key, []).append(h)
    mesh = set()
    for key, group in groups.items():
        a_side = {h["a"] for h in group}
        b_side = {h["b"] for h in group}
        if (len(a_side) >= _TEMPLATE_MIN_PANELS
                and len(b_side) >= _TEMPLATE_MIN_PANELS
                and all(_identity_transform(h) for h in group)):
            mesh.add(key)
    return mesh


def triage_matches(matches: list[dict], panel_meta: dict) -> dict:
    """Split verified matches into reportable ones and named exclusions.

    Every exclusion carries the rule that made it, so the report can be read
    as an argument rather than a number: a cross-paper sweep that silently
    drops 3/4 of its matches is indistinguishable from one that found little.
    """
    reach: dict[str, set] = {}
    for h in matches:
        reach.setdefault(h["a"], set()).add(h["b_paper"])
        reach.setdefault(h["b"], set()).add(h["a_paper"])
    promiscuous = {u for u, ps in reach.items()
                   if len(ps) >= PROMISCUOUS_MIN_PAPERS}
    meshes = _template_meshes(matches)

    kept, excluded = [], []
    for h in matches:
        # THE SAME PAPER FILED TWICE. Corpora accumulate sub-collections, and
        # this one holds the same DOI at the top level and again under
        # `done/`, `new batch/` or `opus_run/`. A figure matching its own copy
        # is a fact about the folder layout, not about the literature -- and
        # it dominated everything else once nested collections were swept
        # (115 of 124 reportable matches).
        if (Path(h["a_paper"]).name == Path(h["b_paper"]).name
                and h["a_paper"] != h["b_paper"]):
            excluded.append({**h, "excluded_by": "same_paper_duplicate_copy",
                             "detail": f"{Path(h['a_paper']).name} is filed in "
                                       "two places in this corpus"})
            continue
        # A PAGE-FURNITURE MESH between exactly two papers, which the
        # corpus-wide screens cannot see -- see `_template_meshes`.
        # UNLABELLED, IDENTICAL, IN TWO PAPERS: a publisher's back-page
        # advert or masthead art -- MEASURED on image_discovery_2026-09, where
        # two Hindawi reviews shared a protein render and a colourised SEM on
        # their last pages at 1.00x, 504 and 478 keypoints, no caption
        # claiming either. Reuse worth reporting is of a FIGURE; a panel no
        # caption claims, identical at 1.00x in two papers, is furniture that
        # promiscuity cannot see when the journal has two papers here.
        la = (panel_meta.get(h["a"]) or {}).get("figure_labels")
        lb = (panel_meta.get(h["b"]) or {}).get("figure_labels")
        if la == [] and lb == [] and _identity_transform(h):
            excluded.append({**h, "excluded_by": "unlabelled_identity",
                             "detail": "neither panel is claimed by any figure "
                                       "caption and the transform is identity: "
                                       "page furniture, not a reused figure"})
            continue
        # TWO CHARTS. Two ROC curves, two Kaplan-Meier plots, two bar charts
        # match on their axes and template, not on data -- MEASURED on
        # image_discovery_2026-09 (AUC 0.69 vs 0.73; LAT1 n=79 vs n=13).
        # The same paper-white rule `copy_move.classify_panel_kind` uses,
        # applied to BOTH panels; an unreadable panel is not a chart.
        wa = _paper_white_frac((panel_meta.get(h["a"]) or {}).get("image_path"))
        wb = _paper_white_frac((panel_meta.get(h["b"]) or {}).get("image_path"))
        if wa is not None and wb is not None and wa >= _CHART_WHITE and wb >= _CHART_WHITE:
            excluded.append({**h, "excluded_by": "chart_pair",
                             "detail": f"both panels are {wa:.0%} / {wb:.0%} "
                                       "paper-white: rendered charts sharing a "
                                       "template, not a photograph reused"})
            continue
        pair_key = tuple(sorted((h["a_paper"], h["b_paper"])))
        if pair_key in meshes:
            excluded.append({**h, "excluded_by": "shared_page_template",
                             "detail": "these two papers share a many-to-many "
                                       "mesh of panels at identity transform, "
                                       "which is a per-page template rather "
                                       "than a reused figure"})
            continue
        wide = [u for u in (h["a"], h["b"]) if u in promiscuous]
        if wide:
            excluded.append({**h, "excluded_by": "matches_many_papers",
                             "detail": f"{wide[0]} appears in "
                                       f"{len(reach[wide[0]])} papers"})
            continue
        pa = panel_meta.get(h["a"], {})
        pb = panel_meta.get(h["b"], {})
        scale = (h.get("match_stats") or {}).get("scale") or 0.0
        both_p1 = pa.get("page") == 1 and pb.get("page") == 1
        small = max(pa.get("pt", 0), pb.get("pt", 0)) <= _BRANDING_MAX_PT
        if both_p1 and (abs(scale - 1.0) <= _UNIT_SCALE_TOL or small):
            # Unit scale catches the masthead; the SIZE arm catches the
            # offprint cover thumbnail, which the same publisher embeds at
            # different resolutions in different years -- the Life Sciences
            # cover matched at scale 4.76 purely because one PDF carried a
            # 203x270 copy and the other a 965x1287 one.
            excluded.append({**h, "excluded_by": "page_one_branding",
                             "detail": "both placements on page 1"
                                       + (" at unit scale" if not small
                                          else f", both under "
                                               f"{_BRANDING_MAX_PT:.0f} pt")
                                       + " -- masthead or cover mark"})
            continue
        kept.append(h)
    return {"matches": kept, "excluded": excluded,
            "n_promiscuous_panels": len(promiscuous)}


#: Emitted into every paper a cross-paper match touches. Bumped when a field
#: changes meaning, so a reader can refuse a shape it does not understand
#: rather than silently mis-render one.
CROSS_PAPER_SCHEMA_VERSION = "1.0"


def _panel_index_lookup(paper_dir: Path) -> dict:
    """`panel_id -> {pages, figure_labels, doc_role}` from PANEL_INDEX.

    Read rather than recomputed: `analyze_paper_images` writes this index and
    it is the only place the placement-derived facts survive a sweep.
    Missing or unreadable yields {}, and the caller then emits nulls with a
    reason -- an absent index is a fact about our run, not about the paper.
    """
    from .image_analysis import PANEL_INDEX
    try:
        obj = json.loads((paper_dir / "panels" / PANEL_INDEX)
                         .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {p.get("panel_id"): p for p in obj.get("panels") or []
            if p.get("panel_id")}


def _side_record(uid: str, paper_key: str, corpus: Path, image_path: str,
                 stats: dict, which: str) -> dict:
    """One side of a cross-paper match, addressed so a client can find it.

    KEYED BY (corpus_root, paper_key), NEVER BY paper_id ALONE. A DOI slug is
    not unique across corpus roots -- 12 of them exist in BOTH
    `cerebrolysin_papers` and `masliah_papers`, including
    `10.1007--s004010051012` -- so a consumer handed only the slug cannot tell
    which copy is meant, and a reviewer's ruling can land on the one they were
    not looking at. `paper_key` is corpus-RELATIVE, which disambiguates
    `10.1x--y` from `done/10.1x--y` inside one root; the root disambiguates
    across roots. Both are required.

    The image path is RELATIVE to that side's own paper directory, because the
    workbench serves media under a containment check and refuses an absolute
    path by design.
    """
    paper_dir = (corpus / paper_key)
    panel_id = uid.split(":")[-1]
    meta = _panel_index_lookup(paper_dir).get(panel_id) or {}
    rel = ""
    if image_path:
        try:
            rel = Path(image_path).resolve().relative_to(
                paper_dir.resolve()).as_posix()
        except (ValueError, OSError):
            rel = ""            # outside the paper dir: unservable, say so
    return {
        "corpus_root": str(corpus),
        "paper_key": paper_key,
        "paper_dir": str(paper_dir),
        "panel_uid": uid,
        "panel_id": panel_id,
        "image_relpath": rel,
        "image_unavailable_reason": (
            "" if rel else
            ("no panel PNG was written for this panel" if not image_path else
             "the panel PNG lies outside its paper directory and cannot be "
             "served under the containment check")),
        # Mirrors PANEL_INDEX. Absent index -> nulls plus a reason, never a
        # confident empty: "we did not record it" and "the paper has none"
        # are different facts.
        "pages": meta.get("pages"),
        "figure_labels": meta.get("figure_labels"),
        "doc_role": meta.get("doc_role"),
        "location_unknown_reason": (
            "" if meta else
            "no panel_index.json for this paper, so page, figure and document "
            "role were not recorded by the run that found this match"),
        "inlier_box": stats.get(f"inlier_box_{which}"),
        "panel_px": stats.get(f"panel_px_{which}"),
    }


def write_cross_paper_matches(result: dict, corpus: Path) -> dict:
    """One JSON per involved paper, for the review workbench to render.

    The markdown report is for a human reading a corpus; this is for the
    studio rendering ONE paper's findings. `webapp_index` reads it and the
    reviewer sees a cross-paper duplication beside the within-paper ones,
    which is the whole point: a panel shared with a DIFFERENT paper never
    reached the reviewer at all before, because prose is not a surface a UI
    can draw boxes from.

    Deliberately mirrors `review_manifest.json`: same seam, same reasons.
    `render_review_media` writes that file, the workbench only reads it, and
    neither side has had to know the other's internals since.
    """
    from ..history_runtime import capture_cross
    capture_cross(corpus, "Before cross-paper update")
    out: dict[str, Path] = {}
    matches = result.get("matches") or []
    # `sweep()` has never set a top-level "adjudicated" key -- its result
    # carries "adjudication" -- so every real file was stamped
    # `adjudicated: false` with the misleading "--no-adjudicate" absent
    # reason even when the paid pass ran. The fallback reads the key the
    # sweep actually writes; the tests used to inject "adjudicated"
    # themselves, which is how this passed for a whole release.
    adjudicated = bool(result.get("adjudicated")
                       or result.get("adjudication"))
    by_paper: dict[str, list] = {}
    for h in matches:
        for side in ("a", "b"):
            by_paper.setdefault(h.get(f"{side}_paper", ""), []).append(
                (h, side))

    for paper_key, entries in by_paper.items():
        if not paper_key:
            continue
        paper_dir = corpus / paper_key
        review = paper_dir / "panels" / "review"
        rows = []
        for h, side in entries:
            other = "b" if side == "a" else "a"
            stats = h.get("match_stats") or {}
            adj = h.get("adjudication")
            rows.append({
                "kind": "cross_paper_image_reuse",
                "reuse_evidence": h.get("reuse_evidence", True),
                "direction": h.get("direction"),
                "this_side": _side_record(
                    h[side], paper_key, corpus,
                    h.get(f"{side}_image", ""), stats, side),
                "other_side": _side_record(
                    h[other], h.get(f"{other}_paper", ""), corpus,
                    h.get(f"{other}_image", ""), stats, other),
                "measurements": stats,
                "adjudication": adj,
                # Per-model records where an escalation ladder judged the
                # match (readjudicate_cross_matches); absent otherwise.
                **({"adjudications": h["adjudications"]}
                   if h.get("adjudications") else {}),
                # "not adjudicated" and "the adjudicator found it benign" must
                # never render the same. The reason is NAMED when there is no
                # verdict, on the same rule the within-paper manifest applies
                # to its refusal states.
                "adjudication_absent_reason": (
                    "" if adj else
                    ("this match was not shown to the adjudicator"
                     if adjudicated else
                     "the sweep ran with --no-adjudicate, so no innocuous "
                     "explanation was sought for any match")),
            })
        try:
            review.mkdir(parents=True, exist_ok=True)
            path = review / "cross_paper_matches.json"
            path.write_text(json.dumps({
                "schema_version": CROSS_PAPER_SCHEMA_VERSION,
                "corpus_root": str(corpus),
                "paper_key": paper_key,
                "paper_dir": str(paper_dir),
                "generated_by": "image_corpus.write_cross_paper_matches",
                "adjudicated": adjudicated,
                "n_matches": len(rows),
                "matches": rows,
            }, indent=1), encoding="utf-8")
            out[paper_key] = path
        except OSError:
            continue            # one unwritable paper never stops the rest
    capture_cross(corpus, "Cross-paper analysis")
    return out


def write_reports(result: dict, corpus: Path) -> dict:
    """Corpus report, plus a report in the LATER paper's own directory."""
    out = {"corpus_report": corpus / "image_corpus_report.md"}
    m = result["matches"]
    lines = [
        "# Cross-paper image reuse", "",
        f"Corpus: `{result['corpus']}`  ",
        f"Papers swept: {result['n_papers_swept']} "
        f"({len(result['excluded_reviews'])} review(s) excluded)  ",
        f"Panels compared: {result['n_panels_compared']} of "
        f"{result['n_panels_described']} described  ",
        f"Pairs verified: {result['n_pairs']:,} "
        f"({'exhaustive' if result['exhaustive'] else 'SHORTLISTED -- partial coverage'})  ",
        f"Wall clock: {result['timings']['total']:.0f}s on "
        f"{result['workers']} workers", "",
        "Every match below is a QUARANTINED signal: a measurement about "
        "pixels, not a conclusion about conduct. Reuse between a preprint and "
        "its own journal version, and between a paper and its own corrigendum, "
        "is expected and legitimate.", "",
        f"## Matches ({len(m)})", "",
    ]
    n_cleared = sum(1 for h in m if h.get("reuse_evidence") is False)
    if n_cleared:
        lines += [f"{n_cleared} of these carry an innocuous explanation an "
                  f"adjudicator accepted, and {len(m) - n_cleared} do not. "
                  "Both are listed; the verdict is stated on each.", ""]
    for h in sorted(m, key=lambda x: -((x["match_stats"] or {}).get("n_inliers") or 0)):
        s = h["match_stats"] or {}
        d = h.get("direction", {})
        lines += [
            f"### {h['a_paper']}  ~  {h['b_paper']}", "",
            f"- panels: `{h['a']}` / `{h['b']}`",
            f"- transform: rotation {s.get('rotation_deg', 0):.1f} deg, "
            f"scale {s.get('scale', 0):.2f}, "
            f"{s.get('n_inliers', 0)} geometrically consistent keypoints"
            + (", mirrored" if h.get("flip") else ""),
            f"- later paper: {d.get('later') or 'undetermined'} ({d.get('basis','')})",
        ]
        adj = h.get("adjudication") or {}
        if adj:
            lines += [
                f"- **adjudicated `{adj.get('verdict','')}`**"
                + (f" ({adj.get('category')})" if adj.get("category")
                   and adj["category"] != "none" else ""),
                f"  - {adj.get('explanation','')}",
            ]
            if adj.get("evidence_quote"):
                lines.append(
                    "  - quote"
                    + (f" (found in {adj['quote_found_in']})"
                       if adj.get("quote_found_in") else "")
                    + f": \"{adj['evidence_quote'][:220]}\"")
            if adj.get("demoted_because"):
                lines.append(f"  - demoted: {adj['demoted_because']}")
        else:
            lines.append("- not adjudicated")
        lines.append("")
    if result.get("excluded_matches"):
        lines += [f"## Excluded ({len(result['excluded_matches'])})", "",
                  "Matches removed by a named screen, listed so the screens "
                  "can be argued with:", ""]
        by_rule: dict[str, int] = {}
        for e in result["excluded_matches"]:
            by_rule[e["excluded_by"]] = by_rule.get(e["excluded_by"], 0) + 1
        for rule, n in sorted(by_rule.items(), key=lambda kv: -kv[1]):
            lines.append(f"- `{rule}`: {n}")
        lines.append("")
    if result.get("corpus_furniture"):
        lines += [f"## Publisher furniture screened corpus-wide "
                  f"({len(result['corpus_furniture'])} streams)", "",
                  "Images present in 3+ papers, excluded before matching:", ""]
        for row in result["corpus_furniture"][:15]:
            lines.append(f"- `{row['sha256'][:12]}` in {row['n_papers']} papers")
        lines.append("")
    out["corpus_report"].write_text("\n".join(lines))

    # The later paper is the one that would have to explain the reuse.
    per_paper: dict[str, list] = {}
    for h in m:
        later = (h.get("direction") or {}).get("later")
        for target in ([later] if later else [h["a_paper"], h["b_paper"]]):
            per_paper.setdefault(target, []).append(h)
    for paper, hs in per_paper.items():
        d = corpus / paper
        if not d.is_dir():
            continue
        body = ["# Cross-paper image reuse involving this paper", "",
                "QUARANTINED signal from a corpus-wide sweep. Reuse between a "
                "preprint and its own journal version is expected; this file "
                "records what was measured, not a conclusion.", ""]
        for h in hs:
            other = h["b_paper"] if h["a_paper"] == paper else h["a_paper"]
            s = h["match_stats"] or {}
            body += [f"- shares an image with **{other}** "
                     f"(rotation {s.get('rotation_deg', 0):.1f} deg, "
                     f"scale {s.get('scale', 0):.2f}, "
                     f"{s.get('n_inliers', 0)} keypoints)"]
        (d / "cross_paper_image_reuse.md").write_text("\n".join(body) + "\n")
        out[paper] = d / "cross_paper_image_reuse.md"
    return out


# ---------------------------------------------------------------------------
# LLM adjudication of cross-paper matches
# ---------------------------------------------------------------------------

#: The only verdict that releases a match from the report. Mirrors
#: `agent._ADJUDICATION_CLEARS`: the escalation direction is not guarded
#: against in prose, it is simply not implemented -- nothing below reads a
#: severity, adds a match, or lifts the quarantine.
_CLEARS = frozenset({"explained"})

#: Text budgets. Whole texts are not an option: one paper in this corpus is a
#: 645 KB thesis. What actually decides these questions is the caption on the
#: matched page, the Methods, and the title -- so those are windowed and the
#: truncation is announced rather than silent.
_METHODS_CHARS = 6000
_ABSTRACT_CHARS = 2500
_CAPTION_CHARS = 1200

_METHODS_RE = re.compile(
    r"^#*\s*(?:\d+\.?\s*)?(materials?\s+and\s+methods?|methods?|"
    r"experimental\s+procedures?)\s*$", re.IGNORECASE | re.MULTILINE)
_NEXT_SECTION_RE = re.compile(
    r"^#*\s*(?:\d+\.?\s*)?(results?|discussion|conclusions?|references?)\s*$",
    re.IGNORECASE | re.MULTILINE)


def _methods_window(text: str) -> tuple[str, str]:
    """(Methods extract, note). Falls back to the head of the paper."""
    if not text:
        return "", "no text could be read for this paper"
    m = _METHODS_RE.search(text)
    if not m:
        return text[:_METHODS_CHARS], (
            "Methods heading not found; showing the opening of the paper")
    tail = text[m.end():]
    nxt = _NEXT_SECTION_RE.search(tail)
    body = tail[:nxt.start()] if nxt else tail
    note = ("" if len(body) <= _METHODS_CHARS
            else f"Methods truncated at {_METHODS_CHARS} characters")
    return body[:_METHODS_CHARS], note


def _captions_on_pages(paper_dir: Path, pages: set) -> str:
    """Caption blocks on the pages the matched panels sit on.

    Reuses `extraction.figures.find_captions_in_blocks`, which reads a PDF
    page's caption text directly -- far better evidence than the whole paper,
    because what a figure CLAIMS is what decides whether sharing it is
    innocuous.
    """
    if not pages:
        return ""
    try:
        import fitz
        from ..extraction.figures import find_captions_in_blocks
        from .image_track import _find_pdfs
        main_pdf = _find_pdfs(paper_dir)[0]   # (main, si, identified); see describe_paper
        if main_pdf is None:
            return ""
        out = []
        with fitz.open(main_pdf) as doc:
            for pno in sorted(p for p in pages if isinstance(p, int)):
                if 1 <= pno <= doc.page_count:
                    for label, text, _rect in find_captions_in_blocks(
                            doc[pno - 1]):
                        out.append(f"p{pno} {label}: {text}"[:_CAPTION_CHARS])
        return "\n".join(out)
    except Exception as exc:  # noqa: BLE001
        return f"(captions could not be read: {type(exc).__name__})"


def _paper_evidence(corpus: Path, paper: str, pages: set,
                    biblio: dict, labels: set | None = None) -> dict:
    """Everything the adjudicator gets about ONE of the two papers.

    Captions come from the figure LABELS of the matched panels when we have
    them, not from the pages: a PMC-render panel has `page: None`, so the
    page-keyed reader returned nothing for exactly the papers with no PDF.
    """
    d = corpus / paper
    rec = biblio.get(Path(paper).name, {}) or {}
    try:
        from ..extraction.jats import paper_text as _paper_text
        text = _paper_text(d)
    except Exception:  # noqa: BLE001
        text = ""
    captions = ""
    ctx = None
    if labels:
        try:
            from .figure_context import build_figure_context, figure_key
            wanted = {k for k in (figure_key(x) for x in labels) if k}
            ctx = build_figure_context(d, wanted)
            captions = "\n".join(
                f"{key}: {rec_.caption}" for key, rec_ in sorted(ctx.captions.items()))
        except Exception as exc:  # noqa: BLE001 -- named, then the page reader
            captions = f"(captions by figure label unavailable: {type(exc).__name__})"
    if not captions.strip() or captions.startswith("(captions by figure label"):
        page_caps = _captions_on_pages(d, pages)
        captions = (captions + "\n" + page_caps).strip() if captions else page_caps
    if ctx is not None and ctx.methods is not None:
        methods, note = ctx.methods.text, ctx.methods.note
    else:
        methods, note = _methods_window(text)
    findings = sorted(d.glob("forensic_review*/findings.json"))
    abstract = ""
    if (d / "abstract.md").exists():
        abstract = (d / "abstract.md").read_text(
            errors="replace")[:_ABSTRACT_CHARS]
    return {
        "paper": paper,
        "title": rec.get("title", ""),
        "journal": rec.get("container_title", ""),
        "year": rec.get("year"),
        "authors": rec.get("authors", [])[:12],
        "doi": rec.get("doi", ""),
        "abstract": abstract,
        "methods": methods,
        "methods_note": note,
        "captions": captions,
        "findings_json": str(findings[0]) if findings else "",
        "text_for_quote_check": text,
    }


def _title_similarity(a: str, b: str) -> float:
    """Jaccard over lowercased word sets -- enough to spot a preprint pair.

    Computed in code and TOLD to the model rather than asked of it: whether
    two titles are the same is decidable without a language model, and a
    preprint and its journal version are the single most common innocuous
    explanation in a topic corpus.
    """
    wa = {w for w in re.findall(r"[a-z0-9]+", (a or "").lower()) if len(w) > 3}
    wb = {w for w in re.findall(r"[a-z0-9]+", (b or "").lower()) if len(w) > 3}
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def build_evidence_bundle(pair: tuple, matches: list[dict], corpus: Path,
                          biblio: dict) -> dict:
    """The prompt-ready evidence for one PAPER PAIR and all its matches."""
    a_paper, b_paper = pair
    pages = {"a": set(), "b": set()}
    labels = {"a": set(), "b": set()}
    for h in matches:
        for side in ("a", "b"):
            meta = h.get(f"{side}_meta") or {}
            pg = meta.get("page")
            if pg:
                pages[side].add(pg)
            for lab in (meta.get("figure_labels") or []):
                if lab:
                    labels[side].add(str(lab))
            if meta.get("figure_label"):
                labels[side].add(str(meta["figure_label"]))
    ev_a = _paper_evidence(corpus, a_paper, pages["a"], biblio, labels["a"])
    ev_b = _paper_evidence(corpus, b_paper, pages["b"], biblio, labels["b"])
    return {
        "a": ev_a, "b": ev_b,
        "title_similarity": round(
            _title_similarity(ev_a["title"], ev_b["title"]), 2),
        "same_filename": Path(a_paper).name == Path(b_paper).name,
        "matches": matches,
    }


def build_adjudication_prompt(bundle: dict) -> str:
    """The user prompt. Every path named here is one the model can `Read`."""
    a, b = bundle["a"], bundle["b"]
    L = ["Two papers in one corpus share one or more images. For each match "
         "below, decide whether an innocuous explanation accounts for it.", ""]
    for key, ev in (("PAPER A", a), ("PAPER B", b)):
        L += [f"## {key}: {ev['paper']}",
              f"- title: {ev['title'] or '(not resolved)'}",
              f"- journal: {ev['journal'] or '(not resolved)'}   "
              f"year: {ev['year'] or '(not resolved)'}",
              f"- doi: {ev['doi']}",
              f"- authors: {', '.join(ev['authors']) or '(not resolved)'}",
              "- findings.json: "
              + (ev["findings_json"] or
                 "NONE -- this paper has not been through a forensic review, "
                 "which says nothing about it"),
              ""]
        if ev["abstract"]:
            L += ["Abstract:", ev["abstract"], ""]
        if ev["captions"]:
            L += ["Captions on the matched pages:", ev["captions"], ""]
        L += [f"Methods ({ev['methods_note'] or 'complete'}):",
              ev["methods"] or "(none available)", ""]
    L += [f"Title similarity (computed, Jaccard over content words): "
          f"{bundle['title_similarity']:.2f}"
          + ("  -- these two directories are the SAME paper filed twice"
             if bundle["same_filename"] else ""), "",
          f"## The {len(bundle['matches'])} match(es)", ""]
    for i, h in enumerate(bundle["matches"], 1):
        s = h.get("match_stats") or {}
        ma = h.get("a_meta") or {}
        mb = h.get("b_meta") or {}
        L += [f"### match_index {i}",
              f"- panel A: `{h['a']}` (page {ma.get('page')}, "
              f"{ma.get('pt', 0):.0f} pt on the page)",
              f"- panel B: `{h['b']}` (page {mb.get('page')}, "
              f"{mb.get('pt', 0):.0f} pt on the page)",
              f"- transform: rotation {s.get('rotation_deg', 0):.1f} deg, "
              f"scale {s.get('scale', 0):.2f}, "
              f"{s.get('n_inliers', 0)} consistent keypoints"
              + (", mirrored" if h.get("flip") else ""),
              f"- images to Read: {h.get('a_image', '')}",
              f"                  {h.get('b_image', '')}"]
        if h.get("exhibit"):
            L.append(f"- boxed side-by-side exhibit (open this FIRST): "
                     f"{h['exhibit']}")
        elif h.get("exhibit_note"):
            L.append(f"- {h['exhibit_note']}; judge from the two panels")
        L.append("")
    return "\n".join(L)


def apply_cross_paper_adjudication(matches: list[dict], verdicts: list,
                                   haystacks: dict, *,
                                   paper_dirs=None) -> list[dict]:
    """Apply verdicts to matches. DOWNGRADE ONLY.

    Nothing here reads a severity, adds a match, or lifts the quarantine: a
    verdict can set `reuse_evidence` False and attach an explanation, and that
    is the whole of its power. The escalation direction is not guarded against
    in prose -- it is simply not implemented.

    Two demotions, both inherited from the single-paper pass because both
    failure modes are the same here: an explanation resting on a quote found
    in NEITHER paper becomes `insufficient_evidence` (a fabricated supporting
    sentence is worse than none, because it reads as sourced), and a match
    cleared with no image opened becomes `insufficient_evidence` (a match
    adjudicated unseen is not adjudicated).
    """
    applied = []
    for v in verdicts or []:
        if not isinstance(v, dict):
            continue
        idx = v.get("match_index")
        if not isinstance(idx, int) or not (1 <= idx <= len(matches)):
            continue                      # the model cannot invent a match
        h = matches[idx - 1]
        quote = str(v.get("evidence_quote") or "")
        record = {
            "verdict": str(v.get("verdict", "")),
            "category": v.get("category", "none"),
            "explanation": str(v.get("explanation") or ""),
            "evidence_quote": quote,
            "quoted_from": v.get("quoted_from", ""),
            "images_read": list(v.get("images_read") or []),
        }
        if quote.strip() and haystacks:
            # TWO haystacks, unlike the single-paper pass: a cross-paper
            # explanation may legitimately quote either document, so the
            # quote is checked against both and the paper it was actually
            # found in is recorded -- a quote verified against the wrong
            # document would be a sourcing error that reads as sourced.
            found = None
            try:
                from .. import quotes as _q
                for paper, hay in haystacks.items():
                    if not hay:
                        continue
                    got = _q.classify(quote, hay)
                    if got.get("quote_verified") in ("verbatim", "elided"):
                        found = (paper, got)
                        break
                if found:
                    record.update(found[1])
                    record["quote_found_in"] = found[0]
                else:
                    record["quote_verified"] = "unverified"
                    record["verdict"] = "insufficient_evidence"
                    record["demoted_because"] = (
                        "the supporting quote could not be located in either "
                        "paper; an explanation that cites a sentence neither "
                        "paper contains is not an explanation")
            except Exception as exc:  # noqa: BLE001
                record["quote_check_failed"] = (
                    f"{type(exc).__name__}: the supporting quote could not be "
                    "checked, so it is reported unverified")
        if paper_dirs:
            from .exhibit_paths import resolve_images_read
            verified, unresolved = resolve_images_read(record["images_read"],
                                                       list(paper_dirs))
            record["images_verified"] = verified
            if unresolved:
                record["images_unresolved"] = unresolved
            opened = bool(verified)
        else:
            opened = bool(record["images_read"])
        if record["verdict"] in _CLEARS and not opened:
            record["verdict"] = "insufficient_evidence"
            record["demoted_because"] = (
                "cleared without opening either image; a match adjudicated "
                "unseen is not adjudicated"
                if not record["images_read"] else
                "cleared citing images that do not exist on disk; a match "
                "adjudicated against a path nobody can open is not adjudicated")
        h["adjudication"] = record
        if record["verdict"] in _CLEARS:
            h["reuse_evidence"] = False
        applied.append(record)
    return applied



def write_exhibit(match: dict, out_dir: Path) -> str:
    """A labelled side-by-side PNG of one cross-paper match.

    The prompt tells the adjudicator to open this FIRST, so it has to exist:
    an instruction naming a file nothing produces is an instruction the model
    silently cannot follow. Deliberately PIL-only and transform-free -- it
    shows the two panels as printed, side by side, and lets the model judge
    them. Warping one onto the other here would be arguing the case in the
    exhibit rather than presenting it.
    """
    try:
        from PIL import Image, ImageDraw
    except Exception as exc:  # noqa: BLE001
        # Recorded, not swallowed: the prompt tells the adjudicator to open
        # the exhibit FIRST, so an exhibit that silently failed to render
        # would have it hunting for a file that was never written.
        match["exhibit_note"] = f"no exhibit: PIL unavailable ({exc})"
        return ""
    a_path, b_path = match.get("a_image", ""), match.get("b_image", "")
    if not (a_path and b_path and Path(a_path).exists()
            and Path(b_path).exists()):
        match["exhibit_note"] = ("no exhibit: one or both panel PNGs are "
                                 "missing from the harvest")
        return ""
    try:
        ims = [Image.open(x).convert("RGB") for x in (a_path, b_path)]
        h = max(i.height for i in ims)
        h = min(h, 900)
        scaled = [i.resize((max(1, round(i.width * h / i.height)), h))
                  for i in ims]
        band = 34
        w = sum(i.width for i in scaled) + 24
        canvas = Image.new("RGB", (w, h + band), (250, 250, 250))
        d = ImageDraw.Draw(canvas)
        x = 8
        for im, label in zip(scaled, (match["a"], match["b"])):
            canvas.paste(im, (x, band))
            d.rectangle([x - 1, band - 1, x + im.width, band + im.height],
                        outline=(120, 120, 120))
            d.text((x, 10), label[:70], fill=(40, 40, 40))
            x += im.width + 16
        out_dir.mkdir(parents=True, exist_ok=True)
        safe = (match["a"] + "__" + match["b"]).replace("/", "_").replace(
            ":", "-")[:110]
        out = out_dir / f"{safe}.png"
        canvas.save(out)
        return str(out)
    except Exception as exc:  # noqa: BLE001
        match["exhibit_note"] = (
            f"no exhibit: {type(exc).__name__} while rendering")
        return ""


async def adjudicate_matches(matches: list[dict], corpus: Path, biblio: dict,
                             model: str = "sonnet", effort: str = "high",
                             budget_usd: Optional[float] = None,
                             timeout: Optional[int] = 900,
                             verbose: bool = False, progress=print,
                             backend=None) -> dict:
    """One adjudication call per PAPER PAIR, not per match.

    Grouping is the point: "one panel of A matches five panels of B, all at
    0.58x" is a single fact (a shared template) and five separate verdicts
    would miss it. On the cerebrolysin corpus 12 matches collapse to 7 pairs,
    so a whole-corpus adjudication is ~7 calls.

    FAILS OPEN. A crashed, timed-out or unparseable call leaves every match
    un-adjudicated and still reported. A triage pass that silently dropped
    matches whenever the model was unavailable would be the worst possible
    failure direction: it would make the sweep look clean precisely when it
    had learned nothing.
    """
    from ..runtime import _build_claude_cmd, _extract_json, _run_stage
    from ..prompts import (cross_paper_adjudication_schema,
                          cross_paper_adjudication_system_prompt)

    pairs: dict[tuple, list] = {}
    for h in matches:
        pairs.setdefault((h["a_paper"], h["b_paper"]), []).append(h)
    stages, n_verdicts, n_cleared = [], 0, 0
    progress(f"  adjudicating {len(matches)} match(es) in {len(pairs)} "
             f"paper pair(s) with {model}")

    exhibit_dir = corpus / CACHE_DIRNAME / "exhibits"
    for pair, group in pairs.items():
        for h in group:
            if not h.get("exhibit"):
                h["exhibit"] = write_exhibit(h, exhibit_dir)
        bundle = build_evidence_bundle(pair, group, corpus, biblio)
        prompt = build_adjudication_prompt(bundle)
        cmd = _build_claude_cmd(
            system_prompt=cross_paper_adjudication_system_prompt(),
            # `Read` and nothing else: this pass may look at images and quote
            # sentences, and has no route to compute its way to an accusation.
            allowed_tools=["Read"],
            model=model, effort=effort,
            json_schema=cross_paper_adjudication_schema(),
            budget_usd=budget_usd,
            backend=backend,
        )
        try:
            stage = await _run_stage(cmd, prompt, verbose=verbose,
                                     timeout=timeout,
                                     stage_label="cross-paper adjudication")
            parsed, _path = _extract_json(stage)
        except Exception as exc:  # noqa: BLE001 -- fail open, never fail worse
            stages.append({"pair": list(pair), "is_error": True,
                           "error_subtype": "adjudication_failed",
                           "detail": f"{type(exc).__name__}: {exc}"})
            continue
        if not parsed:
            stages.append({"pair": list(pair), "is_error": True,
                           "error_subtype": "adjudication_unparseable",
                           "cost_usd": stage.get("cost_usd", 0.0)})
            continue
        haystacks = {}
        from .. import quotes as _q
        for ev in (bundle["a"], bundle["b"]):
            try:
                haystacks[ev["paper"]] = _q.build_haystack(corpus / ev["paper"])
            except Exception:  # noqa: BLE001
                # The fallback has to keep build_haystack's CONTRACT: a dict
                # of NORMALISED texts keyed by source name. `classify`
                # normalises the quote but assumes the haystack already is,
                # so a raw string here silently fails every lookup and would
                # demote every honest quote to insufficient_evidence.
                text = ev.get("text_for_quote_check") or ""
                haystacks[ev["paper"]] = (
                    {"the paper's text": _q.normalise(text)} if text else {})
        applied = apply_cross_paper_adjudication(
            group, parsed.get("verdicts") or [], haystacks,
            paper_dirs=[corpus / bundle["a"]["paper"], corpus / bundle["b"]["paper"]])
        n_verdicts += len(applied)
        n_cleared += sum(1 for r in applied if r["verdict"] in _CLEARS)
        stages.append({
            "pair": list(pair), "is_error": False,
            "cost_usd": stage.get("cost_usd", 0.0),
            "n_verdicts": len(applied),
            "pair_summary": parsed.get("pair_summary", ""),
        })
    cost = sum(s.get("cost_usd") or 0.0 for s in stages)
    progress(f"  adjudication: {n_verdicts} verdict(s), {n_cleared} explained, "
             f"${cost:.2f}")
    return {"stages": stages, "n_verdicts": n_verdicts,
            "n_cleared": n_cleared, "cost_usd": cost, "model": model}


# ---------------------------------------------------------------------------
# Re-adjudicating cross-paper matches already on disk
# ---------------------------------------------------------------------------

def _harvest_meta_for(corpus: Path, paper_key: str, cache: dict) -> dict:
    """panel_id -> {page, pt, image_path, figure_labels} from the paper's own
    harvest, the same fields `sweep()` builds its `panel_meta` from. Read
    fresh here because a per-paper `cross_paper_matches.json` row keeps only
    a subset (no `pt`, and its `figure_labels` come from a different index),
    and the adjudication prompt is better with the harvest's answer."""
    if paper_key in cache:
        return cache[paper_key]
    meta: dict[str, dict] = {}
    pj = corpus / paper_key / "panels" / "panels.json"
    try:
        harvest = json.loads(pj.read_text(encoding="utf-8"))
        for pan in harvest.get("panels", []):
            pls = pan.get("placements") or []
            if not pls or not pan.get("panel_id"):
                continue
            ip = pan.get("image_path") or ""
            meta[pan["panel_id"]] = {
                "page": pls[0].get("page"),
                "pt": max(pls[0].get("placed_w_pt") or 0,
                          pls[0].get("placed_h_pt") or 0),
                "image_path": ip if (not ip or os.path.isabs(ip))
                else str(corpus / paper_key / "panels"
                         / os.path.basename(ip)),
                "figure_labels": sorted({pl.get("figure_label") for pl in pls
                                         if pl.get("figure_label")}),
            }
    except (OSError, ValueError, KeyError, TypeError):
        pass                    # no harvest: the row's own fields carry it
    cache[paper_key] = meta
    return meta


def _side_to_sweep_shape(side: dict, corpus: Path,
                         cache: dict) -> tuple[str, str, str, dict]:
    """(uid, paper_key, abs image path, meta) for one side of a stored row --
    the inverse of `_side_record`, harvest-first with the row as fallback."""
    paper_key = str(side.get("paper_key") or "")
    uid = str(side.get("panel_uid") or "")
    pid = str(side.get("panel_id") or uid.split(":")[-1])
    meta = _harvest_meta_for(corpus, paper_key, cache).get(pid) or {}
    image = meta.get("image_path") or ""
    if (not image or not Path(image).exists()) and side.get("image_relpath"):
        image = str(corpus / paper_key / side["image_relpath"])
    pages = [p for p in (side.get("pages") or []) if p]
    return uid, paper_key, image, {
        "page": meta.get("page") or (pages[0] if pages else None),
        "pt": meta.get("pt") or 0,
        "figure_labels": sorted(set(meta.get("figure_labels") or [])
                                | set(side.get("figure_labels") or [])),
    }


def _sweep_match_from_row(row: dict, corpus: Path, cache: dict) -> dict:
    a = _side_to_sweep_shape(row.get("this_side") or {}, corpus, cache)
    b = _side_to_sweep_shape(row.get("other_side") or {}, corpus, cache)
    stats = dict(row.get("measurements") or {})
    return {
        "a": a[0], "b": b[0], "a_paper": a[1], "b_paper": b[1],
        "a_image": a[2], "b_image": b[2], "a_meta": a[3], "b_meta": b[3],
        "match_stats": stats, "flip": bool(stats.get("flip")),
        "direction": row.get("direction"),
        "reuse_evidence": row.get("reuse_evidence", True),
        "adjudication": row.get("adjudication"),
        "adjudications": dict(row.get("adjudications") or {}),
    }


def collect_cross_matches(corpus: Path) -> dict:
    """Every cross-paper match recorded on this disk, back in the sweep's
    match shape, one entry per pair of panels.

    The per-paper `cross_paper_matches.json` files are the record the
    workbench reads, and each match appears in BOTH papers' files with the
    sides swapped -- the mirror rows are one match, deduplicated here on the
    sorted uid pair (first row read wins the orientation). The persisted
    `sweep_result.json` is NOT the source: on the discovery corpus it holds
    5 of the 79 rows, because the per-paper files came from an earlier,
    larger run."""
    corpus = Path(corpus)
    seen: dict[tuple, dict] = {}
    cache: dict = {}
    n_files = n_rows = 0
    for path in sorted(corpus.glob("*/panels/review/cross_paper_matches.json")):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        n_files += 1
        for row in obj.get("matches") or []:
            if not isinstance(row, dict):
                continue
            ua = str((row.get("this_side") or {}).get("panel_uid") or "")
            ub = str((row.get("other_side") or {}).get("panel_uid") or "")
            if not ua or not ub:
                continue
            n_rows += 1
            key = tuple(sorted((ua, ub)))
            if key not in seen:
                seen[key] = _sweep_match_from_row(row, corpus, cache)
    return {"matches": list(seen.values()), "n_files": n_files,
            "n_rows": n_rows}


#: unexplained beats insufficient_evidence when choosing the dissent to show
#: -- the same order `adjudicate.combine` uses for within-paper groups.
_VERDICT_ORDER = {"unexplained": 0, "insufficient_evidence": 1, "explained": 2}


async def readjudicate_cross_matches(
        corpus: Path, *, screen_model: str = "haiku",
        confirm_model: Optional[str] = "sonnet", effort: str = "high",
        timeout: Optional[int] = 900, budget_usd: Optional[float] = None,
        force: bool = False, progress=print, backend=None) -> dict:
    """Adjudicate the cross-paper matches already on disk -- the path that
    never existed: `adjudicate_matches` was only reachable from a full
    `image-corpus` sweep, so a corpus whose sweep ran without the paid pass
    had NO way to get verdicts onto its 49 review items short of recomputing
    ten million pair comparisons.

    ESCALATION LADDER, Dan's design (2026-09-08): the screen model judges
    every pending pair; the confirm model re-judges only the pairs where the
    screen's answer would clear a match or left it undecided (`explained`,
    `insufficient_evidence`, or an errored call). A screen `unexplained` is
    final without a second call, because adjudication is downgrade-only --
    leaving a match standing is the conservative outcome and needs no
    confirmation. A match is CLEARED only when every model that voted said
    `explained` -- `adjudicate.combine`'s require-all rule, evaluated
    lazily; the shown record is the clearing explanation when cleared, else
    the strongest dissent, with the per-model records kept beside it.

    Writes every involved paper's `cross_paper_matches.json` back through
    `write_cross_paper_matches` (the union of ALL deduplicated rows, judged
    and not, so no row can vanish). Fails open per pair, like everything in
    this pass."""
    corpus = Path(corpus)
    got = collect_cross_matches(corpus)
    matches = got["matches"]
    if force:
        for m in matches:
            m["adjudication"] = None
            m["adjudications"] = {}
            m["reuse_evidence"] = True
    pending = [m for m in matches
               if not m.get("adjudication")
               and m.get("reuse_evidence") is not False]
    backend_name = getattr(backend, "name", backend) or "claude"
    screen_key = f"{backend_name}:{screen_model}"
    confirm_key = f"{backend_name}:{confirm_model}" if confirm_model else None
    summary: dict = {"n_matches": len(matches), "n_files": got["n_files"],
                     "n_rows": got["n_rows"], "n_pending": len(pending),
                     "screen_model": screen_key, "confirm_model": confirm_key,
                     "n_escalated": 0, "n_cleared": 0, "cost_usd": 0.0,
                     "screen": None, "confirm": None}
    if not pending:
        progress("  nothing to adjudicate: every stored match already "
                 "carries a verdict (--force re-judges)")
        return summary

    biblio = load_bibliography(corpus)
    progress(f"  screen pass ({screen_key}) over {len(pending)} match(es)")
    r1 = await adjudicate_matches(pending, corpus, biblio, model=screen_model,
                                  effort=effort, budget_usd=budget_usd,
                                  timeout=timeout, progress=progress,
                                  backend=backend)
    summary["screen"] = r1
    summary["cost_usd"] += r1.get("cost_usd") or 0.0

    escalate = []
    for m in pending:
        rec = m.get("adjudication")
        if rec:
            m.setdefault("adjudications", {})[screen_key] = rec
        if confirm_key and (rec is None
                            or rec.get("verdict") in ("explained",
                                                      "insufficient_evidence")):
            m["adjudication"] = None
            m["reuse_evidence"] = True      # undo any screen-pass downgrade
            escalate.append(m)
        elif rec:
            # Final on the screen's word alone (an `unexplained`, or no
            # confirm model): shown record is a copy, so the per-model
            # record in `adjudications` stays as the model wrote it.
            m["adjudication"] = {**rec, "combined": {
                "rule": "screen_then_confirm", "n_models": 1,
                "n_cleared": 1 if rec.get("verdict") in _CLEARS else 0,
                "models": [screen_key]}}
            if not confirm_key and rec.get("verdict") in _CLEARS:
                m["reuse_evidence"] = False
    summary["n_escalated"] = len(escalate)

    if escalate:
        progress(f"  confirm pass ({confirm_key}) over {len(escalate)} "
                 "escalated match(es)")
        r2 = await adjudicate_matches(escalate, corpus, biblio,
                                      model=confirm_model, effort=effort,
                                      budget_usd=budget_usd, timeout=timeout,
                                      progress=progress, backend=backend)
        summary["confirm"] = r2
        summary["cost_usd"] += r2.get("cost_usd") or 0.0
        for m in escalate:
            rec = m.get("adjudication")
            if rec:
                m.setdefault("adjudications", {})[confirm_key] = rec
            votes = [v for v in (m.get("adjudications") or {}).values()
                     if isinstance(v, dict) and v.get("verdict")]
            if not votes:
                m["adjudication"] = None      # both calls failed: stands, unjudged
                m["reuse_evidence"] = True
                continue
            cleared = [v for v in votes if v.get("verdict") in _CLEARS]
            clear = len(cleared) == len(votes)
            chosen = dict(cleared[0]) if clear else dict(sorted(
                votes, key=lambda v: _VERDICT_ORDER.get(v.get("verdict"), 3))[0])
            chosen.pop("combined", None)
            chosen["combined"] = {
                "rule": "screen_then_confirm", "n_models": len(votes),
                "n_cleared": len(cleared),
                "models": [k for k in (screen_key, confirm_key)
                           if k in (m.get("adjudications") or {})]}
            m["adjudication"] = chosen
            m["reuse_evidence"] = False if clear else True

    summary["n_cleared"] = sum(1 for m in matches
                               if m.get("reuse_evidence") is False)
    written = write_cross_paper_matches(
        {"matches": matches, "adjudicated": True}, corpus)
    summary["files_rewritten"] = len(written)
    progress(f"  {summary['n_cleared']} of {len(matches)} match(es) cleared; "
             f"{summary['files_rewritten']} file(s) rewritten; "
             f"${summary['cost_usd']:.2f}")
    return summary

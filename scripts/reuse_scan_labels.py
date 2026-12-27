#!/usr/bin/env python
"""Step 4: label known-legitimate kinds of repeat on matched pairs. LABELS, not
judgements: a label says a mundane explanation is on record, never that the
pair is fine, and `no_known_link` never says a pair is improper.

Reads the article XML beside the figures (front matter, captions). Writes
labels.jsonl: one row per matched pair (hit or demoted) with every flag and one
primary label by a fixed priority.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reuse_scan_common as C  # noqa: E402

PREPRINT_DOI = ("10.1101/", "10.21203/", "10.20944/", "10.2139/", "10.48550/", "10.31219/", "10.31234/",
                "10.22541/", "10.26434/", "10.12688/", "10.15252/rc.", "10.32388/", "10.2196/preprints")
PREPRINT_JOURNAL = re.compile(r"rxiv|research square|preprints|ssrn|f1000research|wellcome open|gates open|"
                              r"open research europe|hrb open|qeios|authorea|osf", re.I)
CORRECTION_TYPES = {"correction", "retraction", "addendum", "expression-of-concern", "corrected-article",
                    "retracted-article", "partial-retraction", "correction-forward", "retraction-forward",
                    "erratum", "corrigendum"}
BRIEF_TYPES = {"editorial", "in-brief", "news", "article-commentary", "introduction", "meeting-report", "abstract",
               "letter", "reply", "obituary", "book-review", "announcement", "calendar", "other", "discussion"}
CREDIT = re.compile(r"reproduced|reprinted|adapted from|modified from|taken from|with permission|courtesy of|"
                    r"copyright|©|\(c\)\s*\d{4}|wikimedia|wikipedia|biorender|created with|shutterstock|getty|"
                    r"servier|smart\.servier|freepik|istock|adobe stock|image credit|source:|from ref", re.I)
SCAN_NAME = re.compile(r"^([a-z]+)\d{4,}-\d{3,}(?:-cov)?\.[a-z]+$")     # scanned back-issue pages: glasgowmedj75492-0050.jpg
PRIORITY = ("byte_identical_file", "identical_panel_pixels", "same_scanned_page_file_name", "scanned_archive_same_journal",
            "correction_or_retraction", "same_doi_root",
            "preprint_and_published", "related_article_link", "same_title", "overlapping_authors",
            "same_journal_adjacent", "both_credited_third_party", "one_shared_surname", "no_known_link")
# "one_shared_surname" = weak surname overlap (any shared surname short of the strong rule)


def doi_root(doi: str) -> str:
    d = doi.lower().strip()
    d = re.sub(r"(/v\d+|v\d+|\.v\d+)$", "", d)
    d = re.sub(r"^(10\.12688/[a-z0-9]+\.\d+)\.\d+$", r"\1", d)          # F1000-family versions
    d = re.sub(r"^(10\.7554/elife\.\d+)\.\d+$", r"\1", d)               # eLife versions
    return d


def words(title: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{4,}", title.lower())}


def is_preprint(info: dict) -> bool:
    return info.get("doi", "").startswith(PREPRINT_DOI) or bool(PREPRINT_JOURNAL.search(info.get("journal", "")))


def flags_for(s, a: int, b: int, ia: dict, ib: dict, ka: str, kb: str, same_md5: bool, same_sha: bool) -> dict:
    f = {"byte_identical_file": bool(same_md5), "identical_panel_pixels": bool(same_sha)}
    na, nb = ka.rsplit("/", 1)[-1].lower(), kb.rsplit("/", 1)[-1].lower()
    ma, mb = SCAN_NAME.match(na), SCAN_NAME.match(nb)
    f["same_scanned_page_file_name"] = bool(ma and mb) and na.replace("-cov", "") == nb.replace("-cov", "")
    f["scanned_archive_same_journal"] = bool(ma and mb) and ma.group(1) == mb.group(1) \
        and not f["same_scanned_page_file_name"]
    if not (ia.get("xml") and ib.get("xml")):
        f["xml_missing"] = True
    ta, tb = (ia.get("article_type") or "").lower(), (ib.get("article_type") or "").lower()
    f["correction_or_retraction"] = bool({ta, tb} & CORRECTION_TYPES)
    f["brief_item_type"] = bool({ta, tb} & BRIEF_TYPES)
    da, db = doi_root(ia.get("doi", "")), doi_root(ib.get("doi", ""))
    f["same_doi_root"] = bool(da) and da == db
    wa, wb = words(ia.get("title", "")), words(ib.get("title", ""))
    title_sim = len(wa & wb) / max(1, len(wa | wb))
    f["title_jaccard"] = round(title_sim, 2)
    sa = {x.lower() for x in ia.get("surnames", [])}
    sb = {x.lower() for x in ib.get("surnames", [])}
    shared = sa & sb
    f["shared_surnames"] = len(shared)
    f["shared_surname_share"] = round(len(shared) / max(1, min(len(sa), len(sb))), 2) if sa and sb else 0.0
    pa, pb = is_preprint(ia), is_preprint(ib)
    f["one_side_preprint"] = pa != pb
    f["preprint_and_published"] = (pa or pb) and (title_sim >= 0.5 or f["shared_surname_share"] >= 0.5) \
        and not f["same_doi_root"]
    links_a = {r["href"].lower() for r in ia.get("related", []) if r.get("href")}
    links_b = {r["href"].lower() for r in ib.get("related", []) if r.get("href")}
    ids_a = {ia.get("doi", ""), ia.get("pmid", ""), ka.split(".")[0].lower()} - {""}
    ids_b = {ib.get("doi", ""), ib.get("pmid", ""), kb.split(".")[0].lower()} - {""}
    f["related_article_link"] = bool((links_a & ids_b) or (links_b & ids_a))
    f["same_title"] = title_sim >= 0.8 and len(wa) >= 3
    # Surnames only: two shared names among long author lists is common by chance (Wang, Zhang, Li),
    # so the strong label needs a third of the shorter list; anything less is the weak label.
    f["overlapping_authors"] = (len(shared) >= 2 and f["shared_surname_share"] >= 0.34) or (
        len(shared) == 1 and f["shared_surname_share"] >= 0.5)
    f["one_shared_surname"] = len(shared) >= 1 and not f["overlapping_authors"]
    same_journal = bool(ia.get("journal")) and ia.get("journal") == ib.get("journal")
    f["same_journal"] = same_journal
    f["pmcid_distance"] = abs(int(s.panel_paper[a]) - int(s.panel_paper[b]))
    f["same_journal_adjacent"] = same_journal and f["pmcid_distance"] <= 30
    ca, cb = C.caption_for(ia, ka), C.caption_for(ib, kb)
    cred_a = bool(CREDIT.search(ca.get("caption", "") + " " + ca.get("permissions", "")))
    cred_b = bool(CREDIT.search(cb.get("caption", "") + " " + cb.get("permissions", "")))
    f["both_credited_third_party"] = cred_a and cred_b
    f["one_credited_third_party"] = cred_a != cred_b
    f["primary"] = next((p for p in PRIORITY if f.get(p)), "no_known_link")
    return f


def brief(info: dict) -> dict:
    return {k: info.get(k) for k in ("article_type", "doi", "journal", "title", "year")} | {
        "first_author": (info.get("surnames") or [""])[0], "last_author": (info.get("surnames") or [""])[-1],
        "n_authors": len(info.get("surnames") or [])}


def main() -> int:
    s = C.Scan()
    z = np.load(C.OUT / "nominated.npz")
    rows = C.confirm_rows()
    extra = set()
    if len(sys.argv) > 1:                       # extra row ids to label (triage fill)
        extra = {int(x) for x in Path(sys.argv[1]).read_text().split()}
    keep = [r for r in rows if r["outcome"].startswith(("hit_", "demoted:")) or r["row"] in extra]
    articles = sorted({s.key(p).split("/", 1)[0] for r in keep for p in (r["a"], r["b"])})
    t0 = time.time()
    info = {}
    for i, art in enumerate(articles):          # sorted ids = mirror path order
        info[art] = C.article_info(art)
        if i % 1000 == 0:
            print(i, len(articles), round(time.time() - t0), flush=True)
    with open(C.OUT / "labels.jsonl", "w") as fh:
        for r in keep:
            ka, kb = s.key(r["a"]), s.key(r["b"])
            ia, ib = info[ka.split("/", 1)[0]], info[kb.split("/", 1)[0]]
            f = flags_for(s, r["a"], r["b"], ia, ib, ka, kb, bool(z["same_md5"][r["row"]]), bool(z["same_sha"][r["row"]]))
            fh.write(json.dumps({"row": r["row"], "a": r["a"], "b": r["b"], "key_a": ka, "key_b": kb,
                                 "outcome": r["outcome"], "flags": f, "article_a": brief(ia), "article_b": brief(ib),
                                 "caption_a": C.caption_for(ia, ka), "caption_b": C.caption_for(ib, kb)}) + "\n")
    print("labelled", len(keep), "pairs from", len(articles), "articles in", round(time.time() - t0), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

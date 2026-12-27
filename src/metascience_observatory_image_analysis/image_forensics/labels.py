"""PubPeer as a label set for the image track, and the one thing it can tell
us that no fire rate can: what we MISS.

`build_labels` is `examples/pubpeer_ground_truth.py` promoted into the
package (2026-09-01) and is the ONLY network-touching verb of the benchmark
(`metascience image-labels`); `metascience image-benchmark` reads the file
it writes and never goes online. Polite by construction: serial,
rate-limited, cached on disk.

What the labels are NOT. PubPeer is a biased, incomplete sample of papers
somebody already suspected. Absence of a comment is not evidence of a clean
paper; a paper the detector fires on with no entry is not thereby a false
positive; and a paper whose PubPeer status could not be determined is
excluded from every denominator rather than counted as clean. The payload
carries that caveat and the scorecard prints it.

Per-figure KIND. The comment text says whether the allegation is about a
blot, a micrograph or a graph, and recall differs by kind -- the detector
excludes low-texture blot panels wholesale, so "recall" without the split
would average a channel that works with one that is switched off.
`kind_from_comment_text` is a keyword heuristic and is stamped
`source: heuristic`; a human sidecar (`--figure-kinds`) overrides it and is
stamped `source: human`, and the scorecard reports how much of the per-kind
table rests on which.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable  # noqa: F401

#: Figure kinds a reviewer may record. `autoradiograph` and `photo` came
#: from the first real review pass: an in-situ hybridisation film and a
#: gross-specimen photograph are neither a blot nor a micrograph, and the
#: scorer CRASHED on the first of them (KeyError) rather than reporting an
#: unfamiliar kind -- so the vocabulary is explicit here and every consumer
#: tolerates a value outside it.
KINDS = ("blot", "micrograph", "autoradiograph", "graph", "photo", "mixed",
         "unknown")

_KIND_TERMS: dict[str, tuple[str, ...]] = {
    "blot": ("western", "blot", "band", "lane", "gel", "immunoblot",
             "loading control", "membrane", "northern", "southern"),
    "micrograph": ("micrograph", "confocal", "immunostain", "immunohisto",
                   "ihc", "section", "tissue", "staining", "dapi",
                   "fluorescen", "electron micro", "neurons", "cells shown",
                   "histolog", "microscop"),
    "graph": ("graph", "bar chart", "bar graph", "plot", "chart", "error bar",
              "histogram", "scatter"),
}


def kind_from_comment_text(text: str) -> tuple[str, list[str]]:
    """(kind, matched terms). The kind with the most distinct matching terms
    wins; ties go to `blot` > `micrograph` > `graph` because a comment that
    names both a band and a section is usually about the band. No term
    matched is `unknown`, never a guess."""
    low = (text or "").lower()
    scores: dict[str, list[str]] = {}
    for kind, terms in _KIND_TERMS.items():
        hit = [t for t in terms if t in low]
        if hit:
            scores[kind] = hit
    if not scores:
        return "unknown", []
    best = max(scores, key=lambda k: (len(scores[k]), -list(_KIND_TERMS).index(k)))
    return best, scores[best]


def figure_kinds_from_comments(comments: Iterable[dict]) -> dict[str, str]:
    """figure label -> kind, from the comments that name that figure."""
    from ..pubpeer import _IMAGE_TERMS, figure_refs
    out: dict[str, str] = {}
    for comment in comments:
        text = comment.get("text") or ""
        low = text.lower()
        if not any(term in low for term in _IMAGE_TERMS):
            continue
        kind, _ = kind_from_comment_text(text)
        for label in figure_refs(text):
            cur = out.get(label)
            # A specific kind beats unknown; the first specific kind stays.
            if cur is None or (cur == "unknown" and kind != "unknown"):
                out[label] = kind
    return out


def doi_of(paper_dir: Path) -> str:
    """The corpus encodes a DOI in the directory name, `/` written `--`."""
    return paper_dir.name.replace("--", "/", 1)


CAVEAT = (
    "PubPeer is a BIASED, INCOMPLETE label set: it covers papers somebody "
    "already suspected. Absence of a comment is NOT evidence of a clean "
    "paper, and a paper the detector fires on with no PubPeer entry is NOT "
    "thereby a false positive. Recall measured against this is recall "
    "against what humans already caught.")


def build_labels(corpus: str | Path, cache_dir: str | Path | None = None,
                 out: str | Path | None = None, limit: int | None = None,
                 images: bool = True,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    """Ask PubPeer which papers of a corpus have entries and label the
    image-integrity ones figure by figure. Writes and returns the payload."""
    from .. import pubpeer as PP
    from ..progress import Progress
    from ..discovery import iter_paper_dirs

    corpus = Path(corpus)
    papers = iter_paper_dirs(corpus)
    if limit:
        papers = papers[:limit]
    dois = [doi_of(p) for p in papers]
    cache = PP.Cache(Path(cache_dir) if cache_dir else corpus / ".pubpeer_cache")
    out_path = Path(out) if out else corpus / ".image_track" / "pubpeer_labels.json"

    log(f"{len(dois)} paper(s); asking PubPeer which have entries...")
    found = PP.lookup(dois, cache=cache)
    records = found["records"]
    log(f"  {len(records)} with a PubPeer entry "
        f"({len(records) / max(len(dois), 1):.1%})")
    if found["refusals"]:
        n = sum(len(r["dois"]) for r in found["refusals"])
        log(f"  !! {n} DOI(s) could NOT be looked up ({len(found['refusals'])} "
            "failed batch(es)). Their PubPeer status is UNKNOWN and they are "
            "excluded from the denominator, NOT scored as clean.")

    labels: dict[str, dict] = {}
    unknown: list[str] = []
    n_images = 0
    by_doi = {doi_of(p).lower(): p for p in papers}
    bar = Progress(sorted(records.items()), desc="pubpeer pages")
    for doi, rec in bar:
        bar.note(doi)
        url = rec.get("url")
        if not url:
            unknown.append(doi)
            continue
        page = PP.fetch_comments(url, cache=cache)
        if not page.get("ok"):
            log(f"    !! {doi}: {page['refusal']}: status UNKNOWN, not empty")
            unknown.append(doi)
            continue
        label = PP.image_integrity_labels(page["comments"])
        kinds = figure_kinds_from_comments(page["comments"])
        if images:
            for img in page["images"]:
                if PP.fetch_image(img, cache).get("ok"):
                    n_images += 1
        paper = by_doi.get(doi.lower())
        labels[doi] = {
            "doi": doi,
            "paper_dir": paper.name if paper else None,
            "in_corpus": paper is not None,
            "url": url,
            "title": rec.get("title"),
            "total_comments": rec.get("total_comments"),
            "users": rec.get("users"),
            "n_comments_parsed": len(page["comments"]),
            "comment_images": page["images"],
            **label,
            "figure_kinds": {f: kinds.get(f, "unknown") for f in label["figures"]},
            "figure_kinds_source": "heuristic",
        }
        if label["is_image_integrity"]:
            log(f"    IMAGE INTEGRITY {doi}: "
                f"{', '.join(label['figures']) or 'no figure named'}")

    positives = [v for v in labels.values() if v["is_image_integrity"]]
    payload = {
        "corpus": str(corpus),
        "n_papers": len(dois),
        "n_with_pubpeer_entry": len(records),
        "n_image_integrity": len(positives),
        "n_unknown": len(unknown) + sum(len(r["dois"]) for r in found["refusals"]),
        "unknown_dois": unknown,
        "lookup_refusals": found["refusals"],
        "caveat": CAVEAT,
        "labels": labels,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    log(f"{len(records)} paper(s) with a PubPeer entry, of which "
        f"{len(positives)} allege an IMAGE-INTEGRITY problem; "
        f"{n_images} comment image(s) cached; labels -> {out_path}")
    return payload


def load_labels(path: str | Path) -> dict[str, Any]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or "labels" not in obj:
        raise ValueError(f"{path} is not a pubpeer_labels.json payload")
    return obj


def apply_figure_kinds(payload: dict, sidecar: dict[str, dict[str, str]]) -> int:
    """Merge a HUMAN `{doi: {figure: kind}}` sidecar over the heuristic
    kinds. Returns how many figures were overridden. A human's label is a
    different fact from a regex's and is stamped as such per figure."""
    n = 0
    for doi, kinds in (sidecar or {}).items():
        rec = payload["labels"].get(doi)
        if not rec:
            continue
        fk = dict(rec.get("figure_kinds") or {})
        src = dict(rec.get("figure_kinds_source_by_figure") or {})
        for fig, kind in (kinds or {}).items():
            if kind not in KINDS:
                raise ValueError(f"{doi} {fig}: unknown kind {kind!r}; one of {KINDS}")
            fk[fig] = kind
            src[fig] = "human"
            n += 1
        rec["figure_kinds"] = fk
        rec["figure_kinds_source_by_figure"] = src
    return n


#: How a figure's alleged reuse is arranged in the page. THE FIELD THAT
#: DECIDES WHETHER OUR DETECTOR COULD EVER FIND IT.
MECHANISMS = ("cross_panel_within_paper", "intra_panel_clone", "cross_paper",
              "other_integrity", "unclear")

#: Is the alleged figure still in the PDF we hold? A reviewer's paper-level
#: answer; see `apply_review`.
FIGURE_STATES = ("original", "corrected", "unknown")

#: The one mechanism a detector comparing pairs of DISTINCT panels harvested
#: from ONE paper can reach. Everything else is out of ITS scope by
#: construction: a region cloned inside a single panel is never a panel
#: PAIR, a match to a different publication is not in this paper's pool at
#: all, and a splice or a stretched background shares no pixels to match.
#:
#: This stays a statement about the PAIRWISE tiers only, and
#: `detectable_by_panel_pairs` keeps meaning exactly that. Which mechanisms a
#: given SWEEP could reach is a different and larger question -- tier 5
#: reaches `intra_panel_clone`, but only when it was asked to run -- and is
#: answered by `reachable_mechanisms()` below, at scoring time, from the
#: flags that sweep actually ran with.
IN_SCOPE_MECHANISM = "cross_panel_within_paper"

#: Which alleged mechanism each detector tier can reach, and what has to be
#: true of the run for that tier to have looked. `None` means the tier runs
#: in every sweep; a string names the sweep flag that gates it.
#:
#: `cross_paper` is deliberately absent: matching a DIFFERENT publication
#: needs the cross-paper corpus pass, not a per-paper sweep, so no flag here
#: makes it reachable. `other_integrity` and `unclear` are not duplication
#: at all.
MECHANISM_TIER_GATE: dict[str, str | None] = {
    "cross_panel_within_paper": None,      # tiers 1-4, always run
    "intra_panel_clone": "copy_move",      # tier 5, opt-in
}


def reachable_mechanisms(flags: dict | None) -> tuple[frozenset[str], str]:
    """Which alleged mechanisms the sweep described by `flags` could reach,
    and how that was decided.

    Returns `(mechanisms, basis)`. `basis` is `"sweep_flags"` when a real
    stamp was read and `"assumed_pairwise_only"` when there was none.

    FAILS CLOSED on purpose. With no stamp we assume the opt-in tier did NOT
    run, because the alternative -- assuming it did -- moves every
    `intra_panel_clone` allegation into the recall denominator and scores the
    detector as having missed figures nobody ever asked it to look at. An
    absent flag is not evidence that a tier ran.
    """
    if not isinstance(flags, dict):
        return frozenset({IN_SCOPE_MECHANISM}), "assumed_pairwise_only"
    reached = {m for m, gate in MECHANISM_TIER_GATE.items()
               if gate is None or bool(flags.get(gate))}
    return frozenset(reached), "sweep_flags"


def apply_review(payload: dict, review_dir: str | Path,
                 log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """Merge a human/model VISUAL review of the sleuths' own annotated
    images into the labels.

    The regex labels say WHICH FIGURES a comment mentions. They cannot say
    what was alleged about them, and that turns out to decide whether the
    within-paper panel-pair detector could find it at all: measured on the
    first two Masliah positives, one paper's five alleged figures split
    into two cross-panel duplications, two regions cloned inside a single
    panel, and one match to a DIFFERENT publication -- three of five
    outside this detector's reach by construction. Scoring recall against
    all five makes the detector look worse than it is and hides which
    capability is actually missing.

    Each review file is `{doi, paper_dir, reviewer, figures: {label: {kind,
    mechanism, detectable_by_panel_pairs, confidence, note}}}`. Reviewed
    figures REPLACE the regex `figures` list for that paper -- the reviewer
    looked at the images and the regex did not -- and the regex list is
    kept as `figures_from_text` so nothing is lost.
    """
    review_dir = Path(review_dir)
    files = sorted(review_dir.glob("*.json"))
    by_dir: dict[str, dict] = {}
    for f in files:
        if f.name.startswith("_"):
            continue
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log(f"  unreadable review {f.name}: {type(exc).__name__}")
            continue
        if isinstance(obj, dict) and obj.get("paper_dir"):
            by_dir[str(obj["paper_dir"])] = obj
    n_papers = n_figs = 0
    bad: list[str] = []
    for rec in payload["labels"].values():
        obj = by_dir.get(str(rec.get("paper_dir")))
        if not obj:
            continue
        figs = obj.get("figures") or {}
        review: dict[str, dict] = {}
        for label, entry in figs.items():
            if not isinstance(entry, dict):
                continue
            mech = str(entry.get("mechanism") or "unclear")
            if mech not in MECHANISMS:
                bad.append(f"{rec['doi']} {label}: mechanism {mech!r}")
                mech = "unclear"
            review[str(label)] = {
                "kind": str(entry.get("kind") or "unknown"),
                "mechanism": mech,
                # DERIVED, never trusted from the reviewer: the two must not
                # be able to disagree.
                "detectable_by_panel_pairs": mech == IN_SCOPE_MECHANISM,
                "confidence": str(entry.get("confidence") or "medium"),
                "note": str(entry.get("note") or "")[:400],
            }
            n_figs += 1
        # Whether the figure in the PDF we HOLD is still the one the sleuths
        # annotated. `corrected` means the publisher replaced it; the scorer
        # then keeps the paper out of every recall denominator. Anything the
        # reviewer did not state is `unknown` -- never assumed original.
        state = str(obj.get("figure_state") or "unknown")
        if state not in FIGURE_STATES:
            bad.append(f"{rec['doi']}: figure_state {state!r}")
            state = "unknown"
        rec["figure_state"] = state
        if not review:
            continue
        n_papers += 1
        rec["figures_from_text"] = list(rec.get("figures") or [])
        rec["figures"] = sorted(review)
        rec["figure_review"] = review
        rec["figure_kinds"] = {k: v["kind"] for k, v in review.items()}
        rec["figure_kinds_source"] = "visual_review"
        rec["reviewer"] = obj.get("reviewer")
        rec["paper_note"] = str(obj.get("paper_note") or "")[:400]
        rec["n_review_images_read"] = obj.get("n_images_read")
        rec["n_review_images_unreadable"] = obj.get("n_images_unreadable")
    payload["review"] = {
        "papers_reviewed": n_papers, "figures_reviewed": n_figs,
        "review_dir": str(review_dir), "rejected_mechanisms": bad[:20],
    }
    log(f"visual review merged: {n_papers} paper(s), {n_figs} figure(s)"
        + (f"; {len(bad)} bad mechanism value(s)" if bad else ""))
    return payload["review"]


def figure_mechanism(rec: dict, figure: str,
                     reachable: frozenset[str] | None = None
                     ) -> tuple[str, bool | None]:
    """(mechanism, detectable) for one alleged figure. `detectable` is None
    when the figure was never visually reviewed -- unknown, not out of
    scope.

    Without `reachable` this answers the stored, pairwise-only question and
    behaves exactly as it always has. With `reachable` (from
    `reachable_mechanisms()`) it answers the larger one: could THIS SWEEP,
    with the tiers it actually ran, have reached this figure. The stored
    `detectable_by_panel_pairs` is never overwritten -- the two questions
    have different answers and both are worth keeping.
    """
    entry = (rec.get("figure_review") or {}).get(figure)
    if not isinstance(entry, dict):
        return "unreviewed", None
    mech = str(entry.get("mechanism") or "unclear")
    if reachable is not None:
        return mech, mech in reachable
    return mech, bool(entry.get("detectable_by_panel_pairs"))


def paper_in_scope(rec: dict,
                   reachable: frozenset[str] | None = None) -> bool | None:
    """Could the detector reach ANY of this paper's alleged figures? None
    when nothing was reviewed. See `figure_mechanism` for `reachable`."""
    review = rec.get("figure_review") or {}
    if not review:
        return None
    if reachable is not None:
        return any(str(e.get("mechanism") or "unclear") in reachable
                   for e in review.values() if isinstance(e, dict))
    return any(e.get("detectable_by_panel_pairs") for e in review.values()
               if isinstance(e, dict))


def figure_kind(rec: dict, figure: str) -> tuple[str, str]:
    """(kind, source) for one alleged figure of a label record."""
    fk = rec.get("figure_kinds") or {}
    by_fig = rec.get("figure_kinds_source_by_figure") or {}
    kind = fk.get(figure, "unknown")
    if figure in by_fig:
        return kind, by_fig[figure]
    if figure in fk:
        return kind, str(rec.get("figure_kinds_source") or "heuristic")
    return "unknown", "none"


def review_summary(payload: dict) -> dict[str, Any]:
    """What the visual review changed, for the scorecard's provenance."""
    from collections import Counter
    mech: Counter = Counter()
    kinds: Counter = Counter()
    papers = in_scope = out_scope = 0
    for rec in payload["labels"].values():
        if not rec.get("is_image_integrity"):
            continue
        review = rec.get("figure_review") or {}
        if not review:
            continue
        papers += 1
        scope = paper_in_scope(rec)
        in_scope += 1 if scope else 0
        out_scope += 0 if scope else 1
        for entry in review.values():
            mech[str(entry.get("mechanism"))] += 1
            kinds[str(entry.get("kind"))] += 1
    return {"positives_reviewed": papers, "positives_in_scope": in_scope,
            "positives_out_of_scope": out_scope,
            "mechanisms": dict(mech), "kinds": dict(kinds)}

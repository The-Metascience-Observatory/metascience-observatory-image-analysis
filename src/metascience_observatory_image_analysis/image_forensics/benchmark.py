"""`metascience image-benchmark`: score a retained image sweep against the
PubPeer label set and write a DATED scorecard.

`examples/score_against_pubpeer.py` promoted into the package (2026-09-01),
with three things that script could not do:

  * it writes a scorecard (`scorecard.json`, a dated copy, `scorecard.md`)
    instead of printing and forgetting, so two runs can be compared without
    archaeology;
  * every positive lands in exactly ONE attribution bucket, and the buckets
    sum to the number of positives -- `not_in_corpus`, `no_pdf`,
    `not_run_this_sweep`, `refused:<subtype>`, `track_failed:<subtype>`,
    `alleged_figure_not_harvested`, `alleged_figure_panels_excluded:<reason>`
    (the per-paper form of the blot ceiling), `examined_no_fire`,
    `examined_fired_wrong_figure`, `examined_fired_no_figure_named`, `hit`;
  * figure-level recall is the PRIMARY number. A paper-level fire on Figure 4
    when the sleuths named Figure 1 is worth having, and it is not the same
    claim; measured 2026-08-17, only 23.8% of paper-level hits named the
    alleged figure.

Every rate is written beside its numerator and denominator, and both
denominators are given: the positives we EXAMINED, and ALL positives
(coverage gaps count against us -- the honest headline).

The IMGDUP join. Human labels in the workbench are keyed `IMGDUP-N`, where N
is the number `image_track._findings_rows` gave the row -- evidence groups
only. The old scorer numbered ALL groups, context ones included, so on any
paper with a `chart_furniture` group the labels joined to the wrong group.
`imgdup_ids` derives the numbering from the same builder.

Free by construction: reads files, launches nothing, never imports the paid
paths (pinned by test).
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..atomicio import atomic_write_text
from . import FORMAT_ALARM_RATE
from . import retain as _retain
from .labels import (KINDS, apply_figure_kinds, apply_review, figure_kind,
                     figure_mechanism, load_labels, paper_in_scope,
                     reachable_mechanisms, review_summary)
from .sweep import MIN_RAN_FOR_ALARM, TIERS

SCORECARD_VERSION = "1"

#: Every top-level key a scorecard carries, pinned by test so a consumer
#: that reads one cannot silently lose a section.
SCORECARD_KEYS = (
    "image_benchmark_scorecard_version", "generated_at", "corpus",
    "labels_file", "labels_sha256", "sweep_id", "mixed_stamps",
    "sweep_ids_seen", "detector", "flags", "populations", "recall",
    "recall_by_mechanism", "recall_by_kind", "recall_by_detected_kind",
    "panel_typing", "fire_rate", "miss_attribution", "missed_papers",
    "figure_labelling", "precision", "review_negatives", "cross_paper_review", "undiscussed_fired",
    "adjudication",
    "scope", "caveat",
    # Label sets that carry HUMAN-SCREENED negatives (Berrio 2025) and label
    # fields to split recall by. Null on a PubPeer-only corpus such as Masliah.
    "screened_negatives", "recall_by_label_field",
)

#: Label fields recall is split by when the labels carry them: the Berrio
#: 2025 set's dev/holdout split, the review's Bik type, and whether the
#: review called the paper's problem a western blot.
LABEL_SPLIT_FIELDS = ("split", "bik_type", "spreadsheet_blot")

FP_DECISIONS = ("false_positive", "false_positive_other",
                "false_positive_same_condition", "false_positive_chart",
                "false_positive_overlay", "false_positive_supplement",
                "false_positive_magnification", "false_positive_scale_bar",
                "false_positive_channels", "false_positive_logo",
                # Cross-paper re-use reasons (2026-11-22).
                "false_positive_version", "false_positive_credited",
                "false_positive_furniture", "false_positive_own_earlier")


def is_false_positive(decision: str | None) -> bool:
    """Every `false_positive*` decision is a human rejection. Readers test
    the prefix so a new reason (2026-09-14: chart, overlay, supplement,
    magnification) is never silently read as 'not rejected'."""
    return isinstance(decision, str) and decision.startswith("false_positive")


# ---------------------------------------------------------------------------
# Rows from what the sweep retained
# ---------------------------------------------------------------------------

def stamp_key(stamp: dict | None) -> tuple | None:
    """What makes two retained answers COMPARABLE: the detector fingerprint
    and the flags. Not the sweep id -- a sweep that skipped a paper as
    already done leaves the earlier id on it, and that answer IS the one
    the new sweep would have produced."""
    if not isinstance(stamp, dict):
        return None
    fp = (stamp.get("detector") or {}).get("fingerprint")
    flags = stamp.get("flags") or {}
    return (fp, tuple(sorted((k, str(v)) for k, v in flags.items())),
            json.dumps(stamp.get("text_support"), sort_keys=True),
            # A recall lever under measurement is a different answer.
            tuple(stamp.get("experiments") or ()))


def sweep_stamp(corpus: Path, sweep_id: str) -> dict | None:
    """The stamp a named sweep ran with, from its sweep.json; None when no
    such sweep is recorded under the corpus."""
    from .sweep import SWEEPS_SUBDIR
    try:
        obj = json.loads((Path(corpus) / SWEEPS_SUBDIR / sweep_id / "sweep.json")
                         .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj.get("stamp") if isinstance(obj, dict) else None


def load_retained(corpus: str | Path, sweep_id: str | None = None,
                  papers: Iterable[str] | None = None) -> dict[str, dict]:
    """paper dir name -> row, from `image_duplication_findings.json` (ran)
    or `panels/image_track_status.json` (refused / failed). A paper with
    neither has no row: it was never swept, which is a different fact from
    a refusal.

    With `sweep_id`, a paper whose stamp is not EQUIVALENT to that sweep's
    (same detector fingerprint and flags; see `stamp_key`) is kept with
    `stamp_mismatch: True` and scored as `not_run_this_sweep`. When the
    sweep has no sweep.json on disk the id itself is compared, which is the
    only fact left."""
    from ..discovery import iter_paper_dirs

    corpus = Path(corpus)
    want = set(papers) if papers is not None else None
    ref = sweep_stamp(corpus, sweep_id) if sweep_id else None
    ref_key = stamp_key(ref)
    rows: dict[str, dict] = {}
    for d in iter_paper_dirs(corpus):
        if want is not None and d.name not in want:
            continue
        row: dict[str, Any] = {"paper": d.name, "dir": d, "has_pdf":
                               any(d.glob("*.pdf"))}
        res = None
        try:
            res = json.loads((d / _retain.RESULT_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            res = None
        st = _retain.read_status(d)
        if isinstance(res, dict):
            row["status"] = {"ran": True, "refusal_subtype": None,
                             "n_panels": res.get("n_panels"),
                             "n_eligible": res.get("n_eligible")}
            row["result"] = res
            row["groups"] = [g for g in (res.get("duplicate_groups") or [])
                             if isinstance(g, dict)]
            row["sweep"] = res.get("sweep") or (st or {}).get("sweep")
        elif isinstance(st, dict):
            row["status"] = {"ran": bool(st.get("ran")),
                             "refusal_subtype": st.get("refusal_subtype"),
                             "n_panels": st.get("n_panels"),
                             "n_eligible": st.get("n_eligible")}
            row["result"] = None
            row["groups"] = []
            row["sweep"] = st.get("sweep")
        else:
            row["status"] = None
            row["result"] = None
            row["groups"] = []
            row["sweep"] = None
        sid = (row["sweep"] or {}).get("sweep_id")
        row["sweep_id"] = sid
        if not sweep_id:
            row["stamp_mismatch"] = False
        elif ref_key is not None:
            row["stamp_mismatch"] = stamp_key(row["sweep"]) != ref_key
        else:
            row["stamp_mismatch"] = sid != sweep_id
        rows[d.name] = row
    return rows


def detector_ran(row: dict) -> bool:
    return bool((row.get("status") or {}).get("ran")) and not row.get("stamp_mismatch")


def evidence_groups(row: dict) -> list[dict]:
    """Groups standing as evidence NOW (after any adjudication)."""
    return [g for g in row.get("groups") or []
            if g.get("duplication_evidence") is not False]


def cleared_groups(row: dict) -> list[dict]:
    """Groups the adjudicator released: an adjudication record with a
    clearing verdict, and evidence False. Detector-side context groups
    (chart_furniture, same_field_independent_capture) carry no record and
    are not counted here."""
    return [g for g in row.get("groups") or []
            if g.get("duplication_evidence") is False
            and isinstance(g.get("adjudication"), dict)
            and g["adjudication"].get("verdict") == "explained"]


def evidence_groups_pre(row: dict) -> list[dict]:
    """What the DETECTOR fired, before the adjudicator spoke."""
    return evidence_groups(row) + cleared_groups(row)


def fired(row: dict) -> bool:
    return bool(evidence_groups(row))


def fired_pre(row: dict) -> bool:
    return bool(evidence_groups_pre(row))


def figures_named(row: dict, pre: bool = False) -> set[str]:
    out: set[str] = set()
    for g in (evidence_groups_pre(row) if pre else evidence_groups(row)):
        for label in g.get("figure_labels") or []:
            if label:
                out.add(str(label).strip())
    return out


#: Which detector tiers can produce evidence for each alleged mechanism.
#: Mirrors `labels.MECHANISM_TIER_GATE`; kept beside the row helpers because
#: this is the join from a sleuth's WORD to our OUTPUT.
TIERS_FOR_MECHANISM: dict[str, tuple[str, ...]] = {
    "cross_panel_within_paper": ("same_xref_reused", "identical_stream",
                                 "near_duplicate_phash", "transformed_match",
                                 "shared_field_overlap"),
    "intra_panel_clone": ("intra_panel_clone",),
}


def figures_named_by_tiers(row: dict, tiers: tuple[str, ...],
                           pre: bool = False) -> set[str]:
    """Figures named by the groups of these tiers ONLY.

    The point of restricting by tier: a paper where the pairwise tiers fired
    on Figure 2 is not evidence that the clone tier found the cloned region
    in Figure 5. Pooling them lets a tier with no recall of its own inherit
    another tier's hits, which is exactly how a dead tier stays invisible.
    """
    want = set(tiers)
    out: set[str] = set()
    for g in (evidence_groups_pre(row) if pre else evidence_groups(row)):
        if str(g.get("kind")) not in want:
            continue
        for label in g.get("figure_labels") or []:
            if label:
                out.add(str(label).strip())
    return out


def imgdup_ids(row: dict) -> dict[int, str]:
    """group index in the detector's own list -> `IMGDUP-N`, numbered as
    `image_track._findings_rows` numbers them (evidence groups only)."""
    from .image_track import _find_pdfs, _findings_rows
    res = row.get("result")
    if not isinstance(res, dict):
        return {}
    d = Path(row["dir"])
    main, _si, _id = _find_pdfs(d)
    pdf = main or (d / f"{d.name}.pdf")
    out: dict[int, str] = {}
    for r in _findings_rows(res, pdf, d):
        gi = (r.get("inputs") or {}).get("group_index")
        if gi is not None:
            out[int(gi)] = str(r["id"])
    return out


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------

def scoped_image_decisions(paper_dir: Path, sweep_id: str | None
                           ) -> tuple[dict[str, str], int, Counter]:
    """(decisions keyed IMGDUP-N for THIS run, n unscoped legacy labels,
    Counter of labels scoped to other runs). A decision joins only when the
    reviewer recorded it against the image sweep's own run directory
    (`forensic_review_image`) or this sweep's id."""
    from ..review_io import UNSCOPED_RUN, load_review
    accept = {_retain.V2_DIRNAME}
    if sweep_id:
        accept.add(str(sweep_id))
    scoped: dict[str, str] = {}
    unscoped = 0
    others: Counter = Counter()
    doc = load_review(paper_dir)
    for run_name, bucket in (doc.get("runs") or {}).items():
        for key, rec in ((bucket or {}).get("issues") or {}).items():
            if not isinstance(rec, dict) or not rec.get("decision"):
                continue
            kid = str(key)
            if kid.startswith("image:"):
                kid = kid.split(":", 1)[1]
            if not kid.upper().startswith("IMGDUP"):
                continue
            if run_name in accept:
                scoped[kid] = str(rec["decision"])
            elif run_name == UNSCOPED_RUN:
                unscoped += 1
            else:
                others[str(run_name)] += 1
    return scoped, unscoped, others


def fixture_decisions(fixture_rows: list[dict]) -> tuple[dict, dict, Counter]:
    """Index a frozen review fixture BY CONTENT, never by `IMGDUP-n`.

    Returns `(by_members, by_parents, ambiguous)`:

    * `by_members[(paper, frozenset(member_uids))]` -- exact group identity.
    * `by_parents[(paper, frozenset(parent_keys))]` -- splitter-independent,
      the only key that survives a re-split, since a crop uid is a function of
      the splitter that made it.
    * `ambiguous` counts parent-key sets that carry MORE THAN ONE distinct
      decision. Those are refused rather than joined: a re-split can merge two
      labelled gutter groups into one learned group, and picking either
      decision would file a human's verdict against a group they never saw.

    Joining on `IMGDUP-n` would be wrong by construction -- it is an index into
    a list whose length and order change with every detector change.
    """
    by_members: dict[tuple[str, frozenset], str] = {}
    parents: dict[tuple[str, frozenset], set[str]] = {}
    for row in fixture_rows:
        if row.get("conflict") or row.get("human_ground_truth") is False:
            continue
        decision = str(row.get("decision") or "")
        if not decision:
            continue
        paper = str(row.get("paper") or "")
        members = frozenset(str(u) for u in (row.get("member_uids") or []))
        keys = frozenset(str(u) for u in (row.get("parent_keys") or []))
        if members:
            by_members[(paper, members)] = decision
        if keys:
            parents.setdefault((paper, keys), set()).add(decision)
    ambiguous: Counter = Counter()
    by_parents: dict[tuple[str, frozenset], str] = {}
    for key, decisions in parents.items():
        if len(decisions) == 1:
            by_parents[key] = next(iter(decisions))
        else:
            ambiguous[key[0]] += 1
    return by_members, by_parents, ambiguous


#: Exclusion scopes that withhold a panel from the PERCEPTUAL tiers (pHash,
#: keypoint) while leaving it visible to the byte-identity tiers. Kept separate
#: from `all_tiers` on purpose -- see `_alleged_panel_state`.
_PERCEPTUAL_SCOPES = ("perceptual_tiers", "phash_tier", "perceptual_hash_tier", "visual_matching")


def _alleged_panel_state(row: dict, alleged: set[str]) -> tuple[int, Counter, Counter]:
    """(n panels indexed under an alleged figure, reasons they were withheld
    from EVERY tier, reasons they were withheld from the PERCEPTUAL tiers).

    Two counters, because the two facts are different and conflating them has
    already gone wrong in both directions. Merging perceptual-only exclusions
    into the first would file a PMC-render paper as "alleged figure's panels
    all excluded" -- the defect the original comment records. But omitting them
    entirely is the opposite error, and the one that bites NOW that panel
    typing runs: a panel withheld as `low_texture_chart_panel` (scope
    `perceptual_tiers`) is invisible here, so a paper whose alleged panels were
    ALL withheld from the tiers that could have found the allegation reads as
    `examined_no_fire` -- "we looked and found nothing" -- when the truth is
    that we declined to look with the only instrument that applies.
    """
    from ..pubpeer import figures_agree
    d = Path(row["dir"])
    try:
        idx = json.loads((d / "panels" / "panel_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, Counter(), Counter()
    every: dict[str, str] = {}
    perceptual: dict[str, str] = {}
    for e in ((row.get("result") or {}).get("excluded") or []):
        if not (isinstance(e, dict) and e.get("panel")):
            continue
        scope = str(e.get("scope") or "all_tiers")
        reason = str(e.get("reason") or "?")
        if scope == "all_tiers":
            every[str(e["panel"])] = reason
        elif scope in _PERCEPTUAL_SCOPES:
            perceptual[str(e["panel"])] = reason
    n = 0
    reasons: Counter = Counter()
    perc_reasons: Counter = Counter()
    for p in idx.get("panels") or []:
        labels = [str(x) for x in (p.get("figure_labels") or []) if x]
        if not labels or not figures_agree(alleged, labels):
            continue
        n += 1
        uid = str(p.get("uid") or "")
        if uid in every:
            reasons[every[uid]] += 1
        elif uid in perceptual:
            perc_reasons[perceptual[uid]] += 1
    return n, reasons, perc_reasons


def typing_state(rows: list[dict]) -> dict:
    """Did the panel typer actually type anything, and does that match the stamp?

    THE ALARM THIS RAISES COST A CORPUS. The embargoed 2026-09 corpus was swept with
    `panel_detector: "gutter"` because `auto` could not find the installed
    model, so `panel_type` was null for all 2,582 papers and both chart gates
    were inert -- and the only visible consequence was that ~90% of the review
    queue was charts, which reads as "this corpus is full of charts" rather
    than "the classifier never ran". A guard that cannot fire is
    indistinguishable from one that passed (LESSONS section 4), so the state is
    reported as a TRI-STATE and an impossible combination is named.

    * `typed`        -- the stamp says learned and panels carry types.
    * `not_typed`    -- the stamp says gutter; nothing is expected to be typed.
    * `stamp_says_learned_but_nothing_typed` -- the alarm: the run claims a
      typer and no panel has a type, so every `panel_type` consumer was inert.
    """
    typed = 0
    panels = 0
    modes: Counter = Counter()
    for row in rows:
        flags = (row.get("sweep") or {}).get("flags") or {}
        modes[str(flags.get("panel_detector") or "unknown")] += 1
        try:
            idx = json.loads((Path(row["dir"]) / "panels" / "panel_index.json")
                             .read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        for panel in idx.get("panels") or []:
            panels += 1
            if panel.get("panel_type"):
                typed += 1
    learned = modes.get("learned", 0)
    if learned and not typed:
        state = "stamp_says_learned_but_nothing_typed"
    elif typed:
        state = "typed"
    else:
        state = "not_typed"
    return {"state": state, "panels_indexed": panels, "panels_typed": typed,
            "panel_detector_modes": dict(modes),
            "alarm": state == "stamp_says_learned_but_nothing_typed",
            "note": ("every panel_type consumer -- the low-texture routing gate and "
                     "the chart_template pair demotion -- is INERT in this run"
                     if state != "typed" else "")}


def detected_kinds(row: dict, alleged: set[str]) -> tuple[str, dict[str, int]]:
    """`(kind, vote distribution)` for the panels on an alleged figure.

    A PLURALITY IS NOT A CLASSIFICATION. This used to return only
    `votes.most_common(1)[0][0]`, so a figure of four micrographs and one blot
    counted as `Microscopy` in a recall numerator AND its denominator. With the
    corpus census at Microscopy 2,200 against Blots 152, that systematically
    inflates the Microscopy cell and empties the Blots one -- and it makes "all
    our hits are micrographs" indistinguishable from "the blot panels sit on
    figures we call Microscopy", which imply opposite work.

    So the distribution comes back too, and **a figure carrying panels of more
    than one class is `mixed`** -- not its plurality. No share threshold: a
    cut-off here would be a number nobody measured, and the labels are
    FIGURE-level, so when two classes are present there is no way to know which
    one the allegation is about. `untyped` still means no panel on this figure
    carries a type (the sweep ran on gutters, or the detector typed nothing
    there) and is never merged with a class.
    """
    from ..pubpeer import figures_agree
    try:
        idx = json.loads((Path(row["dir"]) / "panels" / "panel_index.json")
                         .read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return "untyped", {}
    votes: Counter = Counter()
    for p in idx.get("panels") or []:
        labels = [str(x) for x in (p.get("figure_labels") or []) if x]
        if not labels or not figures_agree(alleged, labels):
            continue
        if p.get("panel_type"):
            votes[str(p["panel_type"])] += 1
    if not votes:
        return "untyped", {}
    kind = votes.most_common(1)[0][0] if len(votes) == 1 else "mixed"
    return kind, dict(votes)


def _detected_kind(row: dict, alleged: set[str]) -> str:
    """The kind alone. See `detected_kinds` for why the distribution matters."""
    return detected_kinds(row, alleged)[0]


def attribute(rec: dict, row: dict | None, in_corpus: bool) -> str:
    """ONE bucket per positive. Order matters: coverage first, then the
    harvest, then the detector."""
    from ..pubpeer import figures_agree
    if not in_corpus:
        return "not_in_corpus"
    if row is None or row.get("status") is None:
        return "no_pdf" if not (row or {}).get("has_pdf", True) else "not_run_this_sweep"
    if row.get("stamp_mismatch"):
        return "not_run_this_sweep"
    st = row["status"]
    if not st.get("ran"):
        sub = str(st.get("refusal_subtype") or "unspecified")
        if sub in _retain.TRACK_FAILURES:
            return f"track_failed:{sub}"
        return f"refused:{sub}"
    alleged = {str(f) for f in (rec.get("figures") or []) if f}
    if fired(row):
        if not alleged:
            return "examined_fired_no_figure_named"
        if figures_agree(alleged, figures_named(row)):
            return "hit"
        return "examined_fired_wrong_figure"
    if alleged:
        n, reasons, perc = _alleged_panel_state(row, alleged)
        if n == 0:
            return "alleged_figure_not_harvested"
        if sum(reasons.values()) >= n:
            top = reasons.most_common(1)[0][0]
            return f"alleged_figure_panels_excluded:{top}"
        # Withheld from the perceptual tiers but not from every tier: the byte
        # tiers still saw these panels and found nothing, which is a weaker
        # statement than "examined" and must not borrow its authority.
        if sum(reasons.values()) + sum(perc.values()) >= n and perc:
            top = perc.most_common(1)[0][0]
            return f"alleged_figure_panels_perceptually_withheld:{top}"
    return "examined_no_fire"


# ---------------------------------------------------------------------------
# The scorecard
# ---------------------------------------------------------------------------

def _rate(num: int, den: int) -> float | None:
    return (num / den) if den else None


# ---------------------------------------------------------------------------
# What figure-level recall would be by CHANCE
# ---------------------------------------------------------------------------

def _figure_key(label: str) -> tuple | None:
    """A figure label reduced to (supplementary, number): the figure
    granularity `figures_agree` matches at, panel letter dropped."""
    from ..pubpeer import figure_stem
    ref = figure_stem(str(label))
    return (ref[0], ref[1]) if ref else None


def _paper_figure_keys(paper_dir: Path | str | None) -> set[tuple]:
    """Every figure key the harvest placed a panel under, from the paper's
    `panels/panel_index.json`; empty when the index is unreadable."""
    if not paper_dir:
        return set()
    try:
        idx = json.loads((Path(paper_dir) / "panels" / "panel_index.json")
                         .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    out = set()
    for p in idx.get("panels") or []:
        for label in (p.get("figure_labels") or []) if isinstance(p, dict) else []:
            key = _figure_key(label)
            if key:
                out.add(key)
    return out


def poisson_binomial_tail(probabilities: list[float], k: int) -> float:
    """Exact P(X >= k) for X a sum of independent Bernoullis."""
    dist = [1.0]
    for p in probabilities:
        nxt = [0.0] * (len(dist) + 1)
        for i, q in enumerate(dist):
            nxt[i] += q * (1.0 - p)
            nxt[i + 1] += q * p
        dist = nxt
    return float(min(1.0, max(0.0, sum(dist[max(0, k):]))))


def figure_hit_chance(papers: Iterable[str], positives: dict, rows: dict,
                      buckets: dict) -> dict[str, Any]:
    """Expected figure-level hits if every paper's fired figures were drawn
    at random from that paper's own figures.

    WHY. A figure-level hit means a fired figure agrees with an alleged one.
    A paper whose detector fires on D of its N figures, A of which were
    alleged, agrees by chance with probability 1 - C(N-A, D) / C(N, D); on
    the Masliah baseline (f372b968, 2026-09-30) that sums to 10.85 over the
    fired papers against 11 observed. The hit SET is then mostly the luck of
    which figures fired, and a "lost" hit is not evidence of lost recall.

    N is the distinct figure keys of the paper (the panel index's
    `figure_labels`, the alleged figures and the detected ones), A the
    alleged keys, D the detected keys, all at the (supplementary, number)
    granularity `figures_agree` uses. Papers with D = 0 contribute zero and
    are counted. `p_at_least_observed` is the exact Poisson-binomial tail.
    """
    from math import comb
    per_paper: list[dict] = []
    probs: list[float] = []
    observed = 0
    unlabelled_fired = 0
    no_index = 0
    for name in sorted(papers):
        row = rows.get(name) or {}
        rec = positives.get(name) or {}
        detected = {k for k in (_figure_key(x) for x in figures_named(row)) if k}
        alleged = {k for k in (_figure_key(x) for x in rec.get("figures") or []) if k}
        if not detected:
            if fired(row):
                unlabelled_fired += 1
            continue
        harvested = _paper_figure_keys(row.get("dir"))
        if not harvested:
            no_index += 1
        n = len(harvested | alleged | detected)
        a, d = len(alleged), len(detected)
        p = 1.0 - comb(n - a, d) / comb(n, d) if n >= d else 1.0
        hit = buckets.get(name) == "hit"
        observed += hit
        probs.append(p)
        per_paper.append({"paper": name, "N": n, "A": a, "D": d,
                          "p_hit": round(p, 4), "hit": hit})
    expected = sum(probs)
    return {
        "papers_fired_with_figure": len(probs),
        "papers_fired_unlabelled": unlabelled_fired,
        "papers_without_panel_index": no_index,
        "observed_hits": observed,
        "expected_hits_by_chance": round(expected, 3),
        "lift": (round(observed / expected, 3) if expected else None),
        "p_at_least_observed": (round(poisson_binomial_tail(probs, observed), 4)
                                if probs else None),
        "per_paper": per_paper,
        "note": ("Chance model: the detector's D fired figures drawn uniformly "
                 "from the paper's N figures. Lift near 1 and a large p mean the "
                 "figure-hit SET carries little information about recall."),
    }


def _recall_block(num: int, den_examined: int, den_all: int,
                  examined_label: str, all_label: str) -> dict:
    return {"numerator": num,
            examined_label: den_examined, "rate_examined": _rate(num, den_examined),
            all_label: den_all, "rate_all": _rate(num, den_all)}


def score(corpus: str | Path, labels_path: str | Path, *,
          sweep_id: str | None = None, papers: Iterable[str] | None = None,
          reviews: bool = False, reviews_from: str | Path | None = None,
          figure_kinds: str | Path | None = None,
          image_review: str | Path | None = None,
          show: int = 25) -> dict[str, Any]:
    corpus = Path(corpus)
    payload = load_labels(labels_path)
    if image_review:
        apply_review(payload, image_review)
    if figure_kinds:
        apply_figure_kinds(payload, json.loads(Path(figure_kinds).read_text(encoding="utf-8")))
    labels = payload["labels"]
    rows = load_retained(corpus, sweep_id=sweep_id, papers=papers)
    corpus_names = set(rows)

    # WHICH MECHANISMS THIS SWEEP COULD REACH. Tier 5 is opt-in, so whether
    # an `intra_panel_clone` allegation is a miss or was never looked for is
    # a property of the RUN, not of the label. Read it from the stamp the
    # scored rows actually carry; with no stamp `reachable_mechanisms` fails
    # closed to the pairwise tiers.
    _scored_stamps = [r["sweep"] for r in rows.values()
                      if isinstance(r.get("sweep"), dict) and not r.get("stamp_mismatch")]
    reachable, reachable_basis = reachable_mechanisms(
        _scored_stamps[0].get("flags") if _scored_stamps else None)

    positives = {v["paper_dir"]: v for v in labels.values()
                 if v.get("is_image_integrity") and v.get("paper_dir")}
    positives_no_dir = [v for v in labels.values()
                        if v.get("is_image_integrity") and not v.get("paper_dir")]
    # CORRECTED IN PLACE: the visual review found that the figure in the PDF
    # we hold is NOT the one the sleuths annotated -- the publisher replaced
    # it after a correction. The allegation is real and the pixels are gone,
    # so the detector cannot be scored on it either way. Out of every recall
    # denominator, into its own attribution bucket. A paper whose state is
    # `unknown` stays in: unknown is not corrected.
    corrected = {n: positives.pop(n) for n in list(positives)
                 if positives[n].get("figure_state") == "corrected"}
    # A human-screened NEGATIVE is labelled but has no PubPeer entry, so it
    # is not "commented" -- `undiscussed_fired` keeps meaning what it says.
    commented = {v["paper_dir"] for v in labels.values()
                 if v.get("paper_dir") and not v.get("screened_clean")}

    buckets: dict[str, str] = {}
    for name, rec in positives.items():
        b = attribute(rec, rows.get(name), name in corpus_names)
        # A reviewed, out-of-scope positive is labelled as such rather than
        # as a detector miss -- but a HIT stays a hit: finding something the
        # sleuths flagged is worth recording however it was reached.
        if b != "hit" and paper_in_scope(rec, reachable) is False and \
                b.startswith(("examined", "alleged_figure")):
            b = "out_of_scope:" + ",".join(sorted({
                figure_mechanism(rec, f, reachable)[0]
                for f in (rec.get("figures") or [])}))
        buckets[name] = b
    attribution = Counter(buckets.values())
    attribution["not_in_corpus"] += len(positives_no_dir)
    n_positives = len(positives) + len(positives_no_dir)
    if corrected:
        attribution["corrected_in_place"] += len(corrected)
    assert sum(attribution.values()) == n_positives + len(corrected), \
        "buckets must sum to positives"

    examined = [n for n in positives if detector_ran(rows.get(n) or {})]
    # ---- what the detector could ever reach -----------------------------
    # A positive whose every alleged figure is a region cloned INSIDE one
    # panel, a match to a DIFFERENT paper, or a splice is not a miss of the
    # within-paper panel-pair detector; it is outside its reach by
    # construction. Counting those against it makes recall a measure of the
    # wrong thing and hides which capability is missing.
    in_scope = [n for n in positives if paper_in_scope(positives[n], reachable) is True]
    out_scope = [n for n in positives if paper_in_scope(positives[n], reachable) is False]
    unreviewed = [n for n in positives if paper_in_scope(positives[n], reachable) is None]
    examined_in_scope = [n for n in examined if n in set(in_scope)]

    def _in_scope_figs(rec: dict) -> set[str]:
        return {f for f in (rec.get("figures") or [])
                if figure_mechanism(rec, f, reachable)[1] is True}

    named_in_scope = [n for n in in_scope if _in_scope_figs(positives[n])]
    examined_named_in_scope = [n for n in examined_in_scope
                               if _in_scope_figs(positives[n])]
    named = [n for n in positives if positives[n].get("figures")]
    examined_named = [n for n in examined if positives[n].get("figures")]
    hits_fig = [n for n, b in buckets.items() if b == "hit"]
    from ..pubpeer import figures_agree as _agree
    hits_fig_in_scope = [n for n in examined_named_in_scope
                         if fired(rows[n]) and _agree(_in_scope_figs(positives[n]),
                                                      figures_named(rows[n]))]
    hits_paper_in_scope = [n for n in examined_in_scope if fired(rows[n])]
    hits_paper = [n for n in examined if fired(rows[n])]

    # per-kind recall: a positive contributes to each kind its figures name;
    # its hit counts for a kind when the detector named a figure of that kind
    from ..pubpeer import figures_agree
    by_kind: dict[str, dict] = {}
    kind_sources: Counter = Counter()
    def _kind_row(k: str) -> dict:
        # setdefault, not indexing: a reviewer's kind outside the declared
        # vocabulary must be REPORTED, never fatal. The first real review
        # pass used `autoradiograph` and the scorer died with a KeyError.
        return by_kind.setdefault(k, {"numerator": 0,
                                      "denominator_examined_named": 0,
                                      "denominator_all_named": 0})

    for k in KINDS:
        _kind_row(k)
    for name in named:
        rec = positives[name]
        kinds_here: dict[str, set[str]] = {}
        for fig in rec["figures"]:
            kind, src = figure_kind(rec, fig)
            kind_sources[src] += 1
            kinds_here.setdefault(kind, set()).add(fig)
        for kind, figs in kinds_here.items():
            row = _kind_row(kind)
            row["denominator_all_named"] += 1
            if name in examined:
                row["denominator_examined_named"] += 1
                if fired(rows[name]) and figures_agree(figs, figures_named(rows[name])):
                    row["numerator"] += 1
    for k, v in by_kind.items():
        v["rate_examined"] = _rate(v["numerator"], v["denominator_examined_named"])
        v["rate_all"] = _rate(v["numerator"], v["denominator_all_named"])
    by_kind["kind_source_counts"] = dict(kind_sources)

    # per DETECTED kind: the same split, keyed by what the learned panel
    # detector typed the alleged figure's panels as (majority class among
    # the indexed panels whose figure labels agree; "untyped" when none
    # carries a type, i.e. the sweep ran without --panel-detector learned).
    # This is the comment-text table's pixel-side twin: the two disagree
    # exactly where a sleuth's "blot" allegation sits on a figure the model
    # calls Microscopy, and a scorer that cannot show that cannot be trusted
    # with either kind vocabulary.
    by_det: dict[str, dict] = {}
    det_sources: Counter = Counter()
    det_panels: Counter = Counter()
    def _det_row(k: str) -> dict:
        return by_det.setdefault(k, {"numerator": 0,
                                     "denominator_examined_named": 0,
                                     "denominator_all_named": 0})
    for name in named:
        rec = positives[name]
        row_ = rows.get(name)
        alleged = {str(f) for f in rec["figures"] if f}
        kind = "not_examined"
        if row_ is not None and name in examined:
            kind, _votes = detected_kinds(row_, alleged)
            # The panels behind the call, so a reader can see whether a
            # `Microscopy` figure was unanimous or 4-to-1 over a blot.
            for _cls, _n in _votes.items():
                det_panels[_cls] += _n
        det_sources["detector" if kind not in ("untyped", "not_examined", "mixed")
                    else kind] += 1
        r = _det_row(kind)
        r["denominator_all_named"] += 1
        if name in examined:
            r["denominator_examined_named"] += 1
            if fired(rows[name]) and figures_agree(alleged, figures_named(rows[name])):
                r["numerator"] += 1
    by_det["panel_votes"] = dict(det_panels)
    for k, v in by_det.items():
        if k == "panel_votes":
            continue
        v["rate_examined"] = _rate(v["numerator"], v["denominator_examined_named"])
        v["rate_all"] = _rate(v["numerator"], v["denominator_all_named"])
    by_det["kind_source_counts"] = dict(det_sources)

    # fire rate over what ran under this sweep
    ran_rows = [r for r in rows.values() if detector_ran(r)]
    fired_rows = [r for r in ran_rows if fired(r)]
    per_tier: dict[str, dict] = {}
    for t in TIERS:
        papers_t = sum(1 for r in ran_rows
                       if any(g.get("kind") == t for g in evidence_groups(r)))
        groups_t = sum(1 for r in ran_rows for g in evidence_groups(r)
                       if g.get("kind") == t)
        rate = _rate(papers_t, len(ran_rows))
        per_tier[t] = {"papers": papers_t, "groups": groups_t, "rate": rate,
                       "format_alarm": bool(rate is not None
                                            and len(ran_rows) >= MIN_RAN_FOR_ALARM
                                            and rate > FORMAT_ALARM_RATE)}

    # figure labelling coverage of our own instrument
    n_groups = sum(len(evidence_groups(r)) for r in ran_rows)
    n_unlabelled = sum(1 for r in ran_rows for g in evidence_groups(r)
                       if not any(g.get("figure_labels") or []))

    # precision from human labels in the workbench -- SCOPED ONLY.
    # `IMGDUP-N` is a row number of one particular run. review_io keeps
    # legacy (1.x) verdicts unscoped because the run the reviewer saw cannot
    # be recovered; joining those to THIS run's numbering would file a
    # human's decision against a group they never looked at. MEASURED on
    # the first benchmark run (2026-09-02): 79 such labels joined to the
    # baseline sweep read as "1 true issue, 76 false positives" -- a number
    # about nothing. They are counted, shown, and not joined.
    precision: dict[str, Any] | None = None
    if reviews or reviews_from:
        counts: Counter = Counter()
        per_tier_p: dict[str, Counter] = {}
        labelled = 0
        unscoped = 0
        other_runs: Counter = Counter()
        # A FROZEN FIXTURE IS A DIFFERENT SOURCE FROM review.json, and on the
        # corpora this project actually reviews it is the ONLY source: the
        # workbench writes decisions to the shared database, and
        # The embargoed 2026-09 corpus holds 1,980 of them and ZERO review.json files.
        # Run with `--reviews` alone there and the scorecard reads
        # "labelled_groups: 0, precision: null" -- our plumbing gap rendered as
        # an absence of human labels.
        members: dict[tuple[str, frozenset], str] = {}
        parents: dict[tuple[str, frozenset], str] = {}
        ambiguous: Counter = Counter()
        joins: Counter = Counter()
        by_parent_only: Counter = Counter()
        parent_key = str
        if reviews_from:
            from .review_fixture import load as load_fixture
            from .review_fixture import parent_key as parent_key
            members, parents, ambiguous = fixture_decisions(
                load_fixture(Path(reviews_from)))
        for r in ran_rows:
            decs: dict[str, str] = {}
            if reviews:
                decs, n_unscoped, others = scoped_image_decisions(
                    Path(r["dir"]), sweep_id)
                unscoped += n_unscoped
                other_runs.update(others)
            ids = imgdup_ids(r) if decs else {}
            # The fixture keys papers by their corpus-relative dir (what the
            # database stores); `row["paper"]` is the directory NAME, and they
            # coincide only for a flat corpus. Resolve against the corpus root
            # so a nested layout joins too.
            try:
                paper_rel = Path(r["dir"]).resolve().relative_to(corpus.resolve()).as_posix()
            except ValueError:
                paper_rel = str(r.get("paper") or Path(r["dir"]).name)
            for gi, g in enumerate(r["groups"]):
                dec = None
                if decs:
                    fid = ids.get(gi)
                    if fid is not None and fid in decs:
                        dec = decs[fid]
                        joins["review_json"] += 1
                if dec is None and reviews_from:
                    uids = [str(u) for u in (g.get("panels") or [])]
                    dec = members.get((paper_rel, frozenset(uids)))
                    if dec is not None:
                        joins["fixture_by_members"] += 1
                    else:
                        # PARENT-KEY JOINS ARE COUNTED, NOT SCORED. A parent
                        # set is coarser than a group: MEASURED on
                        # the embargoed 2026-09 corpus, the 1,980 labelled groups reduce
                        # to 923 distinct parent sets, and extending those
                        # decisions by parent key would attach Dan's verdicts
                        # to 1,842 FURTHER groups he never opened -- the same
                        # error as the 79 cross-run labels this block already
                        # refuses to join. Kept separate so a cross-splitter
                        # arm can still read it deliberately.
                        loose = parents.get(
                            (paper_rel, frozenset(parent_key(u) for u in uids)))
                        if loose is not None:
                            joins["fixture_parent_key_only"] += 1
                            by_parent_only[
                                "true_issue" if loose == "true_issue" else
                                "false_positive" if loose in FP_DECISIONS else
                                str(loose)] += 1
                if dec is None:
                    continue
                labelled += 1
                key = ("true_issue" if dec == "true_issue" else
                       "false_positive" if dec in FP_DECISIONS else
                       "unsure" if dec == "unsure" else f"other:{dec}")
                counts[key] += 1
                per_tier_p.setdefault(str(g.get("kind")), Counter())[key] += 1
        tp, fp = counts["true_issue"], counts["false_positive"]
        sources = []
        if reviews:
            sources.append("review.json image decisions scoped to run "
                           + _retain.V2_DIRNAME
                           + (f" or {sweep_id}" if sweep_id else ""))
        if reviews_from:
            sources.append(f"frozen fixture {Path(reviews_from).name} "
                           f"({len(members)} groups by member uids, "
                           f"{len(parents)} by parent keys), joined by CONTENT")
        precision = {
            "source": "; ".join(sources),
            "unscoped_legacy_labels": unscoped,
            "labels_on_other_runs": dict(other_runs),
            # HOW each label joined, never a single total: a fixture that
            # joined nothing and a corpus with no labels look identical in a
            # bare count, and only one of them is a broken measurement.
            "joined_by": dict(joins),
            "fixture_rows": len(members) if reviews_from else None,
            "fixture_unjoined_rows": (len(members) - joins["fixture_by_members"]
                                      if reviews_from else None),
            "fixture_ambiguous_parent_keys": dict(ambiguous),
            # Groups whose parent streams carry a decision but whose own
            # member set does not. NOT part of `precision` above: a coarser
            # key attaches a verdict to groups the reviewer never opened. Read
            # it when comparing two splitters, where no member set can match.
            "parent_key_only": (
                {"groups": sum(by_parent_only.values()),
                 "by_decision": dict(by_parent_only),
                 "note": ("counted, never scored: a parent-stream set is "
                          "coarser than a group, so these are decisions on "
                          "OTHER groups of the same figures")}
                if reviews_from else None),
            "labelled_groups": labelled, "true_issue": tp, "false_positive": fp,
            "unsure": counts["unsure"],
            "precision": _rate(tp, tp + fp),
            "per_tier": {t: {"true_issue": c["true_issue"],
                             "false_positive": c["false_positive"],
                             "unsure": c["unsure"],
                             "precision": _rate(c["true_issue"],
                                                c["true_issue"] + c["false_positive"])}
                         for t, c in per_tier_p.items()},
            "unlabelled_fired_groups": n_groups - labelled,
        }
    # The same labels as NEGATIVES, matched by durable pair identity (parent
    # stream + crop rectangle) so they survive a splitter change; see
    # `review_negatives`. Read-only on the corpus; the labelled crops are
    # re-derived from the retained parent PNGs of THIS corpus.
    review_negatives: dict[str, Any] | None = None
    if reviews_from:
        from . import review_negatives as _negatives
        from .review_fixture import load as _load_fixture
        fixture_rows = _load_fixture(Path(reviews_from))
        resolution = _negatives.resolve_fixture(fixture_rows, corpus)
        review_negatives = _negatives.score(fixture_rows, ran_rows)
        review_negatives["resolution"] = resolution
        review_negatives["fixture"] = Path(reviews_from).name

    # ---- human-SCREENED negatives (Berrio 2025) ----------------------------
    # A paper the review's authors examined and did not flag. Still not proof
    # of a clean paper -- screeners miss things -- so a fire here is an UPPER
    # BOUND on a false positive. Uncertain and contested papers are counted
    # and kept out; a paper we never obtained is "not examined", not clean.
    screened_negatives: dict[str, Any] | None = None
    if any(v.get("screened_clean") or v.get("status") in ("uncertain", "contested_negative")
           for v in labels.values()):
        neg = [v for v in labels.values() if v.get("screened_clean")]
        neg_dirs = [v["paper_dir"] for v in neg if v.get("paper_dir")]
        ex_neg = [n for n in neg_dirs if detector_ran(rows.get(n) or {})]
        fired_neg = [n for n in ex_neg if fired(rows[n])]
        ev_by_tier: Counter = Counter()
        ctx_by_kind: Counter = Counter()
        fired_neg_by_tier: Counter = Counter()
        for n in ex_neg:
            kinds_here = set()
            for g in rows[n].get("groups") or []:
                if g.get("duplication_evidence") is False:
                    ctx_by_kind[str(g.get("kind"))] += 1
                else:
                    ev_by_tier[str(g.get("kind"))] += 1
                    kinds_here.add(str(g.get("kind")))
            fired_neg_by_tier.update(kinds_here)

        def _why_not(v: dict) -> str:
            n = v.get("paper_dir")
            if not n:
                return "not_obtained:" + str(v.get("not_obtained_reason") or "unknown")
            row = rows.get(n)
            if row is None or row.get("status") is None:
                return "not_run_this_sweep"
            if row.get("stamp_mismatch"):
                return "not_run_this_sweep"
            return "refused:" + str((row["status"] or {}).get("refusal_subtype") or "unspecified")

        by_split_neg: dict[str, dict] = {}
        for v in neg:
            sp = str(v.get("split") or "none")
            row_ = by_split_neg.setdefault(sp, {"papers": 0, "examined": 0, "fired": 0})
            row_["papers"] += 1
            if v.get("paper_dir") in set(ex_neg):
                row_["examined"] += 1
                row_["fired"] += v["paper_dir"] in set(fired_neg)
        for row_ in by_split_neg.values():
            row_["fire_rate"] = _rate(row_["fired"], row_["examined"])
        screened_negatives = {
            "note": ("papers the label source's human screeners examined and did "
                     "not flag. A fire here is an UPPER BOUND on a false positive: "
                     "screeners miss things. Uncertain and contested papers and "
                     "papers whose PubPeer status is unknown are excluded."),
            "papers": len(neg),
            "examined": len(ex_neg),
            "fired": len(fired_neg),
            "fire_rate": _rate(len(fired_neg), len(ex_neg)),
            "fired_papers_by_tier": dict(fired_neg_by_tier.most_common()),
            "evidence_groups_by_tier": dict(ev_by_tier.most_common()),
            "context_groups_by_kind": dict(ctx_by_kind.most_common()),
            "not_examined_by_reason": dict(Counter(
                _why_not(v) for v in neg if v.get("paper_dir") not in set(ex_neg)).most_common()),
            "excluded": {
                "uncertain": sum(v.get("status") == "uncertain" for v in labels.values()),
                "contested_negative": sum(v.get("status") == "contested_negative"
                                          for v in labels.values()),
                "pubpeer_lookup_unknown": sum(bool(v.get("pubpeer_lookup_unknown"))
                                              and v.get("status") == "screened_clean"
                                              for v in labels.values()),
            },
            "by_split": by_split_neg,
            "fired_papers": [
                {"paper": n, "split": (next((v for v in neg if v.get("paper_dir") == n), {})
                                       .get("split")),
                 "groups": len(evidence_groups(rows[n])),
                 "tiers": dict(Counter(str(g.get("kind")) for g in evidence_groups(rows[n]))),
                 "figures": sorted(figures_named(rows[n]))}
                for n in sorted(fired_neg)][:max(0, show)] if show else [],
        }

    # ---- recall split by label fields (Berrio: split, Bik type, blot) -------
    recall_by_label_field: dict[str, Any] | None = None
    all_pos = list(positives.values()) + positives_no_dir
    fields = [f for f in LABEL_SPLIT_FIELDS if any(f in v for v in all_pos)]
    if fields:
        examined_set = set(examined)
        recall_by_label_field = {}
        for f in fields:
            table: dict[str, dict] = {}
            for v in all_pos:
                val = str(v.get(f))
                n = v.get("paper_dir")
                t = table.setdefault(val, {"paper_hits": 0, "paper_examined": 0,
                                           "paper_all": 0, "figure_hits": 0,
                                           "figure_examined_named": 0,
                                           "figure_all_named": 0})
                t["paper_all"] += 1
                t["figure_all_named"] += bool(v.get("figures"))
                if n in positives and n in examined_set:
                    t["paper_examined"] += 1
                    t["paper_hits"] += fired(rows[n])
                    if v.get("figures"):
                        t["figure_examined_named"] += 1
                        t["figure_hits"] += buckets.get(n) == "hit"
            for t in table.values():
                t["paper_rate_examined"] = _rate(t["paper_hits"], t["paper_examined"])
                t["figure_rate_examined"] = _rate(t["figure_hits"], t["figure_examined_named"])
            recall_by_label_field[f] = dict(sorted(table.items()))

    undiscussed = sorted(r["paper"] for r in fired_rows if r["paper"] not in commented)

    # ---- the adjudicator, audited against the sleuths -------------------
    # The adjudicator may only DOWNGRADE, so its one failure is wrongly
    # CLEARING a real finding, and PubPeer positives are the only place that
    # is visible: a paper every one of whose fired groups was explained away
    # while Bik or Schrag had flagged it. Recall is therefore reported BEFORE
    # and AFTER adjudication, and the papers the adjudicator handed back as
    # fine are listed by name.
    adjudicated_rows = [r for r in ran_rows if any(
        isinstance(g.get("adjudication"), dict) for g in r.get("groups") or [])]
    from ..pubpeer import figures_agree as _fa
    hits_paper_pre = [n for n in examined if fired_pre(rows[n])]
    hits_fig_pre = [n for n in examined_named
                    if fired_pre(rows[n]) and _fa(set(positives[n]["figures"]),
                                                  figures_named(rows[n], pre=True))]
    false_clears = sorted(n for n in examined
                          if fired_pre(rows[n]) and not fired(rows[n]))
    models_seen: Counter = Counter()
    # PER MODEL SET, not blended. MEASURED 2026-09-02 on this corpus: codex
    # alone cleared 66% of the groups it judged, the claude+codex pair
    # (both must clear) 21%. One averaged number would describe neither,
    # and a reader deciding how much to trust a "cleared" group needs to
    # know which of the two produced it.
    by_set: dict[str, dict] = {}
    # WHAT THE CLEAR RESTED ON. A verdict record written before v1.17.0 has
    # none of these fields, and absent is NOT zero: it reads "not recorded",
    # so a mixed corpus cannot silently report old clears as unquoted ones.
    text_basis: dict[str, Counter] = {}
    demotions: Counter = Counter()
    reported_source: Counter = Counter()
    for r in adjudicated_rows:
        judged_sets: set[str] = set()
        for g in r.get("groups") or []:
            adj = g.get("adjudication")
            if not isinstance(adj, dict):
                continue
            cat = str(adj.get("category") or "none")
            text_basis.setdefault(cat, Counter())[
                str(adj.get("quote_context") or "not recorded")] += 1
            why = str(adj.get("demoted_because") or "")
            if why:
                demotions[why[:60]] += 1
            fr = adj.get("figures_reported")
            if fr is None:
                reported_source["not recorded"] += 1
            elif not fr:
                reported_source["empty"] += 1
            else:
                for entry in fr:
                    if isinstance(entry, dict):
                        reported_source[str(entry.get("source") or "?")] += 1
            models = tuple((adj.get("combined") or {}).get("models") or [])
            for m in models:
                models_seen[m] += 1
            key = " + ".join(models) or "unknown"
            judged_sets.add(key)
            row = by_set.setdefault(key, {"papers": 0, "groups": 0, "cleared": 0,
                                          "papers_fully_cleared": 0})
            row["groups"] += 1
            if adj.get("verdict") == "explained" and g.get("duplication_evidence") is False:
                row["cleared"] += 1
        for key in judged_sets:
            by_set[key]["papers"] += 1
            if not evidence_groups(r):
                by_set[key]["papers_fully_cleared"] += 1
    for row in by_set.values():
        row["clear_rate"] = _rate(row["cleared"], row["groups"])
    adjudication_block = {
        "papers_adjudicated": len(adjudicated_rows),
        "models": dict(models_seen),
        "by_model_set": by_set,
        "groups_cleared": sum(len(cleared_groups(r)) for r in adjudicated_rows),
        "groups_standing": sum(len(evidence_groups(r)) for r in adjudicated_rows),
        "positives_fully_cleared": len(false_clears),
        "positives_fully_cleared_papers": false_clears,
        "positives_fired_pre": len(hits_paper_pre),
        "text_basis": {k: dict(v) for k, v in sorted(text_basis.items())},
        "demotions": dict(demotions.most_common()),
        "figures_reported_source": dict(reported_source.most_common()),
        "note": ("a PubPeer positive whose every fired group was explained "
                 "away is a FALSE CLEAR candidate: the sleuths saw something "
                 "on that paper. The figure they named may still differ from "
                 "the one that fired; see missed_papers."),
    } if adjudicated_rows else None
    # ---- recall BY ALLEGED MECHANISM --------------------------------------
    # Each mechanism scored against the tiers that can actually produce it.
    # An aggregate recall number hides a tier that finds nothing: on the
    # Masliah corpus the pairwise tiers reached 34.5% of alleged figures
    # while the clone tier reached 0 of 51, and the pooled figure is 21.6%.
    by_mech: dict[str, dict] = {}
    for _m, _tiers in TIERS_FOR_MECHANISM.items():
        _papers = [n for n, r in positives.items()
                   if any(e.get("mechanism") == _m
                          for e in (r.get("figure_review") or {}).values()
                          if isinstance(e, dict))]
        _ex = [n for n in _papers if n in rows and detector_ran(rows[n])]
        _figs = {n: {f for f, e in (positives[n].get("figure_review") or {}).items()
                     if isinstance(e, dict) and e.get("mechanism") == _m}
                 for n in _ex}
        _ph = _fh = 0
        for n in _ex:
            _named = figures_named_by_tiers(rows[n], _tiers)
            if _named:
                _ph += 1
                if _agree(_figs[n], _named):
                    _fh += 1
        _not_ex = [n for n in _papers if n not in _ex]
        by_mech[_m] = {
            "tiers": list(_tiers),
            "reachable_this_sweep": _m in reachable,
            "papers_alleged": len(_papers),
            "papers_examined": len(_ex),
            "papers_not_examined": len(_not_ex),
            "not_examined_by_reason": dict(Counter(
                str((rows[n].get("status") or {}).get("refusal_subtype"))
                if n in rows else "not_in_corpus" for n in _not_ex).most_common()),
            "figures_alleged": sum(len(v) for v in _figs.values()),
            "paper_level": _recall_block(_ph, len(_ex), len(_papers),
                                         "denominator_examined", "denominator_all"),
            "figure_level": _recall_block(_fh, len(_ex), len(_papers),
                                          "denominator_examined", "denominator_all"),
        }

    sweep_ids_seen = sorted({str(r.get("sweep_id")) for r in rows.values()
                             if r.get("sweep_id")})
    stamps = [r["sweep"] for r in rows.values() if isinstance(r.get("sweep"), dict)
              and not r.get("stamp_mismatch")]
    distinct_keys = {stamp_key(st) for st in stamps}
    detector = (stamps[0].get("detector") if stamps else None)
    flags = (stamps[0].get("flags") if stamps else None)

    missed = [{"paper": n, "bucket": b, "figures": positives[n].get("figures") or [],
               "detected": sorted(figures_named(rows[n])) if n in rows else []}
              for n, b in sorted(buckets.items()) if b != "hit"]

    import hashlib
    card = {
        "image_benchmark_scorecard_version": SCORECARD_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus": str(corpus),
        "labels_file": str(labels_path),
        "labels_sha256": hashlib.sha256(Path(labels_path).read_bytes()).hexdigest(),
        "sweep_id": sweep_id,
        # MIXED means the scored rows disagree on detector or flags -- two
        # answers that are not comparable are being averaged. Several sweep
        # ids with one key is not mixed; that is resume working.
        "mixed_stamps": len(distinct_keys) > 1,
        "sweep_ids_seen": sweep_ids_seen,
        "detector": detector,
        "flags": flags,
        "populations": {
            "papers_in_corpus": len(rows),
            "ran": len(ran_rows),
            "refused": sum(1 for r in rows.values() if r.get("status")
                           and not r["status"].get("ran")
                           and str(r["status"].get("refusal_subtype")) not in _retain.TRACK_FAILURES),
            "failed": sum(1 for r in rows.values() if r.get("status")
                          and str(r["status"].get("refusal_subtype")) in _retain.TRACK_FAILURES),
            "never_swept": sum(1 for r in rows.values() if r.get("status") is None),
            "stamp_mismatch": sum(1 for r in rows.values() if r.get("stamp_mismatch")),
            "positives": n_positives,
            "positives_corrected_in_place": len(corrected),
            "positives_with_named_figure": len(named),
            "positives_examined": len(examined),
            "positives_examined_with_named_figure": len(examined_named),
            "unknown_pubpeer_status": int(payload.get("n_unknown") or 0),
        },
        "recall": {
            "figure_level_PRIMARY": _recall_block(
                len(hits_fig), len(examined_named), len(named),
                "denominator_examined_named", "denominator_all_named"),
            # What the PRIMARY numerator would be by chance, over the same
            # examined-named papers. Measured on the 2026-09-30 baseline:
            # 10.85 expected, 11 observed -- chance level.
            "figure_level_chance": figure_hit_chance(examined_named, positives,
                                                     rows, buckets),
            "paper_level": _recall_block(
                len(hits_paper), len(examined), n_positives,
                "denominator_examined", "denominator_all"),
            # Before the adjudicator: what the detector alone found. Equal to
            # the lines above on an unadjudicated sweep.
            "figure_level_pre_adjudication": _recall_block(
                len(hits_fig_pre), len(examined_named), len(named),
                "denominator_examined_named", "denominator_all_named"),
            "paper_level_pre_adjudication": _recall_block(
                len(hits_paper_pre), len(examined), n_positives,
                "denominator_examined", "denominator_all"),
            # IN SCOPE: only the positives a within-paper panel-pair
            # detector could reach, per the visual review of the sleuths'
            # own annotated images. Null until a review is supplied.
            "figure_level_in_scope": _recall_block(
                len(hits_fig_in_scope), len(examined_named_in_scope),
                len(named_in_scope), "denominator_examined_named",
                "denominator_all_named") if in_scope else None,
            "paper_level_in_scope": _recall_block(
                len(hits_paper_in_scope), len(examined_in_scope),
                len(in_scope), "denominator_examined",
                "denominator_all") if in_scope else None,
        },
        "scope": {
            "reviewed": len(in_scope) + len(out_scope),
            "in_scope": len(in_scope), "out_of_scope": len(out_scope),
            "unreviewed": len(unreviewed),
            # WHAT "IN SCOPE" MEANT FOR THIS SCORECARD. It is a property of
            # the run, not of the labels: tier 5 is opt-in, so the same
            # allegation is a miss in one sweep and was-never-looked-for in
            # another. Both the set and how it was decided are recorded, so
            # two scorecards are never silently compared across it.
            "reachable_mechanisms": sorted(reachable),
            "reachable_basis": reachable_basis,
            "in_scope_means": (
                "at least one alleged figure has a mechanism this sweep could "
                "reach (" + ", ".join(sorted(reachable)) + ")"
                + ("; read from the flags the scored rows ran with"
                   if reachable_basis == "sweep_flags" else
                   "; NO sweep stamp was available, so the opt-in tiers are "
                   "assumed NOT to have run -- an absent flag is not evidence "
                   "that a tier ran")),
            "review": payload.get("review"),
            **(review_summary(payload) if payload.get("review") else {}),
        },
        "adjudication": adjudication_block,
        "recall_by_mechanism": by_mech,
        "recall_by_kind": by_kind,
        "recall_by_detected_kind": by_det,
        # Whether the panel typer ran at all. Reported beside the fire rate
        # because a chart-heavy fire rate means opposite things depending on it.
        "panel_typing": typing_state(ran_rows),
        "fire_rate": {
            "denominator": "papers where the detector ran"
                           + (f" under sweep {sweep_id}" if sweep_id else ""),
            "ran": len(ran_rows), "fired": len(fired_rows),
            "rate": _rate(len(fired_rows), len(ran_rows)),
            "per_tier": per_tier,
            "format_alarm_threshold": FORMAT_ALARM_RATE,
            "min_ran_for_alarm": MIN_RAN_FOR_ALARM,
            "any_alarm": any(v["format_alarm"] for v in per_tier.values()),
        },
        "miss_attribution": dict(sorted(attribution.items())),
        "missed_papers": missed[:max(0, show)] if show else missed,
        "figure_labelling": {"fired_groups": n_groups,
                             "fired_groups_without_figure_label": n_unlabelled},
        "precision": precision,
        "review_negatives": review_negatives,
        "cross_paper_review": cross_paper_review_block(corpus),
        "undiscussed_fired": {"count": len(undiscussed),
                              "papers": undiscussed[:max(0, show)],
                              "note": "NOT false positives by construction: "
                                      "PubPeer's silence is not a clean bill "
                                      "of health"},
        "caveat": str(payload.get("caveat") or ""),
        "screened_negatives": screened_negatives,
        "recall_by_label_field": recall_by_label_field,
    }
    assert set(card) == set(SCORECARD_KEYS), set(card) ^ set(SCORECARD_KEYS)
    return card


def cross_paper_review_block(corpus: str | Path) -> dict[str, Any]:
    """Human decisions on CROSS-paper pairs, from the corpus ledger.

    A within-paper decision lives in one paper's `review.json` and joins the
    precision block above by `IMGDUP-N`. A cross-paper pair has two homes, so
    `image_review.write_decision` writes both papers' `review.json` AND one
    line in `<corpus>/.image_track/image_review.jsonl`; this block reads the
    ledger, the one place a pair is counted once. No PubPeer denominator
    exists for pairs (a commenter reads one paper at a time), so this is a
    decision tally, not a recall figure, and it says so."""
    from ..image_review import read_ledger
    ledger = read_ledger(Path(corpus))
    pairs = {k: v for k, v in ledger.items() if str(k).startswith("cross:")}
    counts: Counter = Counter(str(v.get("decision") or "") for v in pairs.values())
    tp = counts.get("true_issue", 0)
    fp = sum(counts.get(k, 0) for k in FP_DECISIONS)
    return {
        "source": ".image_track/image_review.jsonl (last record per pair)",
        "decided_pairs": len(pairs),
        "true_issue": tp,
        "false_positive": fp,
        "unsure": counts.get("unsure", 0),
        "precision": _rate(tp, tp + fp),
        "true_issue_pairs": sorted(k for k, v in pairs.items() if v.get("decision") == "true_issue"),
        "note": "a decision tally over pairs a human opened, not recall: "
                "PubPeer has no cross-paper denominator",
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _chance_lines(chance: dict | None) -> list[str]:
    """The chance expectation beside the PRIMARY number; nothing for a
    scorecard written before it existed."""
    if not isinstance(chance, dict):
        return []
    p = chance.get("p_at_least_observed")
    return [f"  - By chance (fired figures drawn at random from each paper's "
            f"own figures): {chance['expected_hits_by_chance']} expected over "
            f"{chance['papers_fired_with_figure']} fired paper(s) with a "
            f"labelled figure, {chance['observed_hits']} observed; lift "
            f"{chance.get('lift')}, P(X >= observed) = "
            f"{'n/a' if p is None else f'{p:.3f}'}"
            + (f"; {chance['papers_fired_unlabelled']} fired paper(s) named no "
               "figure" if chance.get("papers_fired_unlabelled") else "") + "."]


def render_markdown(card: dict) -> str:
    p = card["populations"]
    rf = card["recall"]["figure_level_PRIMARY"]
    rp = card["recall"]["paper_level"]
    fr = card["fire_rate"]
    lines = [
        f"# Image benchmark scorecard — {card['generated_at']}",
        "",
        f"Corpus `{card['corpus']}`; labels `{card['labels_file']}` "
        f"(sha256 {card['labels_sha256'][:12]}); sweep "
        f"`{card['sweep_id'] or 'ANY'}`"
        + (" — **MIXED STAMPS**: results from several sweeps are being "
           "scored together: " + ", ".join(card["sweep_ids_seen"])
           if card["mixed_stamps"] else ""),
        "",
        f"> {card['caveat']}",
        "",
        "## Recall",
        "",
        f"- **Figure-level (PRIMARY)**: {rf['numerator']} of "
        f"{rf['denominator_examined_named']} examined positives with a named "
        f"figure = {_pct(rf['rate_examined'])}; of ALL "
        f"{rf['denominator_all_named']} positives with a named figure = "
        f"{_pct(rf['rate_all'])}.",
        *_chance_lines(card["recall"].get("figure_level_chance")),
        f"- Paper-level: {rp['numerator']} of {rp['denominator_examined']} "
        f"examined positives = {_pct(rp['rate_examined'])}; of ALL "
        f"{rp['denominator_all']} positives = {_pct(rp['rate_all'])} "
        "(the honest headline: coverage gaps count against us).",
        "",
    ]
    sc = card.get("scope") or {}
    if sc.get("reviewed"):
        rfi = card["recall"].get("figure_level_in_scope")
        rpi = card["recall"].get("paper_level_in_scope")
        lines += [
            f"- **In scope** ({sc['in_scope']} of {sc['reviewed']} reviewed "
            f"positives; {sc['out_of_scope']} out of scope, "
            f"{sc['unreviewed']} unreviewed): figure-level "
            + (f"{rfi['numerator']} of {rfi['denominator_examined_named']} = "
               f"{_pct(rfi['rate_examined'])}" if rfi else "n/a")
            + "; paper-level "
            + (f"{rpi['numerator']} of {rpi['denominator_examined']} = "
               f"{_pct(rpi['rate_examined'])}" if rpi else "n/a")
            + f". {sc['in_scope_means']}.",
            "",
            "Alleged mechanisms, from the visual review of the sleuths' own "
            "annotated images: "
            + (", ".join(f"{k} {v}" for k, v in
                         sorted((sc.get("mechanisms") or {}).items())) or "none")
            + ".",
        ]
    adj = card.get("adjudication")
    if adj:
        rpf = card["recall"]["figure_level_pre_adjudication"]
        rpp = card["recall"]["paper_level_pre_adjudication"]
        lines += [
            f"- Before adjudication: figure-level {rpf['numerator']} of "
            f"{rpf['denominator_examined_named']} = {_pct(rpf['rate_examined'])}; "
            f"paper-level {rpp['numerator']} of {rpp['denominator_examined']} = "
            f"{_pct(rpp['rate_examined'])}.",
            "",
            "## Adjudicator audit",
            "",
            f"{adj['papers_adjudicated']} paper(s) adjudicated by "
            + (", ".join(f"{k} ({v} groups)" for k, v in sorted(adj['models'].items())) or "?")
            + f"; {adj['groups_cleared']} group(s) cleared, {adj['groups_standing']} standing. "
            f"**PubPeer positives fully cleared: {adj['positives_fully_cleared']} of "
            f"{adj['positives_fired_pre']} that had fired.** {adj['note']}",
            "",
            "| judges | papers | groups | cleared | clear rate | papers fully cleared |",
            "|---|---|---|---|---|---|",
        ]
        for key, v in sorted((adj.get("by_model_set") or {}).items()):
            lines.append(f"| {key} | {v['papers']} | {v['groups']} | {v['cleared']} | "
                         f"{_pct(v['clear_rate'])} | {v['papers_fully_cleared']} |")
        lines += ["", "A single judge and a require-all pair are NOT the same "
                  "instrument: with require-all, extra judges can only clear "
                  "less. Read a cleared group beside the row that produced it."]
        if adj.get("text_basis"):
            lines += ["", "### What each verdict rested on", "",
                      "`quote_context` is where the quote was located: the caption "
                      "of a figure in the group, a sentence citing it, the Methods, "
                      "elsewhere in the paper, absent, or `not recorded` for a "
                      "verdict written before the check existed.", "",
                      "| category | quote_context | n |", "|---|---|---|"]
            for cat, counts in adj["text_basis"].items():
                for ctxt, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                    lines.append(f"| {cat} | {ctxt} | {n} |")
        if adj.get("figures_reported_source"):
            lines += ["", "Where the judge read what each figure reports: "
                      + ", ".join(f"{k} {v}" for k, v
                                  in adj["figures_reported_source"].items()) + "."]
        if adj.get("demotions"):
            lines += ["", "### Demoted, and why", "", "| reason | n |", "|---|---|"]
            for why, n in adj["demotions"].items():
                lines.append(f"| {why} | {n} |")
        lines += [f"- {n}" for n in adj["positives_fully_cleared_papers"][:25]]
    lines += [
        "",
        "## Populations",
        "",
        "| | n |", "|---|---|",
    ]
    for k, v in p.items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Miss attribution (one bucket per positive; sums to "
              f"{p['positives']})", "", "| bucket | n |", "|---|---|"]
    for k, v in card["miss_attribution"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Recall by figure kind", "",
              "| kind | hits | examined named | all named | rate examined | rate all |",
              "|---|---|---|---|---|---|"]
    for k in [x for x in card["recall_by_kind"] if x != "kind_source_counts"]:
        v = card["recall_by_kind"][k]
        lines.append(f"| {k} | {v['numerator']} | {v['denominator_examined_named']} | "
                     f"{v['denominator_all_named']} | {_pct(v['rate_examined'])} | "
                     f"{_pct(v['rate_all'])} |")
    ks = card["recall_by_kind"].get("kind_source_counts") or {}
    lines.append("")
    lines.append("Kind sources, per alleged figure: "
                 + (", ".join(f"{k} {v}" for k, v in sorted(ks.items())) or "none")
                 + " — a `heuristic` kind is a regex over the comment text; "
                 "`none` means the label file predates kinds.")
    det = card.get("recall_by_detected_kind") or {}
    lines += ["", "## Recall by DETECTED kind (learned panel detector)", "",
              "| detected kind | hits | examined named | all named | rate examined | rate all |",
              "|---|---|---|---|---|---|"]
    _not_rows = ("kind_source_counts", "panel_votes")
    for k in [x for x in det if x not in _not_rows]:
        v = det[k]
        lines.append(f"| {k} | {v['numerator']} | {v['denominator_examined_named']} | "
                     f"{v['denominator_all_named']} | {_pct(v['rate_examined'])} | "
                     f"{_pct(v['rate_all'])} |")
    pv = det.get("panel_votes") or {}
    lines.append("")
    lines.append("Typed PANELS behind those figures: "
                 + (", ".join(f"{k} {v}" for k, v in sorted(pv.items())) or "none")
                 + " — a figure row is one allegation, so these counts show "
                   "whether a `Microscopy` figure was unanimous or a plurality "
                   "over panels of another class. A figure carrying more than "
                   "one class is `mixed`, never its plurality: the labels are "
                   "figure-level, so there is no way to know which class the "
                   "allegation is about.")
    ds = det.get("kind_source_counts") or {}
    lines.append("")
    lines.append("Detected kinds, per positive: "
                 + (", ".join(f"{k} {v}" for k, v in sorted(ds.items())) or "none")
                 + " — the majority `panel_type` the ONNX detector gave the alleged "
                 "figure's panels; `untyped` means the sweep ran without "
                 "`--panel-detector learned` (or typed nothing there), never that "
                 "the figure has no kind.")
    lines += ["", "## Fire rate", "",
              f"Denominator: {fr['denominator']}. {fr['fired']} of {fr['ran']} = "
              f"{_pct(fr['rate'])}."
              + ("" if fr["ran"] >= fr["min_ran_for_alarm"] else
                 f" (fewer than {fr['min_ran_for_alarm']} ran: no alarm evaluated)"),
              "", "| tier | papers | groups | rate | alarm |", "|---|---|---|---|---|"]
    for t, v in fr["per_tier"].items():
        lines.append(f"| {t} | {v['papers']} | {v['groups']} | {_pct(v['rate'])} | "
                     f"{'**FORMAT ALARM**' if v['format_alarm'] else ''} |")
    fl = card["figure_labelling"]
    lines += ["", f"Fired groups: {fl['fired_groups']}; without any figure label: "
              f"{fl['fired_groups_without_figure_label']} (our own instrument caps "
              "figure-level recall by this much)."]
    sn = card.get("screened_negatives")
    if sn:
        lines += ["", "## Human-screened negatives", "",
                  f"> {sn['note']}", "",
                  f"**{sn['fired']} of {sn['examined']} examined screened-clean papers "
                  f"fired = {_pct(sn['fire_rate'])}** ({sn['papers']} labelled; not "
                  "examined: " + (", ".join(f"{k} {v}" for k, v in
                                           sn["not_examined_by_reason"].items()) or "none")
                  + "; excluded: " + ", ".join(f"{k} {v}" for k, v in sn["excluded"].items())
                  + ").", "",
                  "Fired papers by tier: " + (", ".join(
                      f"{k} {v}" for k, v in sn["fired_papers_by_tier"].items()) or "none")
                  + ". Context groups already suppressed on these papers: " + (", ".join(
                      f"{k} {v}" for k, v in sn["context_groups_by_kind"].items()) or "none")
                  + ".", "",
                  "| split | papers | examined | fired | fire rate |", "|---|---|---|---|---|"]
        for k, v in sn["by_split"].items():
            lines.append(f"| {k} | {v['papers']} | {v['examined']} | {v['fired']} | "
                         f"{_pct(v['fire_rate'])} |")
    rbf = card.get("recall_by_label_field")
    if rbf:
        lines += ["", "## Recall by label field", ""]
        for f, table in rbf.items():
            lines += [f"### {f}", "",
                      "| value | paper hits / examined (all) | figure hits / examined named (all named) |",
                      "|---|---|---|"]
            for val, t in table.items():
                lines.append(
                    f"| {val} | {t['paper_hits']} / {t['paper_examined']} "
                    f"({t['paper_all']}) = {_pct(t['paper_rate_examined'])} | "
                    f"{t['figure_hits']} / {t['figure_examined_named']} "
                    f"({t['figure_all_named']}) = {_pct(t['figure_rate_examined'])} |")
            lines.append("")
    pr = card["precision"]
    lines += ["", "## Precision (human labels)", ""]
    if pr is None:
        lines.append("Not computed: run with `--reviews` once fired groups have "
                     "been labelled in the workbench. PubPeer cannot supply "
                     "precision.")
    else:
        lines.append(f"Source: {pr['source']}. Unscoped legacy labels NOT joined: "
                     f"{pr['unscoped_legacy_labels']} (made against an earlier "
                     "run's group numbering; the run the reviewer saw is not "
                     "recoverable)"
                     + ("; labels scoped to other runs: "
                        + ", ".join(f"{k} {v}" for k, v in
                                    sorted(pr["labels_on_other_runs"].items()))
                        if pr.get("labels_on_other_runs") else "") + ".")
        lines.append(f"{pr['labelled_groups']} labelled group(s): "
                     f"{pr['true_issue']} true issue, {pr['false_positive']} false "
                     f"positive, {pr['unsure']} unsure → precision "
                     f"{_pct(pr['precision'])}; {pr['unlabelled_fired_groups']} "
                     "fired group(s) still unlabelled.")
        for t, v in pr["per_tier"].items():
            lines.append(f"- {t}: {v['true_issue']} / {v['false_positive']} / "
                         f"{v['unsure']} → {_pct(v['precision'])}")
    if card.get("review_negatives"):
        from .review_negatives import render as _render_negatives
        lines += _render_negatives(card["review_negatives"])
    xr = card.get("cross_paper_review") or {}
    lines += ["", "## Cross-paper pairs (human decisions, corpus ledger)", ""]
    if not xr.get("decided_pairs"):
        lines.append("No cross-paper pair has been decided yet (ledger empty).")
    else:
        lines.append(f"{xr['decided_pairs']} decided pair(s): {xr['true_issue']} true issue, "
                     f"{xr['false_positive']} false positive, {xr['unsure']} unsure → "
                     f"precision {_pct(xr['precision'])}. {xr['note']}.")
        for k in xr.get("true_issue_pairs") or []:
            lines.append(f"- `{k}`")
    ud = card["undiscussed_fired"]
    lines += ["", "## Fired, not discussed on PubPeer", "",
              f"{ud['count']} paper(s). {ud['note']}."]
    if card["missed_papers"]:
        lines += ["", "## Missed (first " + str(len(card["missed_papers"])) + ")", "",
                  "| paper | bucket | alleged | detected |", "|---|---|---|---|"]
        for m in card["missed_papers"]:
            lines.append(f"| {m['paper']} | {m['bucket']} | "
                         f"{', '.join(m['figures']) or '(none named)'} | "
                         f"{', '.join(m['detected']) or '' } |")
    return "\n".join(lines) + "\n"


def write_scorecard(card: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # The full timestamp, not the date: two benchmarks of one sweep on one
    # day (before and after a fetch, say) must not overwrite each other --
    # the baseline's dated copy was lost that way on 2026-09-02 and had to
    # be recovered from git.
    stamp = card["generated_at"].replace("-", "").replace(":", "")
    tag = card["sweep_id"] or "mixed"
    dated = out / f"scorecard_{stamp}_{tag}.json"
    atomic_write_text(out / "scorecard.json", json.dumps(card, indent=1))
    atomic_write_text(dated, json.dumps(card, indent=1))
    atomic_write_text(out / "scorecard.md", render_markdown(card))
    return {"json": out / "scorecard.json", "dated": dated, "md": out / "scorecard.md"}


# ---------------------------------------------------------------------------
# `metascience image-benchmark-compare`: two scorecards, one document
# ---------------------------------------------------------------------------
#
# Two sweeps over the same corpus and labels (gutter vs learned panel
# segmentation, say) used to be compared by reading two JSON files side by
# side. This puts both on one page, with the rules the scorecard itself
# lives by: every rate beside its numerator and denominator, a row absent on
# one side written as ABSENT and never as 0, and -- the one this section
# exists for -- the per-paper lists read WITHIN the window `missed_papers`
# actually covers. `score(show=25)` lists the first 25 misses in paper-name
# order, so a paper listed on one card and not the other is a hit on the
# other side ONLY if the other list reaches that name; past the shorter
# list's last entry it is undetermined. Read naively, the two real cards of
# 2026-09-11 (64 and 66 misses, 25 listed each) showed two papers "gained"
# by the learned detector that were simply beyond the second list's cut.

ABSENT = "absent"


def _den_keys(block: dict) -> tuple[str, str]:
    ex = "denominator_examined_named" if "denominator_examined_named" in block \
        else "denominator_examined"
    al = "denominator_all_named" if "denominator_all_named" in block \
        else "denominator_all"
    return ex, al


def _block_view(block: dict | None) -> dict | str:
    """One recall block as (numerator, den_examined, rate_examined,
    den_all, rate_all), or ABSENT."""
    if not isinstance(block, dict) or "numerator" not in block:
        return ABSENT
    ex, al = _den_keys(block)
    return {"numerator": block["numerator"],
            "denominator_examined": block.get(ex),
            "rate_examined": block.get("rate_examined"),
            "denominator_all": block.get(al),
            "rate_all": block.get("rate_all")}


def _delta(x, y):
    return None if x is None or y is None else y - x


def _compare_block(a: dict | None, b: dict | None) -> dict:
    va, vb = _block_view(a), _block_view(b)
    out: dict[str, Any] = {"a": va, "b": vb}
    if va != ABSENT and vb != ABSENT:
        out["delta_numerator"] = vb["numerator"] - va["numerator"]
        out["delta_rate_examined"] = _delta(va["rate_examined"], vb["rate_examined"])
        out["delta_rate_all"] = _delta(va["rate_all"], vb["rate_all"])
        out["same_denominators"] = (
            va["denominator_examined"] == vb["denominator_examined"]
            and va["denominator_all"] == vb["denominator_all"])
    return out


def _compare_rows(sa: dict | None, sb: dict | None,
                  skip: tuple[str, ...] = ("kind_source_counts",)) -> dict | str:
    """Union of row keys; a row on one side only is ABSENT on the other."""
    if not isinstance(sa, dict) and not isinstance(sb, dict):
        return ABSENT
    sa, sb = sa or {}, sb or {}
    keys = [k for k in sa if k not in skip] + [k for k in sb if k not in sa and k not in skip]
    return {k: _compare_block(sa.get(k), sb.get(k)) for k in keys}


def _missed_window(card: dict) -> dict:
    """How much of the miss list this card actually carries.

    `complete` when every non-hit positive is listed; otherwise `last` is
    the greatest paper name listed, and names beyond it are unknown. A list
    that is neither complete nor sorted covers no window at all."""
    missed = card.get("missed_papers") or []
    names = [m["paper"] for m in missed]
    positives = (card.get("populations") or {}).get("positives")
    hit = (card.get("miss_attribution") or {}).get("hit", 0)
    total = None if positives is None else positives - hit
    complete = total is not None and len(names) >= total
    return {"listed": len(names), "total": total, "complete": complete,
            "sorted": names == sorted(names),
            "last": (names[-1] if names and not complete else None)}


def _determined(window: dict, paper: str) -> bool:
    """Does this card's miss list SAY anything about `paper`'s absence?"""
    if window["complete"]:
        return True
    if not window["sorted"] or window["last"] is None:
        return False
    return paper <= window["last"]


def compare_scorecards(a: dict, b: dict) -> dict:
    """Compare two `score()` cards over the SAME corpus and labels.

    Raises ValueError when `corpus` or `labels_sha256` differ: recall against
    different labels is two measurements, not a comparison. A different
    detector fingerprint or flag set is recorded as a fact (it is normally
    the point of the comparison). Every rate travels with its numerator and
    denominator; a row present on one card only is ABSENT, not 0; the
    per-paper lists are read only inside the window both miss lists cover.
    """
    for field, what in (("corpus", "a corpus"), ("labels_sha256", "a label set")):
        if a.get(field) != b.get(field):
            raise ValueError(
                f"The scorecards differ on `{field}` ({a.get(field)!r} vs "
                f"{b.get(field)!r}); recall against {what} that differs is not "
                "a comparison.")

    def _side(c: dict) -> dict:
        return {"sweep_id": c.get("sweep_id"), "generated_at": c.get("generated_at"),
                "detector_fingerprint": (c.get("detector") or {}).get("fingerprint"),
                "detector_release": (c.get("detector") or {}).get("release"),
                "flags": c.get("flags"), "mixed_stamps": c.get("mixed_stamps")}

    fa, fb = a.get("flags") or {}, b.get("flags") or {}
    flag_diffs = {k: {"a": fa.get(k, ABSENT), "b": fb.get(k, ABSENT)}
                  for k in list(fa) + [k for k in fb if k not in fa]
                  if fa.get(k, ABSENT) != fb.get(k, ABSENT)}

    pa, pb = a.get("populations") or {}, b.get("populations") or {}
    populations = {k: {"a": pa.get(k, ABSENT), "b": pb.get(k, ABSENT),
                       "delta": _delta(pa.get(k), pb.get(k))
                       if k in pa and k in pb else None}
                   for k in list(pa) + [k for k in pb if k not in pa]}

    # recall_by_mechanism rows carry two blocks each and some counts.
    ma, mb = a.get("recall_by_mechanism"), b.get("recall_by_mechanism")
    if not isinstance(ma, dict) and not isinstance(mb, dict):
        by_mech: dict | str = ABSENT
    else:
        ma, mb = ma or {}, mb or {}
        by_mech = {}
        for m in list(ma) + [k for k in mb if k not in ma]:
            ra, rb = ma.get(m), mb.get(m)
            by_mech[m] = {
                "a": ABSENT if ra is None else {k: ra.get(k) for k in
                                                 ("papers_alleged", "papers_examined",
                                                  "figures_alleged", "reachable_this_sweep")},
                "b": ABSENT if rb is None else {k: rb.get(k) for k in
                                                 ("papers_alleged", "papers_examined",
                                                  "figures_alleged", "reachable_this_sweep")},
                "figure_level": _compare_block((ra or {}).get("figure_level"),
                                               (rb or {}).get("figure_level")),
                "paper_level": _compare_block((ra or {}).get("paper_level"),
                                              (rb or {}).get("paper_level")),
            }

    fra, frb = a.get("fire_rate") or {}, b.get("fire_rate") or {}
    ta, tb = fra.get("per_tier") or {}, frb.get("per_tier") or {}
    per_tier = {}
    for t in list(ta) + [k for k in tb if k not in ta]:
        va, vb = ta.get(t), tb.get(t)
        row: dict[str, Any] = {"a": va if va is not None else ABSENT,
                               "b": vb if vb is not None else ABSENT}
        if va is not None and vb is not None:
            row["delta_papers"] = vb["papers"] - va["papers"]
            row["delta_groups"] = vb["groups"] - va["groups"]
            row["delta_rate"] = _delta(va.get("rate"), vb.get("rate"))
        per_tier[t] = row
    fire_rate = {
        "a": {k: fra.get(k) for k in ("ran", "fired", "rate", "any_alarm", "denominator")},
        "b": {k: frb.get(k) for k in ("ran", "fired", "rate", "any_alarm", "denominator")},
        "delta_fired": _delta(fra.get("fired"), frb.get("fired")),
        "delta_ran": _delta(fra.get("ran"), frb.get("ran")),
        "delta_rate": _delta(fra.get("rate"), frb.get("rate")),
        "per_tier": per_tier,
    }

    # Attribution buckets partition the positives (score() asserts the sum),
    # so a bucket absent from one card holds 0 papers there -- unlike a
    # recall row, whose absence is a section nobody computed.
    aa, ab = a.get("miss_attribution") or {}, b.get("miss_attribution") or {}
    attribution = {k: {"a": aa.get(k, 0), "b": ab.get(k, 0),
                       "delta": ab.get(k, 0) - aa.get(k, 0)}
                   for k in sorted(set(aa) | set(ab))}
    attribution_sums = {"a": sum(aa.values()), "b": sum(ab.values()),
                        "positives_a": pa.get("positives"),
                        "positives_b": pb.get("positives")}

    # Per paper, within the window both miss lists cover.
    wa, wb = _missed_window(a), _missed_window(b)
    missed_a = {m["paper"]: m for m in a.get("missed_papers") or []}
    missed_b = {m["paper"]: m for m in b.get("missed_papers") or []}
    gained, lost, changed, undetermined = [], [], [], []
    for p in sorted(set(missed_a) | set(missed_b)):
        ea, eb = missed_a.get(p), missed_b.get(p)
        if ea and eb:
            if ea["bucket"] != eb["bucket"]:
                changed.append({"paper": p, "bucket_a": ea["bucket"], "bucket_b": eb["bucket"],
                                "figures": list(ea.get("figures") or []),
                                "detected_a": list(ea.get("detected") or []),
                                "detected_b": list(eb.get("detected") or [])})
        elif ea:  # missed in A, not listed in B
            entry = {"paper": p, "bucket_a": ea["bucket"],
                     "figures": list(ea.get("figures") or []),
                     "detected_a": list(ea.get("detected") or [])}
            if _determined(wb, p):
                gained.append(entry)
            else:
                undetermined.append({**entry, "why": "beyond B's truncated miss list"})
        else:      # missed in B, not listed in A
            entry = {"paper": p, "bucket_b": eb["bucket"],
                     "figures": list(eb.get("figures") or []),
                     "detected_b": list(eb.get("detected") or [])}
            if _determined(wa, p):
                lost.append(entry)
            else:
                undetermined.append({**entry, "why": "beyond A's truncated miss list"})
    comparable_to = None
    if not (wa["complete"] and wb["complete"]):
        bounds = [w["last"] for w in (wa, wb) if not w["complete"] and w["sorted"]]
        comparable_to = min(bounds) if bounds and all(bounds) else None

    return {
        "comparison_version": "1",
        "corpus": a.get("corpus"),
        "labels_sha256": a.get("labels_sha256"),
        "labels_file": {"a": a.get("labels_file"), "b": b.get("labels_file")},
        "a": _side(a), "b": _side(b),
        "detector_differs": (a.get("detector") or {}).get("fingerprint")
        != (b.get("detector") or {}).get("fingerprint"),
        "flags_differ": bool(flag_diffs), "flag_diffs": flag_diffs,
        "populations": populations,
        "recall": _compare_rows(a.get("recall"), b.get("recall"),
                                skip=("figure_level_chance",)),
        "recall_by_kind": _compare_rows(a.get("recall_by_kind"), b.get("recall_by_kind")),
        "recall_by_detected_kind": _compare_rows(a.get("recall_by_detected_kind"),
                                                 b.get("recall_by_detected_kind")),
        "recall_by_mechanism": by_mech,
        "fire_rate": fire_rate,
        "screened_negatives": {"a": _negatives_view(a), "b": _negatives_view(b)},
        "miss_attribution": attribution,
        "miss_attribution_sums": attribution_sums,
        "papers": {
            "positives": {"a": pa.get("positives"), "b": pb.get("positives")},
            "examined": {"a": pa.get("positives_examined"), "b": pb.get("positives_examined")},
            "hits": {"a": aa.get("hit", 0), "b": ab.get("hit", 0)},
            "missed_list": {"a": wa, "b": wb},
            "comparable_to": comparable_to,
            "gained": gained, "lost": lost, "bucket_changed": changed,
            "undetermined": undetermined,
        },
    }


def _negatives_view(card: dict) -> dict | str:
    """The human-screened-negative fire rate of one card, or ABSENT when its
    labels carry no screened negatives (every PubPeer-only corpus)."""
    sn = card.get("screened_negatives")
    if not sn:
        return ABSENT
    return {k: sn.get(k) for k in ("papers", "examined", "fired", "fire_rate")}


def _nd(v: dict | str, which: str) -> str:
    """`n of d = pct` for one denominator of a block view, or ABSENT."""
    if v == ABSENT:
        return ABSENT
    den, rate = v[f"denominator_{which}"], v[f"rate_{which}"]
    return f"{v['numerator']} of {den} = {_pct(rate)}"


def _pp(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f} pp"


def _delta_cell(row: dict) -> str:
    if "delta_numerator" not in row:
        return "n/a (absent on one side)"
    s = f"{row['delta_numerator']:+d} hits; {_pp(row['delta_rate_examined'])} examined, " \
        f"{_pp(row['delta_rate_all'])} all"
    if not row.get("same_denominators", True):
        s += " (DENOMINATORS DIFFER)"
    return s


def _rows_table(lines: list[str], title: str, rows: dict | str) -> None:
    lines += ["", f"## {title}", ""]
    if rows == ABSENT:
        lines.append("Absent from both cards.")
        return
    lines += ["| row | A examined | A all | B examined | B all | B − A |",
              "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        lines.append(f"| {k} | {_nd(r['a'], 'examined')} | {_nd(r['a'], 'all')} | "
                     f"{_nd(r['b'], 'examined')} | {_nd(r['b'], 'all')} | {_delta_cell(r)} |")


def _paper_line(e: dict) -> str:
    bits = [f"`{e['paper']}`"]
    if "bucket_a" in e and "bucket_b" in e:
        bits.append(f"{e['bucket_a']} → {e['bucket_b']}")
    elif "bucket_a" in e:
        bits.append(f"A: {e['bucket_a']}")
    elif "bucket_b" in e:
        bits.append(f"B: {e['bucket_b']}")
    bits.append("alleged " + (", ".join(e.get("figures") or []) or "(none named)"))
    for side in ("a", "b"):
        if f"detected_{side}" in e:
            bits.append(f"detected {side.upper()}: "
                        + (", ".join(e[f"detected_{side}"]) or "nothing"))
    if e.get("why"):
        bits.append(e["why"])
    return "- " + "; ".join(bits)


def render_comparison(cmp: dict) -> str:
    A, B = cmp["a"], cmp["b"]
    lines = [
        f"# Scorecard comparison — A `{A['sweep_id']}` vs B `{B['sweep_id']}`",
        "",
        f"Same corpus `{cmp['corpus']}` and labels (sha256 "
        f"{(cmp['labels_sha256'] or '')[:12]}). A generated {A['generated_at']}, "
        f"B {B['generated_at']}.",
        "",
        f"- Detector fingerprint: A `{(A['detector_fingerprint'] or '')[:12]}`, "
        f"B `{(B['detector_fingerprint'] or '')[:12]}` — "
        + ("**differ**" if cmp["detector_differs"] else "same") + ".",
        "- Flags: " + (("**differ** on " + ", ".join(
            f"`{k}` (A {v['a']!r}, B {v['b']!r})" for k, v in cmp["flag_diffs"].items()))
            if cmp["flags_differ"] else "same") + ".",
    ]
    if A.get("mixed_stamps") or B.get("mixed_stamps"):
        lines.append("- **MIXED STAMPS** on "
                     + " and ".join(s for s, c in (("A", A), ("B", B)) if c.get("mixed_stamps"))
                     + ": that card averages several sweeps.")
    lines += ["", "## Populations", "", "| | A | B | B − A |", "|---|---|---|---|"]
    for k, v in cmp["populations"].items():
        d = v["delta"]
        lines.append(f"| {k} | {v['a']} | {v['b']} | "
                     f"{'n/a' if d is None else f'{d:+d}'} |")
    _rows_table(lines, "Recall", cmp["recall"])
    _rows_table(lines, "Recall by figure kind", cmp["recall_by_kind"])
    _rows_table(lines, "Recall by DETECTED kind", cmp["recall_by_detected_kind"])
    lines += ["", "## Recall by mechanism", ""]
    bm = cmp["recall_by_mechanism"]
    if bm == ABSENT:
        lines.append("Absent from both cards (no visual review was supplied).")
    else:
        lines += ["| mechanism | level | A examined | A all | B examined | B all | B − A |",
                  "|---|---|---|---|---|---|---|"]
        for m, r in bm.items():
            for level in ("figure_level", "paper_level"):
                x = r[level]
                lines.append(f"| {m} | {level} | {_nd(x['a'], 'examined')} | "
                             f"{_nd(x['a'], 'all')} | {_nd(x['b'], 'examined')} | "
                             f"{_nd(x['b'], 'all')} | {_delta_cell(x)} |")
    fr = cmp["fire_rate"]
    fa, fb = fr["a"], fr["b"]
    lines += ["", "## Fire rate", "",
              f"A: {fa['fired']} of {fa['ran']} = {_pct(fa['rate'])}; "
              f"B: {fb['fired']} of {fb['ran']} = {_pct(fb['rate'])}; "
              f"B − A: {fr['delta_fired']:+d} fired, {fr['delta_ran']:+d} ran, "
              f"{_pp(fr['delta_rate'])}. Any format alarm: A {fa['any_alarm']}, "
              f"B {fb['any_alarm']}.",
              "", "| tier | A papers of ran = rate; groups; alarm | B papers of ran = rate; groups; alarm | B − A |",
              "|---|---|---|---|"]

    def _tier(v, ran):
        if v == ABSENT:
            return ABSENT
        return (f"{v['papers']} of {ran} = {_pct(v.get('rate'))}; {v['groups']} groups; "
                f"{'**FORMAT ALARM**' if v.get('format_alarm') else 'no alarm'}")
    for t, r in fr["per_tier"].items():
        d = (f"{r['delta_papers']:+d} papers, {r['delta_groups']:+d} groups, "
             f"{_pp(r['delta_rate'])}" if "delta_papers" in r else "n/a (absent on one side)")
        lines.append(f"| {t} | {_tier(r['a'], fa['ran'])} | {_tier(r['b'], fb['ran'])} | {d} |")
    sna, snb = cmp["screened_negatives"]["a"], cmp["screened_negatives"]["b"]
    if sna != ABSENT or snb != ABSENT:
        def _neg(v):
            return (ABSENT if v == ABSENT else
                    f"{v['fired']} of {v['examined']} examined = {_pct(v['fire_rate'])}")
        lines += ["", "## Human-screened negatives (upper bound on false positives)", "",
                  f"A: {_neg(sna)}; B: {_neg(snb)}."]
    s = cmp["miss_attribution_sums"]
    lines += ["", "## Miss attribution", "",
              f"One bucket per positive; buckets sum to {s['a']} (A) and {s['b']} (B) "
              f"against {s['positives_a']} and {s['positives_b']} positives.",
              "", "| bucket | A | B | B − A |", "|---|---|---|---|"]
    for k, v in cmp["miss_attribution"].items():
        lines.append(f"| {k} | {v['a']} | {v['b']} | {v['delta']:+d} |")
    P = cmp["papers"]
    wa, wb = P["missed_list"]["a"], P["missed_list"]["b"]

    def _cover(w):
        if w["complete"]:
            return f"{w['listed']} of {w['total']} misses (complete)"
        return (f"{w['listed']} of {w['total']} misses (**TRUNCATED** by `--show`; "
                + (f"complete up to `{w['last']}`" if w["sorted"] else
                   "NOT in name order, so it covers no window") + ")")
    lines += ["", "## Per-paper changes", "",
              f"Positives: A {P['positives']['a']}, B {P['positives']['b']}; examined: "
              f"A {P['examined']['a']}, B {P['examined']['b']}; figure-level hits: "
              f"A {P['hits']['a']}, B {P['hits']['b']}. Miss list on A: {_cover(wa)}; "
              f"on B: {_cover(wb)}."
              + (f" Papers are compared only up to `{P['comparable_to']}`; a paper "
                 "listed on one card and past the other's cut is UNDETERMINED, not "
                 "a hit." if P["comparable_to"] else "")]
    for title, key in (("Gained (missed in A, a hit in B)", "gained"),
                       ("Lost (a hit in A, missed in B)", "lost"),
                       ("Bucket changed (missed on both, differently)", "bucket_changed"),
                       ("Undetermined (past the other card's truncated list)", "undetermined")):
        lines += ["", f"### {title}: {len(P[key])}", ""]
        lines += [_paper_line(e) for e in P[key]] or ["- none"]
    return "\n".join(lines) + "\n"

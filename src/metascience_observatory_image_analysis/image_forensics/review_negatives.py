"""Score a sweep against human review decisions by DURABLE pair identity.

WHY. `review_fixture` freezes each decision beside the member uids it was
recorded against, and `benchmark` joins those uids exactly. That join dies
the moment the splitter changes: a gutter crop `xref72-seg1` and a learned
crop `xref72-seg1` are different rectangles with the same name, and the
2,038 decisions Dan recorded on the embargoed 2026-09 corpus (2026-09-12/13) were
made against a GUTTER sweep whose findings the next learned sweep
overwrote. Joining by parent stream alone is refused there for the opposite
reason: a parent set is coarser than a group, and 1,980 labelled groups
collapse to 923 parent sets.

WHAT THIS DOES INSTEAD. Every labelled member is resolved to the rectangle
it named: its parent stream plus, for a crop, the crop box in that parent's
pixel space. Gutter crops are RECOMPUTED -- `panels.segment_gray` is
deterministic and the parent PNG is still retained -- so `-segN` becomes the
N-th gutter box. A member of the scored sweep matches a labelled member when
the parent stream is the same and the two boxes overlap at IoU >= 0.5 (a
whole panel matches only a whole panel). A labelled PAIR matches a group
when every labelled member matches a distinct group member.

Each labelled pair then lands in exactly one outcome for the scored sweep:

    still_fired            a counted duplicate group contains the pair
    still_fired_context    the pair is in a group demoted to context
                           (`chart_furniture`, `same_field_independent_capture`,
                           `channel_overlay_reshow`, an adjudicator-cleared
                           group) -- visible, not counted
    withheld:<reason>      a member was withheld by a named exclusion
    figure_unsplit         the labelled member was a crop and the scored
                           sweep did not cut that figure at all
    compared_no_match      both members were compared and did not match
    paper_not_run          the scored sweep did not run that paper
    unresolved:<why>       the labelled member could not be resolved
                           (no parent PNG, gutter now refuses, ...)

For FALSE-POSITIVE labels, `still_fired` is the miss. Only a pair that was
COMPARED (`still_fired`, `still_fired_context:*`, `compared_no_match`) says
anything about the detector's judgement; a `withheld:*` or `figure_unsplit`
pair was never looked at, and counting it as suppression credits the
detector with every panel it skipped -- on the 2026-09-30 baseline 1,438 of
the 1,979 reviewed-581 false positives were withheld and only 96 compared and
not matched. `suppression_rate_compared` is the rate over compared pairs;
the older all-scored rate survives as `suppression_rate_including_withheld`.
For TRUE-ISSUE labels `still_fired` is the keep, and each one is reported
per item (`items`) so a gate can ask whether THAT issue still fires. Precision among the
matched pairs is `true_issue still fired / (true_issue + false_positive
still fired)`. Nothing here publishes anything: that corpus is embargoed
and this module only reads it.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .benchmark import FP_DECISIONS, detector_ran
from .review_fixture import parent_key

#: Minimum overlap for two crop rectangles of one parent to be one panel.
CROP_IOU_MIN = 0.5
#: Group kinds that count as fired evidence; every other kind is context.
COUNTED_KINDS = frozenset({"same_xref_reused", "identical_stream",
                           "near_duplicate_phash", "transformed_match",
                           "intra_panel_clone", "shared_field_overlap"})
_SUFFIX = re.compile(r"-(?P<kind>seg|visible)(?P<n>\d+)$")


def iou(a: list | tuple, b: list | tuple) -> float:
    """IoU of two [r0, c0, r1, c1] boxes; 0.0 when either is empty."""
    r0, c0 = max(a[0], b[0]), max(a[1], b[1])
    r1, c1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, r1 - r0) * max(0, c1 - c0)
    area = lambda x: max(0, x[2] - x[0]) * max(0, x[3] - x[1])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _parent_png_candidates(paper_dir: Path, parent: str) -> list[Path]:
    """Where the retained PNG of a parent stream may live, by uid family."""
    name = parent.split(":", 1)[1] if ":" in parent else parent   # drop the doc
    out = [paper_dir / "panels" / f"{name}.png"]
    if name.startswith("pmc:"):
        out.append(paper_dir / "panels" / "pmc" / f"pmc_{name[4:]}.png")
    if name.startswith("render:"):
        out.append(paper_dir / "figures" / f"{name[7:]}.png")
        out.append(paper_dir / "panels" / "figmap" / f"{name[7:]}.png")
    return out


def _gutter_boxes(png: Path, cache: dict) -> dict:
    """The gutter splitter's boxes for a parent PNG, computed once."""
    key = str(png)
    if key in cache:
        return cache[key]
    from .panel_detector import load_rgb
    from .panels import segment_gray
    rgb, why = load_rgb(png)
    if rgb is None:
        cache[key] = {"boxes": [], "reason": f"undecodable: {why}"}
        return cache[key]
    gray = rgb.mean(axis=2).astype("uint8")
    seg = segment_gray(gray)
    if seg["segmentation_uncertain"] or len(seg["boxes"]) < 2:
        cache[key] = {"boxes": [], "reason": f"gutter now refuses: {seg['reason']}"}
    else:
        cache[key] = {"boxes": [list(int(v) for v in b) for b in seg["boxes"]],
                      "reason": ""}
    return cache[key]


def resolve_member(uid: str, paper_dir: Path, cache: dict) -> dict:
    """{uid, parent_key, crop_box|None, how}; `how` names a failure by prefix."""
    parent = parent_key(uid)
    m = _SUFFIX.search(uid)
    if m is None:
        return {"uid": uid, "parent_key": parent, "crop_box": None, "how": "parent"}
    if m.group("kind") == "visible":
        # A rendered visible region is cut from placements, not gutters; its
        # rectangle is not recomputable here. Matched by parent only.
        return {"uid": uid, "parent_key": parent, "crop_box": None,
                "how": "visible_region_parent_only"}
    n = int(m.group("n"))
    png = next((p for p in _parent_png_candidates(paper_dir, parent) if p.exists()), None)
    if png is None:
        return {"uid": uid, "parent_key": parent, "crop_box": None,
                "how": "unresolved:parent_png_missing"}
    boxes = _gutter_boxes(png, cache)
    if not boxes["boxes"]:
        return {"uid": uid, "parent_key": parent, "crop_box": None,
                "how": f"unresolved:{boxes['reason']}"}
    if n > len(boxes["boxes"]):
        return {"uid": uid, "parent_key": parent, "crop_box": None,
                "how": f"unresolved:seg{n} beyond the {len(boxes['boxes'])} gutter boxes"}
    return {"uid": uid, "parent_key": parent, "crop_box": boxes["boxes"][n - 1],
            "how": "gutter_recomputed"}


def resolve_fixture(rows: list[dict], root: Path, *, cache: dict | None = None) -> dict:
    """Attach `members` to every fixture row; returns a census, drops nothing."""
    root = Path(root)
    cache = {} if cache is None else cache
    hows: Counter = Counter()
    for row in rows:
        paper_dir = root / str(row.get("paper") or "")
        members = (row["members"] if row.get("storage") == "local" and "members" in row
                   else [resolve_member(str(u), paper_dir, cache)
                         for u in (row.get("member_uids") or [])])
        row["members"] = members
        for mem in members:
            hows[mem["how"].split(":")[0] if mem["how"].startswith("unresolved") else mem["how"]] += 1
        row["members_resolved"] = all(not m["how"].startswith("unresolved") for m in members)
    return {"rows": len(rows), "member_resolution": dict(hows),
            "rows_resolved": sum(1 for r in rows if r.get("members_resolved"))}


def sweep_identities(row: dict) -> dict[str, dict]:
    """uid -> {parent_key, crop_box} for every panel the scored sweep indexed."""
    out: dict[str, dict] = {}
    try:
        idx = json.loads((Path(row["dir"]) / "panels" / "panel_index.json")
                         .read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return out
    for p in idx.get("panels") or []:
        uid = str(p.get("uid") or "")
        if not uid:
            continue
        box = p.get("crop_box")
        out[uid] = {"parent_key": parent_key(uid),
                    "crop_box": [int(v) for v in box] if box else None}
    return out


#: Containment: the smaller rectangle lies at least this much inside the
#: larger. A gutter strip usually holds several learned panels, so a learned
#: crop inside a labelled strip is the same region seen at a finer cut --
#: the reviewer judged a SUPERSET of it, which the mode name says.
CONTAIN_MIN = 0.7
MODES = ("exact", "contained")


def _member_matches(labelled: dict, candidate: dict | None, mode: str = "exact") -> bool:
    if candidate is None or candidate["parent_key"] != labelled["parent_key"]:
        return False
    lb, cb = labelled.get("crop_box"), candidate.get("crop_box")
    if lb is None and cb is None:
        return True
    if mode == "contained" and (lb is None or cb is None):
        return True                       # a whole panel contains any crop of it
    if lb is None or cb is None:
        return False
    if iou(lb, cb) >= CROP_IOU_MIN:
        return True
    if mode != "contained":
        return False
    r0, c0 = max(lb[0], cb[0]), max(lb[1], cb[1])
    r1, c1 = min(lb[2], cb[2]), min(lb[3], cb[3])
    inter = max(0, r1 - r0) * max(0, c1 - c0)
    smaller = min((lb[2] - lb[0]) * (lb[3] - lb[1]), (cb[2] - cb[0]) * (cb[3] - cb[1]))
    return smaller > 0 and inter / smaller >= CONTAIN_MIN


def _pair_in_group(members: list[dict], group_uids: list[str],
                   ids: dict[str, dict], mode: str = "exact") -> bool:
    """Every labelled member matches a DISTINCT member of the group."""
    free = list(group_uids)
    for mem in members:
        hit = next((u for u in free if _member_matches(mem, ids.get(u), mode)), None)
        if hit is None:
            return False
        free.remove(hit)
    return True


def _outcome(row: dict, ran: dict | None, ids: dict[str, dict], mode: str = "exact") -> str:
    if not row.get("members_resolved"):
        why = next(m["how"] for m in row["members"] if m["how"].startswith("unresolved"))
        return why
    if ran is None or not detector_ran(ran):
        return "paper_not_run"
    members = row["members"]
    best = None
    for g in ran.get("groups") or []:
        uids = [str(u) for u in (g.get("panels") or [])]
        if _pair_in_group(members, uids, ids, mode):
            counted = (g.get("kind") in COUNTED_KINDS
                       and g.get("duplication_evidence") is not False)
            if counted:
                return "still_fired"
            best = best or f"still_fired_context:{g.get('kind')}"
    if best:
        return best
    # Missing/excessive localization is unfinished work, not a suppressed FP
    # or a completed miss. Restrict panel-local failures to the labelled pair.
    result = ran.get('result') or {}
    consumers = ('clones',) if row.get('kind') == 'intra_panel_clone' else ('transformed', 'perceptual', 'overlap')
    for consumer in consumers:
        coverage = (result.get('text_exclusion_coverage') or {}).get(consumer) or {}
        if coverage.get('status') != 'incomplete':
            continue
        failures = coverage.get('incomplete') or []
        if not failures or any(
                any(_member_matches(mem, ids.get(str(failure.get('uid'))), mode) for mem in members)
                for failure in failures):
            return f'incomplete:text_exclusion:{consumer}'
    # not in any group: why? a withheld member, an uncut figure, or a clean miss
    excluded = {str(e.get("panel")): str(e.get("reason") or "?")
                for e in ((ran.get("result") or {}).get("excluded") or [])
                if isinstance(e, dict) and e.get("panel")}
    # Attribute a withholding to the FINEST matching panel: a crop's own
    # exclusion before its parent's. In contained mode a labelled crop also
    # matches the whole parent, whose reason (`provenance_not_original_bytes`
    # on a rendered figure) says nothing about why the crop was not compared.
    for probe in (("exact",) if mode == "exact" else ("exact", "contained")):
        for mem in members:
            for uid, ident in ids.items():
                if uid in excluded and _member_matches(mem, ident, probe):
                    return f"withheld:{excluded[uid]}"
    parents_cut = {i["parent_key"] for i in ids.values() if i["crop_box"]}
    for mem in members:
        if mem["crop_box"] is not None and mem["parent_key"] not in parents_cut:
            return "figure_unsplit"
    return "compared_no_match"


def _decision_class(decision: str) -> str:
    if decision == "true_issue":
        return "true_issue"
    if decision in FP_DECISIONS:
        return "false_positive"
    return "other"


def score(fixture_rows: list[dict], ran_rows: list[dict]) -> dict[str, Any]:
    """The negatives scorecard block for one sweep against resolved labels.

    Both match modes are reported: `exact` (crop IoU >= 0.5) is the strict
    reading; `contained` also accepts a scored crop lying inside the labelled
    rectangle, since the reviewer judged a superset of it.
    """
    excluded = sum(bool(r.get("conflict")) or r.get("human_ground_truth") is False for r in fixture_rows)
    fixture_rows = [r for r in fixture_rows if not r.get("conflict") and r.get("human_ground_truth") is not False]
    by_paper = {str(r.get("paper")): r for r in ran_rows}
    ids_cache: dict[str, dict] = {}
    for paper in {str(r.get("paper") or "") for r in fixture_rows}:
        ran = by_paper.get(paper)
        ids_cache[paper] = sweep_identities(ran) if ran else {}
    return {"labels": len(fixture_rows), "excluded_nonhuman_or_conflicting": excluded,
            "modes": {mode: _score_mode(fixture_rows, by_paper, ids_cache, mode)
                      for mode in MODES},
            "note": ("Outcomes per labelled pair, matched by parent stream + crop "
                     f"rectangle (exact: IoU >= {CROP_IOU_MIN}; contained: or the "
                     f"smaller rectangle >= {CONTAIN_MIN:.0%} inside the larger). "
                     "'still_fired' is a counted duplicate group. Unresolved, incomplete and "
                     "paper_not_run rows are counted, never scored.")}


def item_id(row: dict) -> str:
    """A fixture row's stable identity: its `issue_key` (unique in both
    fixtures, measured 2026-10-01), else the paper plus its member uids."""
    key = row.get("issue_key")
    if key:
        return str(key)
    return f"{row.get('paper')}:{'|'.join(sorted(str(u) for u in row.get('member_uids') or []))}"


def is_compared(outcome: str) -> bool:
    """Was the labelled pair actually put in front of the detector?"""
    return outcome in ("still_fired", "compared_no_match") or \
        outcome.startswith("still_fired_context")


def _score_mode(fixture_rows: list[dict], by_paper: dict, ids_cache: dict,
                mode: str) -> dict[str, Any]:
    outcomes: dict[str, Counter] = {"false_positive": Counter(),
                                    "true_issue": Counter(), "other": Counter()}
    by_kind: dict[str, Counter] = {}
    # The reviewer's stated REASON (`false_positive_chart`, `_overlay`, ...),
    # so a detector rule's remaining miss is read off its own class.
    by_decision: dict[str, Counter] = {}
    # Per item: class and outcome, so a gate compares THE SAME labelled pair
    # across two sweeps instead of two pooled counts.
    items: dict[str, dict] = {}
    for row in fixture_rows:
        paper = str(row.get("paper") or "")
        out = _outcome(row, by_paper.get(paper), ids_cache[paper], mode)
        decision = str(row.get("decision") or "")
        cls = _decision_class(decision)
        outcomes[cls][out] += 1
        by_kind.setdefault(f"{cls}/{row.get('kind')}", Counter())[out] += 1
        if cls == "false_positive":
            by_decision.setdefault(decision, Counter())[out] += 1
        key, n = item_id(row), 1
        while key in items:          # a reused issue key stays two items
            n += 1
            key = f"{item_id(row)}#{n}"
        items[key] = {"class": cls, "outcome": out, "paper": paper}
    fp, ti = outcomes["false_positive"], outcomes["true_issue"]

    def scored(c: Counter) -> int:
        return sum(v for k, v in c.items()
                   if not k.startswith(("unresolved", "incomplete")) and k != "paper_not_run")

    fp_scored, ti_scored = scored(fp), scored(ti)
    fp_fired, ti_fired = fp["still_fired"], ti["still_fired"]
    fp_compared = sum(v for k, v in fp.items() if is_compared(k))
    fp_context = sum(v for k, v in fp.items() if k.startswith("still_fired_context"))
    fp_withheld = {k.split(":", 1)[1]: v for k, v in sorted(fp.items())
                   if k.startswith("withheld:")}
    ti_never_compared = sorted(i for i, v in items.items() if v["class"] == "true_issue"
                               and (v["outcome"].startswith("withheld:")
                                    or v["outcome"] == "figure_unsplit"))
    return {
        "mode": mode,
        "by_class": {k: dict(sorted(v.items())) for k, v in outcomes.items()},
        "by_kind": {k: dict(sorted(v.items())) for k, v in sorted(by_kind.items())},
        "by_decision": {k: dict(sorted(v.items())) for k, v in sorted(by_decision.items())},
        "false_positive_scored": fp_scored,
        "false_positive_still_fired": fp_fired,
        "false_positive_suppressed": (fp_scored - fp_fired),
        # Kept under its old key for old readers, and under a name that says
        # what it counts: a withheld pair is "suppressed" here.
        "suppression_rate": ((fp_scored - fp_fired) / fp_scored) if fp_scored else None,
        "suppression_rate_including_withheld": ((fp_scored - fp_fired) / fp_scored)
                                               if fp_scored else None,
        # What the detector actually judged: compared pairs only.
        "false_positive_compared": fp_compared,
        "false_positive_compared_no_match": fp["compared_no_match"],
        "false_positive_context": fp_context,
        "false_positive_withheld": fp_withheld,
        "false_positive_withheld_total": sum(fp_withheld.values()),
        "false_positive_figure_unsplit": fp["figure_unsplit"],
        "suppression_rate_compared": ((fp["compared_no_match"] + fp_context) / fp_compared)
                                     if fp_compared else None,
        "true_issue_scored": ti_scored,
        "true_issue_still_fired": ti_fired,
        "true_issue_kept_rate": (ti_fired / ti_scored) if ti_scored else None,
        # A true issue that was never compared is not a detector miss and not
        # a keep; it is named, so "0 of 1 still fire" cannot hide it.
        "true_issue_never_compared": ti_never_compared,
        "precision_among_still_fired": ((ti_fired / (ti_fired + fp_fired))
                                        if (ti_fired + fp_fired) else None),
        "items": items,
    }


def render(block: dict[str, Any]) -> list[str]:
    """Markdown lines for the scorecard."""
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    lines = ["", "## Human labels as negatives (durable pair identity)", "",
             f"{block['labels']} labelled pair(s)."]
    if "excluded_nonhuman_or_conflicting" in block:
        lines.append(f"Excluded from human scoring: {block['excluded_nonhuman_or_conflicting']} "
                     "AI-assisted or conflicting review row(s), retained in the fixture.")
    res = block.get("resolution") or {}
    if res:
        lines.append(f"Member resolution (all review rows): {res.get('member_resolution')}; rows fully "
                     f"resolved {res.get('rows_resolved')} of {res.get('rows')}.")
    for mode, m in block["modes"].items():
        compared = (f"; of the {m['false_positive_compared']} actually compared, "
                    f"{pct(m.get('suppression_rate_compared'))} suppressed, the "
                    f"{m.get('false_positive_withheld_total', 0)} withheld never looked at"
                    if "false_positive_compared" in m else "")
        lines += ["", f"**{mode}** -- false positives: {m['false_positive_still_fired']} "
                  f"of {m['false_positive_scored']} still fired, "
                  f"{m['false_positive_suppressed']} not fired "
                  f"({pct(m['suppression_rate'])} including withheld{compared}); true issues: "
                  f"{m['true_issue_still_fired']} of {m['true_issue_scored']} kept "
                  f"({pct(m['true_issue_kept_rate'])}); precision among pairs still "
                  f"fired {pct(m['precision_among_still_fired'])}.", "",
                  "| label class | outcome | n |", "|---|---|---|"]
        for cls, counts in m["by_class"].items():
            for out, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                lines.append(f"| {cls} | {out} | {n} |")
        # The reviewer's reason is what a targeted rule is measured on (a
        # channel-overlay rule against `false_positive_overlay`); computed
        # since the fixture carried reasons, and printed nowhere until now.
        if m.get("by_decision"):
            lines += ["", "| false-positive reason | outcome | n |", "|---|---|---|"]
            for decision, counts in m["by_decision"].items():
                for out, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                    lines.append(f"| {decision} | {out} | {n} |")
    lines += ["", block["note"]]
    return lines

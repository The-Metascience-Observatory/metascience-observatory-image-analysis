"""The typed-chart demotion: a match between panels that are ALL charts is context.

This is the one detector consumer of the panel-type classifier (2026-11-24,
`docs/panel_types.md`). It is fingerprinted with `model.py`; the model file is
data, and its sha256 is the stamp flag `panel_classifier_weights_sha256`.

A panel is a chart when its `plot` or `flow_cytometry_plot` score is at least
`CHART_MIN`, EVERY acquired-image score is below `ACQUIRED_MAX` and `compound`
is below `COMPOUND_MAX`. MEASURED:

* thresholds read off the 1,986-panel gold set (0 of 689 acquired images
  gated, 668 of 771 pure charts);
* held-out, 720 panels from papers in neither the gold nor the training set
  (`ground_truth/panel_types_heldout`, Sonnet + Haiku labels, 2026-11-24):
  396 gated, 0 of 248 panels either labeller called an acquired image, 387 of
  the 402 both called pure charts. Only 4 of the 720 are flow plots.
* long_covid/Original_Research: 819 of 5,758 standing non-exact groups (14%)
  have every member a chart. Dan reviewed 70 of them drawn at most 2 per paper
  and the 21 whose matched content agrees most: all innocent (one border case,
  one mock sample shown for two time points of the same non-PASC case).

Only standing groups of two or more panels are judged. Exact identity (tiers
1 and 2) is never touched: one stream placed twice is not a look-alike. A
group with a member that could not be scored stays evidence and says why --
unscored is never "not a chart", and never "a chart".
"""
from __future__ import annotations

from typing import Callable, Optional

CHART = ("plot", "flow_cytometry_plot")
ACQUIRED = ("blot_gel", "microscopy_fluorescence", "microscopy_brightfield", "microscopy_electron",
            "section_overview", "radiology", "gross_photo")
CHART_MIN = 0.9
ACQUIRED_MAX = 0.05
COMPOUND_MAX = 0.3
#: Panels scored per paper. On CPU the model takes about 1.3 s a panel, and
#: the detector has a deadline; members beyond the cap leave their groups as
#: evidence, counted.
MAX_PANELS = 300
BATCH = 8
KIND = "typed_chart_pair"
MODES = ("off", "learned")


def is_chart(scores: dict) -> bool:
    return (max(scores[c] for c in CHART) >= CHART_MIN
            and max(scores[c] for c in ACQUIRED) < ACQUIRED_MAX
            and scores["compound"] < COMPOUND_MAX)


def eligible(group: dict) -> bool:
    """A standing look-alike between two or more panels."""
    return (group.get("duplication_evidence") is not False
            and len(group.get("panels") or []) >= 2
            and group.get("tier") not in (1, 2)
            and group.get("kind") != "intra_panel_clone")


def demote_typed_charts(groups: list[dict], open_panel: Callable[[str], Optional[object]],
                        load_classifier: Callable[[], object]) -> dict:
    """Demote eligible groups whose every member passes `is_chart`.

    `open_panel(uid)` returns the panel's RGB PIL image or None;
    `load_classifier()` is called only when something is eligible and may
    raise `model.ModelUnavailable`. Returns the summary the result records.
    """
    from .model import ModelUnavailable

    summary = {"n_groups_eligible": 0, "n_panels_scored": 0, "n_demoted": 0,
               "n_groups_not_scored": 0, "not_scored": {}, "gate": {
                   "chart_min": CHART_MIN, "acquired_max": ACQUIRED_MAX, "compound_max": COMPOUND_MAX}}
    todo = [g for g in groups if eligible(g)]
    summary["n_groups_eligible"] = len(todo)
    if not todo:
        return summary
    try:
        classifier = load_classifier()
    except ModelUnavailable as exc:
        for g in todo:
            g["panel_classifier_state"] = "not_scored:model_unavailable"
        summary["n_groups_not_scored"] = len(todo)
        summary["not_scored"] = {"model_unavailable": len(todo)}
        summary["unavailable"] = str(exc)
        return summary
    missing = [c for c in CHART + ACQUIRED + ("compound",) if c not in classifier.classes]
    if missing:
        for g in todo:
            g["panel_classifier_state"] = "not_scored:model_lacks_classes"
        summary["n_groups_not_scored"] = len(todo)
        summary["not_scored"] = {"model_lacks_classes": len(todo)}
        summary["unavailable"] = "the model has no class " + ", ".join(missing)
        return summary
    summary["weights_sha256"] = classifier.sha256
    summary["provider"] = classifier.provider

    order: list[str] = []
    for g in todo:
        for uid in g["panels"]:
            if uid not in order:
                order.append(uid)
    scores: dict[str, dict] = {}
    why: dict[str, str] = {uid: "over_panel_cap" for uid in order[MAX_PANELS:]}
    pending: list[tuple[str, object]] = []

    def flush():
        if pending:
            rows = classifier.scores([image for _, image in pending])
            for (uid, _), row in zip(pending, rows):
                scores[uid] = {c: float(v) for c, v in zip(classifier.classes, row)}
            pending.clear()

    for uid in order[:MAX_PANELS]:
        try:
            image = open_panel(uid)
        except Exception:  # noqa: BLE001 -- unreadable pixels are named, not fatal
            image = None
        if image is None:
            why[uid] = "pixels_unavailable"
            continue
        pending.append((uid, image))
        if len(pending) >= BATCH:
            flush()
    flush()
    summary["n_panels_scored"] = len(scores)

    for g in todo:
        reasons = sorted({why[uid] for uid in g["panels"] if uid in why})
        if reasons:
            g["panel_classifier_state"] = "not_scored:" + reasons[0]
            summary["n_groups_not_scored"] += 1
            summary["not_scored"][reasons[0]] = summary["not_scored"].get(reasons[0], 0) + 1
            continue
        members = [scores[uid] for uid in g["panels"]]
        g["panel_classifier_state"] = "scored"
        g["panel_classifier"] = {
            "weights_sha256": classifier.sha256, "provider": classifier.provider,
            "members": [{"uid": uid, "top": max(s, key=s.get),
                         "chart": round(max(s[c] for c in CHART), 4),
                         "acquired_max": round(max(s[c] for c in ACQUIRED), 4),
                         "compound": round(s["compound"], 4)}
                        for uid, s in zip(g["panels"], members)]}
        if not all(is_chart(s) for s in members):
            continue
        g["duplication_evidence"] = False
        g["kind_before_chart_type"] = g.get("kind")
        g["kind"] = KIND
        g["sentence"] = (
            (g.get("sentence") or "")
            + " Every panel of this match is a chart or flow plot by the panel-type "
            "classifier, where shared axes, gates and templates match by construction; "
            "it is kept as context, NOT as evidence of duplication. A chart reused as "
            "two results is not ruled out.")
        summary["n_demoted"] += 1
    return summary

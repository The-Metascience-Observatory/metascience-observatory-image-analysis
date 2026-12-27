"""One ranking for image groups, shared by every surface that orders them.

WHY ONE MODULE. The review queue in the workbench, the folder builder for a
hand-off, and the benchmark's "strongest first" ordering all need the same
answer to "which of these should a human look at first". Three copies of
that rule drift, and a queue that ranks differently from the folder a
colleague was given is a bug nobody notices until the two are compared.

WHAT THE RULE IS, AND WHERE EACH TERM WAS MEASURED. Read on the Masliah
corpus (2026-09-04) and the discovery corpus (2026-09-06), overlay by
overlay:

  * Whole-panel matches (coverage >= 0.7) were the figure's own label
    scaffold -- shared axes, kDa ladders, lane brackets, column headers --
    in every one of ~25 exhibits read. A PARTIAL match is the shape of a
    region duplication.                                       -> +2
  * A real rotation or a flip is something a layout pipeline does not do
    by accident (the Nature Medicine Fig 1 -> Fig 6 case: 90 deg + mirror).
                                                              -> +2
  * A match that spans two figures crosses a caption boundary, which is
    the strongest context for "two conditions, one image".   -> +1
  * Shared high-frequency grain (r > 0.5, measured inside the inlier box)
    is what two separate exposures cannot share.               -> +1
  * An intra-panel clone is the canonical blot manipulation and is rare
    after its eleven region gates.                             -> +1
    That holds for the LEGACY engine, where the gates refuse. Under the
    hybrid engine they are review annotations, not filters, so a hybrid
    clone gets no bonus; its reason says which `region_gate` state it
    carries (passed / annotated / not_applicable). Crediting `passed` was
    measured and LOWERED localisation@1 (BioFors IDD 62 -> 59 of 102). Nor does a clone's flip or
    rotation score: a band is near mirror-symmetric, and the hybrid engine
    verifies mirrored and rescaled readings of the same region pair
    (BioFors 471/020001, 2026-10-01: four flips ranked above the plain copy).

One term DEMOTES and adds nothing, and the asymmetry is deliberate. The
unaligned control (`match_control`, 2026-09-08: 11 of 90 random same-parent
groups pass it, every one a `transformed_match`; a `chart_furniture` pair at
aligned r 0.93 whose largest agreeing region is 4% of the overlap does not) is
measured at review time and lives in the manifest, so on any corpus it is
present for some groups and absent for the rest until the exhibits are
rebuilt. A "+n when the control passes" term would rank every unmeasured
group below every measured one -- a fact about OUR coverage dressed as a
fact about the paper. So a group whose control was measured and FAILED is
flagged `lookalike` and sorts after every unflagged group of its tier;
`score` is untouched, and an unmeasured group ranks exactly as it did
before the control existed.

Then the adjudicator's verdict orders within a score: `unexplained` (no
innocuous account found) ahead of `insufficient_evidence` (a benign class
suspected but not quotable) ahead of cleared. A group the adjudicator
CLEARED keeps its score but sorts last; it is context, not a candidate.

Nothing here is a probability. It is an ordering, and the reasons travel
with the score so a reviewer can disagree with a term rather than a number.
"""
from __future__ import annotations

from typing import Any

from .match_control import gate_reason, gate_state

PARTIAL_COVERAGE_MAX = 0.7
REAL_ROTATION_DEG = 5.0
GRAIN_MIN = 0.5

#: Verdict tier: lower sorts first.
VERDICT_ORDER = {"unexplained": 0, None: 1, "": 1, "insufficient_evidence": 2,
                 "explained": 3}


def rank_group(group: dict) -> dict[str, Any]:
    """`{score, reasons, verdict, category, verdict_tier, cleared, lookalike}`
    for one detector group. Pure; never raises on a partial record."""
    s = group.get("match_stats") or group.get("measurements") or {}
    reasons: list[str] = []
    score = 0
    mf, cov = s.get("matched_frac"), s.get("coverage_frac")
    partial_of = mf if isinstance(mf, (int, float)) else cov
    if isinstance(partial_of, (int, float)) and partial_of < PARTIAL_COVERAGE_MAX:
        score += 2
        reasons.append(f"partial match ({partial_of:.0%} of the panel): a region, "
                       "not the figure's own scaffold")
    rot = abs(float(s.get("rotation_deg") or 0.0))
    flip = bool(s.get("flip"))
    clone = group.get("kind") == "intra_panel_clone"
    if rot > REAL_ROTATION_DEG or flip:
        transform = (("mirrored" if flip else "") + (" and " if flip and rot > REAL_ROTATION_DEG else "")
                     + (f"rotated {rot:.0f} deg" if rot > REAL_ROTATION_DEG else ""))
        if clone:
            reasons.append(transform + " inside one panel: symmetric content admits this "
                           "reading, so it is not scored")
        else:
            score += 2
            reasons.append(transform + ": a layout pipeline does not do this by accident")
    if group.get("spans_figures"):
        score += 1
        reasons.append("spans two figures: crosses a caption boundary")
    grain = s.get("grain_residual_r")
    if isinstance(grain, (int, float)) and grain > GRAIN_MIN:
        score += 1
        reasons.append(f"shared pixel-scale grain (r = {grain:.2f}): compatible with "
                       "shared image content, including a channel shown in its merge; "
                       "check labels and captions for independent experimental claims")
    # `region_gate` (recorded since 2026-10-01) is SHOWN, not scored. MEASURED
    # 2026-10-01 (`docs/datasets/clone-tier-2026-10-01.md`): a +1 for a hybrid
    # translation that passes every gate moved BioFors IDD localisation@1
    # from 62/102 to 59/102 and the bench clone family from 18/22 to 17/22,
    # because the gates pass about as many wrong region pairs as right ones.
    if clone and s.get("engine") == "hybrid":
        alternates = len(s.get("alternate_hypotheses") or [])
        gate = s.get("region_gate")
        reasons.append("a region repeated inside one panel (hybrid engine: "
                       + ("it passes every region gate" if gate == "passed"
                          else "a region gate annotated it" if gate == "annotated"
                          else "the region gates cannot judge a rotated, mirrored or rescaled pair"
                          if gate == "not_applicable"
                          else "region gates are review annotations, not filters")
                       + ", so this is not scored)"
                       + (f"; {alternates} other transform(s) verified on the same regions"
                          if alternates else ""))
    elif clone:
        score += 1
        reasons.append("a region repeated inside one panel: the canonical blot "
                       "manipulation, after eleven region gates")
    # The control. `gate_state` reads a missing or unmeasurable block as
    # "not_measured", which is the only state that must not move a group.
    control = s.get("control")
    state = gate_state(control)
    lookalike = state == "failed"
    if lookalike:
        reasons.append(f"lookalike: {gate_reason(control)}")
    if s.get("channel_overlay_cross_figure"):
        # Measured as one channel inside a merge, kept as evidence only
        # because the two sit in different figures: sorted with the
        # lookalikes, after every unflagged group of its tier, never above.
        lookalike = True
        reasons.append("lookalike: a single channel and a merge containing it, "
                       "in different figures -- read the captions before "
                       "reading this as reuse")
    elif state == "passed":
        reasons.append(f"aligned r beats the same panels unaligned by "
                       f"{control['lift']:+.2f}: the agreement is specific to "
                       f"the alignment")
    adj = group.get("adjudication") or {}
    verdict = adj.get("verdict")
    cleared = group.get("duplication_evidence") is False
    return {
        "score": score,
        "reasons": reasons,
        "verdict": verdict,
        "category": adj.get("category"),
        "verdict_tier": VERDICT_ORDER.get(verdict, 1),
        "cleared": cleared,
        "lookalike": lookalike,
    }


def sort_key(rank: dict) -> tuple:
    """Cleared last; then measured lookalikes; then the verdict tier, the
    score, and more inliers. `rank` is `rank_group`'s output, optionally
    with `n_inliers`. A group that was never measured has `lookalike` False
    and sorts exactly where it did before the control existed."""
    return (1 if rank.get("cleared") else 0,
            1 if rank.get("lookalike") else 0,
            rank.get("verdict_tier", 1),
            -int(rank.get("score", 0)), -int(rank.get("n_inliers") or 0))


def sort_value(rank: dict) -> int:
    """`sort_key` as one integer, lower first, for a SQL column.

    The review queue stores it per row so it can ORDER BY the same rule the
    folder builder and the benchmark use. Score and inliers are clamped to
    six digits; nothing measured comes near."""
    cleared, lookalike, tier, score, inliers = sort_key(rank or {})
    clamp = lambda v: min(999_999, max(0, int(v)))  # noqa: E731
    return (((cleared * 2 + lookalike) * 10 + min(9, int(tier))) * 10**12
            + (999_999 - clamp(-score)) * 10**6 + (999_999 - clamp(-inliers)))

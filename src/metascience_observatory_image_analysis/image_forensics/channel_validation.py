"""Pair screening obligations for channel/merge explanations.

Code verifies scope and evidence presence; visual/context interpretation remains
the reviewer's task. No caption keyword alone clears or accuses a panel.
"""
from ..quotes import normalise
from .caption_context import caption_variants


def validate_channel_assessment(answer: dict, packet: dict) -> list[str]:
    comparison = (packet.get("localized_comparison") or {}).get("channel_comparison") or {}
    possible = comparison.get("possible_channel_merge") is True
    assessment = answer.get("channel_assessment")
    if not isinstance(assessment, dict):
        if packet.get("policy") in ("image-screen-v5", "image-screen-v6") or possible:
            return ["pair screen lacks explicit channel/merge assessment"]
        return []  # legacy validation fixtures/records are not silently upgraded
    errors = []
    relationship = assessment.get("relationship")
    decision = answer.get("decision")
    if decision == "issue" and relationship in ("same_field_merge", "unresolved"):
        errors.append("issue contradicts the channel/merge assessment")
    if possible and decision == "issue" and relationship != "distinct_claims":
        errors.append("component match requires explicit distinct-claims evidence before issue")
    if relationship == "unresolved" and decision != "unresolved":
        errors.append("unresolved channel relationship cannot support a terminal decision")
    if relationship == "same_field_merge" or (possible and decision == "issue"):
        panels = packet.get("panels") or []
        quote = normalise(str(assessment.get("evidence_quote") or "").strip('"“”'))
        # No unrelated figure's caption or Methods passage can supply this proof.
        if not quote or not any(quote in normalise(c) for p in panels for c in caption_variants(p)):
            errors.append("channel assessment lacks a quotation from the candidate captions")
        if decision == "issue" and quote != normalise(
                str(answer.get("independent_claim_quote") or "").strip('"“”')):
            errors.append("channel assessment must cite the independent experimental claim")
        observed = {r.get("uid") for r in answer.get("panel_readings", [])
                    if r.get("status") == "observed" and r.get("context_text", "").strip()
                    and r.get("attachment_id")}
        if len(panels) != 2 or any(p.get("uid") not in observed for p in panels):
            errors.append("channel assessment requires observed context for both candidates; group-wide clearance is unsupported")
        if relationship == "same_field_merge":
            if decision != "innocuous" or answer.get("category") != "caption_explained":
                errors.append("same-field merge must be a caption-explained innocuous decision")
            if quote != normalise(str(answer.get("evidence_quote") or "").strip('"“”')):
                errors.append("merge clearance and channel assessment must cite the same passage")
            from .figure_context import figure_key
            scopes = [(p.get("document", {}).get("id"), figure_key(p.get("figure_label")))
                      for p in panels]
            if len(scopes) != 2 or not all(scopes[0]) or scopes[0] != scopes[1]:
                errors.append("same-field merge requires the same identified document and figure")
    return errors

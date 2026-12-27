"""Compact model-facing context and v6 scientific relationship obligations."""
from copy import deepcopy

from ..quotes import normalise
from .caption_context import caption_variants

RELATIONSHIPS = ["same_field_merge", "overview_detail", "shared_control", "furniture",
                 "distinct_claims", "source_alias", "not_matching", "unresolved"]
#: `channel_assessment.relationship` values that still bind the scientific
#: relationship, and to what. The two enums overlap in two tokens and were
#: never one vocabulary: `channel_assessment` answers "is a pseudocolour merge
#: the explanation?", `relationship_assessment` answers "which relationship
#: holds?". `same_field_merge` means the same thing in both, so it still has to
#: agree. `distinct_claims` does NOT: in the channel vocabulary it means "a
#: merge does not explain this pair", in the relationship vocabulary it is the
#: ISSUE token. Requiring those to match refused every screen that said "not a
#: merge" and "not actually the same field" -- MEASURED on internal collection,
#: 22 of 142 Luna screens, 19 of them exactly that pair, every one of them with
#: a proposed innocuous decision and none with channel `same_field_merge`. So
#: the relaxation is deliberately asymmetric: it frees the token whose two
#: meanings diverge and leaves the token whose meanings coincide alone.
CHANNEL_BINDS = {
    "same_field_merge": frozenset({"same_field_merge"}),
    "distinct_claims": frozenset(RELATIONSHIPS) - {"same_field_merge"},
}


ASSESSMENT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "relationship": {"enum": RELATIONSHIPS},
        "explanation": {"type": "string", "minLength": 1},
        "evidence_quote": {"type": "string"},
        "benign_explanation_status": {"enum": ["supported", "rejected", "unresolved", "not_applicable"]},
        "benign_explanation": {"type": "string", "minLength": 1},
    },
    "required": ["relationship", "explanation", "evidence_quote",
                 "benign_explanation_status", "benign_explanation"],
}
SUBPANEL_SCHEMA = {
    "type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "label_raw": {"type": ["string", "null"]},
            "label_normalized": {"type": ["string", "null"]},
            "region": {"type": "string", "minLength": 1},
            "context_text": {"type": "string", "minLength": 1},
        }, "required": ["label_raw", "label_normalized", "region", "context_text"],
    },
}


def comparison_brief(packet: dict) -> dict:
    """The exact manifest is delivered; redundant provenance stays in the archive."""
    captions, panels = {}, []
    for p in packet.get("panels", []):
        key = p.get("caption_key") or p["uid"]
        captions[key] = {k: p.get(k) for k in ("caption_raw", "caption_normalized",
                            "caption_locator", "caption_normalizations", "caption_warnings")}
        # Historical packets predate typography variants; retain their actual
        # supplied caption when comparing evidence versions.
        captions[key]["caption_raw"] = p.get("caption_raw") or p.get("caption")
        captions[key]["caption_normalized"] = p.get("caption_normalized") or p.get("caption")
        panels.append({k: deepcopy(p.get(k)) for k in
                       ("uid", "path", "document", "figure_label", "caption_key", "subfigure",
                        "placements", "identity_gaps", "source_identity_status")})
        panels[-1]["caption_key"] = key
    return {
        "task": "Compare the specified candidates, then explain their scientific relationship. "
                "A candidate crop can contain several subpanels. Full figures show row/column "
                "labels and overview/detail context; localized matches may contain only a ruler.",
        "id": packet["id"], "policy": packet.get("policy"),
        "panels": panels, "captions": captions,
        "attachments": packet.get("attachments", []),
        "localized_comparison": packet.get("localized_comparison", {}),
        "measurements": packet.get("measurements"),
        "source_identity": packet.get("source_identity"),
        "context": {doc: {"mentions": c.get("mentions", {}), "gaps": c.get("gaps", [])}
                    for doc, c in packet.get("context", {}).items()},
    }


def validate_relationship(answer: dict, packet: dict) -> list[str]:
    if packet.get("policy") != "image-screen-v6":
        return []
    a = answer.get("relationship_assessment") or {}
    relation, status = a.get("relationship"), a.get("benign_explanation_status")
    decision = answer.get("decision")
    errors = []
    if not a:
        return ["pair screen lacks scientific relationship assessment"]
    channel = (answer.get("channel_assessment") or {}).get("relationship")
    allowed = CHANNEL_BINDS.get(channel)
    if allowed is not None and relation not in allowed:
        errors.append(
            f"channel/merge assessment {channel!r} contradicts scientific "
            f"relationship {relation!r}: "
            + ("a disclosed same-field merge is that relationship"
               if channel == "same_field_merge" else
               "a merge that cannot explain the pair cannot also be the "
               "pair's explanation")
        )
    if decision != "unresolved" and (relation == "unresolved" or status == "unresolved"):
        errors.append("unresolved benign explanation requires further review")
    if decision == "issue" and (relation != "distinct_claims" or status != "rejected"):
        errors.append("issue must identify distinct claims and reject the supported benign alternative")
    if decision == "innocuous" and relation == "distinct_claims":
        # NAMES THE FIX, because the model's usual error here is vocabulary,
        # not science: it answers "what do A and B claim to represent?" in a
        # field that asks "which relationship holds?". MEASURED on
        # internal collection: 33 of 142 Luna screens, every one of them
        # benign_explanation_status=supported with a proposed innocuous
        # decision -- i.e. the model had already concluded the reuse was
        # legitimate and then labelled it with the issue token.
        errors.append(
            "innocuous decision contradicts distinct-claims relationship: "
            "distinct_claims is the ISSUE relationship (the same content "
            "presented as two independent experimental claims). A legitimate "
            "reuse must name the relationship that makes it legitimate "
            "(same_field_merge, overview_detail, shared_control, furniture, "
            "source_alias or not_matching) and describe the competing claims "
            "in the explanation instead"
        )
    if decision == "issue" or relation in ("same_field_merge", "overview_detail", "shared_control"):
        quote = normalise(str(a.get("evidence_quote") or "").strip('"“”'))
        if not quote or not any(quote in normalise(c) for p in packet.get("panels", [])
                                for c in caption_variants(p)):
            errors.append("relationship quotation is absent from the candidate captions")
        expected_quote = answer.get("independent_claim_quote" if decision == "issue" else "evidence_quote")
        if quote != normalise(str(expected_quote or "").strip('"“”')):
            errors.append("relationship and decision must cite the same supporting passage")
        for p in packet.get("panels", []):
            for index, _ in enumerate(p.get("placements") or [{}]):
                if not any(r.get("uid") == p["uid"] and r.get("placement_index") == index
                           and r.get("status") == "observed" and str(r.get("context_text") or "").strip()
                           for r in answer.get("panel_readings", [])):
                    errors.append("relationship requires observed context for every candidate placement")
        if decision == "innocuous" and (answer.get("category") != "caption_explained" or status != "supported"):
            errors.append("legitimate reuse must be a supported caption-explained decision")
        if len(packet.get("panels", [])) > 2 and decision == "innocuous":
            errors.append("group clearance requires pairwise support; a single relationship is insufficient")
    return errors


def incomplete_read(answer: dict) -> bool:
    errors = " ".join(str(e) for e in answer.get("validation_errors", []))
    return (answer.get("images_delivered") is False or "panel readings do not cover" in errors
            or "delivery/read" in errors)

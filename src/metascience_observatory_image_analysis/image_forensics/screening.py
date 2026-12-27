"""Mandatory, evidence-versioned AI publication decisions for image candidates.

The detector is a candidate generator. This ledger is deliberately separate
from its pristine results: rerunning a legacy adjudicator cannot publish one.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import time
import uuid
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..atomicio import atomic_write_text
from .screening_config import (
    DEFAULT_SCREEN, DEFAULT_CONFIRM, DEFAULT_SCREEN_SELECTOR, DEFAULT_CONFIRM_SELECTOR,
)

POLICY = "image-screen-v6"
CLONE_POLICY = "image-clone-screen-v1"
# Pair-v4's semantic code digest at the start of this clone-contract rollout.
# Clone-only changes must not make every unrelated pair stale.
PAIR_V4_EVIDENCE_CODE = "b1b93eafb9c6627ccdac446ced9185f33bb3d0a3f65f6f2e079561d5b28c69c7"
CLONE_EVIDENCE_VERSION = "image-clone-evidence-v1"
LEDGER = Path(".image_track/ai_screening.json")
_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
SYSTEM = (_PROMPTS / "image_screening.md").read_text()
CLONE_SYSTEM = SYSTEM + "\n\n" + (_PROMPTS / "image_clone_screening.md").read_text()
SCHEMA = json.loads((_PROMPTS / "schema/image_screening.schema.json").read_text())
CLONE_SCHEMA = json.loads(json.dumps(SCHEMA))
CLONE_SCHEMA["properties"]["comparison_readings"] = {
    "type": "array", "minItems": 2, "maxItems": 2,
    "items": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "candidate": {"enum": ["A", "B"]},
            "attachment_id": {"type": "string"},
            "observed_content": {"type": "string", "minLength": 1},
        },
        "required": ["candidate", "attachment_id", "observed_content"],
    },
}
CLONE_SCHEMA["required"] = [*CLONE_SCHEMA["required"], "comparison_readings"]

# Pair-only extension: preserve the clone prompt/schema and its validity stamp.
SYSTEM += "\n\n" + (_PROMPTS / "image_channel_screening.md").read_text()
SCHEMA["properties"]["channel_assessment"] = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "relationship": {"enum": ["same_field_merge", "distinct_claims",
                                    "not_applicable", "unresolved"]},
        "explanation": {"type": "string", "minLength": 1},
        "evidence_quote": {"type": "string"},
    },
    "required": ["relationship", "explanation", "evidence_quote"],
}
LEGACY_PAIR_SCHEMA = json.loads(json.dumps(SCHEMA))
from .pair_context import ASSESSMENT_SCHEMA, SUBPANEL_SCHEMA
SYSTEM += "\n\n" + (_PROMPTS / "image_relationship_screening.md").read_text()
SCHEMA["properties"]["relationship_assessment"] = ASSESSMENT_SCHEMA
SCHEMA["properties"]["panel_readings"]["items"]["properties"]["subpanels"] = SUBPANEL_SCHEMA
SCHEMA["required"] = [*SCHEMA["required"], "panel_readings", "channel_assessment", "relationship_assessment"]


def is_clone(item: dict) -> bool:
    return item.get("detector_kind") == "intra_panel_clone"


def policy_for(item: dict) -> str:
    return CLONE_POLICY if is_clone(item) else POLICY


def system_for(item: dict) -> str:
    return CLONE_SYSTEM if is_clone(item) else SYSTEM


def schema_for(item: dict) -> dict:
    return CLONE_SCHEMA if is_clone(item) else SCHEMA


def read_ledger(root: Path) -> dict:
    p = Path(root) / LEDGER
    if not p.exists():
        return {"policy": POLICY, "items": {}}
    return json.loads(p.read_text())


@contextmanager
def ledger_lock(root: Path):
    # All screening writers and reconciliations use the same short-held lock.
    import fcntl

    p = Path(root) / LEDGER.with_suffix(".lock")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def evidence(root: Path, item: dict) -> dict:
    from .evidence import build_packet, prepare_visuals
    packet = build_packet(root, item)
    system, schema, policy = system_for(item), schema_for(item), policy_for(item)
    packet.update(policy=policy, screening_profile=("clone" if is_clone(item) else "pair"),
                  prompt_sha=hashlib.sha256(
                      (system + json.dumps(schema, sort_keys=True)).encode()).hexdigest())
    return prepare_visuals(root, packet)


def fingerprint(packet: dict) -> str:
    return hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()


def source_files(paper: Path) -> set[Path]:
    """Inputs shared by screening and the workbench's freshness checks."""
    files = set()
    for pattern in ("*.xml", "*.pdf", "*.html", "*.htm", "*.md", "markdown/*.md", "figures/*",
                    "*_figures.json", "*_images.json", "*_supplementary_info.json",
                    "*_linked_artifacts.json", "*.provenance.json", "metadata.json",
                    "panels/panel_index.json", "supplements/**/*", "supplementary/**/*",
                    "pmc_figures/**/*", "publisher_figures/**/*", "images/**/*",
                    ".extraction_cache/**/*.json"):
        files.update(paper.glob(pattern))
    return files


def input_stamp(root: Path, item: dict) -> str:
    """Cheap publication check; expensive context assembly is done only to judge."""
    from .evidence import VERSION
    from .channel_merge import code_sha as channel_code_sha
    files = set()
    for p in item.get("panels", []):
        paper = root / p["paper_dir"]
        files.add(paper / (p.get("image") or "__missing__"))
        if (p.get("document") or {}).get("path"):
            files.add(paper / p["document"]["path"])
        if p.get("parent_image"):
            files.add(paper / p["parent_image"])
        files.update(source_files(paper))
    stamps = []
    for path in sorted(files):
        if path.is_file():
            st = path.stat()
            stamps.append((str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        else:
            stamps.append((str(path), None, None))
    # Geometry, document identity, caption source, labels and uncertainty all
    # alter interpretation, including for the overwhelmingly common pair.
    panels = item.get("panels", [])
    clone = is_clone(item)
    system, schema, policy = system_for(item), schema_for(item), policy_for(item)
    evidence_code = (hashlib.sha256(json.dumps({
        "contract": CLONE_EVIDENCE_VERSION, "prompt": CLONE_SYSTEM,
        "schema": CLONE_SCHEMA}, sort_keys=True).encode()).hexdigest()
                     if clone else fingerprint({"base": PAIR_V4_EVIDENCE_CODE,
                                                "context_code": {name: hashlib.sha256(
                                                    Path(__file__).with_name(name).read_bytes()).hexdigest()
                                                    for name in ("evidence.py", "figure_context.py", "caption_context.py",
                                                                 "pair_context.py", "review_media.py", "screening.py")},
                                                "channel_code": channel_code_sha(),
                                                "channel_validation": hashlib.sha256(
                                                    Path(__file__).with_name("channel_validation.py").read_bytes()).hexdigest(),
                                                "visuals": hashlib.sha256(
                                                    Path(__file__).with_name("screening_visuals.py").read_bytes()).hexdigest()}))
    return fingerprint(
        {
            "files": stamps,
            "evidence_schema": CLONE_EVIDENCE_VERSION if clone else VERSION,
            "evidence_code": evidence_code,
            "panels": panels,
            "measurements": item.get("measurements"),
            "captions": item.get("captions"),
            "source_identity": item.get("source_identity"),
            "policy": policy,
            "prompt": system,
            "schema": schema,
        }
    )


def survives(record: Any, expected: str | None = None, policy: str = POLICY) -> bool:
    return (
        isinstance(record, dict)
        and record.get("policy") == policy
        and record.get("decision") == "issue"
        and record.get("validated") is True
        and record.get("confidence") in ("medium", "high")
        and (expected is None or record.get("fingerprint") == expected)
    )


def published_items(root: Path, items: list[dict]) -> list[dict]:
    ledger = read_ledger(root)
    out = []
    for item in items:
        # Deterministic clearances are published for the explicit audit view.
        # They do not require (and must not be reopened by) an AI screening
        # record.  The client-side standing filter keeps them out of the
        # normal queue.
        if item.get("cleared"):
            out.append(item)
            continue
        if str((item.get("decision") or {}).get("decision") or "").startswith("false_positive"):
            continue  # an AI rerun cannot resurrect a human-rejected finding
        rec = ledger.get("items", {}).get(item["id"])
        if rec:
            from ..history_publication import human_rejected
            if human_rejected(root,item["id"],rec.get("inputs_stamp")): continue
        if rec and survives(rec, policy=policy_for(item)) and rec.get("inputs_stamp") == input_stamp(root, item):
            item = dict(item)
            item["screening"] = rec
            item["cleared"] = False
            item["adjudication"] = {
                "verdict": "unexplained",
                "category": "none",
                "explanation": rec["explanation"],
                "confidence": rec["confidence"],
            }
            out.append(item)
    return out


def deterministic_clone_clearance(root: Path, item: dict) -> dict | None:
    """Re-evaluate retained clone candidates through today's detector gate."""
    if not is_clone(item) or len(item.get("panels") or []) != 1:
        return None
    panel = item["panels"][0]
    path = Path(root) / panel["paper_dir"] / (panel.get("image") or "__missing__")
    if not path.is_file():
        return None
    try:
        import numpy as np
        from PIL import Image
        from .image_analysis import _tier5_region_gate
        gray = np.asarray(Image.open(path).convert("L"))
        refused = _tier5_region_gate(gray, item.get("measurements") or {})
    except Exception as exc:
        warnings.warn(
            f"clone annotation gate unavailable for {item.get('id')}: "
            f"{type(exc).__name__}: {exc}; candidate remains eligible for screening",
            stacklevel=2,
        )
        return None  # missing deterministic capability is not a clearance
    if refused is None:
        return None
    return {"reason": refused[0], "detail": refused[1], "panel": panel["uid"]}


def expected_label(raw: str | None) -> str | None:
    """The normalized form we require for a printed panel label.

    `normalise_subletter` answers a NARROWER question: it returns a bare
    subletter (parentheses and brackets stripped, apostrophes unified to
    primes) and **None** for anything that is not one. Comparing the model's
    answer against that None while `raw` is non-empty demanded the model
    report NO LABEL for a panel it could plainly see labelled `ii`,
    `A*01:01`, `R444C`, `2a` or `A2` -- a claim that is false, and a rule no
    prompt states. MEASURED on internal collection: 21 label mismatches across
    the Luna screens, 17 of them exactly this shape, 8 whole screens refused
    on nothing else.

    The `subpanels` branch of `validate` already carried this fallback and the
    `subfigure_raw` branch did not, which is the drift this one function
    exists to prevent. A label that IS a subletter still has to be normalized
    (`(a)` -> `a`); a label that is not one is echoed verbatim.
    """
    from .evidence import normalise_subletter
    if not raw:
        return None
    return normalise_subletter(raw) or raw.strip() or None


def validate(answer: dict, packet: dict, images_delivered: bool) -> dict:
    import jsonschema

    from ..quotes import normalise

    errors = []
    quote_normalizations = []
    try:
        contract = (schema_for(packet) if is_clone(packet) or packet.get("policy") == POLICY
                    else LEGACY_PAIR_SCHEMA)
        jsonschema.validate(answer, contract)
    except jsonschema.ValidationError as exc:
        errors.append(exc.message)
    if not images_delivered:
        errors.append("panel image delivery/read was not established")
    if any(p.get("source_identity_status") == "mismatch" for p in packet.get("panels", [])):
        errors.append("source image changed since detection; retained crop cannot identify this document")
    if packet.get("schema"):
        expected = {(p["uid"], i): (p, pl) for p in packet["panels"]
                    for i, pl in enumerate(p.get("placements") or [{}])}
        readings = answer.get("panel_readings") or []
        seen = set()
        assets = {a["id"]: a for a in packet.get("attachments", [])}
        for r in readings:
            key = (r.get("uid"), r.get("placement_index"))
            if key in seen or key not in expected:
                errors.append("panel reading duplicates or invents a placement")
                continue
            seen.add(key)
            p, pl = expected[key]
            if r.get("document_id") != p["document"]["id"] or r.get("page") != pl.get("page"):
                errors.append("panel reading names the wrong document or page")
            raw = r.get("subfigure_raw")
            for sub in r.get("subpanels") or []:
                if expected_label(sub.get("label_raw")) != sub.get("label_normalized"):
                    errors.append("subpanel normalization changed the printed label")
            compound = (re.fullmatch(r"(?:Fig(?:ure)?\s*)?\d+([A-Za-z])", raw, re.IGNORECASE)
                        if is_clone(packet) and isinstance(raw, str) else None)
            compound_clone_label = bool(compound and r.get("subfigure_normalized") in
                                        (raw, compound.group(1)))
            if raw and expected_label(raw) != r.get("subfigure_normalized") \
                    and not compound_clone_label:
                errors.append(
                    f"subfigure normalization changed the printed label: "
                    f"{raw!r} normalizes to {expected_label(raw)!r}"
                )
            if r.get("status") == "observed":
                from .figure_context import figure_key
                asset = assets.get(r.get("attachment_id"), {})
                def matches(role):
                    if role.get("document_id") != p["document"]["id"]:
                        return False
                    if role.get("role") == "placement_context":
                        return (role.get("uid") == p["uid"] and role.get("page") == pl.get("page")
                                and role.get("placement_index") == r.get("placement_index"))
                    if role.get("role") == "full_figure":
                        expected_figure = figure_key(pl.get("figure_label") or p.get("figure_label"))
                        return bool(expected_figure and figure_key(role.get("label") or role.get("uid")) == expected_figure)
                    return role.get("role") in ("candidate", "parent_context") and role.get("uid") == p["uid"]
                if not any(matches(role) for role in asset.get("roles", [])):
                    errors.append("observed label has no attachment for this candidate/document")
            if r.get("status") == "unresolved" and (raw or r.get("subfigure_normalized")):
                errors.append("unresolved subfigure must not invent a label")
        if seen != set(expected):
            errors.append("panel readings do not cover every candidate placement")
    clone = is_clone(packet)
    if not clone:
        from .channel_validation import validate_channel_assessment
        from .pair_context import validate_relationship
        errors.extend(validate_channel_assessment(answer, packet))
        errors.extend(validate_relationship(answer, packet))
    if clone:
        assets = {a["id"]: a for a in packet.get("attachments", [])}
        readings = answer.get("comparison_readings") or []
        seen_regions = set()
        for reading in readings:
            candidate = reading.get("candidate")
            asset = assets.get(reading.get("attachment_id"), {})
            expected_role = f"clone_region_{str(candidate).lower()}"
            if candidate in seen_regions or candidate not in ("A", "B"):
                errors.append("clone comparison reading duplicates or invents a region")
                continue
            seen_regions.add(candidate)
            if not any(role.get("role") == expected_role for role in asset.get("roles", [])):
                errors.append(f"clone region {candidate} was not read from its localized attachment")
        if seen_regions != {"A", "B"}:
            errors.append("clone comparison readings must cover regions A and B")
    if answer.get("decision") == "issue":
        if answer.get("category") != "scientific_content" or not all(
            str(answer.get(k, "")).strip() for k in ("matching_content", "region_a", "region_b")
        ):
            errors.append("issue lacks identified scientific content in both images")
        if answer.get("content_role") != "experimental_result":
            errors.append(
                "reuse of a procedural illustration or furniture "
                "is not an experimental duplication issue"
            )
        if not clone:
            quote = normalise(str(answer.get("independent_claim_quote", "")).strip('"\u201c\u201d'))
            from .caption_context import caption_variants
            captions = [normalise(c) for p in packet["panels"] for c in caption_variants(p)]
            captions += [
                normalise(v.get("caption", ""))
                for ctx in packet.get("context", {}).values()
                for v in ctx.get("captions", {}).values()
            ]
            if not quote or not any(quote in c for c in captions):
                errors.append(
                    "issue lacks a verified caption quotation "
                    "supporting independent experimental claims"
                )
    if answer.get("category") == "source_alias":
        if clone:
            errors.append("source_alias does not apply to two regions within one panel")
        elif not (packet.get("source_identity") or {}).get("verified"):
            errors.append(
                "source-alias clearance requires verified identity of candidates A and B, "
                "not each candidate and its own full figure"
            )
    if answer.get("category") == "caption_explained":

        def norm(value):
            return normalise(str(value).strip('"\u201c\u201d'))

        quote = norm(answer.get("evidence_quote", ""))
        from .caption_context import caption_variants
        captions = [norm(c) for p in packet["panels"] for c in caption_variants(p)]
        captions += [
            norm(v.get("caption", ""))
            for v in (packet.get("captions") or {}).values()
            if isinstance(v, dict)
        ]
        for ctx in packet.get("context", {}).values():
            captions += [norm(v.get("caption", "")) for v in ctx.get("captions", {}).values()]
            captions += [norm((ctx.get("methods") or {}).get("text", ""))]
            captions += [
                norm(m.get("sentence", "")) for ms in ctx.get("mentions", {}).values() for m in ms
            ]
        if not quote or not any(quote in c for c in captions):
            # A clone can live in a diagram whose caption is rasterized into
            # the delivered page and therefore absent from text extraction.
            # Accept that visual caption only for an innocuous procedural
            # illustration, and only when an observed reading ties the quote
            # to the correct delivered placement-context attachment.
            assets = {a["id"]: a for a in packet.get("attachments", [])}
            visual_procedure_quote = (
                is_clone(packet)
                and images_delivered
                and answer.get("decision") == "innocuous"
                and answer.get("content_role") == "procedure_illustration"
                and quote
                and any(
                    reading.get("status") == "observed"
                    and quote in norm(reading.get("context_text", ""))
                    and any(role.get("role") == "placement_context"
                            for role in assets.get(reading.get("attachment_id"), {}).get("roles", []))
                    for reading in answer.get("panel_readings") or []
                )
            )
            if visual_procedure_quote:
                return result_with_validation(answer, errors, quote_normalizations)
            # PDF ToUnicode errors sometimes turn a PRIME into '=' (the live
            # MCB Figure 2 regression). Only a visually observed primed label
            # from this candidate/document permits the DELIMITED label token
            # to be normalized. Never rewrite an equation, or an unseen label.
            # Original text remains in the packet; this transformation is
            # recorded on the judgment and forwarded to the adjudicator.
            variants = []
            if images_delivered and not errors:
                for p in packet.get("panels", []):
                    changes = []
                    text = p.get("caption") or ""
                    for r in answer.get("panel_readings") or []:
                        label = r.get("subfigure_normalized") or ""
                        if (r.get("uid") != p.get("uid") or r.get("status") != "observed" or
                                r.get("document_id") != (p.get("document") or {}).get("id") or
                                not re.fullmatch(r"[A-Za-z]′", label)):
                            continue
                        pattern = r"\b" + re.escape(label[0]) + r"=(?=\s*[,;)])"
                        text, count = re.subn(pattern, label, text)
                        if count:
                            changes.append({"document_id": r["document_id"],
                                            "raw_token": label[0]+"=", "normalized_token": label,
                                            "basis": "observed primed label in delivered image",
                                            "attachment_id": r.get("attachment_id")})
                    if changes:
                        variants.append((norm(text), changes))
            matched = next((changes for text, changes in variants if quote and quote in text), None)
            if matched:
                quote_normalizations = matched
            else:
                errors.append("supporting quotation is absent from supplied captions")
    if not errors:
        for p in packet.get("panels", []):
            for quote in (answer.get("evidence_quote"), answer.get("independent_claim_quote")):
                q = normalise(str(quote or "").strip('"“”'))
                if (q and q in normalise(p.get("caption_normalized") or "")
                        and q not in normalise(p.get("caption_raw") or "")):
                    quote_normalizations.extend({**change, "document_id": p.get("document", {}).get("id"),
                                                 "pages": p.get("caption_locator", {}).get("pages", [])}
                                                for change in p.get("caption_normalizations", []))
    return result_with_validation(answer, errors, quote_normalizations)


def result_with_validation(answer: dict, errors: list[str], quote_normalizations: list[dict]) -> dict:
    result = dict(answer)
    result["proposed_decision"] = answer.get("decision")
    relationship = answer.get("relationship_assessment") or {}
    if relationship and not errors:
        result["explanation"] = str(result.get("explanation") or "") + "\n\nScientific relationship: " + relationship["explanation"]
    assessment = answer.get("channel_assessment")
    if isinstance(assessment, dict) and not errors:
        # Existing report/workbench consumers display explanation, so this
        # obligation cannot become a stored field nobody sees.
        detail = str(assessment.get("explanation") or "").strip()
        if detail:
            summary = "Channel/merge assessment: " + detail
            if summary not in str(result.get("explanation") or ""):
                result["explanation"] = str(result.get("explanation") or "") + "\n\n" + summary
    result["validated"] = not errors
    result["validation_errors"] = errors
    result["quote_normalizations"] = quote_normalizations
    if errors:
        result.update(decision="unresolved", confidence="low")
    return result


def needs_escalation(answer: dict) -> bool:
    relationship = answer.get("relationship_assessment") or {}
    return (
        not answer.get("validated")
        or answer.get("decision") == "unresolved"
        or answer.get("confidence") == "low"
        or relationship.get("relationship") == "unresolved"
        or relationship.get("benign_explanation_status") == "unresolved"
    )


def preferred_attempt(attempts: list[dict]) -> dict:
    """Use the newest structurally valid judgment, never a broken confirmer.

    Confirmation is advisory.  A timeout, placeholder, or malformed second
    response must not erase a complete first reading and turn an
    evidence-based unresolved decision into a transport failure.
    """
    return next((attempt for attempt in reversed(attempts) if attempt.get("validated")), attempts[-1])


def terminal_evidence_block(answer: dict) -> bool:
    """A deterministic prerequisite cannot be repaired by a second model."""
    return answer.get("terminal_evidence_block") in ("source_identity_unverified", "missing_evidence")


async def judge(
    packet: dict, backend: str, model: str, timeout: int = 300, previous: dict | None = None,
    trace_path: Path | None = None,
) -> dict:
    from ..runtime import _build_claude_cmd, _extract_json, _run_stage
    from ..llm_backend import resolve_backend

    paths = [p["path"] for p in packet["panels"] if p["sha256"]]
    base = {"backend": backend, "model": model}
    if packet.get("deterministic_clearance"):
        clearance = packet["deterministic_clearance"]
        assets = packet.get("attachments") or []
        readings = []
        for candidate in ("A", "B"):
            role = f"clone_region_{candidate.lower()}"
            attachment = next((a for a in assets if any(
                r.get("role") == role for r in a.get("roles", []))), None)
            if attachment:
                readings.append({"candidate": candidate, "attachment_id": attachment["id"],
                                 "observed_content": clearance["detail"]})
        return {
            "backend": "deterministic", "model": None,
            "decision": "innocuous", "confidence": "high", "validated": True,
            "category": "furniture", "content_role": "furniture",
            "explanation": clearance["detail"], "matching_content": "",
            "region_a": "measured source region", "region_b": "measured copy region",
            "evidence_quote": "", "independent_claim_quote": "",
            "comparison_readings": readings, "panel_readings": [],
            "validation_errors": [], "quote_normalizations": [],
            "images_delivered": True,
            "image_delivery": {"method": "deterministic_pixel_gate", "complete": True,
                               "required": assets, "missing": [], "read_paths": paths},
            "deterministic_clearance": clearance,
            "cost_usd": 0, "wall_seconds": 0, "input_tokens": 0, "output_tokens": 0,
        }
    if model == "gpt-5.3-codex-spark":
        return {
            **base,
            "decision": "unresolved",
            "confidence": "low",
            "validated": False,
            "validation_errors": ["Spark does not support image input"],
            "explanation": "Image input unsupported",
        }
    missing = [p.get("image_unavailable_reason") or f"Missing candidate {p.get('uid')}"
               for p in packet["panels"] if not p.get("sha256") or not Path(p["path"]).is_file()]
    missing += [f"Missing context attachment {a.get('id')}" for a in packet.get("attachments", [])
                if not a.get("sha256") or not Path(a["path"]).is_file()]
    missing += [f"Changed source stream for {p.get('uid')}" for p in packet["panels"]
                if p.get("source_identity_status") == "mismatch"]
    if not paths or missing:
        return {
            **base,
            "decision": "unresolved",
            "confidence": "low",
            "validated": False,
            "validation_errors": missing or ["missing panel images"],
            "explanation": "Screening could not run: " + "; ".join(missing or ["missing panel images"]),
            "terminal_evidence_block": "missing_evidence",
        }
    try:
        from .evidence import attachments, attach_to_command, delivery
        packet = dict(packet)
        packet["attachments"] = packet.get("attachments") or attachments(packet)
        localized = packet.get("localized_comparison", {"images": []})
        system, schema = system_for(packet), schema_for(packet)
        cmd = _build_claude_cmd(
            system_prompt=system,
            allowed_tools=["Read"],
            model=model,
            effort="high",
            json_schema=schema,
            paper_dir=Path(paths[0]).parent,
            backend=resolve_backend(backend),
            vision=True,
        )
        attach_to_command(cmd, packet, backend)
        from .pair_context import comparison_brief
        prompt = json.dumps(comparison_brief(packet) if packet.get("policy") == POLICY and not is_clone(packet)
                            else packet, indent=2)
        if len(paths) == 1 and not is_clone(packet):
            prompt += (
                "\nThis is a single embedded image reused at multiple PDF placements. "
                "A and B refer to distinct placements listed in the evidence, not two files. "
                "Inspect their full-figure context. Overlapping placements at the same "
                "location are PDF rendering layers, not independent experimental panels. "
                "If distinct claims cannot be located, return unresolved or innocuous as supported."
            )
        elif len(paths) > 2:
            prompt += (
                "\nThis candidate is a group: compare ALL supplied candidate panels, not just "
                "the first and last. Name the exact pair and their locations for any issue. "
                "Only clear the group if every proposed reuse has an innocuous explanation."
            )
        if previous:
            prompt += (
                "\nPrevious screen (not ground truth); reassess independently:\n"
                + json.dumps({k: v for k, v in previous.items() if k not in
                              ("image_delivery", "attempts", "evidence_packet")})
                + "\nComplete the reading now. Correct the listed validation errors using the supplied "
                  "evidence; a mistaken source_alias category can instead be caption_explained. "
                  "Return a completed assessment, not a plan to inspect."
            )
        stage = await _run_stage(cmd, prompt, timeout=timeout, stage_label="mandatory image screen")
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(trace_path, json.dumps({"system": system, "prompt": prompt,
                                                     "stage": stage}, default=str))
        answer, _ = _extract_json(stage)
        receipt = delivery(packet, stage, backend)
        delivered = receipt["complete"]
        result = validate(answer if isinstance(answer, dict) else {}, packet, delivered)
        return {
            **result,
            **base,
            "images_delivered": delivered,
            "image_delivery": {**receipt, "localized": localized},
            "cost_usd": stage.get("cost_usd"),
            "wall_seconds": stage.get("wall_seconds"),
            "input_tokens": stage.get("input_tokens"),
            "output_tokens": stage.get("output_tokens"),
        }
    except Exception as exc:
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(trace_path, json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return {
            **base,
            "decision": "unresolved",
            "confidence": "low",
            "validated": False,
            "explanation": f"Screen failed: {type(exc).__name__}: {exc}",
            "validation_errors": [str(exc)],
        }


def delivered_images(messages: list[dict]) -> set[str]:
    calls, succeeded, grok_reads = {}, set(), set()
    for event in messages:
        for b in (event.get("message") or {}).get("content", []):
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use" and b.get("name") in ("Read", "view_image", "read_file"):
                spec = b.get("input") or {}
                path = spec.get("file_path") or spec.get("path") or spec.get("target_file")
                if path:
                    calls[b.get("id")] = str(Path(path).resolve())
                if b.get("grok_meta_tool") == "read_file" or b.get("name") == "read_file":
                    grok_reads.add(b.get("id"))
            if b.get("type") == "tool_result" and not b.get("is_error"):
                content = b.get("content")
                if isinstance(content, list) and any(
                    c.get("type") == "image" for c in content if isinstance(c, dict)
                ):
                    succeeded.add(b.get("tool_use_id"))
                elif isinstance(content, str) and b.get("tool_use_id") in grok_reads:
                    # Observed in a live Grok image read on 2026-09-09:
                    # read_file(target_file) returns JSON ReadFile/ImageContent.
                    # TextContent (even text claiming an image was read) is not
                    # image delivery. Validate the encoded image bytes too.
                    try:
                        import base64
                        from io import BytesIO
                        from PIL import Image
                        obj = json.loads(content)
                        image = obj.get("ImageContent") or {}
                        if obj.get("type") != "ReadFile" or not str(image.get("mime_type", "")).startswith("image/"):
                            continue
                        data = base64.b64decode(image["data"], validate=True)
                        with Image.open(BytesIO(data)) as im:
                            im.verify()
                        succeeded.add(b.get("tool_use_id"))
                    except (ValueError, KeyError, OSError, TypeError):
                        # A malformed payload is a failed delivery, reflected
                        # in the caller's missing list, never a successful read.
                        continue
    return {calls[k] for k in succeeded if k in calls}


async def review_packet(packet: dict, screen: tuple[str, str], confirm: tuple[str, str],
                        timeout: int = 300, trace_dir: Path | None = None,
                        budget=None) -> list[dict]:
    """Shared production/evaluation route, at most three attempts per packet.

    ``budget`` is an optional ``call_budget.CallBudget``.  When it refuses a
    call, a non-validated placeholder is recorded in place of the answer, which
    keeps ``needs_escalation`` true and keeps ``preferred_attempt`` from
    selecting it.  The candidate therefore stays unresolved rather than
    inheriting an unvalidated or low-confidence first reading as its verdict --
    a spending limit must not become a scientific conclusion.
    """
    from .call_budget import budget_blocked_attempt
    from .pair_context import incomplete_read
    attempts = []

    async def invoke(route, previous=None) -> bool:
        if budget is not None and not budget.reserve():
            stage = "initial_screen" if not attempts else "escalation"
            attempts.append(budget_blocked_attempt(*route, stage=stage))
            return False
        kwargs = {"timeout": timeout, "previous": previous}
        if trace_dir is not None:
            kwargs["trace_path"] = trace_dir / f"attempt-{len(attempts)+1}.json"
        attempts.append(await judge(packet, *route, **kwargs))
        return True

    if not await invoke(screen):
        return attempts
    if needs_escalation(attempts[0]) and not terminal_evidence_block(attempts[0]):
        if await invoke(confirm, attempts[0]):
            if not is_clone(packet) and incomplete_read(attempts[-1]):
                await invoke(confirm, attempts[-1])
    return attempts


async def screen_item(
    root: Path,
    item: dict,
    *,
    screen: tuple[str, str],
    confirm: tuple[str, str],
    timeout: int = 300,
    force=False,
    budget=None,
) -> dict:
    if item.get("cleared"):
        return {"id": item["id"], "skipped": "deterministically_cleared",
                "decision": "innocuous"}
    from ..history_runtime import preserve_image
    for head in item["papers"]:
        preserve_image(root / head["dir"], "Before screening")
    inputs_stamp = input_stamp(root, item)
    policy = policy_for(item)
    old = read_ledger(root).get("items", {}).get(item["id"])
    routing = {"screen": list(screen), "confirm": list(confirm)}
    if (
        not force
        and old
        and old.get("policy") == policy
        and old.get("inputs_stamp") == inputs_stamp
        and old.get("routing") == routing
        and (not needs_escalation(old) or terminal_evidence_block(old))
    ):
        return {"id": item["id"], "skipped": "current", "decision": old["decision"]}
    packet = evidence(root, item)
    clearance = deterministic_clone_clearance(root, item)
    if clearance:
        packet["deterministic_clearance"] = clearance
    stamp = fingerprint(packet)
    from .evidence import persist_packet
    packet_ref = persist_packet(root, packet)
    owner = uuid.uuid4().hex
    with ledger_lock(root):
        ledger = read_ledger(root)
        claim = ledger.get("claims", {}).get(item["id"], {})
        if claim.get("until", 0) > time.time():
            return {"id": item["id"], "skipped": "another worker is screening this candidate"}
        ledger.setdefault("claims", {})[item["id"]] = {
            "owner": owner,
            "until": time.time() + timeout * 3 + 300,
        }
        atomic_write_text(root / LEDGER, json.dumps(ledger, indent=1))
    from ..history_runtime import begin_screening_attempt, finish_screening_attempt
    attempt = None
    attempts = []
    failure_status = "failed"
    failure_detail = "Screening did not commit: evidence changed, the lease was replaced, or a newer judgment was saved."
    try:
        attempt = begin_screening_attempt(root, item, policy, routing)
        attempts = await review_packet(packet, screen, confirm, timeout,
                                       budget=budget)
        # Pair screening keeps its established last-adjudicator semantics. The
        # fallback is part of the clone profile only, where a malformed
        # confirmer otherwise recreates the missing-region failure this
        # contract exists to prevent.
        selected = preferred_attempt(attempts) if is_clone(item) else attempts[-1]
        final = {
            **selected,
            "policy": policy,
            "screening_profile": "clone" if is_clone(item) else "pair",
            "fingerprint": stamp,
            "evidence_packet": packet_ref,
            "attempts": attempts,
            "inputs_stamp": inputs_stamp,
            "routing": routing,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        with ledger_lock(root):
            # Re-read the candidates before committing, not only the image bytes.
            from ..image_review import _cross_items, _within_items
            from ..image_review import read_ledger as reviews

            dirs = [root / p["dir"] for p in item["papers"]]
            candidates = (
                _within_items(dirs[0], False, [], root)
                if item["kind"] == "within"
                else _cross_items(dirs, False, reviews(root), [], root)
            )
            current = next((x for x in candidates if x["id"] == item["id"]), None)
            ledger = read_ledger(root)
            if ledger.get("claims", {}).get(item["id"], {}).get("owner") != owner:
                return {"id": item["id"], "error": "screening lease was replaced"}
            ledger["claims"].pop(item["id"], None)
            if current is None or input_stamp(root, current) != inputs_stamp:
                atomic_write_text(root / LEDGER, json.dumps(ledger, indent=1))
                return {"id": item["id"], "error": "evidence changed while screening"}
            prior = ledger["items"].get(item["id"])
            if prior != old:
                atomic_write_text(root / LEDGER, json.dumps(ledger, indent=1))
                return {"id": item["id"], "error": "another worker committed a newer screen"}
            if prior:
                ledger.setdefault("history", []).append({"id": item["id"], "record": prior})
            ledger["items"][item["id"]] = final
            atomic_write_text(root / LEDGER, json.dumps(ledger, indent=1))
        finish_screening_attempt(attempt, committed=True, judgments=attempts)
        return {
            "id": item["id"],
            "decision": final["decision"],
            "confidence": final["confidence"],
            "validated": final["validated"],
            "escalated": len(attempts) > 1,
        }
    except BaseException as exc:
        failure_status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
        failure_detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        with ledger_lock(root):
            ledger = read_ledger(root)
            if ledger.get("claims", {}).get(item["id"], {}).get("owner") == owner:
                ledger["claims"].pop(item["id"], None)
                atomic_write_text(root / LEDGER, json.dumps(ledger, indent=1))
        if attempt:
            finish_screening_attempt(attempt, status=failure_status, detail=failure_detail, judgments=attempts)


async def screen_paper_result(
    paper: Path, result: dict, *, coverage: dict | None = None
) -> list[dict]:
    """The full analysis pipeline's mandatory screen before image-row injection."""
    from ..image_review import _within_items
    from .screening_reconcile import current_items, image_document, project_root

    root = project_root(paper)
    from ..history_runtime import preserve_image
    preserve_image(paper, "Before full-audit screening")
    with ledger_lock(root):
        target = paper / "image_duplication_findings.json"
        if target.exists() and json.loads(target.read_text()) != result:
            original = target.read_text()
            archive = (
                paper / ".image_screening_history" / hashlib.sha256(original.encode()).hexdigest()
            )
            archive.mkdir(parents=True, exist_ok=True)
            atomic_write_text(archive / target.name, original)
        atomic_write_text(target, json.dumps(result, indent=1))
    screen = tuple(os.environ.get("METASCIENCE_IMAGE_SCREEN", DEFAULT_SCREEN_SELECTOR).split(":", 1))
    confirm = tuple(os.environ.get("METASCIENCE_IMAGE_CONFIRM", DEFAULT_CONFIRM_SELECTOR).split(":", 1))
    items = [item for item in _within_items(paper, True, [], root)
             if not item.get("cleared")]
    for item in items:
        await screen_item(root, item, screen=screen, confirm=confirm)
    if coverage is not None:
        ledger = read_ledger(root).get("items", {})
        unresolved = 0
        for item in items:
            rec = ledger.get(item["id"], {})
            if (rec.get("policy") != policy_for(item)
                    or rec.get("inputs_stamp") != input_stamp(root, item)
                    or needs_escalation(rec)):
                unresolved += 1
        coverage.update(n_candidates=len(items), n_unresolved=unresolved)
    return image_document({"findings": []}, paper, current_items(paper))["findings"]


async def run(root: Path, screen=DEFAULT_SCREEN, confirm=DEFAULT_CONFIRM, workers=2,
              limit=None, ids=None, timeout=300, force=False, reconcile=True,
              max_calls=None):
    from ..analysis_runs import Archive, provenance, read
    from ..history_runtime import CONTEXT
    archive = Archive(root)
    execution = archive.execution("image_forensics", name="AI screening", components=["image_forensics"],
                                  configuration={"screen": list(screen), "confirm": list(confirm), "force": force,
                                                 "limit": limit, "ids": ids,
                                                 "max_calls": max_calls,
                                                 "policies": {"pair": POLICY, "clone": CLONE_POLICY}},
                                  provenance=provenance(
                                      "image_forensics",
                                      screening_policy={"pair": POLICY, "clone": CLONE_POLICY}))
    token = CONTEXT.set({"root": str(archive.root), "execution_id": execution["id"], "screening_execution": True})
    try:
        result = await _run_screening(root, screen, confirm, workers, limit, ids,
                                      timeout, force, reconcile, max_calls)
        archive.finish_execution(execution["id"], "completed")
        from ..history_db import try_sync
        run_index = read(archive.base / "index.json", {"runs": {}}).get("runs", {})
        created = [uid for uid, record in run_index.items()
                   if record.get("execution_id") == execution["id"]]
        print(json.dumps({"finalization": {"stage": "shared_sync", "runs": len(created)}}), flush=True)
        sync_result = await asyncio.to_thread(try_sync, root, created)
        print(json.dumps({"shared_sync": sync_result}), flush=True)
        return result
    except BaseException as exc:
        archive.finish_execution(execution["id"], "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed")
        raise
    finally:
        CONTEXT.reset(token)


async def _run_screening(
    root: Path,
    screen=DEFAULT_SCREEN,
    confirm=DEFAULT_CONFIRM,
    workers=2,
    limit=None,
    ids=None,
    timeout=300,
    force=False,
    reconcile=True,
    max_calls=None,
):
    from .call_budget import CallBudget
    from ..image_review import build_items, write_cache

    if ids is not None and all(uid.startswith("within:") for uid in ids):
        from ..image_review import _within_items
        owners = sorted({uid[len("within:"):].rsplit(":", 1)[0] for uid in ids})
        papers = [(root / owner).resolve() for owner in owners]
        for paper in papers:
            paper.relative_to(root.resolve())
        items = [item for paper in papers for item in _within_items(paper, True, [], root)
                 if not item.get("cleared")]
    else:
        items = [item for item in build_items(
            root, materialise=True, include_candidates=True)["items"]
            if not item.get("cleared")]
    if ids:
        items = [i for i in items if i["id"] in ids]
    if not force:
        records = read_ledger(root).get("items", {})
        routing = {"screen": list(screen), "confirm": list(confirm)}
        items = [
            i
            for i in items
            if not (
                (r := records.get(i["id"]))
                and r.get("policy") == policy_for(i)
                and r.get("routing") == routing
                and r.get("inputs_stamp") == input_stamp(root, i)
                and (not needs_escalation(r) or terminal_evidence_block(r))
            )
        ]
    if limit is not None:
        items = items[:limit]
    sem = asyncio.Semaphore(workers)
    log = root / ".image_track/screening_runs" / f"{uuid.uuid4().hex}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    # Persist the affected scope BEFORE screening so a crash after the last
    # saved decision can resume finalization even when every screen is current.
    pending_dir = root / ".image_track/reconciliation_pending"
    if reconcile and items:
        pending_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(pending_dir / log.name,
                          json.dumps(sorted({p["dir"] for item in items for p in item["papers"]})))
    budget = CallBudget(max_calls, label=str(root.name))
    print(
        json.dumps(
            {"run_log": str(log), "candidates": len(items), "screen": screen,
             "confirm": confirm, "call_budget": budget.snapshot()}
        ),
        flush=True,
    )

    async def one(item):
        async with sem:
            # Checked before the lease is claimed and the packet is built, so an
            # unfundable candidate costs nothing at all and is not left holding
            # a claim another worker would have to wait out.
            if budget.exhausted:
                r = {"id": item["id"], "skipped": "call_budget_exhausted",
                     "call_budget": budget.snapshot()}
            else:
                r = await screen_item(
                    root, item, screen=screen, confirm=confirm, timeout=timeout,
                    force=force, budget=budget,
                )
            print(json.dumps(r), flush=True)
            with log.open("a") as f:
                f.write(json.dumps(r) + "\n")
            return r

    results = await asyncio.gather(*(one(i) for i in items))
    not_attempted = sum(1 for r in results
                        if isinstance(r, dict) and r.get("skipped") == "call_budget_exhausted")
    budget_report = budget.snapshot() | {
        "candidates_not_attempted": not_attempted,
        "stopped_on_call_budget": bool(budget.exhausted and not_attempted),
    }
    # A truncated screen must never read as a complete one.
    if budget_report["stopped_on_call_budget"]:
        print(json.dumps({"warning": "PARTIAL SCREEN: the model-call ceiling was "
                                     "reached", "call_budget": budget_report}), flush=True)
    with log.open("a") as f:
        f.write(json.dumps({"call_budget_summary": budget_report}) + "\n")
    atomic_write_text(log.with_suffix(".budget.json"), json.dumps(budget_report, indent=1))
    if reconcile:
        from .screening_reconcile import reconcile_project

        pending = list(pending_dir.glob("*.jsonl"))
        affected = sorted({name for path in pending for name in json.loads(path.read_text())})
        report = reconcile_project(
            root, papers=[root / name for name in affected],
            progress=lambda state: print(json.dumps({"finalization": state}), flush=True))
        if not report["sync_pending"]:
            for path in pending:
                path.unlink(missing_ok=True)
        print(
            json.dumps({"reconciliation": {k: v for k, v in report.items() if k != "papers"}}),
            flush=True,
        )
    else:
        write_cache(root, materialise=False)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--screen", default=DEFAULT_SCREEN_SELECTOR)
    p.add_argument("--confirm", default=DEFAULT_CONFIRM_SELECTOR)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-model-calls", type=int, default=None,
                   help="hard ceiling on paid model calls (0 = none); counts every "
                        "screen, escalation and retry, unlike --limit which slices "
                        "candidates")
    p.add_argument("--id", action="append")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.workers < 1 or (a.limit is not None and a.limit < 1):
        p.error("workers and limit must be positive")
    asyncio.run(
        run(
            a.root.resolve(),
            tuple(a.screen.split(":", 1)),
            tuple(a.confirm.split(":", 1)),
            a.workers,
            a.limit,
            a.id,
            a.timeout,
            a.force,
            max_calls=a.max_model_calls,
        )
    )


if __name__ == "__main__":
    main()

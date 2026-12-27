"""Replace current image findings, retaining audit originals and run identities."""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

from ..atomicio import atomic_write_text
from .screening import CLONE_POLICY, POLICY, ledger_lock, policy_for, published_items


def screening_fields(record: dict) -> tuple[str, dict]:
    """The v2 description is capped at 700; retain the full judgment as evidence."""
    explanation = record["explanation"]
    description = explanation
    if len(description) > 700:
        description = description[:697].rsplit(" ", 1)[0] + "..."
    return description, {
        "policy": record.get("policy", POLICY),
        "fingerprint": record["fingerprint"],
        "decision": record["decision"],
        "confidence": record["confidence"],
        "explanation": explanation,
        "evidence_packet": record.get("evidence_packet"),
        "image_delivery": record.get("image_delivery"),
        "panel_readings": record.get("panel_readings"),
        "channel_assessment": record.get("channel_assessment"),
        "relationship_assessment": record.get("relationship_assessment"),
        "comparison_readings": record.get("comparison_readings"),
        "screening_profile": record.get("screening_profile"),
        "quote_normalizations": record.get("quote_normalizations"),
    }


def project_root(paper: Path) -> Path:
    for p in paper.parents:
        if (p / ".image_track").is_dir():
            return p
    return paper.parent


def current_items(paper: Path) -> list[dict]:
    from ..image_review import _cross_items, _within_items, read_ledger

    root = project_root(paper)
    candidates = _within_items(paper, False, [], root)
    candidates += _cross_items([paper], False, read_ledger(root), [], root)
    # Reconciliation writes publishable *findings*.  Deterministically
    # cleared candidates remain in the review feed for audit, but must never
    # be rebuilt as forensic findings.
    return [item for item in published_items(root, candidates)
            if not item.get("cleared")]


def project_document(doc: dict, paper: Path, items: list[dict] | None = None) -> dict:
    """Replace only explicitly image-track-owned rows. Never touch analyst rows."""
    out = deepcopy(doc)
    if not any(r.get("producer") == "image_track" for r in doc.get("findings", [])):
        return out
    items = current_items(paper) if items is None else items
    by_panels = {tuple(sorted(p["uid"] for p in i["panels"])): i for i in items}
    rows = []
    for row in out.get("findings", []):
        if row.get("producer") != "image_track":
            rows.append(row)
            continue
        uids = (row.get("inputs") or {}).get("panel_ids") or []
        item = by_panels.get(tuple(sorted(uids))) if uids else None
        if item is None:
            continue
        rec = item["screening"]
        row["description"], info = screening_fields(rec)
        row.setdefault("inputs", {})["ai_screening"] = info
        rows.append(row)
    out["findings"] = rows
    return out


def image_document(doc: dict, paper: Path, items: list[dict]) -> dict:
    """Rebuild all survivors, including those beyond the old ten-row budget."""
    from ..findings_v2 import assign_finding_ids
    from .image_track import _find_pdfs, _findings_rows_v2

    out = deepcopy(doc)
    result_path = paper / "image_duplication_findings.json"
    result = (
        json.loads(result_path.read_text()) if result_path.exists() else {"duplicate_groups": []}
    )
    pdf = _find_pdfs(paper)[0] or paper / "__no_pdf__.pdf"
    rows = []
    for item in items:
        if item["kind"] == "within":
            index = item["group_index"] - 1
            g = deepcopy(result["duplicate_groups"][index])
        else:
            if paper.resolve().relative_to(project_root(paper).resolve()).as_posix() != min(p["dir"] for p in item["papers"]):
                continue  # one canonical database row per cross-paper pair
            index = None
            g = {
                "kind": "cross_paper_image_reuse",
                "panels": [p["uid"] for p in item["panels"]],
                "placements": {p["uid"]: p["placements"] for p in item["panels"]},
                "figure_labels": item["figure_labels"],
                "spans_figures": True,
                "severity_before_quarantine": "indeterminate",
            }
        g["duplication_evidence"] = True
        rec = item["screening"]
        g["sentence"] = rec["explanation"]
        built = _findings_rows_v2({**result, "duplicate_groups": [g]}, pdf, paper)
        for row in built:
            row["slug"] = item["source_id"]
            row["description"], info = screening_fields(rec)
            row["inputs"]["group_index"] = index
            if item["kind"] == "cross":
                row["inputs"]["image_scope"] = "cross"
            row["inputs"]["ai_screening"] = info
        rows.extend(built)
    assign_finding_ids(rows, paper.name)
    out["findings"] = rows
    from ..image_review import _within_items
    from .screening import input_stamp, needs_escalation, read_ledger

    root = project_root(paper)
    ledger = read_ledger(root).get("items", {})
    candidates = _within_items(paper, False, [], root)
    complete = bool(candidates) and all(
        (r := ledger.get(i["id"], {})).get("policy") == policy_for(i)
        and not needs_escalation(r)
        and r.get("inputs_stamp") == input_stamp(root, i)
        for i in candidates
    )
    out["adjudication"] = {
        "ran": complete,
        "summary": (
            f"AI screening completed; {len(rows)} active image findings."
            if complete
            else "AI screening has pending or unresolved candidates; "
            "only completed survivors are published."
        ),
    }
    if "image_forensics" in out.get("channels", {}):
        out["channels"]["image_forensics"]["detail"] = f"{len(rows)} AI-screened image finding(s)"
    return out


def reconcile_paper(paper: Path, *, push=True, conn=None, import_history=True,
                    refresh_publication=True) -> dict:
    from .. import db_push

    root = project_root(paper)
    from ..analysis_history import import_reports
    from ..analysis_runs import Archive
    import_report = {"imported": 0, "errors": []}
    if import_history:
        import_reports(Archive(root), [paper], import_report)
    changed, pushed, errors = [], [], list(import_report["errors"])
    with ledger_lock(root):
        items = current_items(paper)
        if items and not (paper / "forensic_review_image/findings.v2.json").exists():
            from .retain import write_v2_document

            write_v2_document(paper, {"findings_rows_v2": [], "status": {"ran": True}}, {})
        paths = list(paper.glob("forensic_review*/findings.v2.json"))
        if (paper / "findings.v2.json").exists():
            paths.append(paper / "findings.v2.json")
        for path in paths:
            doc = json.loads(path.read_text())
            projected = (
                image_document(doc, paper, items)
                if path.parent.name == "forensic_review_image"
                else project_document(doc, paper, items)
            )
            if projected != doc:
                original = path.read_bytes()
                sha = hashlib.sha256(original).hexdigest()
                archive = paper / ".image_screening_history" / sha / path.parent.name
                archive.mkdir(parents=True, exist_ok=True)
                if not (archive / path.name).exists():
                    atomic_write_text(archive / path.name, original.decode())
                atomic_write_text(path, json.dumps(projected, indent=1))
                changed.append(str(path.relative_to(paper)))
            if push:
                try:
                    meta_path = path.parent / "run_meta.json"
                    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                    if conn is not None:
                        pushed.append(
                            db_push.push_run(
                                conn, projected, meta, paper, root.name, run_name=path.parent.name
                            )
                        )
                    else:
                        with db_push._connect(None, connect_timeout=10) as connection:
                            pushed.append(
                                db_push.push_run(
                                    connection,
                                    projected,
                                    meta,
                                    paper,
                                    root.name,
                                    run_name=path.parent.name,
                                )
                            )
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    db_push.record_pending(root, paper, reason)
                    errors.append(reason)
    from ..history_publication import EmbargoViolation, refresh
    publication = "not_requested"
    if refresh_publication:
        try:
            refresh(root, paper)
            publication = "refreshed"
        except EmbargoViolation as exc:
            # THE EMBARGO REFUSES PUBLICATION, NOT ANALYSIS. Letting it out of
            # here killed `image-screen` at its very last step on
            # the embargoed 2026-09 corpus -- after every model call was paid for and
            # every judgment written -- and left the reconciliation scope
            # pending. The guard stays hard at the publication boundary; the
            # refusal is recorded and named here rather than swallowed, so it
            # cannot be mistaken for a refresh that happened.
            publication = f"refused: {exc}"
    return {"paper": paper.name, "changed": changed, "pushed": len(pushed),
            "errors": errors, "publication": publication}


def reconcile_project(root: Path, *, push=True, papers=None, progress=None) -> dict:
    from .. import db_push
    from ..image_review import write_cache
    from ..discovery import iter_paper_dirs
    from .repair_source_identity import refresh_project_index

    started = time.monotonic()
    dirs = list(papers) if papers is not None else iter_paper_dirs(root)
    dirs = sorted(set(Path(p).resolve() for p in dirs))
    for paper in dirs:
        paper.relative_to(root.resolve())  # Explicit mappings must stay in this corpus.
    def emit(stage, **fields):
        if progress:
            progress({"stage": stage, "elapsed_seconds": round(time.monotonic()-started, 2), **fields})

    emit("reconcile", completed=0, total=len(dirs))
    if papers is not None and not dirs:
        emit("reconciliation_complete", sync_pending=0)
        return {"papers": [], "sync_pending": 0, "state": "unchanged"}

    connection = None
    connection_error = None
    if push:
        try:
            connection = db_push._connect(None, connect_timeout=10)
        except Exception as exc:
            connection_error = f"{type(exc).__name__}: {exc}"
    try:
        records = []
        for p in dirs:
            rec = reconcile_paper(p, push=push and connection is not None, conn=connection,
                                  import_history=papers is None, refresh_publication=False)
            if connection_error:
                db_push.record_pending(root, p, connection_error)
                rec["errors"].append(connection_error)
            records.append(rec)
            emit("reconcile", completed=len(records), total=len(dirs), paper=str(p.relative_to(root)))
    finally:
        if connection is not None:
            connection.close()
    from ..history_publication import EmbargoViolation, refresh
    emit("publication", total=len(dirs))
    publication = {"state": "no_papers"}
    if dirs:
        try:
            refresh(root, papers=dirs)
            publication = {"state": "refreshed", "papers": len(dirs)}
        except EmbargoViolation as exc:
            # See `reconcile_paper`: an embargoed corpus may be analysed and
            # reconciled, only never published. A named refusal in the report
            # and in the progress stream, never a silent skip.
            publication = {"state": "refused", "reason": str(exc)}
            emit("publication_refused", reason=str(exc))
    emit("cache")
    feed = write_cache(root, materialise=False)
    index = refresh_project_index(root) if papers is None else {"state": "unchanged", "reason": "screening does not change paper metadata"}
    report = {
        "policies": {"pair": POLICY, "clone": CLONE_POLICY},
        "papers": records,
        "active_findings": feed["counts"]["items"],
        "publication": publication,
        "sync_pending": sum(bool(r["errors"]) for r in records),
        "index": index,
        "elapsed_seconds": round(time.monotonic()-started, 2),
    }
    (root / ".image_track").mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        root / ".image_track/screening_reconciliation.json", json.dumps(report, indent=1)
    )
    emit("reconciliation_complete", sync_pending=report["sync_pending"])
    return report

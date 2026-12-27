"""Read retained localization for one explicit run; never compute localization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import encode

SCHEMA = """CREATE TABLE IF NOT EXISTS image_text_panels(
 project TEXT NOT NULL, run TEXT NOT NULL, paper TEXT NOT NULL, uid TEXT NOT NULL,
 body TEXT NOT NULL, PRIMARY KEY(project,run,paper,uid));"""


def index_run(catalog, project, root, run, *, load_index=None):
    """Import compact audit rows while importing an already sealed run."""
    by_path = {
        (a.get("paper"), a.get("original_path")): (aid, a)
        for aid, a in run.get("artifacts", {}).items()
    }
    result = []
    for (paper, name), (aid, artifact) in by_path.items():
        if name != "panels/text_regions/index.json":
            continue
        sha = artifact["sha256"]
        if load_index is None:
            path = Path(root) / ".analysis_runs" / "objects" / sha[:2] / sha
            data = path.read_bytes()
        else:
            data = load_index(aid, artifact)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Retained localization index failed hash verification")
        index = json.loads(data)
        for row in index.get("panels", []):

            def reference(name):
                value = by_path.get((paper, name))
                return f"__runs/{run['id']}/{value[0]}" if value else None

            loc = row.get("localization") or {}
            filename = loc.get("file", "")
            if Path(filename).name != filename:
                raise ValueError("Localization reference must be an artifact basename")
            localization = reference("panels/text_regions/" + filename)
            media_name = Path(row.get("analysis_image") or "").name
            image = reference("panels/text_regions/media/" + media_name) if media_name else None
            body = dict(
                row,
                localization=localization,
                image=image,
                paper=paper,
                provenance=index.get("provenance"),
                policy=index.get("policy"),
                rollout=index.get("rollout"),
                run=run["id"],
                index_sha256=sha,
            )
            body["consumers"] = [
                dict(
                    consumer,
                    artifact=reference("panels/text_regions/" + consumer["artifact"]["file"]),
                )
                for consumer in row.get("consumers", [])
            ]
            body.pop("analysis_image", None)
            result.append((project, run["id"], paper, row["uid"], encode(body)))
    with catalog.lock, catalog.db:
        catalog.db.execute(SCHEMA)
        catalog.db.execute(
            "DELETE FROM image_text_panels WHERE project=? AND run=?", [project, run["id"]]
        )
        catalog.db.executemany("INSERT INTO image_text_panels VALUES(?,?,?,?,?)", result)


def _scope(service, args):
    project, run = args["project"], args.get("run")
    if not run or run == "latest":
        raise ValueError("Select an exact run for text-region auditing")
    records = service.catalog.rows_for("runs", "run_uid", [run])
    if not records:
        raise LookupError("Selected run is not available locally")
    record = records[0]
    if (
        record.get("retired_at")
        or record.get("retirement_reason")
        or (record.get("history_record") or {}).get("workbench_retired")
    ):
        raise LookupError("Selected run has been retired")
    # Resolve an artifact through the normal project-scoped authority, including
    # runs with no findings. A run without artifacts cannot have an audit.
    artifacts = service.catalog.rows_for("run_artifacts", "run_id", [record["id"]])
    if artifacts:
        service.catalog.artifact_record(project, run, artifacts[0]["artifact_uid"])
    return project, run


def _import_shared_index(service, project, run):
    """Cache a selected run's sealed compact index via normal media authority.

    Shared records contain artifact references, never image bytes. This does not
    localize images or rebuild evidence, and touches no other run or directory.
    """
    catalog = service.catalog
    exists = catalog.reader.execute(
        "SELECT 1 FROM sqlite_master WHERE name='image_text_panels'"
    ).fetchone()
    if exists and catalog.reader.execute(
        "SELECT 1 FROM image_text_panels WHERE project=? AND run=? LIMIT 1", [project, run]
    ).fetchone():
        return
    record = catalog.rows_for('runs', 'run_uid', [run])[0]
    artifacts = {row['artifact_uid']: row['record'] for row in
                 catalog.rows_for('run_artifacts', 'run_id', [record['id']])}
    if not any(a.get('original_path') == 'panels/text_regions/index.json'
               for a in artifacts.values()):
        return
    def load(aid, artifact):
        source = service.artifact(dict(project=project, dir=artifact.get('paper'),
                                       f=f'__runs/{run}/{aid}'))
        return Path(source['path']).read_bytes()
    index_run(catalog, project, None, dict(id=run, artifacts=artifacts), load_index=load)


def read(service, args):
    project, run = _scope(service, args)
    _import_shared_index(service, project, run)
    table = service.catalog.reader.execute(
        "SELECT 1 FROM sqlite_master WHERE name='image_text_panels'"
    ).fetchone()
    if not table:
        return dict(
            status="not_recorded",
            reason="No imported text-region audit for this run",
            panels=[],
            total=0,
        )
    where, values = "project=? AND run=?", [project, run]
    if args.get("uid"):
        where += " AND paper=? AND uid=?"
        values += [args.get("paper", ""), args["uid"]]
    if args.get("uid"):
        saved = service.catalog.reader.execute(
            "SELECT body FROM image_text_panels WHERE " + where, values
        ).fetchone()
        if not saved:
            raise LookupError("Panel not recorded in selected run")
        panel = json.loads(saved[0])
        if args.get("summary_only") in (True, "true", "1"):
            return dict(panel=panel, status="recorded")
        ref = panel.get("localization")
        if not ref:
            return dict(
                panel=panel, status="unavailable", reason="Localization artifact not retained"
            )
        source = service.artifact(dict(project=project, dir=panel["paper"], f=ref))
        data = Path(source["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError("Retained localization failed hash verification")
        record = json.loads(data)
        if record.get("status") == "measured":
            from metascience_observatory_image_analysis.image_forensics.text_regions import (
                decode_mask,
            )

            decode_mask(record)
        usage = None
        if args.get("consumer") is not None:
            index = int(args["consumer"])
            consumers = panel.get("consumers") or []
            if index < 0 or index >= len(consumers):
                raise ValueError("Consumer ledger not recorded for this panel")
            reference = consumers[index].get("artifact")
            if not reference:
                raise FileNotFoundError("Consumer ledger artifact unavailable")
            source = service.artifact(dict(project=project, dir=panel["paper"], f=reference))
            data = Path(source["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != source["sha256"]:
                raise ValueError("Consumer ledger failed hash verification")
            usage = json.loads(data)
            if usage.get("mask_bits"):
                from metascience_observatory_image_analysis.image_forensics.text_regions import (
                    decode_mask,
                )

                decode_mask(usage)
                if usage.get("analysis_size") != record.get("size"):
                    raise ValueError("Consumer ledger uses another image frame")
        return dict(panel=panel, localization=record, usage=usage, status=record["status"])
    offset = max(0, int(args.get("offset") or 0))
    limit = min(100, max(1, int(args.get("limit") or 50)))
    total = service.catalog.reader.execute(
        "SELECT COUNT(*) FROM image_text_panels WHERE " + where, values
    ).fetchone()[0]
    rows = service.catalog.reader.execute(
        "SELECT body FROM image_text_panels WHERE "
        + where
        + " ORDER BY paper,uid LIMIT ? OFFSET ?",
        values + [limit, offset],
    ).fetchall()
    return dict(
        status="recorded" if total else "not_recorded",
        run=run,
        total=total,
        reason=None if total else "No retained text-region audit was imported for this exact run",
        panels=[json.loads(row[0]) for row in rows],
        pagination=dict(
            offset=offset,
            limit=limit,
            next_offset=offset + limit if offset + limit < total else None,
        ),
    )

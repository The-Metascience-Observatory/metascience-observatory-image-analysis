"""Freeze human review decisions into a content-keyed fixture.

WHY THIS EXISTS. `IMGDUP-<n>` is nothing but the 1-based index of a group in
`image_duplication_findings.json` (`image_review.build_items`: `source_id =
f"IMGDUP-{idx}"`), so ANY change to how many groups a paper yields, or in what
order, silently re-points every decision recorded against it. The 1,980
decisions Dan recorded on the embargoed 2026-09 corpus on 2026-09-12 are the only
precision fixture this project has ever had, and the next sweep would have
stranded them.

They are also not where the scorer looks: `benchmark.scoped_image_decisions`
reads a per-paper `review.json` through `review_io.load_review`, and there are
ZERO such files in that corpus -- the workbench writes decisions to Postgres.
Run against the corpus as it stands, `image-benchmark --reviews` would have
reported `precision: null` from zero labels, which is LESSONS.md section 1 in
its purest form: our plumbing failure rendered as an absence of labels.

WHAT IT WRITES. One JSONL row per standing decision, carrying both the
addressable key (`issue_key`) and the CONTENT it was recorded against:

    member_uids  every panel uid in the group, as recorded
    parent_keys  those uids reduced to their parent streams

`parent_keys` is the load-bearing field. Most labelled members are crops --
MEASURED on this corpus: of 14,329 group-member uids, 12,656 carry `-segN` and
641 `-visibleN` -- and a crop uid is a function of the SPLITTER that made it. A
gutter crop and a learned crop of the same figure are different objects with
different uids, so a fixture keyed on crops cannot survive the change it exists
to measure. The parent stream (`paper.pdf:xref825`, or a `pmc:` render) is the
one unit both splitters agree on.

"Standing decision" means the latest event per (run, issue, reviewer): the
`reviews` table is an append-only event log, and counting its rows gives 2,002
where the truth is 1,980 -- two `true_issue` events on `10.1111--neup.12241`
were superseded by `false_positive` the same day.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from ..atomicio import atomic_write_text

#: Crop suffixes to strip when reducing a uid to its parent stream. Measured on
#: the embargoed 2026-09 corpus (see the module docstring); anything else is already a
#: parent. Deliberately a closed list: a suffix we have never seen must show up
#: as an unchanged key, not be guessed at by a greedy pattern.
_CROP_SUFFIX = re.compile(r"-(?:seg|visible)\d+$")

FINDINGS_FILE = "image_duplication_findings.json"
_ITEM_KEY = re.compile(r"^(?:within|cross):(?P<paper>.+):(?P<source>IMGDUP-(?P<n>[1-9][0-9]*))$")
#: A cross-paper item's key names BOTH papers and a content token
#: (`complete_export`, `reuse_scan_export`): `cross:<dirA>:<dirB>:<token>`.
_CROSS_KEY = re.compile(r"^cross:(?P<a>[^:]+):(?P<b>[^:]+):(?P<token>[^:]+)$")


def parent_key(uid: str) -> str:
    """A panel uid reduced to the stream it was cropped from.

    `10.1021--x.pdf:xref669-visible1` -> `10.1021--x.pdf:xref669`. A uid with no
    crop suffix is returned unchanged -- it is already a parent.
    """
    return _CROP_SUFFIX.sub("", str(uid))


def item_paper(row: dict) -> str | None:
    """The corpus-relative paper a fixture row's item lives in: its `paper`,
    else the one its `within:` issue key names. None for a cross-paper item
    (its key names one of TWO papers) or a key that does not parse -- a caller
    that needs the item's papers must then take the whole corpus."""
    key = str(row.get("issue_key") or "")
    if key.startswith("cross:"):
        return None  # two papers: see `item_papers`
    match = _ITEM_KEY.match(key)
    if not match:
        return None
    return str(row.get("paper") or match.group("paper"))


def item_papers(row: dict) -> list[str]:
    """Every corpus-relative paper a fixture row's item lives in: both papers
    of a cross-paper item (its recorded `papers`, else the two its
    `cross:<a>:<b>:<token>` key names), the one paper of a within-paper item.
    Empty when the key names no paper -- unknown, never "no papers"."""
    if row.get("papers"):
        return [str(p) for p in row["papers"]]
    cross = _CROSS_KEY.match(str(row.get("issue_key") or ""))
    if cross and not cross.group("token").startswith("IMGDUP-"):
        return [cross.group("a"), cross.group("b")]
    paper = item_paper(row)
    return [paper] if paper else []


def standing_decisions(conn, corpus: str) -> list[dict]:
    """Latest decision per (run, issue, reviewer) for one corpus, from Postgres.

    The ordering is explicit rather than left to the table: `decided_at` then
    `id`, so two events in the same millisecond resolve the same way on every
    run instead of by insertion luck.
    """
    cur = conn.cursor()
    cur.execute(
        """
        select distinct on (r.run_id, r.issue_key, r.reviewer_id)
               r.issue_key, r.decision, r.note, r.extra, r.decided_at,
               u.run_uid, p.dir, coalesce(w.legacy_name, w.name, r.reviewer_id::text)
          from reviews r
          join runs u on u.id = r.run_id
          join papers p on p.id = r.paper_id
          join corpora co on co.id = p.corpus_id
          left join users w on w.id = r.reviewer_id
         where co.name = %s
         order by r.run_id, r.issue_key, r.reviewer_id, r.decided_at desc, r.id desc
        """,
        (corpus,),
    )
    rows = []
    for key, decision, note, extra, at, run_uid, paper_dir, reviewer in cur.fetchall():
        rows.append({
            "issue_key": key, "decision": decision, "note": note or "",
            "extra": extra if isinstance(extra, dict) else {},
            "decided_at": at.isoformat() if hasattr(at, "isoformat") else str(at),
            "run_uid": run_uid, "paper": paper_dir, "reviewer": reviewer,
        })
    return rows


def _groups_of(paper_dir: Path) -> list[dict] | None:
    """The paper's detector groups in `IMGDUP-n` order, or None if unreadable."""
    try:
        doc = json.loads((paper_dir / FINDINGS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    groups = doc.get("duplicate_groups")
    return groups if isinstance(groups, list) else None


def _sweep_stamp(paper_dir: Path) -> dict:
    """Which sweep, under which detector fingerprint, produced these groups.

    Recorded because `IMGDUP-n` is an index: a fixture that cannot say which
    sweep it was labelled against cannot prove a later baseline is comparable.
    The stamp lives under `run_meta.json:sweep` -- and the fingerprint in it is
    the thing to compare, not the release number.
    """
    try:
        meta = json.loads((paper_dir / "forensic_review_image" / "run_meta.json")
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    sweep = meta.get("sweep")
    if not isinstance(sweep, dict):
        return {}
    detector = sweep.get("detector") if isinstance(sweep.get("detector"), dict) else {}
    return {"sweep_id": sweep.get("sweep_id"),
            "detector_fingerprint": detector.get("fingerprint"),
            "flags": sweep.get("flags")}


def build(root: Path, rows: list[dict]) -> dict:
    """Attach detector content to each decision. Never drops one silently.

    Every row lands in exactly one of `rows` (content attached) or
    `unjoinable`, and each unjoinable row keeps a NAMED reason. A fixture that
    quietly holds fewer labels than the reviewer recorded would understate
    precision's denominator, which is the error this file exists to prevent.
    """
    root = Path(root)
    groups_cache: dict[str, list[dict] | None] = {}
    sweeps: dict[str, dict] = {}
    out: list[dict] = []
    unjoinable: list[dict] = []
    for row in rows:
        match = _ITEM_KEY.match(str(row["issue_key"]))
        if not match:
            unjoinable.append({**row, "reason": "issue key is not within|cross:<paper>:IMGDUP-n"})
            continue
        paper = row["paper"] or match.group("paper")
        paper_dir = root / paper
        if paper not in groups_cache:
            groups_cache[paper] = _groups_of(paper_dir) if paper_dir.is_dir() else None
            sweeps[paper] = _sweep_stamp(paper_dir) if paper_dir.is_dir() else {}
        groups = groups_cache[paper]
        if groups is None:
            unjoinable.append({**row, "reason": f"no readable {FINDINGS_FILE} at {paper}"})
            continue
        index = int(match.group("n")) - 1
        if not 0 <= index < len(groups):
            unjoinable.append({**row, "reason": (
                f"IMGDUP-{index + 1} is outside the {len(groups)} groups this paper "
                "now yields -- the labelled sweep has already been superseded")})
            continue
        group = groups[index]
        uids = [str(u) for u in (group.get("panels") or [])]
        out.append({
            **row,
            "sweep": sweeps.get(paper) or {},
            "source_id": match.group("source"),
            "kind": group.get("kind"),
            "tier": group.get("tier"),
            "duplication_evidence": group.get("duplication_evidence"),
            "figure_labels": group.get("figure_labels") or [],
            "member_uids": uids,
            "parent_keys": sorted({parent_key(u) for u in uids}),
        })
    return {"rows": out, "unjoinable": unjoinable}


def export(root: Path, out: Path, *, corpus: str | None = None, conn=None,
           db_url: str | None = None, log=print, local_database: Path | None = None,
           since: str = "", archive_roots: list[Path] | None = None) -> dict:
    """Write the fixture and report what it contains. Read-only on the corpus."""
    from .. import db_push

    root = Path(root).resolve()
    corpus = corpus or root.name
    if local_database is not None:
        if conn is not None or db_url is not None:
            raise ValueError('choose local_database or shared database, not both')
        built = build_local_roots([root, *(archive_roots or [])], local_database, corpus, since=since)
        rows = built['rows'] + built['unjoinable']
    else:
        if since or archive_roots:
            raise ValueError('--since and --archive-root require --local-db')
        own = conn is None
        connection = conn or db_push._connect(db_url, connect_timeout=15)
        try:
            rows = standing_decisions(connection, corpus)
        finally:
            if own:
                connection.close()
        built = build(root, rows)
    lines = "".join(json.dumps(r, sort_keys=True) + "\n" for r in built["rows"])
    atomic_write_text(Path(out), lines)
    if local_database is not None:
        atomic_write_text(Path(str(out) + ".audit.json"), json.dumps(built, indent=2))

    census: dict[str, int] = {}
    for row in built["rows"]:
        census[str(row["decision"])] = census.get(str(row["decision"]), 0) + 1
    reasons: dict[str, int] = {}
    for row in built["unjoinable"]:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    report = {
        "corpus": corpus, "path": str(out),
        "standing_decisions": len(rows),
        "joined": len(built["rows"]),
        "unjoinable": len(built["unjoinable"]),
        "unjoinable_reasons": reasons,
        "decisions": census,
        # A cross-paper row lives in two papers; a within-paper row has no
        # `papers` and counts its one paper, as before.
        "papers": len({p for r in built["rows"] for p in (r.get("papers") or [r["paper"]])}),
        "sweep_ids": sorted({str((r.get("sweep") or {}).get("sweep_id"))
                             for r in built["rows"]}),
        "detector_fingerprints": sorted({str((r.get("sweep") or {}).get("detector_fingerprint"))[:8]
                                         for r in built["rows"]}),
        "kinds": sorted({str(r.get("kind")) for r in built["rows"]}),
    }
    log(json.dumps(report, indent=1))
    return report


#: How a reviewer's manipulation type reads as a ground-truth `transform`.
_TRANSFORM = {'rotation_flip': 'rotation/flip', 'whole_panel_reuse': 'translation',
              'partial_overlap': 'translation', 'splice': 'splice', 'clone': 'clone', 'other': 'unknown'}


def missed_ground_truth(database: Path, corpus: str) -> dict[str, dict]:
    """Reviewer-recorded MISSED duplications as ground-truth files, per paper.

    The workbench stores each as an immutable `image_missed` event: two boxes
    drawn on PDF pages (points, top-left origin), optionally the panel under
    each, a manipulation type and a note. The output follows
    `eval/ground_truth/image/*.json`, except that a side is located by
    `document` + `page` + `bbox_pt` (and `panel_uid` when known) instead of a
    printed grid position; `scripts/image_ground_truth_score.py` reads both.
    Read-only on the database.
    """
    import sqlite3
    connection = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        exists = connection.execute("select 1 from sqlite_master where name='image_missed'").fetchone()
        events = [json.loads(r[0]) for r in connection.execute(
            'select body from image_missed where project=? order by at,event_id', (corpus,))] if exists else []
    finally:
        connection.close()
    papers: dict[str, dict] = {}
    for e in events:
        gt = papers.setdefault(e['paper'], {
            'paper': e['paper'],
            'doi': e['paper'].replace('--', '/', 1) if '--' in e['paper'] else None,
            'source': f'Missed duplications recorded by reviewers in the review workbench (project {corpus!r}); '
                      'each issue is one reviewer\'s pair of boxes drawn on the paper\'s pages.',
            'label_semantics': 'Each issue is ONE pair of regions the reviewer judged to be the same image data '
                               'that the detector did not flag. A side names its document, 1-based page and '
                               'bbox_pt (PDF points, top-left origin), and panel_uid when the box was drawn over '
                               'a known panel. A detector CATCHES an issue as in the hand-made files: a retained '
                               'group holding a panel from each side (or an intra-panel group for one panel).',
            'figures': {}, 'issues': []})
        gt['issues'].append({
            'id': e['event_id'],
            'figures': [r.get('figure') for r in e['regions']],
            'panels': [{k: r.get(k) for k in ('figure', 'paper_dir', 'document', 'page', 'bbox_pt', 'panel_uid')}
                       for r in e['regions']],
            'region': 'reviewer-drawn boxes',
            'relationship': e['manipulation'],
            'transform': _TRANSFORM.get(e['manipulation'], 'unknown'),
            'note': e.get('note') or '',
            'reviewer': e.get('reviewer'), 'recorded_at': e.get('at'),
            'context': e.get('context') or {},
        })
    for gt in papers.values():
        gt['counts'] = {'issues': len(gt['issues'])}
    return papers


def export_missed(database: Path, corpus: str, out_dir: Path, log=print) -> dict:
    papers = missed_ground_truth(database, corpus)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for paper, gt in papers.items():
        atomic_write_text(out_dir / f"{paper.replace('/', '--')}.json", json.dumps(gt, indent=1) + "\n")
    report = {'corpus': corpus, 'missed_out': str(out_dir), 'papers': len(papers),
              'issues': sum(len(g['issues']) for g in papers.values())}
    log(json.dumps(report, indent=1))
    return report


def load(path: Path) -> list[dict[str, Any]]:
    """Read a fixture back. An unparseable line raises rather than being skipped."""
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{n} is not a JSON object: {exc}") from exc
    return rows


#: Reviewer names that are a MODEL's pre-review, not a person's decision. The
#: workbench records Claude pre-reviews ("Claude (Sonnet pre-review)", 940
#: events by 2026-12-02) with no `human_ground_truth` flag at all, so the
#: flag alone let them through as human labels.
_AI_REVIEWER = re.compile(r"\b(claude|codex|gpt|grok|luna|gemini|sonnet|haiku|opus|llm)\b|pre-review|\bai\b",
                          re.IGNORECASE)


def is_human_reviewer(reviewer: Any, extra: Optional[dict] = None,
                      humans: Optional[Iterable[str]] = None) -> bool:
    """Is this decision a PERSON's? `humans`, when given, is the allowlist and
    the only test; otherwise an event flagged `human_ground_truth: false` or
    `ai_assisted`, or one whose reviewer name is a model's, is not human."""
    extra = extra or {}
    if humans is not None:
        return str(reviewer) in set(humans)
    if extra.get("human_ground_truth") is False or extra.get("ai_assisted"):
        return False
    return not _AI_REVIEWER.search(str(reviewer or ""))


def _local_events(database: Path, corpus: str) -> tuple[list[dict], list[dict]]:
    import sqlite3
    connection = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        connection.execute('BEGIN')
        events = [json.loads(r[0]) for r in connection.execute(
            'select body from image_events where project=? order by at,event_id', (corpus,))]
        conflicts = [json.loads(r[0]) for r in connection.execute(
            'select body from image_review_conflicts where project=?', (corpus,))]
        return events, conflicts
    finally:
        connection.close()


def build_local(root: Path, database: Path, corpus: str, *, since: str = '', _snapshot=None) -> dict:
    """Freeze local standing reviews against exact sealed runs, without DB writes.

    Human and AI-assisted events remain distinct; conflicting reviewers remain
    separate rows. `since` selects recently reviewed targets AFTER supersession.
    No fallback to a current paper's IMGDUP index is permitted.
    """
    import hashlib
    from ..analysis_runs import digest

    root = Path(root)
    events, conflicts = _snapshot if _snapshot is not None else _local_events(database, corpus)
    latest = {}
    # A resolution event (`extra.resolution`, written by the workbench) settles
    # the conflict it names; the events it settled stay exported, marked.
    resolutions, order = {}, {}
    for n, event in enumerate(events):
        latest[(event['run_id'], event['item'], event['reviewer'])] = event
        order[event['event_id']] = n
        if (event.get('extra') or {}).get('resolution'):
            resolutions[(event['run_id'], event['item'])] = event
    def superseded(event):
        res = resolutions.get((event['run_id'], event['item']))
        return res is not None and order.get(event['event_id'], -1) < order[res['event_id']]
    settled = {(t, i) for t, res in resolutions.items() for i in res['extra']['resolution'].get('resolves') or []}
    conflicted = {(e['run_id'], e['item']) for e in conflicts if ((e['run_id'], e['item']), e.get('event_id')) not in settled}
    target_decisions = {}
    for (run,item,_), event in latest.items():
        if not superseded(event):
            target_decisions.setdefault((run,item),set()).add(event['decision'])
    rows, unresolved = [], []
    for (run,item,reviewer), event in latest.items():
        if event.get('at','') < since:
            continue
        row = dict(issue_key=item, run_uid=run, reviewer=reviewer,
                   decision=event['decision'], note=event.get('note',''),
                   extra=event.get('extra',{}), event_id=event['event_id'],
                   decided_at=event.get('at'), storage='local',
                   conflict=(run,item) in conflicted or len(target_decisions.get((run,item),()))>1,
                   superseded_by_resolution=superseded(event),
                   # A spot check of an automatic demotion ("the context rule
                   # was right / wrong"), from the workbench's sampling mode.
                   demotion_check=(event.get('extra') or {}).get('demotion_check'),
                   resolution=({k: resolutions[(run,item)][k] for k in ('event_id','decision','reviewer')}
                               if (run,item) in resolutions else None),
                   human_ground_truth=is_human_reviewer(reviewer, event.get('extra')))
        try:
            if not re.fullmatch(r'ar_[a-zA-Z0-9_-]+',run):
                raise ValueError('invalid run identity')
            manifest = json.loads((root/'.analysis_runs/runs'/f'{run}.json').read_text())
            if manifest.get('id') != run or not manifest.get('sealed_digest'):
                raise ValueError('run is not sealed with the requested identity')
            if digest({k:v for k,v in manifest.items() if k!='sealed_digest'}) != manifest['sealed_digest']:
                raise ValueError('sealed run digest mismatch')
            matches = [i for i in manifest['items'] if i['id']==item]
            if len(matches)!=1:
                raise ValueError('item is missing or ambiguous in the recorded run')
            record = matches[0]
            panels = []
            for panel in record['panels']:
                ref = panel.get('image','').split('/')[-1]
                artifact = manifest['artifacts'][ref]
                sha = artifact['sha256']
                if not re.fullmatch('[0-9a-f]{64}',sha):
                    raise ValueError('invalid panel hash')
                path = root/'.analysis_runs/objects'/sha[:2]/sha
                if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
                    raise ValueError('archived panel hash mismatch')
                panels.append(dict(uid=panel['uid'], sha256=sha, path=str(path),
                                   crop_box=panel.get('crop_box'), parent_uid=panel.get('parent_uid')))
            uids = [p['uid'] for p in panels]
            members = [dict(uid=p['uid'],parent_key=parent_key(p['uid']),
                            crop_box=p['crop_box'],how=('unresolved:archived_crop_missing'
                            if re.search(r'-seg\d+$',p['uid']) and p['crop_box'] is None
                            else 'archived'),sha256=p['sha256']) for p in panels]
            # A cross-paper run has no paper of its own (`paper: None`): the
            # row is filed under the item's owner and carries BOTH papers.
            # Within-paper rows are written exactly as before.
            cross = ({'papers': [h['dir'] for h in record.get('papers') or [record['paper']]]}
                     if record.get('kind') == 'cross' else {})
            rows.append(dict(row, paper=manifest.get('paper') or record['paper']['dir'], **cross,
                             sealed_digest=manifest['sealed_digest'],
                             source_id=record.get('source_id'), kind=record['detector_kind'],
                             member_uids=uids, parent_keys=sorted({parent_key(u) for u in uids}),
                             panels=panels, members=members,
                             members_resolved=all(m['how']=='archived' for m in members),
                             sweep=dict(sweep_id=manifest.get('execution_id'),
                                        detector_fingerprint=manifest.get('provenance',{}).get('code_fingerprint'),
                                        flags=manifest.get('provenance',{}).get('parameters')),
                             measurements=record.get('measurements',{}),
                             provenance=manifest.get('provenance',{})))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            unresolved.append(dict(row,reason=str(exc)))
    return dict(rows=rows, unjoinable=unresolved, conflicting_events=conflicts)


def build_local_roots(roots: list[Path], database: Path, corpus: str, *, since: str = '') -> dict:
    """Resolve exact sealed identities across explicitly supplied archive roots.

    A project may hold runs in several scratch/production locations. Copies of
    the same sealed run are deduplicated; conflicting contents under one run ID
    are refused. Never substitute a different run or mutable findings file.
    """
    joined, missing, conflicts, collisions = {}, {}, {}, set()
    snapshot = _local_events(database, corpus)
    for root in dict.fromkeys(Path(root).resolve() for root in roots):
        result = build_local(root, database, corpus, since=since, _snapshot=snapshot)
        for row in result['rows']:
            key = row['event_id']
            if key in joined and joined[key]['sealed_digest'] != row['sealed_digest']:
                collisions.add(key)
            else:
                joined.setdefault(key, dict(row, archive_root=str(root)))
        for row in result['unjoinable']:
            entry = missing.setdefault(row['event_id'], dict(row, attempted_roots=[]))
            entry['attempted_roots'].append(dict(root=str(root), reason=row['reason']))
        for event in result['conflicting_events']:
            conflicts[json.dumps(event, sort_keys=True)] = event
    for key in collisions:
        row = joined.pop(key)
        missing[key] = dict(row, reason='conflicting sealed contents for the same run identity')
    return dict(rows=sorted(joined.values(), key=lambda row: row['event_id']),
                unjoinable=[row for key, row in sorted(missing.items()) if key not in joined],
                conflicting_events=list(conflicts.values()))

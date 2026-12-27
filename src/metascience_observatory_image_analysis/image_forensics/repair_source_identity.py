"""Audit/repair retained image findings without changing their IDs or human reviews.

python -m metascience_observatory_image_analysis.image_forensics.repair_source_identity PROJECT --apply
Add --readjudicate to run the prior model set on affected contextual cases.
Original detector files and media are archived once per repair revision.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
from pathlib import Path
import shutil

from ..atomicio import atomic_write_text
from .source_identity import REVISION, resolve_retained, refresh_counts
from .review_media import needs_animation

RESULT = 'image_duplication_findings.json'
INDEX = 'panels/panel_index.json'
MANIFEST = 'panels/review/review_manifest.json'


def save(path: Path, value) -> None:
    atomic_write_text(path, json.dumps(value, indent=2) + '\n')


def backup(paper: Path, rel: str) -> None:
    source = paper / rel
    dest = paper / '.source_identity_repair' / f'v{REVISION}' / rel
    if source.is_file() and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)


def update_manifest(paper: Path, result: dict) -> bool:
    path = paper / MANIFEST
    if not path.is_file():
        return False
    manifest = json.loads(path.read_text())
    old = copy.deepcopy(manifest)
    for entry in manifest.get('groups', []):
        i = entry.get('findings_index', entry.get('group_index', 0)) - 1
        groups = result.get('duplicate_groups', [])
        if not 0 <= i < len(groups):
            continue
        group = groups[i]
        if entry.get('panels') != group.get('panels'):
            matches = [(j, g) for j, g in enumerate(groups)
                       if g.get('panels') == entry.get('panels') and g.get('kind') == entry.get('kind')]
            if len(matches) != 1:
                continue  # ambiguous legacy numbering must not relabel evidence
            i, group = matches[0]
        entry['findings_index'] = i + 1
        entry['adjudication'] = group.get('adjudication')
        entry['figure_labels'] = group.get('figure_labels', [])
        entry['spans_figures'] = group.get('spans_figures', False)
        want, reason = needs_animation(group)
        if not want:
            if entry.get('video_mp4'):
                entry.setdefault('archived_video_mp4', entry['video_mp4'])
                entry.pop('video_mp4', None)
            entry['video_reason'] = reason
    manifest['video_policy'] = 'Automatic videos: rotation >= 3 degrees or flip only; scale-only matches use static comparisons.'
    if manifest != old:
        backup(paper, MANIFEST)
        save(path, manifest)
        return True
    return False


async def rejudge(paper: Path, result: dict, indices: list[int]) -> dict:
    from .adjudicate import judge_once, combine
    work = copy.deepcopy(result)
    selected = [i for i in indices if result['duplicate_groups'][i-1].get('duplication_evidence') is not False]
    if not selected:
        return {'indices': [], 'errors': []}
    work['duplicate_groups'] = [copy.deepcopy(result['duplicate_groups'][i-1]) for i in selected]
    models = sorted({key for g in work['duplicate_groups'] for key in (g.get('adjudications') or {})})
    if not models:
        models = ['claude:haiku', 'claude:sonnet']
    votes = []
    for key in models:
        backend, model = key.split(':', 1)
        votes.append(await judge_once(paper, work, backend=backend, model=model, timeout=600))
    # One bounded retry for malformed quotations, not for an unwanted verdict.
    for vote in votes:
        bad = [i for i, record in enumerate(vote.get('records', []))
               if isinstance(record, dict) and record.get('quote_verified') in ('stitched', 'unverified')
               and 'supporting quote could not be located' in record.get('demoted_because', '')]
        if not bad:
            continue
        retry_work = copy.deepcopy(work)
        retry_work['duplicate_groups'] = [work['duplicate_groups'][i] for i in bad]
        retry_work['adjudication_validation_feedback'] = True
        retried = await judge_once(paper, retry_work, backend=vote['backend'], model=vote['model'], timeout=600)
        vote['cost_usd'] = vote.get('cost_usd', 0) + retried.get('cost_usd', 0)
        if not retried.get('is_error') and len(retried.get('records', [])) == len(bad):
            for i, record in zip(bad, retried['records']):
                if isinstance(record, dict):
                    record['quote_format_retry'] = {'attempts': 1, 'previous_record': vote['records'][i]}
                    vote['records'][i] = record
    errors = [v.get('error') or 'model returned incomplete records' for v in votes
              if v.get('is_error') or len(v.get('records', [])) != len(selected)
              or any(not isinstance(r, dict) for r in v.get('records', []))]
    if errors:
        return {'indices': selected, 'errors': errors}
    combined = combine(work, votes, require_all=True)
    for i, updated in zip(selected, combined['duplicate_groups']):
        old = result['duplicate_groups'][i-1]
        history = old.setdefault('adjudication_history', [])
        history.append({'reason': 'source_identity_and_context_repair_v1',
                        'adjudication': old.get('adjudication'), 'adjudications': old.get('adjudications'),
                        'duplication_evidence': old.get('duplication_evidence')})
        for key in ('adjudication', 'adjudications', 'duplication_evidence'):
            old[key] = updated.get(key)
    return {'indices': selected, 'errors': [], 'models': models,
            'cost_usd': round(sum(v.get('cost_usd', 0) for v in votes), 4)}


def affected_context_indices(result: dict, baseline: dict) -> list[int]:
    """Only changed caption context or refusals affected by the resizing rule.

    A legacy same-condition category alone does not justify another paid call.
    Compare against the archived input so this selection is stable on resume.
    """
    from .figure_context import figure_key
    originals = baseline.get('duplicate_groups', [])
    pending = []
    for i, group in enumerate(result.get('duplicate_groups', []), 1):
        if group.get('duplication_evidence') is False or group.get('adjudication_history'):
            continue
        old = originals[i-1] if i <= len(originals) else group
        labels_changed = ({figure_key(x) for x in group.get('figure_labels', [])} !=
                          {figure_key(x) for x in old.get('figure_labels', [])})
        stats = group.get('match_stats') or {}
        scale = stats.get('scale') or 1
        resized = (group.get('kind') == 'transformed_match'
                   and abs(stats.get('rotation_deg') or 0) < 3 and not stats.get('flip')
                   and (scale >= 1.11 or 0 < scale <= 1 / 1.11))
        records = list((old.get('adjudications') or {}).values()) + [old.get('adjudication')]
        resize_refusal = resized and any(r and (
            r.get('category') == 'same_condition_in_both_figures'
            or any(term in r.get('explanation', '').lower()
                   for term in ('magnif', 'rescal', 'enlarg', 'zoom')))
            for r in records)
        if labels_changed or resize_refusal:
            pending.append(i)
    return pending


def audit_paper(paper: Path, apply: bool) -> dict:
    path = paper / RESULT
    result = json.loads(path.read_text())
    if result.get('success') is False:
        return {'paper': paper.name, 'skipped': 'detector_refused', 'changed': False}
    original = copy.deepcopy(result)
    index = json.loads((paper / INDEX).read_text())
    original_index = copy.deepcopy(index)
    report = resolve_retained(result, index.get('panels', []), paper)
    archive = paper / '.source_identity_repair' / f'v{REVISION}' / RESULT
    baseline = json.loads(archive.read_text()) if archive.is_file() else original
    pending = affected_context_indices(result, baseline)
    previous_pending = set((original.get('source_identity_repair') or {}).get('pending_context', []))
    report['unchanged_context_retained'] = sorted(previous_pending - set(pending))
    result['source_identity_repair'] = {'revision': REVISION, 'selector_revision': 2,
                                       'pending_context': pending}
    # The evidence remains on each group; summary counts survive repeat runs.
    report['verified_artifacts'] = [i for i, g in enumerate(result.get('duplicate_groups', []), 1)
                                    if (g.get('source_identity') or {}).get('verified')]
    report['newly_cleared'] = [i for i, (before, after) in enumerate(zip(
        original.get('duplicate_groups', []), result.get('duplicate_groups', [])), 1)
        if before.get('duplication_evidence') is not False
        and after.get('duplication_evidence') is False]
    report['pending_context'] = sorted(pending)
    report['paper'] = paper.name
    report['changed'] = result != original or index != original_index
    if apply:
        if result != original:
            backup(paper, RESULT)
            save(path, result)
        if index != original_index:
            backup(paper, INDEX)
            save(paper / INDEX, index)
        report['media_changed'] = update_manifest(paper, result)
    return report


async def run(project: Path, *, apply: bool = False, readjudicate: bool = False,
              workers: int = 2, priority_papers: tuple[str, ...] = (),
              sync_db: bool = False) -> dict:
    rows = []
    files = sorted(project.glob('*/' + RESULT))
    for n, path in enumerate(files, 1):
        try:
            row = audit_paper(path.parent, apply)
        except Exception as exc:
            row = {'paper': path.parent.name, 'error': f'{type(exc).__name__}: {exc}'}
        if row.get('error') or row.get('errors'):
            print(f"Audit issue {path.parent.name}: {row.get('error') or row.get('errors')}", flush=True)
        rows.append(row)
        if n % 25 == 0 or n == len(files):
            print(f'Audited {n}/{len(files)} papers; {sum(len(r.get("verified_artifacts", [])) for r in rows)} verified artifacts', flush=True)
    if apply and readjudicate:
        semaphore = asyncio.Semaphore(workers)
        async def one(row):
            if not row.get('pending_context'):
                return
            async with semaphore:
                paper = project / row['paper']
                result = json.loads((paper / RESULT).read_text())
                judged = await rejudge(paper, result, row['pending_context'])
                row['context_recheck'] = judged
                if not judged['errors']:
                    result['source_identity_repair']['pending_context'] = []
                    refresh_counts(result)
                    save(paper / RESULT, result)
                    update_manifest(paper, result)
                print(f'Context {paper.name}: {judged}', flush=True)
        ordered = sorted(rows, key=lambda row: (row['paper'] not in priority_papers,
                                                len(row.get('pending_context', [])), row['paper']))
        await asyncio.gather(*(one(row) for row in ordered))
    summary = {'revision': REVISION, 'applied': apply, 'papers': rows,
               'n_papers': len(rows),
               'n_parent_pairs_evaluated': sum(r.get('n_parent_pairs_evaluated', 0) for r in rows),
               'n_parent_aliases': sum(r.get('n_parent_aliases', 0) for r in rows),
               'n_ambiguous_parents': sum(r.get('n_ambiguous_parents', 0) for r in rows),
               'n_verified_artifacts': sum(len(r.get('verified_artifacts', [])) for r in rows),
               'n_newly_cleared': sum(len(r.get('newly_cleared', [])) for r in rows),
               'n_pending_context': sum(len(r.get('pending_context', [])) for r in rows
                                        if not r.get('context_recheck') or (r.get('context_recheck') or {}).get('errors')),
               'n_errors': sum(bool(r.get('error') or r.get('errors') or (r.get('context_recheck') or {}).get('errors')) for r in rows)}
    if apply:
        # Save the audit before refreshing derived UI data, so a UI failure
        # cannot lose completed repairs or paid judgments.
        save(project / 'source_identity_repair_report.json', summary)
        summary['index_refresh'] = refresh_project_index(project)
        from ..image_review import write_cache, CACHE
        backup(project, str(CACHE))
        # Reconcile only papers whose alias/context result can change.  The
        # old project-wide pass reopened every PDF and rebuilt the same cache
        # twice; on 1,010 papers one malformed PDF emitted thousands of
        # repeated MuPDF diagnostics and obscured the actual repair counts.
        from .screening_reconcile import reconcile_paper
        from ..history_runtime import preserve_image
        sync_rows = []
        history_rows = []
        for row in rows:
            if not (row.get('verified_artifacts') or row.get('pending_context')):
                continue
            paper = project / row['paper']
            sync_rows.append(reconcile_paper(paper, push=sync_db))
            # The workbench serves sealed analysis-history snapshots, not the
            # mutable compatibility file.  `preserve_image` appends a
            # content-addressed revision with the repaired items and current
            # screening ledger; it never edits the prior run or its reviews.
            saved = preserve_image(
                paper,
                'Source identity repair',
                source_identity_revision=REVISION,
            )
            history_rows.append({
                'paper': row['paper'],
                'run_id': saved['id'],
                'revision_of': saved.get('revision_of'),
            })
        feed = write_cache(project)
        summary['findings_sync'] = {
            'papers': len(sync_rows),
            'changed': sum(bool(r.get('changed')) for r in sync_rows),
            'sync_pending': sum(bool(r.get('errors')) for r in sync_rows),
        }
        summary['database_sync'] = bool(sync_db)
        summary['history_refresh'] = {
            'papers': len(history_rows),
            'runs': history_rows,
        }
        summary['review_cache_items'] = len(feed.get('items', []))
        save(project / 'source_identity_repair_report.json', summary)
    return summary


from ..integration import refresh_project_index as refresh_project_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--readjudicate', action='store_true')
    parser.add_argument('--sync-db', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--priority-paper', action='append', default=[], help='Judge this paper first; other papers are still processed')
    args = parser.parse_args()
    if args.readjudicate and not args.apply:
        parser.error('--readjudicate requires --apply')
    if args.workers < 1:
        parser.error('--workers must be positive')
    result = asyncio.run(run(args.project, apply=args.apply, readjudicate=args.readjudicate,
                             sync_db=args.sync_db, workers=args.workers,
                             priority_papers=tuple(args.priority_paper)))
    print(json.dumps({k: v for k, v in result.items() if k != 'papers'}, indent=2))
    raise SystemExit(bool(result['n_errors']))


if __name__ == '__main__':
    main()

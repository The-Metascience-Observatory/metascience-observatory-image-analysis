"""Archive completed cross-paper candidates in bounded, independently retained batches."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


def export_matches(corpus: Path, checkpoint: Path, run_root: Path, *, batch_size=500):
    from ..analysis_runs import Archive, digest, now, provenance
    from ..image_review import _paper_head, _targets
    from .evidence import enrich_panel
    from .shared_inventory import sha256
    from .triage_rank import rank_group
    from .reprint_containment import ReprintOracle

    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    archive = Archive(corpus)
    reprints = ReprintOracle(corpus)
    db = sqlite3.connect(f'file:{checkpoint}?mode=ro', uri=True)
    try:
        state = json.loads(db.execute('SELECT body FROM state WHERE id=1').fetchone()[0])
        # A resumed partial export must not reuse a sealed batch with different
        # contents: include the committed result snapshot in the publication id.
        publication = digest([state['signature'], state['cursor'], state['completed'], state['failed']])
        execution_id = 'complete_cross_' + publication[:24]
        execution_path = archive.base / 'executions' / f'{execution_id}.json'
        if execution_path.exists():
            execution = json.loads(execution_path.read_text())
        else:
            execution = archive.execution('image_forensics', name='Complete deterministic cross-paper comparison',
                execution_id=execution_id, components=['image_forensics'],
                configuration={'complete_run': run_root.name, 'ai_screening': False, 'ai_adjudication': False},
                provenance=provenance('image_forensics'), started_at=now())
        rows = db.execute('SELECT body FROM matches ORDER BY a,b')
        run_ids, count = [], 0
        batch = []

        def publish(hits, ordinal):
            rid = f'{execution_id}_{ordinal:06d}'
            if (archive.base / 'runs' / f'{rid}.json').is_file():
                return rid
            run = archive.start(execution['id'], 'image_forensics', None, run_id=rid,
                                provenance=provenance('image_forensics'))
            run['scope_key'] = f'cross:complete:{ordinal}'
            # Select this execution's complete batch set together. A later
            # execution with fewer batches must not inherit older tail batches.
            run['selection_family'] = 'cross:complete'
            run['coverage'] = {k: state[k] for k in ('total','attempted','completed','failed','remaining','status')}
            # Panels refused by text eligibility were compared for exact
            # identity only; the export must say so, not imply full coverage.
            if state.get('refused_panels'):
                run['coverage']['refused_panels'] = state['refused_panels']
            # Which pairs were compared at all: every one (exhaustive) or a
            # retrieval shortlist, with its parameters and measured recall.
            run['coverage']['mode'] = state.get('mode', 'exhaustive')
            if state.get('retrieval'):
                run['coverage']['retrieval'] = {k: v for k, v in state['retrieval'].items()
                                                if k != 'owners_unavailable'}
            items = []
            n_reprint = 0
            for hit in hits:
                panels, heads = [], []
                for side in ('a', 'b'):
                    paper = hit[f'{side}_paper']
                    root = (corpus / paper).resolve()
                    if not root.is_relative_to(corpus.resolve()):
                        raise ValueError('Cross-paper source escapes corpus')
                    for relative_source, expected in hit.get(f'identity_sources_{side}', {}).items():
                        original = (root / relative_source).resolve()
                        if not original.is_relative_to(root) or not original.is_file() or sha256(original) != expected:
                            raise ValueError(f'Source identity changed before cross-paper publication: {paper}/{relative_source}')
                    source = Path(hit[f'{side}_image'])
                    digest_pixels = hit.get(f'{side}_pixel_sha256')
                    if not digest_pixels or sha256(source) != digest_pixels:
                        raise ValueError('Matching pixels changed before cross-paper publication')
                    # Matching cache PNGs are grayscale. Review media must use
                    # verified source-color pixels in the same coordinate frame.
                    from .display_pixels import source_color
                    source, digest_pixels = source_color(source, digest_pixels, source.parent / 'manifest.json')
                    relative = f'panels/complete_display_sources/{digest_pixels}.png'
                    destination = root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not destination.exists():
                        from shutil import copyfile
                        copyfile(source, destination)
                    if sha256(destination) != digest_pixels:
                        raise ValueError('Archived candidate pixels changed')
                    record = hit[f'source_{side}']
                    labels = record.get('figure_labels') or [p.get('figure_label') for p in record.get('placements', []) if p.get('figure_label')]
                    panel = {'uid': hit[side], 'paper_dir': paper, 'paper_path': str(root),
                             'image': relative, 'placements': record.get('placements', []),
                             'figure_label': labels[0] if labels else None, 'caption': None,
                             'caption_key': None, 'caption_source': None}
                    panel = enrich_panel(root, panel)
                    panels.append(panel)
                    head = _paper_head(root)
                    head['dir'] = paper
                    heads.append(head)
                stats = hit['match_stats']
                token = hashlib.sha256(json.dumps([hit['a'], hit['b'], stats], sort_keys=True).encode()).hexdigest()[:20]
                names = sorted(h['dir'] for h in heads)
                iid = f'cross:{names[0]}:{names[1]}:{token}'
                # A paper that IS part of the other (a journal volume reprinted
                # as a book) shows the same figure twice: retained context.
                reprint = reprints.relation(hit['a_paper'], hit['b_paper'])
                sentence = 'Regions in two papers match under a measured transform; copying direction is unknown.'
                kind = 'cross_paper_image_reuse'
                if reprint['reprint']:
                    kind = 'reprinted_publication'
                    n_reprint += 1
                    sentence += (f" {round(100 * reprint['containment'])}% of {reprint['contained']}'s text "
                                 f"is reproduced in {reprint['container']} ({reprint['size_ratio']}x larger): "
                                 'the same article reprinted, not a second use of the figure. '
                                 'Reported for context; NOT duplication evidence.')
                group = {'kind': kind, 'match_stats': stats, 'duplication_evidence': not reprint['reprint']}
                items.append({'id': iid, 'kind': 'cross', 'source_id': f'XPAPER-{token}',
                    'paper': heads[0], 'papers': heads, 'panels': panels,
                    'detector_kind': kind, 'group_index': None,
                    'kind_before_reprint_gate': 'cross_paper_image_reuse' if reprint['reprint'] else None,
                    'reprint_containment': reprint, 'sentence': sentence,
                    'figure_labels': [p['figure_label'] for p in panels if p.get('figure_label')],
                    'spans_figures': True, 'direction': None, 'captions': {},
                    'targets': _targets(iid, panels), 'measurements': stats,
                    'adjudication': None, 'cleared': bool(reprint['reprint']), 'rank': rank_group(group),
                    'exhibit': None, 'video': None, 'decision': None,
                    'coverage_status': 'complete' if state['status'] == 'complete' else 'incomplete'})
            run['coverage']['reprint_context'] = n_reprint
            frozen, artifacts = archive.freeze_items(run, items, verified=True)
            if any(not p.get('image') for it in frozen for p in it['panels']):
                raise ValueError('Cross-paper export lost matching pixels')
            archive.seal(run, frozen, artifacts=artifacts,
                         status='completed' if state['status'] == 'complete' else 'incomplete', completed_at=now())
            return rid

        for (body,) in rows:
            for hit in json.loads(body):
                batch.append(hit)
                count += 1
                if len(batch) == batch_size:
                    run_ids.append(publish(batch, len(run_ids)))
                    batch = []
        if batch or not run_ids:
            run_ids.append(publish(batch, len(run_ids)))
        archive.finish_execution(execution['id'], 'completed' if state['status'] == 'complete' else 'incomplete')
        return {'execution_id': execution['id'], 'run_ids': run_ids, 'items': count, 'ai_calls': 0}
    finally:
        db.close()

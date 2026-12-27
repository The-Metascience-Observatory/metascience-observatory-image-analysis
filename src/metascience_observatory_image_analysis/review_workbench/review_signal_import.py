"""Score a project's queue with the review signal. A RANKING backfill.

`image_import --review-signal [--project P]` (this module's `score_project`)
reads each current, non-retired EVIDENCE row's stored record from `details`,
scores it with the installed `review_signal` model, and writes the score to
`image_signal` and the row's `signal_band` / `signal_p`. Nothing else moves:
no run, review, archive, `publication_status`, `base_status` or clearance is
touched, and the detector's own context demotions (`base_status='cleared'`)
are not scored at all -- they stay cleared exactly as the rules left them.

Idempotent per model: a row already scored by this model sha and feature
version is skipped unless `force`. No re-sweep; batches of 250 rows per
transaction, one revision bump per batch so open queues refresh.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

BATCH = 250


def score_project(c, project: str, scorer, *, force: bool = False, progress=None) -> dict:
    from metascience_observatory_image_analysis.image_forensics.review_signal import BAND_NAME, FEATURE_VERSION
    c.ensure_signal_columns()
    before = dict(c.reader.execute(
        'select publication_status,count(*) from image_queue where project=? group by 1', [project]).fetchall())
    burden = Counter()
    for paper, n in c.reader.execute(
            "select paper,count(*) from image_queue where project=? and retired=0 and base_status!='cleared' "
            "group by paper", [project]):
        burden[paper] = n
    done = set()
    if not force:
        done = {(r, i) for r, i in c.reader.execute(
            'select run,item from image_signal where project=? and model_sha256=? and feature_version=?',
            [project, scorer.sha256, FEATURE_VERSION])}
    rows = [r for r in c.reader.execute(
        "select run,item,record_key,paper from image_queue where project=? and retired=0 and base_status!='cleared' "
        "order by run,item", [project]).fetchall() if (r[0], r[1]) not in done]
    counts, bands = Counter(skipped_already_scored=len(done)), Counter()
    now = datetime.now(timezone.utc).isoformat()
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        records, keep = [], []
        for run, item, record_key, paper in batch:
            stored = c.reader.execute("select body from details where entity='component_items' and key=?",
                                      [record_key]).fetchone()
            if stored is None:
                counts['no_stored_record'] += 1      # left unscored (NULL), never scored low
                continue
            records.append(json.loads(stored[0]))
            keep.append((run, item, record_key, paper))
        scores = scorer.score_many(records, [burden.get(k[3]) for k in keep]) if records else []
        with c.lock, c.db:
            for (run, item, record_key, _), s in zip(keep, scores):
                c.db.execute('insert or replace into image_signal values(?,?,?,?,?,?,?,?,?,?)',
                             [project, run, item, record_key, s['model_sha256'], s['feature_version'], s['p'],
                              s['band'], json.dumps(s, sort_keys=True), now])
                c.db.execute('update image_queue set signal_band=?,signal_p=? where project=? and run=? and item=?',
                             [s['band'], s['p'], project, run, item])
                bands[BAND_NAME[s['band']]] += 1
                counts['scored'] += 1
            c.bump(project)
        if progress:
            progress(f'{project}: {min(start + BATCH, len(rows))}/{len(rows)} rows')
    after = dict(c.reader.execute(
        'select publication_status,count(*) from image_queue where project=? group by 1', [project]).fetchall())
    if before != after:      # a ranking must not move a status; say so loudly if it ever does
        counts['STATUS_CHANGED'] = 1
    return {'project': project, 'model_sha256': scorer.sha256, 'feature_version': FEATURE_VERSION,
            'rows_considered': len(rows), 'bands': dict(bands), **counts,
            'publication_status_unchanged': before == after, 'publication_status': after}

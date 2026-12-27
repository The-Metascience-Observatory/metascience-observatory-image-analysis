"""Explicit image-result reset on disk; sources and other analyses are never targets.

The database half (`migrate`, `clear_database`) runs against the local findings database and stays
with the host, in `forensic_metascience_ai_toolkit.workbench.image_cleanup`.
"""
import json
import os
from pathlib import Path

from ..analysis_runs import Archive, read, now
from ..atomicio import atomic_write_text, file_lock


def disk_plan(root):
    root = Path(root).resolve()
    archive = Archive(root)
    manifests = [(p,read(p)) for p in (archive.base/'runs').glob('*.json')]
    removed = {run_record['id']:run_record for _,run_record in manifests if run_record['component']=='image_forensics'}
    # Source snapshots can be the only surviving original; preserve them even
    # when their last analysis is removed. Shared objects are never deleted.
    protected = {a['sha256'] for _,run_record in manifests for a in run_record.get('artifacts',{}).values()
                 if run_record['id'] not in removed or a.get('role') in ('source','source_pdf','source_xml','input_file')}
    generated = {a['sha256'] for run_record in removed.values() for a in run_record.get('artifacts',{}).values()} - protected
    targets = {p for p,run_record in manifests if run_record['id'] in removed}
    targets.update(archive.base/'objects'/sha[:2]/sha for sha in generated)
    for p in (archive.base/'executions').glob('*.json'):
        if read(p).get('requested_components') == ['image_forensics']: targets.add(p)
    # Named producer output trees only. Never remove figures/images/supplements.
    output_dirs = {'panels','.source_identity_repair','.image_corpus_cache','.image_screening_history'}
    reviews = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        dirs[:] = [d for d in dirs if d != '.analysis_runs']
        for name in list(dirs):
            if name in output_dirs or name.startswith('forensic_review_image'):
                targets.add(base/name); dirs.remove(name)
        for name in files:
            if name.startswith('image_duplication_findings') or name.startswith('cross_paper_image_reuse'):
                targets.add(base/name)
            if name == 'review.json':
                p=base/name; body=read(p)
                if isinstance(body,dict) and isinstance(body.get('findings'),dict):
                    filtered={key:value for key,value in body['findings'].items()
                              if not key.startswith(('IMGDUP-','image:','within:','cross:'))}
                    if len(filtered)!=len(body['findings']):
                        st=p.stat()
                        reviews[str(p.relative_to(root))]={'size':st.st_size,'mtime_ns':st.st_mtime_ns,
                            'body':{**body,'findings':filtered}}
    track = root/'.image_track'
    if track.exists():
        for p in track.iterdir():
            # Preserve ground-truth labels, input paper lists, and fetch records.
            # `review_fixture_*.jsonl` is a frozen human-label set
            # (`image-reviews-export`): the only precision fixture this
            # project has, and it was in this DELETE set until 2026-09-13.
            if (p.name in ('sweeps','screening_runs','image_review_items.json','image_review.jsonl','furniture.json')
                    or p.name.startswith('ai_screening') or p.name.endswith('.furniture.json')
                    or (p.suffix in ('.log','.jsonl') and not p.name.startswith(('pubpeer_','review_fixture_')))):
                targets.add(p)
    files = {}
    for target in targets:
        entries = [target] if target.is_file() or target.is_symlink() else target.rglob('*') if target.is_dir() else []
        for p in entries:
            if p.is_file() or p.is_symlink():
                if not p.resolve().is_relative_to(root): raise ValueError(f'Output escapes corpus: {p}')
                st = p.lstat()
                files[str(p.relative_to(root))] = {'size':st.st_size,'mtime_ns':st.st_mtime_ns}
    tombstones = {uid:{k:r.get(k) for k in ('id','execution_id','component','paper','sealed_digest','started_at','completed_at')}
                  for uid,r in removed.items()}
    return {'root':str(root),'at':now(),'runs':tombstones,'files':files,
            'review_edits':reviews,
            'directories':[str(p.relative_to(root)) for p in targets if p.is_dir()],
            'protected_source_objects':len(protected),'bytes':sum(f['size'] for f in files.values())}


def clear_disk(plan):
    root = Path(plan['root']).resolve()
    archive = Archive(root)
    # Verify the entire plan before deleting; concurrent new analysis is not
    # permission to erase files that changed since this administrative snapshot.
    for rel,expected in {**plan['files'],**plan.get('review_edits',{})}.items():
        p = root/rel
        if not p.resolve().is_relative_to(root): raise ValueError('Output escaped corpus')
        if p.exists():
            st = p.lstat()
            if (st.st_size,st.st_mtime_ns) != (expected['size'],expected['mtime_ns']):
                raise ValueError(f'Output changed since cleanup plan: {rel}')
    with file_lock(archive.base/'catalog.lock'):
        retired = read(archive.base/'retired_runs.json',{})
        retired.update(plan['runs'])
        atomic_write_text(archive.base/'retired_runs.json',json.dumps(retired))
        index = read(archive.base/'index.json',{'runs':{}})
        index['runs'] = {uid:r for uid,r in index['runs'].items() if uid not in plan['runs']}
        atomic_write_text(archive.base/'index.json',json.dumps(index))
        events = archive.base/'reviews.jsonl'
        if events.exists():
            rows = [line for line in events.read_text().splitlines() if json.loads(line).get('run_id') not in plan['runs']]
            atomic_write_text(events,'\n'.join(rows)+ ('\n' if rows else ''))
        atomic_write_text(archive.base/'publication.json',json.dumps({'at':now(),'items':[]}))
        for rel,edit in plan.get('review_edits',{}).items():
            atomic_write_text(root/rel,json.dumps(edit['body'],indent=2))
        count = size = 0
        for rel,expected in plan['files'].items():
            p = root/rel
            if p.exists() or p.is_symlink():
                p.unlink();count+=1;size+=expected['size']
        for rel in sorted(plan['directories'],key=len,reverse=True):
            p = root/rel
            if p.is_dir():
                for directory,_,_ in os.walk(p,topdown=False):
                    try: Path(directory).rmdir()
                    except OSError: pass  # A concurrently created file is preserved.
    return {'files':count,'bytes':size,'runs':len(plan['runs'])}

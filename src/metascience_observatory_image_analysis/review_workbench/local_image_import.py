"""Explicit, resumable import into durable local image review; never runs analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

from . import host
from .common import cache_path, encode, now
from .local_images import LocalImages, image_path, _assembled


def backup_cache(source):
    destination=source.with_name(f'{source.stem}.before-local-images-{time.strftime("%Y%m%d-%H%M%S")}.sqlite3')
    with sqlite3.connect(f'file:{source}?mode=ro',uri=True) as src, sqlite3.connect(destination) as dst:
        src.backup(dst,pages=2048,sleep=.01)
    return str(destination)


def copy_cache(c, source):
    """One-time stable snapshot. Never reset this durable store on a DB switch."""
    if c.state('cache_imported'):return
    # ATTACH uses a read-only URI. A transaction makes all source reads consistent.
    with c.lock,c.db:
        c.db.execute('attach database ? as old',[f'file:{source}?mode=ro'])
        c.db.execute('begin')
        c.db.execute('''insert or ignore into records select entity,key,body from old.records
          where entity in ('corpora','papers','executions','users','image_publication')
          or (entity='runs' and (json_extract(body,'$.component')='image_forensics' or json_extract(body,'$.kind')='image_track'))''')
        for entity in ('component_items','run_artifacts','reviews','run_channels','run_review_status'):
            c.db.execute('''insert or ignore into records select o.entity,o.key,o.body from old.records o
            where o.entity=? and json_extract(o.body,'$.run_id') in
              (select json_extract(body,'$.id') from records where entity='runs')''',[entity])
        c.db.execute('''insert or ignore into records select o.entity,o.key,o.body from old.records o
          where o.entity='component_item_derived' and json_extract(o.body,'$.item_id') in
          (select json_extract(body,'$.id') from records where entity='component_items')''')
        c.db.execute('''insert or ignore into details select d.* from old.details d join records r on d.entity=r.entity and d.key=r.key''')
        for table in ('roots','papers_local','files'):
            c.db.execute(f'insert or ignore into {table} select * from old.{table}')
        # Preserve existing generated-media job identities and their original DB namespace.
        row=c.db.execute("select value from old.state where key='db_identity'").fetchone()
        if row:c.db.execute("insert or replace into state values('db_identity',?)",row)
        has_jobs=c.db.execute("select sql from old.sqlite_master where name='local_video_jobs'").fetchone()
        if has_jobs:
            c.db.execute(has_jobs[0].replace('CREATE TABLE','CREATE TABLE IF NOT EXISTS',1))
            c.db.execute('insert or ignore into local_video_jobs select * from old.local_video_jobs')
        pending=[json.loads(r[0]) for r in c.db.execute('select body from old.outbox')]
        c.db.execute("insert or replace into state values('inherited_outbox',?)",[encode(pending)])
        c.db.execute("insert or replace into state values('cache_imported',?)",[encode(now())])
    c.db.execute('detach database old')


def import_event(c,project,event):
    try:c.event(project,event)
    except ValueError:
        # Keep both versions of a conflicting immutable ID. Do not abort the
        # rest of the history, or turn a conflict into a scientific clearance.
        c.db.execute('insert or ignore into image_review_conflicts values(?,?,?,?,?)',[event['event_id'],project,event['run_id'],event['item'],encode(event)])


def import_reviews(c, project, repo, root=None):
    users={r['id']:r for r in c.rows_for('users')}
    runs={r['id']:r for r in repo.runs_by_project.get(project,[])}
    with c.lock,c.db:
        for r in c.rows_for('reviews','run_id',runs):
            user=users.get(r['reviewer_id'],{})
            import_event(c,project,dict(event_id=r.get('event_uid') or f"legacy:{r['id']}",run_id=runs[r['run_id']]['run_uid'],item=r['issue_key'],decision=r.get('decision'),reviewer=user.get('legacy_name') or user.get('name') or str(r['reviewer_id']),at=r.get('decided_at'),note=r.get('note'),extra=r.get('extra')))
        for e in c.state('inherited_outbox') or []:
            if e['run_id'] in repo.by_uid:import_event(c,project,e)
        if root:
            path=Path(root)/'.analysis_runs/reviews.jsonl'
            if path.is_file():
                for line in path.read_text().splitlines():
                    if not line.strip():continue
                    e=json.loads(line)
                    if e.get('run_id') in repo.by_uid:import_event(c,project,e)


def local_id(identity):
    return -int.from_bytes(hashlib.sha256(identity.encode()).digest()[:7],"big")


def derive_types(c, root, run, pk, ids=None):
    """Image type per item, from the papers' panel_index.json -- the local
    equivalent of history_db.sync_image_types, with the same rule.

    Runs ingested from a publication journal never received the
    component_item_derived rows a database import carries, so every such item read
    as `untyped` and the queue's type filter offered nothing else
    (jun_ren_rw20260922, 2026-09-26). Caller holds the catalog transaction."""
    from metascience_observatory_image_analysis.history_db import derive_image_types, image_type_for
    # `ids` (item uid -> local item row id) comes from the caller inside an
    # open write transaction, whose rows the reader connection cannot see.
    if ids is None:
        ids={r['item_uid']:r['id'] for r in c.rows_for('component_items','run_id',[pk])}
    # A run exported from a corpus scan (`reuse_scan_export`) has no
    # panels/panel_index.json; it seals the scan's own panel classes on each
    # item instead. Used ONLY where the index typed no panel of the item.
    recorded={i['id']:i['panel_types_recorded'] for i in run.get('items',[])
              if isinstance(i.get('panel_types_recorded'),dict) and isinstance(i['panel_types_recorded'].get('types'),dict)}
    n=0
    for row in derive_image_types(root,[run]):
        if not row['panel_types'] and row['item'] in recorded:
            types={u:t for u,t in recorded[row['item']]['types'].items() if t}
            row={**row,'panel_types':types,'image_type':image_type_for(types),'typer':recorded[row['item']].get('typer')}
        item_id=ids.get(row['item'])
        if item_id is None:continue
        c.put('component_item_derived',dict(item_id=item_id,image_type=row['image_type'],
              panel_types=row['panel_types'],typer=row['typer'],derived_at=now()),encode([item_id]))
        n+=1
    return n


def backfill_types(c, project, root):
    """Derive types for runs this store already ingested, and re-project them."""
    index=Path(root)/'.analysis_runs/index.json'
    if not index.is_file():return {'runs':0,'items':0}
    done={r for (r,) in c.reader.execute("select run from image_imports where project=? and state='complete'",[project])}
    runs=items=0
    for rid in json.loads(index.read_text()).get('runs',{}):
        if rid not in done:continue
        path=index.parent/'runs'/f'{rid}.json'
        if path.resolve().parent!=(index.parent/'runs').resolve() or not path.is_file():continue
        run=json.loads(path.read_text())
        if run.get('component')!='image_forensics':continue
        old=c.rows_for('runs','run_uid',[rid])
        if not old:continue
        with c.lock,c.db:items+=derive_types(c,root,run,old[0]['id'])
        project_run(c,project,old[0]['id']);runs+=1
    LocalImages(c).rebuild_latest(project)
    return {'runs':runs,'items':items}


#: The sidecar a triage pass writes beside the sealed runs: one JSON line per
#: item, `{"item": <item id>, "opinions": [{model, category, confidence,
#: reason, prompt_version}]}`. Sealed archives are never edited for it.
MODEL_OPINIONS_SIDECAR='.analysis_runs/model_opinions.jsonl'


def read_model_opinions(path):
    """(item id -> opinions, sha256, problems). The LAST line for an item
    wins; a line that is not an object with an item id and a list of opinions
    is named in `problems` and skipped, never guessed at."""
    raw=Path(path).read_bytes();by_item={};problems=[]
    for n,line in enumerate(raw.decode('utf-8').splitlines(),1):
        if not line.strip():continue
        try:
            row=json.loads(line)
        except ValueError:
            problems.append(f'line {n}: not JSON');continue
        if not isinstance(row,dict) or not isinstance(row.get('item'),str) or not isinstance(row.get('opinions'),list):
            problems.append(f'line {n}: needs "item" and a list "opinions"');continue
        by_item[row['item']]=[o for o in row['opinions'] if isinstance(o,dict)]
    return by_item,hashlib.sha256(raw).hexdigest(),problems


def import_model_opinions(c, project, root):
    """Replace `model_triage` in the stored detail of the project's CURRENT
    (latest-selection) items from the root's sidecar, and re-project their
    queue rows.

    Machine opinions only. It creates no run, changes no run or item
    identity, writes no review event and never touches a sealed archive: the
    stored detail gains `model_triage` and `model_opinion_source` (the
    sidecar's sha256 and prompt versions), and the queue row its
    `model_opinion` categories. An item the sidecar does not name keeps what
    it had. Re-running with an unchanged sidecar rewrites nothing."""
    from .queue_fields import model_opinion_categories
    path=Path(root)/MODEL_OPINIONS_SIDECAR
    report=dict(project=project,root=str(root),sidecar=str(path))
    if not path.is_file():return {**report,'state':'no_sidecar'}
    by_item,sha,problems=read_model_opinions(path)
    c.ensure_model_opinion_column()
    images=LocalImages(c)
    runs=images.selected(dict(project=project))
    seen=set();updated=unchanged=not_screened=items=0
    for run in runs:
        rows=c.rows_for('component_items','run_id',[run['id']])
        for start in range(0,len(rows),250):
            with c.lock,c.db:
                for raw in rows[start:start+250]:
                    items+=1;key=encode([raw['id']]);uid=raw['item_uid']
                    stored=c.db.execute("select body from details where entity='component_items' and key=?",[key]).fetchone()
                    full=json.loads(stored[0]) if stored else None
                    if uid in by_item and full is not None:
                        seen.add(uid);opinions=by_item[uid]
                        source=dict(sidecar=MODEL_OPINIONS_SIDECAR,sha256=sha,
                                    prompt_versions=sorted({str(o['prompt_version']) for o in opinions if o.get('prompt_version')}))
                        record=full.get('record') or {}
                        if record.get('model_triage')==opinions and record.get('model_opinion_source')==source:unchanged+=1
                        else:
                            full={**full,'record':{**record,'model_triage':opinions,'model_opinion_source':source}}
                            c.db.execute('insert or replace into details values(?,?,?)',['component_items',key,encode(full)]);updated+=1
                    # Every current row is re-projected, so a row written before
                    # the column existed gets its value too.
                    images.project_item(project,raw,full)
                    if not model_opinion_categories((full or {}).get('record') or {}):not_screened+=1
                c.bump(project)
    missing=sorted(set(by_item)-seen)
    return {**report,'state':'imported','sha256':sha,'runs':len(runs),'items':items,'lines':len(by_item),'updated':updated,'unchanged':unchanged,
            'lines_without_item':len(missing),'lines_without_item_examples':missing[:10],'not_screened':not_screened,'problems':problems[:20]}


def ingest_run(c, project, root, run, execution=None, *, defer_latest=False):
    """One sealed archive -> one transaction. Tombstones always win."""
    from metascience_observatory_image_analysis.analysis_runs import digest
    if run.get('component')!='image_forensics':return False
    rid=run['id'];sha=run.get('sealed_digest')
    if not sha or digest({k:v for k,v in run.items() if k!='sealed_digest'})!=sha:raise ValueError(f'Invalid sealed digest: {rid}')
    tombstones=Path(root)/'.analysis_runs/retired_runs.json'
    if tombstones.exists() and rid in json.loads(tombstones.read_text()):return False
    old=c.rows_for('runs','run_uid',[rid])
    if old and (old[0].get('retired_at') or old[0].get('retirement_reason') or (old[0].get('history_record') or {}).get('workbench_retired')):return False
    if old and old[0].get('sealed_digest') not in (None,sha):raise ValueError(f'Sealed run conflict: {rid}')
    imported=c.reader.execute('select digest,state from image_imports where project=? and run=?',[project,rid]).fetchone()
    if imported== (sha,'complete'):return False
    corpora=[r for r in c.rows_for('corpora') if r['name']==project]
    corpus=corpora[0]['id'] if corpora else local_id('corpus:'+project)
    papers={r['dir']:r for r in c.rows_for('papers','corpus_id',[corpus])}
    paper_dirs={p['dir'] for i in run.get('items',[]) for p in i.get('papers',[i['paper']])}
    if run.get('paper'):paper_dirs.add(run['paper'])
    pk=old[0]['id'] if old else local_id('run:'+rid)
    existing={r['item_uid']:r for r in c.rows_for('component_items','run_id',[pk])}
    with c.lock,c.db:
        c.put('corpora',dict(corpora[0] if corpora else {},id=corpus,name=project,papers_root=str(root)))
        for d in paper_dirs:
            if d not in papers:papers[d]=dict(id=local_id(f'paper:{project}:{d}'),corpus_id=corpus,dir=d)
            c.put('papers',papers[d])
        if execution:
            c.put('executions',{**execution,'execution_uid':execution['id'],'corpus_id':corpus},encode([execution['id']]))
        owner=run.get('paper') or min(paper_dirs,default=None)
        record=dict(old[0] if old else {},id=pk,run_uid=rid,paper_id=papers.get(owner,{}).get('id'),component='image_forensics',kind='image_track',status=run['status'],execution_status=run['status'],execution_uid=run['execution_id'],parent_run_uid=run.get('parent_run_id'),revision_of=run.get('revision_of'),sealed_digest=sha,pipeline_version=run.get('provenance',{}).get('version'),analysed_at=run.get('completed_at') or run.get('started_at'),history_record={k:v for k,v in run.items() if k not in ('items','artifacts')})
        c.put('runs',record)
        item_ids={}
        for item in run.get('items',[]):
            raw=existing.get(item['id']) or dict(id=local_id(f"item:{rid}:{item['id']}"),run_id=pk,item_uid=item['id'],owner_paper_id=papers[item['paper']['dir']]['id'])
            item_ids[item['id']]=raw['id']
            raw={**raw,'record':item}
            summary={k:v for k,v in item.items() if k in ('id','kind','rank','paper','papers','panels','screening','adjudication','cleared','retired','detector_kind','video','figure_labels','region_measurements','coverage_status')}
            summary['panels']=[{k:v for k,v in p.items() if k in ('uid','paper_dir','image','figure_label')} for p in item.get('panels',[])]
            key=c.put('component_items',{**raw,'record':summary})
            c.db.execute('insert or replace into details values(?,?,?)',['component_items',key,encode(raw)])
        for aid,a in run.get('artifacts',{}).items():
            c.put('run_artifacts',dict(run_id=pk,artifact_uid=aid,role=a.get('role') or 'source',content_sha256=a['sha256'],size_bytes=a.get('size'),local_reference=f'__runs/{rid}/{aid}',record=a),encode([pk,aid]))
        derive_types(c,root,run,pk,item_ids)
        c.db.execute('insert or replace into image_imports values(?,?,?,\'indexed\',null)',[project,rid,sha])
        c.bump(project,headers=True)
    from .text_regions import index_run
    index_run(c, project, root, run)
    project_run(c,project,pk)
    if not defer_latest:LocalImages(c).rebuild_latest(project)
    with c.lock,c.db:c.db.execute("update image_imports set state='complete' where project=? and run=?",[project,rid])
    return True


def project_run(c,project,pk,images=None):
    images=images or LocalImages(c)
    rows=c.rows_for('component_items','run_id',[pk])
    # Bound each write transaction, keeping interactive readers on their WAL snapshot.
    for start in range(0,len(rows),250):
        with c.lock,c.db:
            for raw in rows[start:start+250]:
                images.project_item(project,raw,c.detail('component_items',encode([raw['id']])))


def reconcile(c, project, root, stop=None):
    retired=apply_retirements(c,project,root)
    index=Path(root)/'.analysis_runs/index.json'
    if not index.is_file():
        if retired:LocalImages(c).rebuild_latest(project)
        return {'imported':0,'errors':[]}
    entries=json.loads(index.read_text()).get('runs',{})
    imported={r:d for r,d in c.reader.execute("select run,digest from image_imports where project=? and state='complete'",[project])}
    count=0;errors=[]
    for rid,entry in entries.items():
        # One run's ingest takes seconds; a stopping service finishes the
        # current run and leaves the rest for the next start (the cursor is
        # per run, so nothing is lost).
        if stop is not None and stop.is_set():break
        if entry.get('component')!='image_forensics' or imported.get(rid)==entry.get('sealed_digest'):continue
        try:
            path=index.parent/'runs'/f'{rid}.json'
            # Manifests are identifiers, never arbitrary paths.
            if path.resolve().parent!=(index.parent/'runs').resolve():raise ValueError('Run path escapes archive')
            if not path.is_file():raise FileNotFoundError(f'Archive manifest missing: {rid}')
            run=json.loads(path.read_text());eid=run['execution_id']
            execution_path=index.parent/'executions'/f'{eid}.json'
            if execution_path.resolve().parent!=(index.parent/'executions').resolve():raise ValueError('Execution path escapes archive')
            execution=json.loads(execution_path.read_text()) if execution_path.is_file() else None
            count+=ingest_run(c,project,root,run,execution,defer_latest=True)
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}';errors.append(dict(run=rid,error=error))
            with c.lock,c.db:c.db.execute('insert or replace into image_imports values(?,?,?,\'failed\',?)',[project,rid,entry.get('sealed_digest'),error])
    if count or retired:LocalImages(c).rebuild_latest(project)
    return dict(imported=count,errors=errors)


def image_run_count(root):
    """Sealed image runs a folder's archive lists (0 when it has no archive)."""
    index=Path(root)/'.analysis_runs/index.json'
    try:runs=json.loads(index.read_text()).get('runs',{})
    except (OSError,ValueError):return 0
    return sum(1 for r in runs.values() if r.get('component')=='image_forensics')


def ingest_root(c, project, root, stop=None):
    """Import a folder's sealed image runs now and mark its project ready.

    Idempotent and incremental: `reconcile` skips runs already imported at
    the same digest, so calling this every few minutes while a corpus is
    being analysed shows each paper as soon as it seals. It needs no webapp
    and no running review service. 2026-09-27: a finished author waited ten
    hours for someone to open an images page, because only the page's
    on-demand worker ever imported anything."""
    root=Path(root)
    if not root.is_dir():raise FileNotFoundError(f'Local root is not an available directory: {root}')
    c.register_root(project,root)
    result=reconcile(c,project,root,stop=stop)
    with c.lock,c.db:
        c.db.execute('insert into image_projects(project,ready) values(?,1) on conflict(project) do update set ready=1',[project])
        c.db.execute('delete from notifications where path=?',[str(root)])
    c.set_state('image_ingest_error:'+project,result['errors'][:10] or None)
    # The landing page lists projects from the SHARED workbench, a separate
    # registry: register there too, or imported results are reachable only by URL.
    result['shared']=_register_shared(root)
    return result


def _register_shared(root):
    """The host's landing-page registry; a standalone store has none."""
    if host.register_shared is None:
        return {'state': 'standalone', 'detail': 'No shared workbench is configured.'}
    return host.register_shared(root)


def watch(c, interval=60.0, projects=None, once=False, log=print):
    """Poll every registered folder that has image runs and import what is new.

    The standing, webapp-independent importer. A folder is re-read only when
    its archive index or tombstones change."""
    stamps={}
    while True:
        for root in c.roots():
            project,path=root['project'],Path(root['path'])
            if (projects and project not in projects) or not root['available']:continue
            index=path/'.analysis_runs/index.json'
            try:
                tomb=index.with_name('retired_runs.json')
                stamp=(index.stat().st_mtime_ns,index.stat().st_size,tomb.stat().st_mtime_ns if tomb.exists() else None)
            except OSError:continue
            if stamps.get(str(index))==stamp or not image_run_count(path):continue
            try:
                result=ingest_root(c,project,path)
                stamps[str(index)]=stamp if not result['errors'] else None
                if result['imported'] or result['errors']:
                    log(encode({'at':now(),'project':project,'imported':result['imported'],'errors':len(result['errors'])}))
            except Exception as exc:
                log(encode({'at':now(),'project':project,'error':f'{type(exc).__name__}: {exc}'}))
        if once:return
        time.sleep(interval)


def apply_retirements(c,project,root):
    """A newer local tombstone also retires a previously cached run."""
    path=Path(root)/'.analysis_runs/retired_runs.json'
    if not path.is_file():return 0
    tombstones=json.loads(path.read_text());changed=0
    with c.lock,c.db:
        for run in c.rows_for('runs','run_uid',list(tombstones)):
            if run.get('retirement_reason'):continue
            marker=tombstones[run['run_uid']]
            run['retirement_reason']='local_archive_tombstone'
            run['retired_at']=marker.get('retired_at') or now() if isinstance(marker,dict) else now()
            run['history_record']={**(run.get('history_record') or {}),'latest_eligible':False,'workbench_retired':True}
            c.put('runs',run)
            c.db.execute('update image_queue set retired=1 where project=? and run=?',[project,run['run_uid']])
            changed+=1
        if changed:c.bump(project,headers=True)
    return changed


def import_remote_reviews(c,remote,repo,project):
    """One-time read-only catch-up. A different database cannot share integer IDs."""
    if c.state('db_identity') and remote.identity()!=c.state('db_identity'):
        raise ValueError('Database identity differs from the backed-up cache; refusing to join integer IDs')
    run_ids=[r['id'] for r in repo.runs_by_project.get(project,[]) if isinstance(r['id'],int) and r['id']>0]
    paper_ids=[p['id'] for p in repo.papers.values() if isinstance(p['id'],int) and p['id']>0]
    conn=remote.connect()
    with conn.transaction():
        conn.execute('set transaction isolation level repeatable read, read only')
        rows=conn.execute('select to_jsonb(t) from users t').fetchall()
        with c.lock,c.db:
            for (row,) in rows:c.put('users',row)
        for table,field,ids in [('reviews','run_id',run_ids),('image_publication','paper_id',paper_ids)]:
            for start in range(0,len(ids),500):
                rows=conn.execute(f'select to_jsonb(t) from {table} t where {field}=any(%s)',[ids[start:start+500]]).fetchall()
                with c.lock,c.db:
                    for (row,) in rows:
                        key=encode([row['paper_id'],row['item_uid']]) if table=='image_publication' else None
                        c.put(table,row,key)


def migrate(c,source,projects=None,remote=None):
    copy_cache(c,source)
    images=LocalImages(c);report={'started_at':now(),'projects':{}}
    names=projects or [r['name'] for r in c.rows_for('corpora')]
    for project in names:
        print(encode({'project':project,'phase':'archives'}),flush=True)
        images.repo.refresh(project)
        if not images.repo.runs_by_project.get(project):continue
        roots=c.roots(project)
        result={'archives':[],'missing_details':[],'errors':[]}
        if remote and not c.state('remote_reviews:'+project):
            try:
                import_remote_reviews(c,remote,images.repo,project)
                c.set_state('remote_reviews:'+project,now())
            except Exception as exc:
                result['errors'].append(f'Database review catch-up: {exc}');remote.close()
        try:import_reviews(c,project,images.repo)
        except ValueError as exc:result['errors'].append(str(exc))
        for root in roots:
            if root['available']:
                result['archives'].append(reconcile(c,project,root['path']))
                images.repo.refresh(project)
                try:import_reviews(c,project,images.repo,root['path'])
                except ValueError as exc:result['errors'].append(str(exc))
        images.repo.refresh(project)
        runs=images.repo.runs_by_project.get(project,[])
        missing=[]
        for run in runs:
            for raw in c.rows_for('component_items','run_id',[run['id']]):
                key=encode([raw['id']])
                if not c.detail('component_items',key) and not raw['record'].get('retired') and not run.get('retired_at'):missing.append((key,raw))
        if remote:
            print(encode({'project':project,'phase':'missing_details','count':len(missing)}),flush=True)
            for start in range(0,len(missing),100):
                batch=missing[start:start+100];ids=[raw['id'] for _,raw in batch if isinstance(raw['id'],int)]
                try:
                    rows=remote.connect().execute('select to_jsonb(t) from component_items t where id=any(%s)',[ids]).fetchall() if ids else []
                    with c.lock,c.db:
                        for (raw,) in rows:
                            key=encode([raw['id']]);c.db.execute('insert or replace into details values(?,?,?)',['component_items',key,encode(raw)])
                except Exception as exc:
                    result['errors'].append(f'Missing-detail batch {start}: {exc}');remote.close()
        result['missing_details']=[dict(run=images.repo.runs[raw['run_id']]['run_uid'],item=raw['item_uid']) for key,raw in missing if not c.detail('component_items',key)]
        print(encode({'project':project,'phase':'queue','runs':len(runs)}),flush=True)
        for run in runs:project_run(c,project,run['id'],images)
        images.rebuild_latest(project)
        result['items']=c.reader.execute('select count(*) from image_queue where project=?',[project]).fetchone()[0]
        result['review_conflicts']=c.reader.execute('select count(*) from image_review_conflicts where project=?',[project]).fetchone()[0]
        result['reviews']=c.reader.execute('select count(*) from image_events where project=?',[project]).fetchone()[0]
        with c.lock,c.db:
            c.db.execute('insert into image_projects(project,ready,error) values(?,1,?) on conflict(project) do update set ready=1,error=excluded.error',[project,f"{len(result['missing_details'])} full records unavailable; see import report" if result['missing_details'] else None]);c.bump(project,headers=True)
        report['projects'][project]=result
        print(encode({'project':project,'phase':'ready','items':result['items'],'missing':len(result['missing_details']),'conflicting_review_versions':result['review_conflicts']}),flush=True)
    report['finished_at']=now()
    c.set_state('import_report',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=cache_path());parser.add_argument('--db',type=Path,default=image_path())
    parser.add_argument('--project',action='append');parser.add_argument('--from-db',action='store_true',help='Also catch up reviews and publication state from the local findings database');parser.add_argument('--backup',action='store_true')
    parser.add_argument('--derive-types',action='store_true',help='Derive image types for already-ingested runs of the local roots (optionally --project) and re-project them; nothing else is imported')
    parser.add_argument('--model-opinions',action='store_true',help='Read .analysis_runs/model_opinions.jsonl of each registered folder (optionally --project), replace the model opinions of the matching CURRENT items and re-project their queue rows; adds the image_queue.model_opinion column if absent. No runs, reviews or archives are touched')
    parser.add_argument('--review-signal',action='store_true',help='Score the CURRENT evidence rows of every registered project (optionally --project) with the installed review-signal model and store band and P for the queue\'s `signal` sort; adds image_signal and image_queue.signal_band/signal_p if absent. A ranking only: no status, review, run or archive is touched')
    parser.add_argument('--review-signal-model',type=Path,help='With --review-signal: the model file (default: $METASCIENCE_REVIEW_SIGNAL_MODEL, else the installed review_signal.json)')
    parser.add_argument('--force',action='store_true',help='With --review-signal: re-score rows this model already scored')
    parser.add_argument('--watch',action='store_true',help='Keep importing newly sealed image runs of every registered folder (optionally --project); no webapp needed')
    parser.add_argument('--once',action='store_true',help='With --watch: one pass, then exit')
    parser.add_argument('--root',type=Path,help='Register this folder (an author session corpus or a corpus root) and import it now')
    parser.add_argument('--interval',type=float,default=60.0)
    args=parser.parse_args()
    if args.root or args.watch:
        c=_assembled('ImageCatalog')(args.db)
        try:
            if args.root:
                from .common import project_for_root
                project=project_for_root(args.root.resolve(),c.roots())
                if project is None:raise SystemExit('A run workspace is not a project')
                if args.project:
                    # An explicit name wins over the folder's basename (2026-11-25: a
                    # corpus folder named `corpus` was registered as "corpus" with the
                    # requested name silently ignored). A folder already registered
                    # under another name is refused, never renamed in place.
                    if len(args.project)!=1:raise SystemExit('--root takes one --project')
                    registered=next((r['project'] for r in c.roots() if Path(r['path'])==args.root.resolve()),None)
                    if registered not in (None,args.project[0]):
                        raise SystemExit(f'{args.root} is already registered as {registered!r}')
                    project=args.project[0]
                print(encode({'project':project,**ingest_root(c,project,args.root.resolve())}),flush=True)
            if args.watch:watch(c,args.interval,args.project,once=args.once,log=lambda m:print(m,flush=True))
        finally:
            c.close()
        return
    if args.model_opinions:
        c=_assembled('ImageCatalog')(args.db)
        try:
            for root in c.roots():
                if args.project and root['project'] not in args.project:continue
                if not root.get('available',True):
                    print(encode({'project':root['project'],'root':root['path'],'state':'root_unavailable'}),flush=True);continue
                print(encode(import_model_opinions(c,root['project'],root['path'])),flush=True)
        finally:
            c.close()
        return
    if args.review_signal:
        from metascience_observatory_image_analysis.image_forensics.review_signal import Scorer, discover_model
        from .review_signal_import import score_project
        path,note=discover_model(args.review_signal_model)
        if path is None:raise SystemExit(f'no review-signal model: {note}')
        scorer=Scorer(path)
        c=_assembled('ImageCatalog')(args.db)
        try:
            projects=sorted({r['project'] for r in c.roots()}|{p for (p,) in c.reader.execute('select project from image_projects')})
            for project in projects:
                if args.project and project not in args.project:continue
                print(encode({'model':str(path),**score_project(c,project,scorer,force=args.force,progress=lambda m:print(m,flush=True))}),flush=True)
        finally:
            c.close()
        return
    if args.derive_types:
        c=_assembled('ImageCatalog')(args.db)
        try:
            for root in c.roots():
                if args.project and root['project'] not in args.project:continue
                if not root.get('available',True):continue
                print(encode({'project':root['project'],**backfill_types(c,root['project'],root['path'])}),flush=True)
        finally:
            c.close()
        return
    if args.backup:print(encode({'backup':backup_cache(args.source)}),flush=True)
    remote=None
    if args.from_db:
        remote=host.require('remote')()
    c=_assembled('ImageCatalog')(args.db)
    # Imports are reconstructible from retained sources. Review writers keep
    # SQLite FULL durability; this importer alone can use WAL NORMAL.
    c.db.execute("pragma synchronous=NORMAL")
    try:
        report=migrate(c,args.source,args.project,remote)
        report_path=args.db.with_suffix('.import.json');report_path.write_text(encode(report)+'\n')
        print(encode({'report':str(report_path)}))
    finally:
        if remote:remote.close()
        c.close()


if __name__=='__main__':main()

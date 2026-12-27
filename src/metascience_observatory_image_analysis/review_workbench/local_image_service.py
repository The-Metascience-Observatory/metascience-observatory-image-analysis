"""Independent local image worker: no remote connection or shared-cache locks.

The worker is the host's JSON-lines `Service` with the image methods in front
of it: `host.bind_service` assembles `LocalImageService` from the mixin here
and that base, so a method this mixin does not answer (sources, media,
thumbnails, jobs) is the host's, exactly as before.
"""
from pathlib import Path
import json
import threading
import time
from typing import TYPE_CHECKING

from . import host
from .local_images import LocalImages, _assembled
from .local_image_import import reconcile, ingest_run, ingest_root, image_run_count
from .common import project_for_root

if TYPE_CHECKING:
    # Assembled at bind time from the host's service base (`_assemble`);
    # reading it before a host has bound raises `host.HostUnavailable`.
    LocalImageService: type


class Offline:
    bytes=0
    def close(self):pass
    def detail(self,*args):raise LookupError('Evidence was not imported locally')


class LocalImageServiceMixin:
    """The image worker's methods over a host `Service` (assembled as `LocalImageService`)."""
    def __init__(self,catalog=None,background=True,**kwargs):
        catalog=catalog or _assembled('ImageCatalog')()
        super().__init__(catalog,Offline(),background=False,detail_remote=Offline())
        self.images=LocalImages(catalog)
        if background:
            self.videos.start()
            self.local_thread=threading.Thread(target=self.reconcile,daemon=True,name='local-image-import')
            self.local_thread.start()

    @property
    def repo(self):return self.images.repo

    def detail(self,entity,key):
        value=self.catalog.detail(entity,key)
        if value is None:raise LookupError('Full evidence unavailable locally; see the import report')
        return value

    def publications(self,project,root):
        journal=Path(root)/'.analysis_runs/review_publications.jsonl'
        if not journal.is_file():return
        key='image_journal:'+str(root)
        offset=self.catalog.state(key) or 0
        if journal.stat().st_size<offset:offset=0
        with journal.open('rb') as stream:
            stream.seek(offset)
            for _ in range(100):
                line=stream.readline()
                if not line or not line.endswith(b'\n'):break
                try:
                    entry=json.loads(line);rid=entry['run']
                    path=journal.parent/'runs'/f'{rid}.json'
                    if path.resolve().parent!=(journal.parent/'runs').resolve():raise ValueError('Run path escapes archive')
                    run=json.loads(path.read_text())
                    if run.get('sealed_digest')!=entry['digest']:raise ValueError('Published run digest mismatch')
                    eid=run['execution_id'];ep=journal.parent/'executions'/f'{eid}.json'
                    if ep.resolve().parent!=(journal.parent/'executions').resolve():raise ValueError('Execution path escapes archive')
                    execution=json.loads(ep.read_text()) if ep.is_file() else None
                    ingest_run(self.catalog,project,root,run,execution)
                except Exception as exc:
                    self.catalog.set_state('image_ingest_error:'+project,f'Publication entry: {exc}')
                    # Continue the journal; manifest reconciliation retries failures.
                self.catalog.set_state(key,stream.tell())

    def reconcile_videos(self):
        # Only durable video jobs are inspected, never all image candidates.
        scopes=self.catalog.reader.execute("select distinct scope from local_video_jobs where status='ready'").fetchall()
        for (scope,) in scopes:
            identity,project,run,item_id=json.loads(scope)
            if identity!=self.catalog.state('db_identity'):continue
            try:
                item=self.images.item(dict(project=project,run=run,item=item_id))
                video=self.videos.view(project,item).get('video') or item.get('video')
            except LookupError:continue
            row=self.catalog.reader.execute('select summary from image_queue where project=? and run=? and item=?',[project,run,item_id]).fetchone()
            if not row:continue
            summary=json.loads(row[0])
            if summary.get('video')==video:continue
            summary['video']=video;summary['video_revision']=None
            with self.catalog.lock,self.catalog.db:
                self.catalog.db.execute('update image_queue set summary=?,has_video=? where project=? and run=? and item=?',[json.dumps(summary),'yes' if video else 'no',project,run,item_id])
                self.catalog.bump(project)

    def reconcile(self):
        stamps={};retry_at={}
        while not self.stop.is_set():
            with self.catalog.lock,self.catalog.db:
                notifications=self.catalog.db.execute('select path from notifications').fetchall()
            for (root_path,) in notifications:
                root=Path(root_path)
                project=project_for_root(root,self.catalog.roots())
                if project is None:
                    # A run workspace is never a project; drop its notification.
                    with self.catalog.lock,self.catalog.db:self.catalog.db.execute('delete from notifications where path=?',[root_path])
                    continue
                if not root.is_dir():continue
                self.catalog.register_root(project,root)
                # Existing imports retain their readiness. A genuinely new
                # local project is initialized from its publication manifest.
                existing=self.catalog.reader.execute('select ready from image_projects where project=?',[project]).fetchone()
                if not existing or not existing[0]:
                    try:
                        result=reconcile(self.catalog,project,root)
                        if result['errors']:raise ValueError(str(result['errors'][:3]))
                        with self.catalog.lock,self.catalog.db:
                            self.catalog.db.execute('insert into image_projects(project,ready) values(?,1) on conflict(project) do update set ready=1',[project])
                    except Exception as exc:
                        self.catalog.set_state('image_ingest_error:'+project,str(exc));continue
                with self.catalog.lock,self.catalog.db:self.catalog.db.execute('delete from notifications where path=?',[root_path])
            for root in self.catalog.roots():
                if self.stop.is_set():break
                ready=self.catalog.reader.execute('select ready from image_projects where project=?',[root['project']]).fetchone()
                if not root['available']:continue
                if not ready or not ready[0]:
                    # A registered folder that has sealed image runs but was
                    # never imported (no notification reached us): import it
                    # now rather than waiting for someone to ask.
                    try:
                        if image_run_count(root['path']):ingest_root(self.catalog,root['project'],root['path'],stop=self.stop)
                    except Exception as exc:self.catalog.set_state('image_ingest_error:'+root['project'],f'{type(exc).__name__}: {exc}')
                    continue
                path=Path(root['path'])/'.analysis_runs/index.json'
                try:
                    self.publications(root['project'],root['path'])
                    stat=path.stat();tombstone=path.with_name('retired_runs.json')
                    tombstone_stat=tombstone.stat() if tombstone.exists() else None
                    stamp=(stat.st_mtime_ns,stat.st_size,tombstone_stat.st_mtime_ns if tombstone_stat else None)
                    if stamps.get(str(path))==stamp and time.monotonic()<retry_at.get(str(path),float('inf')):continue
                    result=reconcile(self.catalog,root['project'],root['path'],stop=self.stop)
                    if result['errors']:
                        self.catalog.set_state('image_ingest_error:'+root['project'],result['errors'][:10])
                        stamps[str(path)]=stamp;retry_at[str(path)]=time.monotonic()+60
                    else:
                        stamps[str(path)]=stamp
                        retry_at.pop(str(path),None)
                        self.catalog.set_state('image_ingest_error:'+root['project'],None)
                except FileNotFoundError:continue
                except Exception as exc:self.catalog.set_state('image_ingest_error:'+root['project'],f'{type(exc).__name__}: {exc}')
            try:self.reconcile_videos()
            except Exception as exc:self.catalog.set_state('image_video_error',str(exc))
            try:self.images.refresh_availability(stop=self.stop)
            except Exception as exc:self.catalog.set_state('image_availability_error',f'{type(exc).__name__}: {exc}')
            try:self.catalog.checkpoint_when_idle(self.last_active)
            except Exception as exc:self.catalog.set_state('checkpoint_error',f'{type(exc).__name__}: {exc}')
            self.local_wake.wait(5);self.local_wake.clear()

    def bulk(self,args,progress=None):
        from ..review_io import ALL_DECISIONS
        decision=args.get('decision') or 'false_positive'
        if decision not in ALL_DECISIONS:raise ValueError('Valid decision required')
        explicit=args.get('items')
        if not str(args.get('reviewer') or '').strip():raise ValueError('Reviewer required')
        if explicit is not None and (not isinstance(explicit,list) or not explicit):raise ValueError('items must be a non-empty list')
        if explicit is None:
            scope={k:v for k,v in args.items() if k not in ('decision','reviewer','reason','note','expected_total','offset','limit','items')}
            items,pagination,_=self.images.page({**scope,'limit':100})
            if args.get('expected_total') is not None and int(args['expected_total'])!=pagination['total']:raise ValueError('The selection changed; refresh before applying a bulk decision')
            if pagination['total']>5000:raise ValueError('More than 5000 items match; narrow the filter')
            for offset in range(100,pagination['total'],100):items+=self.images.page({**scope,'offset':offset,'limit':100})[0]
        else:
            if len(explicit)>5000:raise ValueError('More than 5000 selected items')
            items=[dict(id=i.get('id') or i.get('item'),run_id=i.get('run') or i.get('run_id')) for i in explicit]
        todo=[i for i in items if not (explicit is None and i.get('decision'))]
        skipped=len(items)-len(todo)
        if progress is not None:progress.update(matched=len(items),to_save=len(todo),skipped_already_decided=skipped,processed=0,saved=0,failed=0)
        base={k:v for k,v in args.items() if k in ('project','reviewer','note')}
        saved,failed=self.images.save_reviews([{**base,'item':i['id'],'run':i['run_id'],'decision':decision,'extra':{'bulk_reason':args.get('reason')}} for i in todo],progress)
        return dict(matched=len(items),saved=len(saved),skipped_already_decided=skipped,failed=[dict(id=f['id'],run=f['run'],error=f['error']) for f in failed],decision=decision,events=[e['event_id'] for e in saved])

    def handle(self,method,args):
        if method=='import_index':
            result=self.catalog.import_index(args['path'])
            index=json.loads(Path(args['path']).read_text())
            with self.catalog.lock,self.catalog.db:
                for project in index['projects']:
                    root=Path(project['root']).resolve()
                    if (root/'.analysis_runs/index.json').is_file():
                        self.catalog.db.execute('insert or replace into notifications values(?)',[str(root)])
            self.local_wake.set()
            return result
        if method=='register_root':
            result=self.catalog.register_root(args['project'],args['path'])
            with self.catalog.lock,self.catalog.db:self.catalog.db.execute('insert or replace into notifications values(?)',[result['path']])
            self.local_wake.set();return result
        if method in ('image_status','status','sync'):
            if method=='sync':self.local_wake.set()
            result=self.catalog.status()
            if args.get('project'):
                row=next((r for r in result['projects'] if r['project']==args['project']),None)
                result['ready']=bool(row and row['ready'])
                result['error']=row['error'] if row else None
            result['import_error']=self.catalog.state('image_ingest_error:'+str(args.get('project') or ''))
            return result
        if method in ('item','item_core','item_details'):
            from .image_geometry import recover_item_geometry
            item = self.images.item(args,compact=method=='item_core')
            return recover_item_geometry(item, lambda directory, ref: self.artifact({**args, 'dir': directory, 'f': ref}))
        if method=='item_diagnostics':
            from .content_support import detail
            item=self.images.item(args)
            return dict(content_support=detail(self.catalog,args['project'],item),record_revision=item['record_revision'])
        if method=='image_review_counts':
            counts=self.images.review_counts();views=self.images.view_counts()
            for project,row in views['projects'].items():counts['projects'].setdefault(project,dict(n_items=0,n_papers=0,n_items_other_runs=0)).update(n_latest_items=row['n_items'],n_viewed=row['n_viewed'])
            return dict(counts,view_errors=views['errors'])
        if method=='image_viewed':return self.images.record_view(args)
        if method=='feed':return self.images.feed(args)
        if method=='feed_facets':return self.images.feed_facets(args)
        if method=='image_run_options':self.images.ready(args['project']);return dict(runs=self.images.run_options(args['project']))
        if method=='image_navigation':return self.images.navigation(args)
        if method=='review':return self.images.save_review(args)
        if method=='image_missed_record':return self.images.record_missed(args)
        if method=='image_missed':return self.images.missed(args)
        if method=='image_carried':return self.images.carried(args)
        if method=='review_filter':return self.bulk(args)
        if method=='review_filter_start':return self.start_job('review_filter',lambda progress:self.bulk(args,progress))
        if method=='video_status':return self.videos.view(args['project'],self.images.item(args))
        if method=='video_generate':return self.videos.submit(args['project'],self.images.item(args))
        result=super().handle(method,args)
        if method=='source' and result.get('article',{}).get('html'):
            result={**result,'article':{**result['article'],'html':result['article']['html'].replace('/api/media?','/api/media?component=image_forensics&amp;')}}
        return result


def _assemble(service):
    """Build `LocalImageService` from the host's service base (`host.bind_service`)."""
    global LocalImageService
    if 'LocalImageService' in globals():
        return
    LocalImageService = type('LocalImageService', (LocalImageServiceMixin, service),
                             {'__module__': __name__, '__qualname__': 'LocalImageService',
                              '__doc__': LocalImageServiceMixin.__doc__})


def __getattr__(name):
    if name == 'LocalImageService':
        raise host.unbound(name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

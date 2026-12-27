"""Durable local image review. Interactive reads never import or contact the findings database.

The archive remains immutable evidence; this database owns local review events.
Queue rows are a rebuildable SQL projection, separate from full evidence blobs.

The store is the host workbench's SQLite `Catalog` with the image tables
added, and items are rendered through the host's `Repository`: both are lent
by `host.bind`, which assembles `ImageCatalog` and `ImageRepository` below
from the mixins here and those bases (see `host`).
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING
import functools
import json
import re
import os
import sqlite3
from pathlib import Path
import threading
import uuid

from . import host
from .common import WAL_LIMIT, cache_path, encode, now
from .queue_fields import (run_time, judgment_decision,
                           adjudicator_output, paper_column, _folder_search_forms,
                           MODEL_OPINION_NONE, model_opinion_categories,
                           model_opinion_value, model_opinion_filter)
from .match_regions import region_coverage, max_region_percent, REGION_MODES, SUSPICIOUS_TRANSFORMATIONS, transformation_kind, figure_span

if TYPE_CHECKING:
    # Assembled at bind time from the host's bases (`_assemble`); reading
    # either before a host has bound raises `host.HostUnavailable`.
    ImageCatalog: type
    ImageRepository: type


#: The queue's triage order key; the same expression is indexed. NULL only on
#: a row written by an older process, which then sorts last, not first.
TRIAGE='coalesce(triage,9223372036854775807)'
#: The review signal's band and P (`image_forensics.review_signal`), NULL-free.
#: 25 is `review_signal.BANDS['unscored']`: between P2 and P3, never last.
SIGNAL_BAND='coalesce(signal_band,25)'
SIGNAL_P='coalesce(signal_p,-1.0)'
#: Band integers as the queue names them (`review_signal.BANDS`, repeated so
#: reading the queue never imports the scorer).
SIGNAL_BAND_NAMES={10:'P1',20:'P2',25:'unscored',30:'P3',40:'P4'}


def signal_view(band,p,body=None):
    """The review signal as the queue and item page show it. A row the model
    never scored (NULL band) is `unscored`, never a low band."""
    out=dict(json.loads(body)) if body else {}
    out.update(band=SIGNAL_BAND_NAMES.get(band,'unscored') if band is not None else 'unscored',p=p)
    return out


def image_path():
    return Path(os.environ.get('METASCIENCE_IMAGE_REVIEW_DB') or cache_path().with_name('image-review.sqlite3'))



_CITATION_FIELDS = ('title', 'authors', 'journal', 'volume', 'issue', 'pages', 'year')


@functools.lru_cache(maxsize=4096)
def _xml_citation(path: str) -> tuple:
    """Reference fields from the publisher XML beside a paper, as sorted
    (field, value) pairs. Read at DISPLAY time and never written: a
    `metadata.json` in a paper folder is a source file in the detector's
    inputs digest, so writing one would mark every finished paper stale.
    Authors are joined with ';' (the `metadata.json` convention) from the
    structured list, because the XML's own joined string uses commas that
    also appear inside "Surname, Given". Absent or unreadable XML gives ()."""
    try:
        import xml.etree.ElementTree as ET
        from ..extraction.jats import article_metadata, find_xml
        xml = find_xml(Path(path))
        if xml is None:
            return ()
        raw = article_metadata(ET.parse(xml).getroot())
    except Exception:  # noqa: BLE001 - a reference is orientation, never an error
        return ()
    out = {k: raw.get(k) for k in _CITATION_FIELDS if k != 'authors'}
    names = [str(a).strip() for a in (raw.get('author_list') or []) if str(a).strip()]
    out['authors'] = '; '.join(names) or raw.get('authors')
    return tuple(sorted((k, v) for k, v in out.items() if v not in (None, '')))


def with_citations(heads, roots=()):
    """Fill each paper head's reference fields from its `metadata.json`,
    then, for what is still missing, from the publisher XML.

    Item records snapshot the heads when the run was written, often before the
    paper's metadata was fetched, so a cross-paper finding could name neither
    paper. Recorded values win; the files only fill what is missing. Looked for
    in the head's own `path` (usually the run's temporary workspace, reclaimed
    after the run), then `<root>/<dir>` for each registered project root: the
    corpus copy is the reliable one. An absent or unreadable file leaves the
    head unchanged -- no reference, not an error.
    """
    out = []
    for head in heads:
        head = dict(head or {})
        folders = [head.get('path')]
        if head.get('dir') or head.get('paper_dir'):
            folders += [str(Path(r) / (head.get('dir') or head.get('paper_dir'))) for r in roots]
        for folder in folders:
            if not folder or not any(not head.get(k) for k in _CITATION_FIELDS):
                continue
            meta = {}
            try:
                meta = json.loads((Path(folder) / 'metadata.json').read_text(encoding='utf-8'))
            except (OSError, ValueError):
                meta = {}
            if not isinstance(meta, dict):
                meta = {}
            for k in _CITATION_FIELDS:
                if not head.get(k) and meta.get(k) not in (None, ''):
                    head[k] = meta[k]
            if any(not head.get(k) for k in _CITATION_FIELDS):
                for k, v in _xml_citation(str(folder)):
                    if not head.get(k):
                        head[k] = v
        out.append(head)
    return out


def paper_year(*values):
    """The first value that reads as a plausible publication year, else None.
    Accepts ints and strings like '2022' or '2022-05-01'."""
    for value in values:
        try:
            year = int(str(value).strip()[:4])
        except (TypeError, ValueError):
            continue
        if 1800 <= year <= 2100:
            return year
    return None


def _metadata_year(heads, roots=()):
    """`year` from the first paper head whose folder has a `metadata.json`:
    the head's own `path`, then `<root>/<dir>` for each registered project
    root. A head's `path` usually names the run's temporary workspace, which
    is reclaimed after the run, so the corpus copy is the reliable one."""
    for head in heads or []:
        filled = with_citations([head])[0]
        if paper_year(filled.get('year')):
            return filled.get('year')
        folder = (head or {}).get('dir') or (head or {}).get('paper_dir')
        for root in roots:
            if folder:
                filled = with_citations([{'path': str(Path(root) / folder)}])[0]
                if paper_year(filled.get('year')):
                    return filled.get('year')
    return None


_SELECTION_CACHE = {}


def _selection_years(root):
    """DOI (lower case) -> year from the author corpus's selection list,
    `eligible_dois.csv`, found in the root or up to three folders above it
    (a session corpus is `<author>/analysis_sessions/<session>/corpus`).
    Author-corpus `metadata.json` files carry only the DOI; this list is
    where their publication years live."""
    import csv
    root = Path(root)
    for folder in [root, *list(root.parents)[:3]]:
        path = folder / 'eligible_dois.csv'
        try:
            stamp = (str(path), path.stat().st_mtime_ns)
        except OSError:
            continue
        if stamp not in _SELECTION_CACHE:
            years = {}
            try:
                with path.open(newline='', encoding='utf-8') as f:
                    for row in csv.DictReader(f):
                        doi = (row.get('DOI') or row.get('doi') or '').strip().lower()
                        year = paper_year(row.get('year') or row.get('publication_year'))
                        if doi and year:
                            years[doi] = year
            except (OSError, ValueError, csv.Error):
                years = {}
            _SELECTION_CACHE[stamp] = years
        return _SELECTION_CACHE[stamp]
    return {}


def _selection_year(heads, roots=()):
    for head in heads or []:
        doi = str((head or {}).get('doi') or '').strip().lower()
        if doi:
            for root in roots:
                year = _selection_years(root).get(doi)
                if year:
                    return year
    return None


class ImageCatalogMixin:
    """The image tables over a host `Catalog` (assembled as `ImageCatalog`)."""
    def __init__(self, path=None):
        super().__init__(path or image_path())
        self.db.close()
        self.db=sqlite3.connect(self.path,uri=True,check_same_thread=False)
        self.db.execute("pragma busy_timeout=5000")
        self.db.execute(f"pragma journal_size_limit={WAL_LIMIT}")
        self.db.executescript('''
create table if not exists image_projects(project text primary key, revision integer not null default 0, ready integer not null default 0, error text, headers_revision integer not null default 0);
create table if not exists image_equivalences(project text,run text,item text,canonical text,run_digest text,proof text,created_at text,primary key(project,run,item));
create table if not exists image_latest(project text,run text,primary key(project,run));
create table if not exists image_review_conflicts(event_id text,project text,run text,item text,body text,primary key(event_id,body));
create index if not exists image_review_conflicts_target on image_review_conflicts(project,run,item);
create table if not exists image_events(event_id text primary key, project text not null, run text not null, item text not null, at text, body text not null);
create index if not exists image_events_target on image_events(project,run,item,at,event_id);
create table if not exists image_views(project text not null, run text not null, item text not null, viewer text not null, first_at text not null, last_at text not null, n_views integer not null, primary key(project,run,item,viewer));
create table if not exists image_imports(project text,run text,digest text,state text,error text, primary key(project,run));
create table if not exists image_missed(event_id text primary key, project text not null, paper text not null, at text, body text not null);
create index if not exists image_missed_paper on image_missed(project,paper,at);
create table if not exists image_queue(
 project text not null, run text not null, item text not null, record_key text not null,
 summary text not null, base_status text not null, publication_status text not null, historical_base text not null, historical_status text not null,
 score real not null, paper text not null, owner text not null, search text not null,
 kind text, detector_kind text, judgment text, adjudicator text, image_type text,
 has_video text, lookalike text, transformation text, coverage text,
 region_a real, region_b real, decided integer not null, retired integer not null,
 primary key(project,run,item));
create index if not exists image_queue_rank on image_queue(project,score desc,item,run);
create index if not exists image_queue_run on image_queue(project,run,score desc,item);
create index if not exists image_queue_item on image_queue(project,item,run);
create index if not exists image_queue_paper on image_queue(project,paper,score desc,item);
create index if not exists image_queue_status on image_queue(project,publication_status,score desc,item);
create index if not exists image_queue_judgment on image_queue(project,judgment,score desc,item);
create index if not exists image_record_item on records(entity,json_extract(body,'$.run_id'),json_extract(body,'$.item_uid'));
''')
        project_columns={row[1] for row in self.db.execute('pragma table_info(image_projects)')}
        if 'headers_revision' not in project_columns:self.db.execute('alter table image_projects add column headers_revision integer not null default 0')
        columns={row[1] for row in self.db.execute('pragma table_info(image_queue)')}
        for column in ('historical_base','historical_status'):
            if column not in columns:self.db.execute(f"alter table image_queue add column {column} text not null default 'unscreened'")
        if 'text_label_context' not in columns:
            self.db.execute('alter table image_queue add column text_label_context integer not null default 0')
        # The agreed decision value (NULL undecided, 'conflict' when reviewers
        # disagree), so the queue can sort by it. Backfilled from the events
        # once, when the column first appears.
        # The paper's publication year, so the queue can sort by it. Item
        # snapshots often omit it (written before the paper's metadata was
        # fetched); the paper record, then the item, then metadata.json fill
        # it. Backfilled once, when the column first appears.
        if 'year' not in columns:
            self.db.execute('alter table image_queue add column year integer')
            self.backfill_years()
        if 'decision' not in columns:
            self.db.execute('alter table image_queue add column decision text')
            for project,run,item in self.db.execute('select distinct project,run,item from image_events union select distinct project,run,item from image_review_conflicts').fetchall():
                self.db.execute('update image_queue set decision=? where project=? and run=? and item=?',[self.queue_decision(project,run,item,self.db),project,run,item])
        # Whether the item's panels come from different figures of one paper
        # (`match_regions.figure_span`). Backfilled once from the stored
        # summaries, which keep every panel's figure label.
        if 'figure_span' not in columns:
            self.db.execute("alter table image_queue add column figure_span text not null default 'unknown'")
            for rowid,summary in self.db.execute('select rowid,summary from image_queue').fetchall():
                span=figure_span(json.loads(summary))
                if span!='unknown':self.db.execute('update image_queue set figure_span=? where rowid=?',[span,rowid])
        # `triage_rank.sort_key` as an integer, so the default queue order is
        # the shared triage rule (cleared, then lookalikes, last), not the
        # bare score. Backfilled once from the stored summaries' rank.
        if 'triage' not in columns:
            from metascience_observatory_image_analysis.image_forensics.triage_rank import sort_value
            self.db.execute('alter table image_queue add column triage integer')
            for rowid,summary in self.db.execute('select rowid,summary from image_queue').fetchall():
                self.db.execute('update image_queue set triage=? where rowid=?',[sort_value(json.loads(summary).get('rank') or {}),rowid])
        self.db.execute(f'create index if not exists image_queue_triage on image_queue(project,{TRIAGE},item,run)')
        # Whether the item's archived panel pixels resolve on THIS computer
        # ('available' / 'missing' / 'unknown' = not yet checked). Media for
        # 32,899 embargoed-corpus items answered 404; the queue could not say so. Filled in
        # the background (`refresh_availability`), never on a read.
        if 'evidence' not in columns:
            self.db.execute("alter table image_queue add column evidence text not null default 'unknown'")
            self.db.execute('alter table image_queue add column evidence_checked text')
        if not any(row[2]=='evidence' for row in self.db.execute('pragma index_info(image_queue_filter)')):
            self.db.execute('drop index if exists image_queue_filter')
        self.db.execute('create index if not exists image_queue_filter on image_queue(project,run,retired,publication_status,historical_status,judgment,adjudicator,kind,detector_kind,image_type,has_video,lookalike,transformation,coverage,decided,region_a,region_b,search,owner,score,paper,item,text_label_context,figure_span,evidence)')
        self.db.execute("create index if not exists image_queue_evidence on image_queue(evidence,evidence_checked)")
        # `model_opinion` (the categories of an item's model opinions) is NOT
        # added here to a store that already holds rows: a worker of a running
        # service executes this method whenever it starts, and a large live
        # store is altered only when its operator asks
        # (`image_import --model-opinions` -> `ensure_model_opinion_column`).
        # A new, empty store gets the column at once.
        if 'model_opinion' not in columns and self.db.execute('select 1 from image_queue limit 1').fetchone() is None:
            self.db.execute('alter table image_queue add column model_opinion text')
        self.db.commit()

    def has_model_opinion_column(self):
        """Whether `image_queue.model_opinion` exists. Asked of the database
        until the answer is yes (another process may add it while this one
        runs); the column is never dropped, so yes is remembered."""
        if not getattr(self,'_model_opinion_column',False):
            self._model_opinion_column=any(row[1]=='model_opinion' for row in self.reader.execute('pragma table_info(image_queue)'))
        return self._model_opinion_column

    def ensure_model_opinion_column(self):
        """Add `image_queue.model_opinion` if absent. One nullable column with
        no default: SQLite rewrites the schema text only, never the table, so
        the cost does not depend on the store's size; no index changes. NULL
        (a row projected before the column existed) reads as not screened.
        Idempotent. Returns True when this call added it."""
        with self.lock,self.db:
            if any(row[1]=='model_opinion' for row in self.db.execute('pragma table_info(image_queue)')):
                added=False
            else:
                self.db.execute('alter table image_queue add column model_opinion text');added=True
        self._model_opinion_column=True
        return added

    def has_signal_columns(self):
        """Whether `image_queue.signal_band` exists (`ensure_signal_columns`).
        Asked until yes; the columns are never dropped."""
        if not getattr(self,'_signal_columns',False):
            self._signal_columns=any(row[1]=='signal_band' for row in self.reader.execute('pragma table_info(image_queue)'))
        return self._signal_columns

    def ensure_signal_columns(self):
        """The review signal's storage, added only when its operator asks
        (`image_import --review-signal`), never when a worker starts -- the
        same rule as `ensure_model_opinion_column`. `image_signal` keeps each
        item's latest score with the model sha that made it, so a queue row
        re-projected later gets its score back; `image_queue` gains two
        nullable columns (a schema-text change, not a table rewrite) and an
        index for the `signal` sort. NULL reads as unscored, which sorts
        between P2 and P3: unmeasured is never the weakest. Idempotent."""
        with self.lock,self.db:
            self.db.execute('create table if not exists image_signal(project text not null,run text not null,item text not null,'
                            'record_key text,model_sha256 text not null,feature_version integer not null,p real,band integer not null,'
                            'body text not null,scored_at text not null,primary key(project,run,item))')
            columns={row[1] for row in self.db.execute('pragma table_info(image_queue)')}
            added='signal_band' not in columns
            if added:
                self.db.execute('alter table image_queue add column signal_band integer')
                self.db.execute('alter table image_queue add column signal_p real')
            self.db.execute(f'create index if not exists image_queue_signal on image_queue(project,{SIGNAL_BAND},{SIGNAL_P} desc,{TRIAGE},item,run)')
        self._signal_columns=True
        return added

    def status(self):
        rows=self.reader.execute('select project,ready,error from image_projects').fetchall()
        return dict(ready=bool(rows) and any(r[1] for r in rows), source='Local image review',
                    local=True,pending_writes=0,pending_errors=[],
                    error=None, projects=[dict(project=p,ready=bool(r),error=e) for p,r,e in rows])

    def bump(self, project, *, headers=False):
        self.db.execute('insert into image_projects(project,revision) values(?,1) on conflict(project) do update set revision=revision+1',[project])
        if headers:self.db.execute('update image_projects set headers_revision=headers_revision+1 where project=?',[project])

    def header_revision(self,project):
        row=self.reader.execute('select headers_revision from image_projects where project=?',[project]).fetchone()
        return row[0] if row else 0

    def revision(self, project):
        row=self.reader.execute('select revision from image_projects where project=?',[project]).fetchone()
        return row[0] if row else 0

    def put(self, entity, record, key=None):
        key=key or encode([record.get('id') or record.get('execution_uid')])
        self.db.execute('insert or replace into records values(?,?,?)',[entity,key,encode(record)])
        return key

    def backfill_years(self):
        years={}
        for (body,) in self.db.execute("select body from records where entity='papers'"):
            d=json.loads(body);years[d.get('id')]=paper_year(d.get('year'))
        owner={}
        for (key,body) in self.db.execute("select key,json_extract(body,'$.owner_paper_id') from records where entity='component_items'"):
            owner[key]=body
        cache={};roots={}
        for project,path in self.db.execute('select project,path from roots'):roots.setdefault(project,[]).append(path)
        rows=self.db.execute('select rowid,project,record_key,summary from image_queue where year is null').fetchall()
        for rowid,project,key,summary in rows:
            year=years.get(owner.get(key))
            if year is None:
                s=json.loads(summary);paper=s.get('paper') or {}
                dirs=(project,paper.get('dir'))
                if dirs not in cache:
                    heads=[paper]+list(s.get('papers') or [])
                    cache[dirs]=paper_year(paper.get('year'),_metadata_year(heads,roots.get(project,())),_selection_year(heads,roots.get(project,())))
                year=cache[dirs]
            if year is not None:self.db.execute('update image_queue set year=? where rowid=?',[year,rowid])

    def queue_decision(self, project, run, item, db=None):
        """The image_queue.decision value for one item, read through `db`."""
        reviews=self.events(project,run,item,db)
        if reviews['decision']:return reviews['decision']['decision']
        return 'conflict' if reviews['conflict'] else None

    def events(self, project, run, item, db=None):
        """An item's review state from its immutable events.

        Reviewers who disagree, or two versions of one imported event id,
        are a conflict. A RESOLUTION event (`extra.resolution`) settles every
        event and conflicting version recorded before it -- it names them in
        `resolves` -- without removing any: the history keeps both originals.
        Only disagreement recorded after the resolution reopens the item.
        """
        db=db or self.reader
        rows=db.execute('select body from image_events where project=? and run=? and item=? order by at,event_id',[project,run,item]).fetchall()
        conflicts=[json.loads(r[0]) for r in db.execute('select body from image_review_conflicts where project=? and run=? and item=?',[project,run,item])]
        return self.summarize([json.loads(r[0]) for r in rows],conflicts)

    def events_many(self, project, targets):
        """`events` for many (run, item) targets in two queries, not two per row."""
        out={t:([],[]) for t in targets}
        for start in range(0,len(targets),200):
            chunk=targets[start:start+200]
            if not chunk:continue
            pairs=','.join('(?,?)' for _ in chunk);flat=[v for t in chunk for v in t]
            for run,item,body in self.reader.execute(f'select run,item,body from image_events where project=? and (run,item) in (values {pairs}) order by at,event_id',[project,*flat]):
                out[(run,item)][0].append(json.loads(body))
            for run,item,body in self.reader.execute(f'select run,item,body from image_review_conflicts where project=? and (run,item) in (values {pairs})',[project,*flat]):
                out[(run,item)][1].append(json.loads(body))
        return {t:self.summarize(*v) for t,v in out.items()}

    @staticmethod
    def summarize(events, conflicts):
        resolution=next((n for n in range(len(events)-1,-1,-1) if (events[n].get('extra') or {}).get('resolution')),None)
        settled=set((events[resolution]['extra']['resolution'].get('resolves') or [])) if resolution is not None else set()
        latest={}
        for e in events[resolution or 0:]: latest[e['reviewer']]=e
        reviewers=list(latest.values());conflict=len({r['decision'] for r in reviewers})>1
        if any(c.get('event_id') not in settled for c in conflicts):conflict=True
        events+=conflicts
        return dict(history=events,reviewers=reviewers,conflict=conflict,decision=reviewers[-1] if reviewers and not conflict else None,
                    resolution=events[resolution] if resolution is not None else None)

    def event(self, project, event):
        event={**event,'pending':False,'storage':'local'}
        body=encode(event)
        previous=self.db.execute('select body from image_events where event_id=?',[event['event_id']]).fetchone()
        if previous and json.loads(previous[0])!=event: raise ValueError('Review event identity conflict')
        self.db.execute('insert or ignore into image_events values(?,?,?,?,?,?)',[event['event_id'],project,event['run_id'],event['item'],event.get('at'),body])
        return event


class ImageRepositoryMixin:
    """Headers only: no project-wide candidate hydration, even for source reads.

    Over a host `Repository` (assembled as `ImageRepository`)."""
    def run_history(self,project,kind=None,**args):
        self.refresh(project)
        return self.catalog_runs(project,kind,**args)

    def refresh(self, project=None, selection=None, kind=None):
        version=self.catalog.header_revision(project)
        if self.version==version and getattr(self,'scope',None)==project:return
        with self.catalog.snapshot():
            data=self.catalog.state('image_headers:'+str(project)) or self.catalog.headers(project)
        self.load(project,data,version)

    def load(self, project, data, version):
        self.corpora={r['id']:r for r in data['corpora']}
        self.papers={r['id']:r for r in data['papers']}
        self.runs={r['id']:r for r in data['runs']}
        self.by_uid={r['run_uid']:r for r in self.runs.values()}
        self.executions={r['execution_uid']:r for r in data['executions']}
        self.runs_by_project={};self.runs_by_paper={}
        for r in self.runs.values():
            self.runs_by_project.setdefault(self.project_for_run(r),[]).append(r)
            self.runs_by_paper.setdefault(r.get('paper_id'),[]).append(r)
        self.version=version;self.scope=project


class LocalImages:
    def __init__(self, catalog):
        self.catalog=catalog
        self.workers=threading.local()
        self.cache={};self.cache_lock=threading.Lock()
        self.selections={};self.selection_lock=threading.Lock()

    @property
    def repo(self):
        if not hasattr(self.workers,'repo'):self.workers.repo=_assembled('ImageRepository')(self.catalog)
        return self.workers.repo

    def selected(self,args):
        """The runs a selection shows. For 'latest' the ONE authority is the
        `image_selection` state `rebuild_latest` writes, read in the same
        snapshot as the header revision it was written with: the queue, the
        point read (`find`) and navigation all answer from it. `find` used to
        read the `image_latest` table instead, and a request landing between an
        ingest's revision bump and the deferred selection write cached the old
        selection under the new revision for good."""
        project=args['project'];selection=args.get('run') or 'latest'
        with self.selection_lock:
            cached=self.selections.get((project,self.catalog.header_revision(project),selection))
        if cached is not None:return cached
        with self.catalog.snapshot():
            revision=self.catalog.header_revision(project)
            stored=self.catalog.state('image_selection:'+project) if selection=='latest' else None
        key=(project,revision,selection)
        with self.selection_lock:
            if key not in self.selections:
                if stored is None:
                    r=self.repo;r.refresh(project)
                    stored=r.selected_runs(project,selection,'image_forensics')
                self.selections[key]=stored
                while len(self.selections)>32:self.selections.pop(next(iter(self.selections)))
            return self.selections[key]

    def review_counts(self):
        """Per project: reviewed image items and their papers, from the events.

        Image decisions live only in this database, so the shared landing-page
        count never saw them. Read from the small events table and join the
        queue by primary key; filtering image_queue on `decision` scans the
        whole queue (67 s measured 2026-09-26). An item reviewed on a run no
        longer in the queue is counted separately, never dropped.
        """
        rows=self.catalog.reader.execute('''select e.project,
            sum(q.item is not null and q.retired=0),count(distinct case when q.retired=0 then q.paper end),sum(q.item is null)
            from (select distinct project,run,item from image_events) e
            left join image_queue q on q.project=e.project and q.run=e.run and q.item=e.item
            group by e.project''').fetchall()
        return dict(projects={p:dict(n_items=i or 0,n_papers=n or 0,n_items_other_runs=o or 0) for p,i,n,o in rows})

    def record_view(self,args):
        """Record that a person opened an item's detail page.

        A view is not a decision: it bumps no revision and changes no queue
        row, so opening items never invalidates cached queue pages. Stored per
        viewer; an unnamed viewer is recorded as ''.
        """
        run,item,_,_=self.find(args)
        viewer=str(args.get('viewer') or '').strip();at=now()
        with self.catalog.lock,self.catalog.db:
            self.catalog.db.execute('''insert into image_views values(?,?,?,?,?,?,1)
                on conflict(project,run,item,viewer) do update set last_at=excluded.last_at,n_views=n_views+1''',
                [args['project'],run,item,viewer,at,at])
        return dict(project=args['project'],run=run,item=item,viewer=viewer,at=at)

    def view_counts(self):
        """Per ready project: items in the latest queue (the queue header's
        all-verdicts scope, so the denominators agree) and how many of them
        someone has opened. A project whose count fails is named, not zero.
        Cached on the project revisions and the views table's state (~1 s
        uncached across ~60 projects, 2026-09-26)."""
        db=self.catalog.reader
        key=encode([db.execute('select project,revision from image_projects order by project').fetchall(),
                    db.execute('select count(*),sum(n_views),max(last_at) from image_views').fetchone()])
        with self.cache_lock:
            cached=self.cache.get(('view_counts',key))
        if cached is not None:return cached
        out={};errors={}
        for (project,) in self.catalog.reader.execute('select project from image_projects where ready=1').fetchall():
            try:
                where,values,_=self.query({'project':project,'run':'latest','verdict':'all'})
                total,viewed=self.catalog.reader.execute(f'''select count(*),sum(exists(select 1 from image_views v
                    where v.project=image_queue.project and v.run=image_queue.run and v.item=image_queue.item))
                    from image_queue indexed by image_queue_filter where {where}''',values).fetchone()
                out[project]=dict(n_items=total,n_viewed=viewed or 0)
            except Exception as exc:errors[project]=f'{type(exc).__name__}: {exc}'
        result=dict(projects=out,errors=errors)
        if not errors:
            with self.cache_lock:
                self.cache[('view_counts',key)]=result
                while len(self.cache)>32:self.cache.pop(next(iter(self.cache)))
        return result

    def ready(self, project):
        row=self.catalog.reader.execute('select ready,error from image_projects where project=?',[project]).fetchone()
        if row and row[0]:return
        if row and row[1]:raise LookupError(row[1])
        from .local_image_import import image_run_count
        roots=[r for r in self.catalog.roots(project) if r['available']]
        pending=sum(image_run_count(r['path']) for r in roots)
        if pending:
            # Sealed runs exist but are not imported: queue the import (the
            # worker picks the notification up within seconds) and say so.
            with self.catalog.lock,self.catalog.db:
                for r in roots:self.catalog.db.execute('insert or ignore into notifications values(?)',[r['path']])
            raise LookupError(f'Importing {pending} image run(s) for this project now; refresh in a minute.')
        if roots:
            # A folder with no image analysis yet is an EMPTY queue, not an
            # error; being ready, it is watched and fills as runs seal.
            with self.catalog.lock,self.catalog.db:
                self.catalog.db.execute('insert into image_projects(project,ready) values(?,1) on conflict(project) do update set ready=1',[project])
                self.catalog.bump(project)
            return
        raise LookupError('No local folder is registered for this project, so it has no image results here.')

    def rebuild_latest(self,project):
        """Headers, the latest selection and its run options, in ONE transaction
        that also bumps the header revision: every cache keyed on that revision
        (`selected`, `ImageRepository.refresh`) sees the new selection or none."""
        # Materialize compact headers at ingestion, not once per request worker.
        # The legacy header loader visits every run through both paper and
        # execution indexes, including historical records not in this queue.
        data=self.catalog.headers(project)
        fields=('id','run_uid','paper_id','kind','component','status','execution_uid','parent_run_uid','revision_of','sealed_digest','execution_status','pipeline_version','analysed_at','retired_at','retirement_reason','name')
        history_fields=('scope_key','selection_family','latest_eligible','completed_at','started_at','workbench_retired','replacement_run')
        data['runs']=[{**{k:r[k] for k in fields if k in r},'history_record':{
            **{k:v for k,v in (r.get('history_record') or {}).items() if k in history_fields},
            'provenance':{k:v for k,v in ((r.get('history_record') or {}).get('provenance') or {}).items() if k in ('code_fingerprint','parameters')}}} for r in data['runs']]
        repo=_assembled('ImageRepository')(self.catalog);repo.load(project,data,None)
        selected=repo.selected_runs(project,'latest','image_forensics')
        options=repo.catalog_runs(project,'image_forensics',limit=100)['runs']
        with self.catalog.lock,self.catalog.db:
            self.catalog.db.execute("insert or replace into state values(?,?)",['image_headers:'+project,encode(data)])
            self.catalog.db.execute("insert or replace into state values(?,?)",['image_selection:'+project,encode(selected)])
            self.catalog.db.execute("insert or replace into state values(?,?)",['image_run_options:'+project,encode(options)])
            # A derived mirror kept for older readers of this database; nothing
            # here reads it any more (`selected` is the authority).
            self.catalog.db.execute('delete from image_latest where project=?',[project])
            self.catalog.db.executemany('insert into image_latest values(?,?)',[(project,r['run_uid']) for r in selected])
            self.catalog.bump(project,headers=True)

    def find(self,args):
        self.ready(args['project'])
        selection=args.get('run') or 'latest'
        rows=self.catalog.reader.execute('select run,item,record_key,retired from image_queue where project=? and item=?',[args['project'],args['item']]).fetchall()
        if selection=='latest' or not any(r[0]==selection for r in rows):
            ids={r['run_uid'] for r in self.selected(args)}
            rows=[r for r in rows if r[0] in ids]
        else:rows=[r for r in rows if r[0]==selection]
        rows=[r for r in rows if not args.get('owner') or args['owner']==r[0]]
        if len(rows)!=1:raise LookupError('Item is absent or ambiguous in the selected run')
        importing=self.catalog.reader.execute("select state from image_imports where project=? and run=?",[args['project'],rows[0][0]]).fetchone()
        if importing and importing[0]!='complete':raise LookupError('This run is still being imported; retry shortly.')
        selected_run=self.catalog.rows_for('runs','run_uid',[rows[0][0]])[0]
        if selected_run.get('retired_at') or selected_run.get('retirement_reason'):
            raise LookupError('Image results retired; awaiting a new analysis.')
        if rows[0][3]:raise LookupError('Superseded image details were retired; select the newer run.')
        return rows[0]

    def item(self,args,compact=False):
        run,item,key,_=self.find(args)
        from .image_equivalence import canonical
        target=canonical(self.catalog,args['project'],run,item)
        if target!=item:
            result=self.item({**args,'run':run,'item':target},compact=compact)
            result['requested_item_id']=item
            return result
        full=self.catalog.detail('component_items',key)
        if full is None:raise LookupError('Full evidence is unavailable locally; see the import report. This is not an empty finding.')
        raw=self.catalog.record('component_items',key)
        # The detail path reads only this run and this item's owner and judgments.
        # It does not even load project headers.
        repo=host.require('Repository')(self.catalog)
        runs=self.catalog.rows_for('runs','run_uid',[run])
        repo.runs={r['id']:r for r in runs}
        repo.papers={p['id']:p for p in self.catalog.rows_for('papers','id',[raw['owner_paper_id']])}
        repo.derived={d['item_id']:d for d in self.catalog.rows_for('component_item_derived','item_id',[raw['id']])}
        repo.publication={(p['paper_id'],p['item_uid']):p for p in self.catalog.rows_for('image_publication','paper_id',[raw['owner_paper_id']])}
        repo.decisions={}
        result=repo.item_view(raw,args.get('run') or 'latest',full['record'])
        reviews=self.catalog.events(args['project'],run,item)
        result.update(reviews=reviews,decision=reviews['decision'],review_conflict=reviews['conflict'])
        if reviews['decision'] and reviews['decision']['decision'].startswith('false_positive'):result['publication_status']='cleared'
        result['record_revision']=str(self.catalog.revision(args['project']))
        _roots=[r['path'] for r in self.catalog.roots(args['project'])]
        result['paper'],*_=with_citations([result.get('paper')],_roots)
        result['papers']=with_citations(result.get('papers') or [],_roots)
        result['paper_findings']=self.paper_findings(args['project'],run,result.get('id') or item,(result.get('paper') or {}).get('dir'))
        # The review signal's score with its reasons and model sha, as stored
        # by `image_import --review-signal`. A ranking, never a judgment.
        if self.catalog.has_signal_columns():
            stored=self.catalog.reader.execute('select band,p,body from image_signal where project=? and run=? and item=?',[args['project'],run,item]).fetchone()
            result['signal']=signal_view(*stored) if stored else signal_view(None,None)
        # A loose supplement file has no PDF page: name it, and show what the
        # figure's labels say about it (read from files, never computed here).
        from .supplement_source import annotate as _supplement_source
        _supplement_source(result,_roots)
        if compact:
            keep=('id','run_id','record_revision','kind','detector_kind','paper','paper_findings','signal','papers','panels','targets','measurements','decision','review_conflict','reviews','publication_status','screening_status','scientific_disposition','eligibility_detail','video','video_revision','exhibit','cross_context','model_triage','raw_label_check')
            result={k:result[k] for k in keep if k in result}
            panel_keep=('uid','image','paper_dir','figure_label','placements','document','subfigure','crop_box','parent_image','evidence_source','source_role','source_file')
            result['panels']=[{k:v for k,v in p.items() if k in panel_keep} for p in result['panels']]
            geometry=('affine','inlier_box_a','inlier_box_b','regions','flip','rotation_deg','scale')
            result['measurements']={k:v for k,v in result['measurements'].items() if k in geometry}
        return result

    def paper_findings(self,project,run,item,paper_dir):
        """This finding's place among its paper's findings in the same run:
        {'index': k, 'total': N}, ordered by the number in the id (IMGDUP-2
        before IMGDUP-10). Retired items are not counted, nor automatically
        cleared ones (judgment 'automatic_clearance'; Dan, 2026-12-04: the
        "(k/N)" link should list only findings left to look at). None when the
        paper is unknown or the item is not counted (the bar then shows no count)."""
        if not paper_dir:return None
        ids=[r[0] for r in self.catalog.reader.execute(
            "select item from image_queue where project=? and run=? and owner=? and not retired"
            " and coalesce(judgment,'')!='automatic_clearance'",[project,run,paper_dir])]
        if item not in ids:return None
        ids.sort(key=lambda s:[(0,int(t),'') if t.isdigit() else (1,0,t) for t in re.split(r'(\d+)',s)])
        return {'index':ids.index(item)+1,'total':len(ids)}

    def project_item(self,project,raw,full=None):
        """Import/write path only; normalize queue fields once."""
        repo=host.require('Repository')(self.catalog)
        repo.runs={r['id']:r for r in self.catalog.rows_for('runs','id',[raw['run_id']])}
        repo.papers={p['id']:p for p in self.catalog.rows_for('papers','id',[raw['owner_paper_id']])}
        run=repo.runs[raw['run_id']]['run_uid']
        repo.derived={d['item_id']:d for d in self.catalog.rows_for('component_item_derived','item_id',[raw['id']])}
        repo.publication={(p['paper_id'],p['item_uid']):p for p in self.catalog.rows_for('image_publication','paper_id',[raw['owner_paper_id']])}
        repo.decisions={}
        item=repo.item_view(raw,'latest',full and full['record'],deep=False)
        base_status=item['publication_status']
        historical_base=repo.item_view(raw,run,full and full['record'],deep=False)['publication_status']
        reviews=self.catalog.events(project,run,raw['item_uid'])
        item.update(reviews=reviews,decision=reviews['decision'])
        if reviews['decision'] and reviews['decision']['decision'].startswith('false_positive'):item['publication_status']='cleared'
        dirs=[item['paper'].get('dir','')]+[p.get('dir','') for p in item.get('papers',[])]+[p.get('paper_dir','') for p in item.get('panels',[])]
        search='\n'.join(sorted({s.lower() for d in dirs for s in _folder_search_forms(d)}))
        region=region_coverage(item) or {}
        summary={k:v for k,v in item.items() if k in ('id','run_id','kind','detector_kind','paper','papers','panels','rank','sentence','screening','adjudication','cleared','video','video_revision','figure_labels','image_type','panel_types','region_coverage','publication_status','screening_status','scientific_disposition','eligibility_detail','coverage_status')}
        support=(item.get('measurements') or {}).get('text_support') or {}
        summary['text_label_context']=bool(support.get('demote') is True and item.get('detector_kind')=='chart_furniture')
        # Machine opinions (`model_triage`), as categories only: the queue row
        # says what the models called the pair, the item page shows the rest.
        opinions=model_opinion_categories(item)
        if opinions:summary['model_opinions']=opinions
        summary['panels']=[{k:v for k,v in p.items() if k in ('uid','paper_dir','image','figure_label')} for p in item['panels']]
        summary['paper']={k:v for k,v in item['paper'].items() if k in ('dir','doi','title','journal','year','pdf')}
        if summary.get('screening'):summary['screening']={k:v for k,v in summary['screening'].items() if k in ('validated','decision','confidence')}
        values=[project,run,item['id'],encode([raw['id']]),encode(summary),base_status,item['publication_status'],historical_base,'cleared' if reviews['decision'] and reviews['decision']['decision'].startswith('false_positive') else historical_base,float((item.get('rank') or {}).get('score') or 0),paper_column(item).lower(),item['paper'].get('dir',''),search,item.get('kind'),item.get('detector_kind'),judgment_decision(item),adjudicator_output(item),item.get('image_type') or 'untyped','yes' if item.get('video') else 'no','yes' if (item.get('rank') or {}).get('lookalike') else 'no',transformation_kind(item),item.get('coverage_status') or 'unknown',region.get('a'),region.get('b'),int(bool(reviews['decision'])),int(bool(item.get('retired') or repo.runs[raw['run_id']].get('retired_at') or repo.runs[raw['run_id']].get('retirement_reason') or (repo.runs[raw['run_id']].get('history_record') or {}).get('workbench_retired')))]
        values.append(int(summary['text_label_context']))
        values.append(figure_span(item))
        values.append(reviews['decision']['decision'] if reviews['decision'] else 'conflict' if reviews['conflict'] else None)
        heads=[item['paper']]+list(item.get('papers') or []);project_roots=[r['path'] for r in self.catalog.roots(project)]
        values.append(paper_year((repo.papers.get(raw.get('owner_paper_id')) or {}).get('year'),item['paper'].get('year'),_metadata_year(heads,project_roots),_selection_year(heads,project_roots)))
        from metascience_observatory_image_analysis.image_forensics.triage_rank import sort_value
        values.append(sort_value(item.get('rank') or {}))
        extra=''
        if self.catalog.has_model_opinion_column():
            extra=',model_opinion';values.append(model_opinion_value(item))
        if self.catalog.has_signal_columns():
            # The score this item was given (`image_signal`), kept across a
            # re-projection; an item never scored stays NULL = unscored.
            scored=self.catalog.db.execute('select band,p from image_signal where project=? and run=? and item=?',[project,run,item['id']]).fetchone()
            extra+=',signal_band,signal_p';values.extend(scored or (None,None))
        self.catalog.db.execute('insert or replace into image_queue (project,run,item,record_key,summary,base_status,publication_status,historical_base,historical_status,score,paper,owner,search,kind,detector_kind,judgment,adjudicator,image_type,has_video,lookalike,transformation,coverage,region_a,region_b,decided,retired,text_label_context,figure_span,decision,year,triage'+extra+') values('+','.join('?' for _ in values)+')',values)

    def save_review(self,args):
        with self.catalog.lock,self.catalog.db:
            saved=self._save_one(args)
            self.catalog.bump(args['project'])
        return saved

    #: Decisions per write transaction in a bulk save. One transaction (and
    #: one fsync) per item made a 5,000-item save outlast the bridge's 60 s.
    BULK_CHUNK=250

    def save_reviews(self,entries,progress=None):
        """Many decisions in bounded transactions, one revision bump each.

        A chunk commits or rolls back whole; `failed` names each refused row.
        `progress` (a dict) is updated after every chunk so a background job
        can report how many are durable while it runs."""
        saved=[];failed=[]
        for start in range(0,len(entries),self.BULK_CHUNK):
            chunk=entries[start:start+self.BULK_CHUNK];done=[];projects=set()
            with self.catalog.lock,self.catalog.db:
                for args in chunk:
                    # A savepoint per row: a refused row leaves no half-written event.
                    self.catalog.db.execute('savepoint review_row')
                    try:
                        done.append(self._save_one(args));projects.add(args['project'])
                        self.catalog.db.execute('release review_row')
                    except Exception as exc:  # noqa: BLE001 -- one bad row must not lose the rest
                        self.catalog.db.execute('rollback to review_row');self.catalog.db.execute('release review_row')
                        failed.append(dict(id=args.get('item'),run=args.get('run'),error=str(exc)))
                for project in projects:self.catalog.bump(project)
            saved.extend(done)
            if progress is not None:progress.update(processed=start+len(chunk),saved=len(saved),failed=len(failed))
        return saved,failed

    def _save_one(self,args):
        """Caller holds the writer transaction."""
        from ..review_io import ALL_DECISIONS
        if not args.get('run') or args['run']=='latest':raise ValueError('An exact owning run is required')
        run,item,_,_=self.find(args)
        reviewer=str(args.get('reviewer') or '').strip()
        if not reviewer:raise ValueError('Reviewer required')
        c=self.catalog
        # The writer connection sees this transaction's own earlier events.
        previous=c.events(args['project'],run,item,c.db)
        retry=c.db.execute('select body from image_events where event_id=?',[args.get('event_id')]).fetchone()
        old=json.loads(retry[0]) if retry else next((e for e in reversed(previous['history']) if e['reviewer']==reviewer),{})
        decision=args.get('decision',old.get('decision','unsure')) or 'unsure'
        if decision not in ALL_DECISIONS:raise ValueError('Valid decision required')
        extra={**(old.get('extra') or {}),**(args.get('extra') or {})}
        if not retry:
            extra.pop('resolution',None);extra.pop('carried_from',None)  # never inherited by a later event
        if args.get('carry_from') and not retry:
            # Re-proved here, at save time; the client's offer is not proof.
            prior=next((o for o in self.carried({**args,'run':run,'item':item})['offers'] if o['run']==args['carry_from']),None)
            if prior is None:raise ValueError('The earlier decision is not provably on the same evidence; decide this item directly')
            decision=prior['decision']
            extra['carried_from']=dict(run=prior['run'],event_id=prior['event_id'],reviewer=prior['reviewer'],
                                       proof='detector kind + panel uid, archived pixel sha256 and crop box')
        check=(args.get('extra') or {}).get('demotion_check')
        if check is not None and (not isinstance(check,dict) or check.get('verdict') not in ('right','wrong')):
            raise ValueError("demotion_check.verdict must be 'right' or 'wrong'")
        if not retry and args.get('resolve') in (True,'true'):
            # Settles what the resolver saw; both originals stay in the history.
            if not previous['conflict']:raise ValueError('This item has no conflicting reviews to resolve')
            extra['resolution']=dict(resolves=[e['event_id'] for e in previous['history']],
                                     decisions=sorted({e['decision'] for e in previous['history']}))
        event=dict(event_id=args.get('event_id') or 'rv_'+uuid.uuid4().hex,run_id=run,item=item,decision=decision,reviewer=reviewer,note=str(args.get('note',old.get('note')) or ''),at=args.get('at') or (old.get('at') if retry else None) or now(),extra=extra)
        saved=c.event(args['project'],event)
        self._requeue(args['project'],run,item)
        return saved

    def _requeue(self,project,run,item):
        """Refresh one queue row's decision columns from its events (writer txn)."""
        c=self.catalog
        reviews=c.events(project,run,item,c.db)
        decision=reviews['decision']['decision'] if reviews['decision'] else None
        cleared=bool(decision and decision.startswith('false_positive'))
        c.db.execute("update image_queue set decided=?, decision=?, publication_status=case when ? then 'cleared' else base_status end, historical_status=case when ? then 'cleared' else historical_base end where project=? and run=? and item=?",[int(decision is not None),decision or ('conflict' if reviews['conflict'] else None),cleared,cleared,project,run,item])

    def _full_record(self,project,run,item):
        row=self.catalog.reader.execute('select record_key from image_queue where project=? and run=? and item=?',[project,run,item]).fetchone()
        key=row[0] if row else None
        if key is None:
            runs=self.catalog.rows_for('runs','run_uid',[run])
            if len(runs)!=1:return None
            hit=self.catalog.reader.execute("select key from records where entity='component_items' and json_extract(body,'$.run_id')=? and json_extract(body,'$.item_uid')=?",[runs[0]['id'],item]).fetchone()
            key=hit[0] if hit else None
        full=self.catalog.detail('component_items',key) if key else None
        return (full or {}).get('record')

    def evidence_proof(self,project,run,item):
        """What makes two runs' items the SAME evidence, or None if unprovable.

        The detector kind and, per panel, its uid, the sha256 of the archived
        panel pixels and its crop box. An item id alone is not proof: ids are
        per-run indices. The item's `evidence_key` also hashes measurements,
        which move with any detector change (10 of 374 stranded decisions
        matched on it on a snapshot, 2026-10-01, against 148 on this)."""
        record=self._full_record(project,run,item)
        if not record or not record.get('panels'):return None
        panels=[]
        for panel in record['panels']:
            ref=str(panel.get('image') or '').split('/')
            if len(ref)!=3 or ref[0]!='__runs':return None
            try:sha=self.catalog.artifact_record(project,ref[1],ref[2])['content_sha256']
            except (ValueError,FileNotFoundError,KeyError):return None
            panels.append([panel.get('uid'),sha,panel.get('crop_box')])
        return dict(detector_kind=record.get('detector_kind'),kind=record.get('kind'),panels=sorted(panels,key=encode))

    def carried(self,args):
        """Decisions on an earlier run of this item whose evidence is PROVABLY
        the same, offered for one-click confirmation; never applied silently."""
        run,item,_,_=self.find(args)
        current=self.catalog.events(args['project'],run,item)
        if current['decision'] or current['conflict']:return dict(offers=[],not_provable=[])
        others=[r for (r,) in self.catalog.reader.execute('select distinct run from image_events where project=? and item=? and run!=?',[args['project'],item,run])]
        if not others:return dict(offers=[],not_provable=[])
        proof=self.evidence_proof(args['project'],run,item)
        offers=[];unproven=[]
        for other in others:
            reviews=self.catalog.events(args['project'],other,item)
            if not reviews['decision']:continue
            same=proof is not None and self.evidence_proof(args['project'],other,item)==proof
            row=dict(run=other,decision=reviews['decision']['decision'],reviewer=reviews['decision']['reviewer'],
                     at=reviews['decision'].get('at'),event_id=reviews['decision']['event_id'])
            (offers if same else unproven).append(row)
        return dict(offers=sorted(offers,key=lambda r:str(r.get('at') or ''),reverse=True),not_provable=unproven)

    #: A 'missing' row is checked again after this long (a root may appear).
    RECHECK_MISSING_SECONDS=900

    def refresh_availability(self,budget=5000,stop=None):
        """Check whether queue rows' archived panel pixels resolve here.

        The same lookup the media route makes, without hashing: a verified
        `files` row whose file is still the recorded size, or the object in a
        registered root's `.analysis_runs/objects`. Unchecked rows first, then
        'missing' ones older than RECHECK_MISSING_SECONDS. Returns the number
        of rows whose state changed; a changed project's revision moves."""
        from datetime import datetime, timedelta, timezone
        c=self.catalog
        stale=(datetime.now(timezone.utc)-timedelta(seconds=self.RECHECK_MISSING_SECONDS)).isoformat()
        rows=c.reader.execute("select project,run,item,summary,evidence from image_queue where evidence='unknown' and evidence_checked is null limit ?",[budget]).fetchall()
        if len(rows)<budget:
            rows+=c.reader.execute("select project,run,item,summary,evidence from image_queue where evidence='missing' and (evidence_checked is null or evidence_checked<?) limit ?",[stale,budget-len(rows)]).fetchall()
        if not rows:return 0
        shas={};roots={};known={}
        def sha_of(project,run,aid):
            if (run,aid) not in shas:
                try:shas[(run,aid)]=c.artifact_record(project,run,aid)['content_sha256']
                except (ValueError,FileNotFoundError,KeyError):shas[(run,aid)]=None
            return shas[(run,aid)]
        def present(project,sha):
            if (project,sha) in known:return known[(project,sha)]
            hit=False
            for path,size in c.reader.execute('select path,size from files where sha=?',[sha]):
                try:hit=Path(path).stat().st_size==size
                except OSError:hit=False
                if hit:break
            if not hit:
                if project not in roots:roots[project]=[Path(r['path'])/'.analysis_runs/objects' for r in c.roots(project) if r['available']]
                hit=any((base/sha[:2]/sha).is_file() for base in roots[project])
            known[(project,sha)]=hit
            return hit
        updates=[];now_=now()
        for project,run,item,summary,old in rows:
            if stop is not None and stop.is_set():break
            refs=[str(p.get('image') or '') for p in (json.loads(summary).get('panels') or [])]
            state='unknown'
            if refs and all(r.startswith('__runs/') and len(r.split('/'))==3 for r in refs):
                state='available'
                for ref in refs:
                    _,rid,aid=ref.split('/')
                    sha=sha_of(project,rid,aid)
                    if not sha or not present(project,sha):state='missing';break
            elif not refs:state='missing'
            updates.append((state,now_,project,run,item,old))
        changed={u[2] for u in updates if u[0]!=u[5]}
        with c.lock,c.db:
            # Rows a non-__runs reference leaves 'unknown' are stamped too, so
            # they are not re-read on every pass.
            c.db.executemany('update image_queue set evidence=?,evidence_checked=? where project=? and run=? and item=?',[u[:5] for u in updates])
            for project in changed:c.bump(project)
        return sum(u[0]!=u[5] for u in updates)

    #: What a reviewer says a missed duplication looks like.
    MANIPULATIONS=('whole_panel_reuse','partial_overlap','rotation_flip','splice','clone','other')

    def record_missed(self,args):
        """A duplication the detector did NOT flag, as an immutable event.

        Two regions, each a box drawn on a page of a paper's document (PDF
        points, top-left origin, the pane's own coordinates), optionally the
        panel under it, a manipulation type and a note. A repeat of the same
        event id returns the stored event; a different body under that id is
        refused. Nothing here changes a queue row or a detector result: these
        are recall labels, exported by `image-reviews-export --missed-out`.
        """
        reviewer=str(args.get('reviewer') or '').strip()
        if not reviewer:raise ValueError('Reviewer required')
        manipulation=args.get('manipulation')
        if manipulation not in self.MANIPULATIONS:raise ValueError(f'manipulation must be one of {", ".join(self.MANIPULATIONS)}')
        regions=args.get('regions')
        if isinstance(regions,str):regions=json.loads(regions)
        if not isinstance(regions,list) or len(regions)!=2:raise ValueError('Exactly two regions (A and B) are required')
        clean=[]
        for side,r in zip('AB',regions):
            try:
                bbox=[float(v) for v in r['bbox_pt']];page=int(r['page'])
            except (KeyError,TypeError,ValueError):raise ValueError(f'Region {side} needs a page and a bbox_pt of four numbers') from None
            if len(bbox)!=4 or not (bbox[0]<bbox[2] and bbox[1]<bbox[3]) or page<1:raise ValueError(f'Region {side} is not a box on a page')
            paper=str(r.get('paper_dir') or '').strip();document=str(r.get('document') or '').strip()
            if not paper or not document:raise ValueError(f'Region {side} must name its paper and document')
            clean.append(dict(side=side,paper_dir=paper,document=document,page=page,bbox_pt=[round(v,2) for v in bbox],
                              panel_uid=r.get('panel_uid') or None,figure=r.get('figure') or None))
        context={k:args.get(k) for k in ('run','item') if args.get(k)}
        event=dict(event_id=args.get('event_id') or 'mx_'+uuid.uuid4().hex,project=args['project'],paper=clean[0]['paper_dir'],
                   reviewer=reviewer,at=args.get('at') or now(),manipulation=manipulation,note=str(args.get('note') or ''),
                   regions=clean,context=context,kind='missed_duplication')
        c=self.catalog
        with c.lock,c.db:
            old=c.db.execute('select body from image_missed where event_id=?',[event['event_id']]).fetchone()
            if old:
                stored=json.loads(old[0])
                if {k:v for k,v in stored.items() if k!='at'}!={k:v for k,v in event.items() if k!='at'}:raise ValueError('Missed-duplication event identity conflict')
                return stored
            c.db.execute('insert into image_missed values(?,?,?,?,?)',[event['event_id'],event['project'],event['paper'],event['at'],encode(event)])
        return event

    def missed(self,args):
        """Recorded missed duplications for a project, or one paper of it."""
        sql='select body from image_missed where project=?'+(' and paper=?' if args.get('paper') else '')+' order by at,event_id'
        return dict(missed=[json.loads(r[0]) for r in self.catalog.reader.execute(sql,[args['project'],*([args['paper']] if args.get('paper') else [])])])

    #: The stored categories of a row; a row projected before the column
    #: existed (NULL) has no recorded opinion.
    MODEL_OPINION=f"coalesce(model_opinion,',{MODEL_OPINION_NONE},')"

    def model_opinion_counts(self,args):
        """Items per model-opinion category GIVEN the other filters, like every
        other facet. An item with two categories counts under both."""
        # A store without the column has no opinions to count, and is not
        # charged a query for saying so: no counts, which the queue shows as
        # unknown rather than as zero.
        if not self.catalog.has_model_opinion_column():return {}
        where,values,_=self.query(args,'model_opinions')
        db=self.catalog.reader
        out={}
        for stored,n in db.execute(f'select {self.MODEL_OPINION},count(*) from image_queue indexed by image_queue_filter where {where} group by 1',values):
            for category in stored.strip(',').split(','):
                if category:out[category]=out.get(category,0)+n
        return dict(sorted(out.items()))

    def filters(self,args):
        clauses={};params={}
        def add(name,sql,*values):clauses[name]=sql;params[name]=list(values)
        status={'unexplained':'published','cleared':'cleared','unscreened':'unscreened'}.get(args.get('verdict') or 'unexplained')
        if status:add('verdict','publication_status=?',status)
        elif args.get('verdict')=='standing':add('verdict',"publication_status!='cleared'")
        if args.get('text_context','exclude')=='exclude':
            add('text_context',"(text_label_context=0 or publication_status='published' or (decided=1 and publication_status!='cleared'))")
        elif args.get('text_context')=='only':
            add('text_context','text_label_context=1')
        judgments=args.get('judgments')
        if isinstance(judgments,str):judgments=json.loads(judgments)
        if judgments is not None:add('judgments','judgment in (select value from json_each(?))',encode(judgments))
        opinions=model_opinion_filter(args)
        if opinions is not None:
            # ANY of the chosen categories. Without the column (a store its
            # operator has not migrated) every row is "not screened".
            if self.catalog.has_model_opinion_column():
                add('model_opinions',f"exists (select 1 from json_each(?) where instr({self.MODEL_OPINION},','||value||',')>0)",encode(opinions))
            else:
                add('model_opinions','exists (select 1 from json_each(?) where value=?)',encode(opinions),MODEL_OPINION_NONE)
        if args.get('undecided') in (True,'true'):add('undecided','decided=0')
        band=args.get('band')
        if band and band!='all':
            from metascience_observatory_image_analysis.image_forensics.review_signal import BANDS
            if band not in BANDS:add('band','0')
            elif self.catalog.has_signal_columns():add('band',f'{SIGNAL_BAND}=?',BANDS[band])
            else:add('band','1' if band=='unscored' else '0')   # nothing scored yet
        for name,column in [('adjudicator','adjudicator'),('image_type','image_type'),('lookalike','lookalike'),('transformation','transformation'),('coverage','coverage'),('figure_span','figure_span'),('evidence','evidence')]:
            if name=='transformation' and args.get(name)=='any_suspicious':add(name,'transformation in ('+','.join('?'*len(SUSPICIOUS_TRANSFORMATIONS))+')',*SUSPICIOUS_TRANSFORMATIONS)
            elif args.get(name) and args[name]!='all':add(name,f'{column}=?',args[name])
        if args.get('kind') and args['kind']!='all':add('kind','(kind=? or detector_kind=?)',args['kind'],args['kind'])
        threshold=max_region_percent(args.get('region_max_percent'))/100
        region="case when region_a is null then 'unknown' when region_a<=? and region_b<=? then 'partial_both' when region_a<=? or region_b<=? then 'partial_one' else 'large_both' end"
        if args.get('match_region') in REGION_MODES:add('match_region',f'({region})=?',threshold,threshold,threshold,threshold,args['match_region'])
        if str(args.get('q') or '').strip():add('q','instr(search,?)>0',str(args['q']).strip().lower())
        return clauses,params,region,[threshold]*4

    #: Spot-check sample size per demotion kind, unless the request says.
    SPOT_PER_KIND=25

    def spot_sample(self,args):
        """A seeded, stratified sample of AUTOMATIC context demotions.

        Rows the detector itself cleared (`base_status='cleared'`: e.g.
        same_field_independent_capture, chart_furniture, channel_overlay_reshow,
        chart_template) are never shown as candidates, and on masliah_subset
        ~34k of them had no human decision while a real PubPeer positive was
        once among them. Per kind, the rows are ordered by sha256(seed, run,
        item) and the first `spot_n` taken: the same seed gives the same
        sample, independent of decisions, sort or paging."""
        import hashlib
        seed=str(args.get('spot_check'));n=max(1,min(500,int(args.get('spot_n') or self.SPOT_PER_KIND)))
        selected=self.selected(args)
        key=('spot',args['project'],self.catalog.header_revision(args['project']),args.get('run') or 'latest',seed,n)
        with self.cache_lock:cached=self.cache.get(key)
        if cached is not None:return cached
        from .image_equivalence import QUEUE_UNIQUE
        rows=self.catalog.reader.execute("select run,item,detector_kind from image_queue where project=? and run in (select value from json_each(?)) and retired=0 and base_status='cleared' and "+QUEUE_UNIQUE,
                                         [args['project'],encode([r['run_uid'] for r in selected])]).fetchall()
        strata={}
        for run,item,kind in rows:strata.setdefault(kind or 'unknown',[]).append((run,item))
        def rank(t):return hashlib.sha256(f'{seed}\x1f{t[0]}\x1f{t[1]}'.encode()).hexdigest()
        sample={kind:sorted(members,key=rank)[:n] for kind,members in strata.items()}
        result=dict(seed=seed,per_kind=n,keys=[f'{r}\x1f{i}' for members in sample.values() for r,i in members],
                    strata={kind:dict(population=len(strata[kind]),sampled=len(sample[kind])) for kind in sorted(strata)})
        with self.cache_lock:
            self.cache[key]=result
            while len(self.cache)>64:self.cache.pop(next(iter(self.cache)))
        return result

    def query(self,args,exclude=None):
        selected=self.selected(args)
        if args.get('spot_check'):
            # The sample IS the selection: the queue's other filters (verdict,
            # text context, judgments) would hide exactly the cleared rows.
            from .image_equivalence import QUEUE_UNIQUE
            sample=self.spot_sample(args)
            where="project=? and run in (select value from json_each(?)) and retired=0 and (run||char(31)||item) in (select value from json_each(?)) and "+QUEUE_UNIQUE
            return where,[args['project'],encode([r['run_uid'] for r in selected]),encode(sample['keys'])],selected
        clauses,params,_,_=self.filters(args)
        where="project=? and run in (select value from json_each(?)) and retired=0 and not exists (select 1 from image_imports i where i.project=image_queue.project and i.run=image_queue.run and i.state!='complete')"
        from .image_equivalence import QUEUE_UNIQUE
        where += ' and ' + QUEUE_UNIQUE
        values=[args['project'],encode([r['run_uid'] for r in selected])]
        for k,v in clauses.items():
            if k!=exclude:where+=' and '+(v.replace('publication_status','historical_status') if args.get('run','latest')!='latest' else v);values.extend(params[k])
        return where,values,selected

    # Decision sort, ascending: true issue, unsure, conflicting reviews, the
    # generic false positive, then each reason-specific one by name.
    # Undecided rows stay last in both directions.
    DECISION_RANK="case decision when 'true_issue' then 0 when 'unsure' then 1 when 'conflict' then 2 when 'false_positive' then 3 else 4 end"

    @classmethod
    def order_keys(cls,args):
        """The queue order as (expression, direction) keys, NULL-free so a
        keyset comparison (`navigation`) means the same order as ORDER BY."""
        sort=args.get('sort') or 'triage'
        if sort=='signal' and not args.get('_signal_columns'):sort='triage'   # store not migrated
        if sort not in ('triage','score','paper','decision','year','signal'):sort='triage'
        first='asc' if sort in ('paper','decision','triage','signal') else 'desc'
        direction=str(args.get('direction') or first).lower()
        direction=direction if direction in ('asc','desc') else first
        tail=[('score','desc'),('item','asc'),('run','asc')]
        if sort=='decision':
            # Undecided rows stay last in both directions.
            return [('(decision is null)','asc'),(cls.DECISION_RANK,direction),("coalesce(decision,'')",direction),*tail]
        if sort=='year':
            # Unknown years stay last in both directions.
            return [('(year is null)','asc'),('coalesce(year,0)',direction),('paper','asc'),*tail]
        if sort=='paper':return [('paper',direction),*tail]
        if sort=='triage':
            # NULL only for a row written by an older process; it sorts as
            # the lowest priority rather than first.
            return [(TRIAGE,direction),('item','asc'),('run','asc')]
        if sort=='signal':
            # Band (P1 first; unscored between P2 and P3), then the model's
            # P within a band, then the shared triage rule.
            other='desc' if direction=='asc' else 'asc'
            return [(SIGNAL_BAND,direction),(SIGNAL_P,other),(TRIAGE,direction),('item','asc'),('run','asc')]
        return [('score',direction),('item','asc'),('run','asc')]

    @classmethod
    def ordering(cls,args):
        return ', '.join(f'{e} {d}' for e,d in cls.order_keys(args))

    @staticmethod
    def keyset(keys,after=True):
        """SQL for "rows strictly after (or before) the row whose keys are ?".

        Leads with a redundant bound on the first key (`score<=?` ...) so the
        planner seeks into the (project, score desc, item, run) index rather
        than walking it from one end; bind with `keyset_values`."""
        terms=[]
        for i,(expr,direction) in enumerate(keys):
            op='>' if (direction=='asc')==after else '<'
            terms.append('('+' and '.join([f'{e}=?' for e,_ in keys[:i]]+[f'{expr}{op}?'])+')')
        bound='>=' if (keys[0][1]=='asc')==after else '<='
        return f'({keys[0][0]}{bound}? and ('+' or '.join(terms)+'))'

    @staticmethod
    def keyset_values(values):
        out=[values[0]]
        for i in range(len(values)):out.extend([*values[:i],values[i]])
        return out

    @staticmethod
    def status_column(args):
        return "historical_status" if args.get("run", "latest")!="latest" else "publication_status"

    def page(self,args):
        args={**args,'_signal_columns':self.catalog.has_signal_columns()}
        where,values,selected=self.query(args);db=self.catalog.reader
        total=db.execute('select count(*) from image_queue indexed by image_queue_filter where '+where,values).fetchone()[0]
        limit=max(1,min(100,int(args.get('limit') or 50)));offset=max(0,int(args.get('offset') or 0))
        order=self.ordering(args)
        if args.get('focus'):
            row=db.execute(f'select n from (select item,row_number() over(order by {order})-1 n from image_queue where {where}) where item=? limit 1',[*values,args['focus']]).fetchone()
            offset=max(0,row[0]-20) if row else 0
        scored=args['_signal_columns']
        rows=db.execute(f'select summary,run,item,{self.status_column(args)},year,figure_span,evidence'+(',signal_band,signal_p' if scored else ',null,null')+
                        f' from image_queue where {where} order by {order} limit ? offset ?',[*values,limit,offset]).fetchall()
        result=[]
        reviews_by=self.catalog.events_many(args['project'],[(run,item) for _,run,item,*_ in rows])
        for body,run,item,status,year,span,evidence,band,p in rows:
            obj=json.loads(body);reviews=reviews_by[(run,item)]
            obj.update(publication_status=status,reviews=reviews,decision=reviews['decision'],year=year,figure_span=span,evidence=evidence,
                       signal=signal_view(band,p) if scored else None);result.append(obj)
        return result,dict(offset=offset,limit=limit,total=total,next_offset=offset+limit if offset+limit<total else None),selected

    #: Undecided items after the current one returned for prefetching.
    UPCOMING=5

    def navigation(self,args):
        """Neighbours of one item under the queue's filter and order.

        Keyset queries from the item's own sort keys: the old version ran two
        window functions over the whole filtered set plus a count, 0.2 s per
        keypress on a 67,511-item queue (snapshot, 2026-10-01). `upcoming`
        lists the next undecided items so the client can prefetch them."""
        args={**args,'_signal_columns':self.catalog.has_signal_columns()}
        self.ready(args['project']);where,values,_=self.query(args);keys=self.order_keys(args)
        db=self.catalog.reader
        total=self.filtered_total(args,where,values)
        exprs=', '.join(e for e,_ in keys)
        # The item's own row by its key, never by walking the rank index.
        current=db.execute(f'select {exprs} from image_queue indexed by image_queue_item where {where} and item=?'+(' and run=?' if args.get('owner') else '')+' limit 1',
                           [*values,args['item'],*([args['owner']] if args.get('owner') else [])]).fetchone()
        if not current:return dict(prev=None,next=None,next_undecided=None,upcoming=[],position=None,total=total)
        after,before=self.keyset(keys,True),self.keyset(keys,False)
        kv=self.keyset_values(list(current))
        order=self.ordering(args)
        reverse=', '.join(f"{e} {'desc' if d=='asc' else 'asc'}" for e,d in keys)
        def ref(row):return dict(id=row[0],run_id=row[1]) if row else None
        nxt=db.execute(f'select item,run from image_queue where {where} and {after} order by {order} limit 1',[*values,*kv]).fetchone()
        prev=db.execute(f'select item,run from image_queue where {where} and {before} order by {reverse} limit 1',[*values,*kv]).fetchone()
        upcoming=db.execute(f'select item,run from image_queue where {where} and decided=0 and {after} order by {order} limit ?',[*values,*kv,self.UPCOMING]).fetchall()
        position=db.execute(f'select count(*) from image_queue where {where} and {before}',[*values,*kv]).fetchone()[0]+1
        return dict(prev=ref(prev),next=ref(nxt),next_undecided=ref(upcoming[0] if upcoming else None),
                    upcoming=[ref(r) for r in upcoming],position=position,total=total)

    def filtered_total(self,args,where,values):
        """Rows matching the filter, cached until the project's revision moves."""
        key=encode(['total',args['project'],self.catalog.revision(args['project']),{k:v for k,v in args.items() if k not in ('item','owner','offset','limit','focus','sort','direction')}])
        with self.cache_lock:cached=self.cache.get(key)
        if cached is not None:return cached
        total=self.catalog.reader.execute('select count(*) from image_queue indexed by image_queue_filter where '+where,values).fetchone()[0]
        with self.cache_lock:
            self.cache[key]=total
            while len(self.cache)>64:self.cache.pop(next(iter(self.cache)))
        return total

    def run_options(self,project):
        """The run selector's options; they change only with the headers."""
        options=self.catalog.state('image_run_options:'+project)
        if options is None:
            self.repo.refresh(project)
            options=self.repo.catalog_runs(project,'image_forensics',limit=100)['runs']
        return options

    def feed(self,args):
        """One queue page. `facets='none'` returns the rows alone.

        Facet counts (seven queries, 59-431 ms) are keyed on the revision every
        decision bumps, and each 50-row page repeated ~31 KB of run options and
        sync status. The queue now asks for rows with facets='none', and for
        `feed_facets` and `image_run_options` separately (debounced and once),
        so a reviewer's decision never waits on the counts."""
        self.ready(args['project']);items,pagination,selected=self.page(args)
        revision=self.catalog.revision(args['project'])
        if args.get('facets')=='none':
            empty=None
            if not pagination['total']:
                notes=self.notes(selected)
                scope={k:v for k,v in args.items() if k in ('project','run')};scope['verdict']='all'
                where,values,_=self.query(scope)
                n=self.filtered_total(scope,where,values)
                empty=' '.join(notes) or (f"{n} saved results exist in this run selection, but none match the current filters. Adjust the filters." if n else 'No saved candidates in this selection. Inspect recorded run status.')
            return dict(project=args['project'],items=items,pagination=pagination,selection=args.get('run') or 'latest',revision=str(revision),empty_reason=empty,built_at=now(),seconds=0)
        meta=dict(self.facets(args,selected,revision),runs=self.run_options(args['project']))
        empty=None if pagination['total'] else (' '.join(meta['notes']) or (f"{meta['counts']['items']} saved results exist in this run selection, but none match the current filters. Adjust the filters." if meta['counts']['items'] else 'No saved candidates in this selection. Inspect recorded run status.'))
        return dict(meta,project=args['project'],items=items,pagination=pagination,selection=args.get('run') or 'latest',revision=str(revision),empty_reason=empty,built_at=now(),seconds=0,sync=self.catalog.status())

    def feed_facets(self,args):
        self.ready(args['project'])
        revision=self.catalog.revision(args['project'])
        out=dict(self.facets(args,self.selected(args),revision),project=args['project'],revision=str(revision),sync=self.catalog.status())
        if args.get('spot_check'):out['spot_check']=self.spot_progress(args)
        return out

    def spot_progress(self,args):
        """Per demotion kind: population, sample size, and how many sampled rows
        reviewers have called right or wrong (`extra.demotion_check`)."""
        sample=self.spot_sample(args);keys=sample['keys']
        kinds={}
        for chunk in range(0,len(keys),400):
            part=keys[chunk:chunk+400]
            for kind,body in self.catalog.reader.execute("select q.detector_kind,e.body from image_events e join image_queue q on q.project=e.project and q.run=e.run and q.item=e.item "
                                                         "where e.project=? and (e.run||char(31)||e.item) in (select value from json_each(?)) order by e.at,e.event_id",[args['project'],encode(part)]):
                event=json.loads(body);check=(event.get('extra') or {}).get('demotion_check') or {}
                if check.get('verdict') in ('right','wrong'):kinds.setdefault(kind,{})[(event['run_id'],event['item'],event['reviewer'])]=check['verdict']
        strata={kind:dict(row,right=sum(v=='right' for v in kinds.get(kind,{}).values()),wrong=sum(v=='wrong' for v in kinds.get(kind,{}).values()))
                for kind,row in sample['strata'].items()}
        return dict(seed=sample['seed'],per_kind=sample['per_kind'],strata=strata)

    @staticmethod
    def notes(selected):
        retired=any(r.get('retired_at') or r.get('retirement_reason') for r in selected)
        return ['Retired image results; awaiting a new analysis.'] if retired else (['No image analysis has been run for this project yet -- this is NOT a clean result. Results appear here as each paper finishes.'] if not selected else [])

    def facets(self,args,selected,revision):
        cache_key=encode(['facets',args['project'],revision,{k:v for k,v in args.items() if k not in ('offset','limit','focus','facets','sort','direction')}])
        with self.cache_lock:meta=self.cache.get(cache_key)
        if meta is None:
            db=self.catalog.reader
            def counts(column,exclude,extra='',extra_values=()):
                where,values,_=self.query(args,exclude)
                return {str(k):n for k,n in db.execute(f'select {column},count(*) from image_queue indexed by image_queue_filter where {where} {extra} group by 1',[*extra_values,*values]) if k is not None}
            def options(d):return [dict(value=k,count=v) for k,v in sorted(d.items())]
            kinds=counts('detector_kind','kind');types=counts('image_type','image_type');outputs=counts('adjudicator','adjudicator')
            _,_,region,rv=self.filters(args)
            regions=counts(region,'match_region',extra_values=rv)
            scope={k:v for k,v in args.items() if k in ('project','run')};scope['verdict']='all'
            where,values,_=self.query(scope)
            total,published,unscreened,decided,within,cross,papers=db.execute(f"select count(*),sum({self.status_column(args)}='published'),sum({self.status_column(args)}='unscreened'),sum(decided),sum(kind='within'),sum(kind='cross'),count(distinct owner) from image_queue indexed by image_queue_filter where {where}",values).fetchone()
            kind_counts=counts('kind','kind')
            newest=max(selected,key=lambda r:(run_time(r),r['id']),default={})
            stamps={encode((r.get('history_record') or {}).get('provenance')) for r in selected if ((r.get('history_record') or {}).get('provenance') or {}).get('parameters')}
            meta=dict(counts=dict(items=total,unexplained=published or 0,unscreened=unscreened or 0,decided=decided or 0,within=within or 0,cross=cross or 0,papers=papers),kinds=options(kinds),image_types=options(types),adjudicator_outputs=options(outputs),judgment_counts=counts('judgment','judgments'),model_opinion_counts=self.model_opinion_counts(args),lookalike_counts=options(counts('lookalike','lookalike')),figure_span_counts=options(counts('figure_span','figure_span')),evidence_counts=options(counts('evidence','evidence')),match_region_counts=[dict(value=k,count=regions.get(k,0)) for k in REGION_MODES],facet_totals=dict(kind=sum(kind_counts.values()),kind_cross=kind_counts.get('cross',0)),coverage=dict(runs=len(selected),states=dict(Counter(r.get('execution_status') or r.get('status') or 'unknown' for r in selected))),notes=self.notes(selected),latest_info=dict(newest_run_at=run_time(newest),configurations_in_view=len(stamps),papers_in_view=len({r.get('paper_id') for r in selected}),newest_run=dict(run_uid=newest.get('run_uid'),execution_uid=newest.get('execution_uid')),configuration=((newest.get('history_record') or {}).get('provenance') or {}).get('parameters') or {}))
            # Items per priority band GIVEN the other filters. Absent (not
            # zero) on a store nobody has scored: the queue shows "…".
            if self.catalog.has_signal_columns():
                bands=counts(SIGNAL_BAND,'band')
                meta['signal_band_counts']={name:bands.get(str(n),0) for n,name in SIGNAL_BAND_NAMES.items()}
            with self.cache_lock:
                self.cache[cache_key]=meta
                while len(self.cache)>64:self.cache.pop(next(iter(self.cache)))
        return meta


def _assemble(catalog, repository):
    """Build the concrete classes from the host's bases (`host.bind`). Their
    resolution order is what the host used to declare: the image methods
    first, then the host's."""
    global ImageCatalog, ImageRepository
    if 'ImageCatalog' in globals():
        return
    ImageCatalog = type('ImageCatalog', (ImageCatalogMixin, catalog),
                        {'__module__': __name__, '__qualname__': 'ImageCatalog', '__doc__': ImageCatalogMixin.__doc__})
    ImageRepository = type('ImageRepository', (ImageRepositoryMixin, repository),
                           {'__module__': __name__, '__qualname__': 'ImageRepository', '__doc__': ImageRepositoryMixin.__doc__})


def _assembled(name):
    value = globals().get(name)
    if value is None:
        raise host.unbound(name)
    return value


def __getattr__(name):
    if name in ('ImageCatalog', 'ImageRepository'):
        raise host.unbound(name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

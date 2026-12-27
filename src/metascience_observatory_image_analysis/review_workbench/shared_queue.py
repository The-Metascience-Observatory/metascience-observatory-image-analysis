"""The shared-storage image queue: items and feed over the host's projection.

`METASCIENCE_IMAGE_STORAGE=shared` (the rollback from local image review)
serves the image queue from the host workbench's synchronized projection.
These methods are mixed into the host's `Repository`, whose attributes they
read: `runs`, `papers`, `items`, `items_by_run`, `derived`, `publication`,
`feed_pages`, `version`, `catalog`, `videos`, and its `judgments`,
`selected_runs` and `catalog_runs`.
"""
from __future__ import annotations

import copy
import json
import sqlite3
from collections import Counter

from .common import component, db_primary_key, now, page
from .match_regions import REGION_MODES, SUSPICIOUS_TRANSFORMATIONS, figure_span, max_region_percent, region_coverage, region_kind, transformation_kind
from .queue_fields import MODEL_OPINION_NONE, model_opinion_categories, model_opinion_filter
from .queue_fields import adjudicator_output, judgment_decision, matches_paper_folder, run_time, sort_feed_items


class SharedImageQueueMixin:
    def item_view(self, raw, selection='latest', full=None, deep=True):
        """One item as the client sees it.

        `deep=False` takes a SHALLOW copy of the stored record. Every key this
        method writes is top-level -- `paper` is rebuilt as a new dict rather
        than mutated -- so a shallow copy is sufficient to keep the projection's
        own record intact, and the view is serialized to JSON and dropped.

        MEASURED 2026-09-15 on the embargoed 2026-09 corpus (37,465 items): the deep
        copy was **3.79 s of a 4.94 s** cold feed build, 3.9 million recursive
        `copy.deepcopy` calls, because each record carries nested panels,
        measurements and captions that nobody on this path writes to. The feed
        passes `deep=False`; the DETAIL path keeps the deep copy, where a
        caller is handed the full record and may edit it.
        """
        r = self.runs[raw['run_id']]
        source = full if full is not None else raw['record']
        it = copy.deepcopy(source) if deep else dict(source)
        it.update(id=raw['item_uid'],run_id=r['run_uid'],execution_id=r.get('execution_uid'),
                  provenance={'version':r.get('pipeline_version')},run_status=r.get('execution_status') or r.get('status'))
        it.setdefault('paper',{})
        p = self.papers.get(raw['owner_paper_id'],{})
        it['paper'] = {**it['paper'],'dir':p.get('dir') or it['paper'].get('dir') or f"@{p.get('id')}",
                       'doi':p.get('doi') or it['paper'].get('doi'),'title':p.get('title') or it['paper'].get('title')}
        for key,default in [('panels',[]),('targets',[]),('papers',[it['paper']]),('figure_labels',[]),('measurements',{}),('rank',{}),('captions',{})]:
            if it.get(key) is None: it[key]=default
        derived=getattr(self,'derived',{}).get(raw['id'])
        # 'untyped' is absence of a derivation, never a class -- the same rule
        # the derivation itself applies to a panel the typer did not see.
        it['image_type']=(derived or {}).get('image_type') or 'untyped'
        it['panel_types']=(derived or {}).get('panel_types') or {}
        it['region_coverage'] = region_coverage(it)
        screen=it.get('screening') or {}
        status = 'cleared' if it.get('cleared') or (screen.get('decision')=='innocuous' and screen.get('validated')) else 'published' if screen.get('validated') and screen.get('decision')=='issue' and screen.get('confidence') in ('medium','high') else 'unscreened'
        it['screening_status'] = ('failed' if screen.get('validated') is False else
                                  'unresolved' if screen.get('decision')=='unresolved' else
                                  'completed' if screen.get('validated') else 'not_screened')
        it['scientific_disposition'] = screen.get('decision') if screen.get('validated') else None
        if selection=='latest' and component(r)=='image_forensics' and not it.get('cleared'):
            pub=self.publication.get((raw['owner_paper_id'],raw['item_uid']))
            if pub:
                current = pub.get('policy')==screen.get('policy') and pub.get('source_fingerprint')==screen.get('inputs_stamp')
                if not pub['eligible'] or not current:
                    if status != 'cleared' or not current:
                        status='unscreened'
                    it['eligibility_detail']=('Not published: validated innocuous match.' if status=='cleared'
                                              else 'Not eligible for current publication; this is not a scientific clearance.')
            else:
                status='unscreened'
                it['eligibility_detail']='Current publication eligibility has not been synchronized.'
        judgments=self.judgments(r['run_uid'],raw['item_uid'])
        if judgments['decision'] and str(judgments['decision']['decision']).startswith('false_positive'):
            status='cleared'
        it.update(publication_status=status,decision=judgments['decision'],reviews=judgments)
        return it

    def local_video_items(self, project):
        """Verified local refs keyed by (owning run, item), never bare item ID.

        Load job rows once, then use the detail availability contract. Only
        items with ready jobs need locally cached evidence; no network or corpus
        scan occurs. If a journal update invalidated detail, availability waits
        for current evidence instead of attaching a video to unknown inputs.
        """
        try:
            cursor = self.catalog.reader.execute(
                "select * from local_video_jobs where status='ready' order by updated desc")
        except sqlite3.OperationalError as exc:
            if 'no such table: local_video_jobs' in str(exc):
                return {}
            raise
        columns = [c[0] for c in cursor.description]
        scopes = {}
        identity = self.catalog.state('db_identity')
        for values in cursor.fetchall():
            row = dict(zip(columns, values))
            try:
                parts = json.loads(row['scope'])
            except (TypeError, ValueError):
                continue
            if (isinstance(parts, list) and len(parts) == 4
                    and parts[:2] == [identity, project]
                    and all(isinstance(part, str) for part in parts[2:])):
                scopes.setdefault(tuple(parts[2:]), []).append(row)
        if not scopes:
            return {}
        if self.videos is None:
            from .videos import VideoAvailability
            self.videos = VideoAvailability(self.catalog)
        found = {}
        for raw in self.items.values():
            run = self.runs.get(raw['run_id'], {})
            key = (run.get('run_uid'), raw['item_uid'])
            rows = scopes.get(key)
            if not rows:
                continue
            full = self.catalog.detail('component_items', json.dumps([raw['id']]))
            # Some local imports contain full records in the summary itself.
            # Otherwise snapshot() cannot match a job's complete evidence.
            item = self.item_view(raw, full=full['record'] if full else None, deep=False)
            state = self.videos.view(project, item, rows=rows)
            if state['video']:
                found[key] = state['video']
        return found

    def feed(self, args):
        project=args['project']; selection=args.get('run') or 'latest'; kind=args.get('component') or 'image_forensics'
        selected=self.selected_runs(project,selection,kind)
        ids={db_primary_key(r) for r in selected}
        cache_key=(project,selection,kind)
        if cache_key not in self.feed_pages:
            items=[self.item_view(i,selection,deep=False) for rid in ids for i in self.items_by_run.get(rid,[]) if not i['record'].get('retired')]
            items.sort(key=lambda i:(-float((i.get('rank') or {}).get('score') or 0),i['id']))
            self.feed_pages[cache_key]=items
            if len(self.feed_pages)>16: self.feed_pages.pop(next(iter(self.feed_pages)))
        items=self.feed_pages[cache_key]
        # Attach locally-stored videos before anything counts or filters, so
        # the tally, the filter and the row all agree about what has one.
        local_videos=self.local_video_items(project)
        if local_videos:
            items = [{**item, 'video': local_videos[(item['run_id'], item['id'])],
                      'video_revision': None}
                     if (item['run_id'], item['id']) in local_videos else item
                     for item in items]
        verdict=args.get('verdict') or 'unexplained'
        status={'unexplained':'published','cleared':'cleared','unscreened':'unscreened'}.get(verdict)
        judgments = args.get('judgments')
        if isinstance(judgments, str):
            judgments = json.loads(judgments)
        opinions = model_opinion_filter(args)
        def opinion_set(i):
            return model_opinion_categories(i) or [MODEL_OPINION_NONE]
        region_mode = args.get('match_region', 'all')
        if region_mode not in REGION_MODES:
            region_mode = 'all'
        region_max = max_region_percent(args.get('region_max_percent'))

        # FACETED COUNTS. Each dropdown's numbers are computed over the items
        # that pass every OTHER filter, so they say "how many would I get if I
        # picked this", not "how many exist in the run". Counting the whole run
        # made the numbers useless the moment any filter was set, and counting
        # the FULLY filtered set is worse: the option you already picked would
        # be the only non-zero one.
        #
        # One pass, not one per facet. Each item gets a bitmask of which
        # predicates it passes; a facet's base set is then `mask | own bit ==
        # all bits`, which is arithmetic rather than another 37,465-item
        # sweep. Seven list comprehensions over this corpus would have undone
        # the feed work done earlier today.
        facets=(
            ('verdict', lambda i: ((not status or i['publication_status']==status)
                                   and (verdict!='standing' or i['publication_status']!='cleared'))),
            ('judgments', lambda i: judgments is None or judgment_decision(i) in judgments),
            ('adjudicator', lambda i: args.get('adjudicator','all') in ('all', adjudicator_output(i))),
            ('model_opinions', lambda i: opinions is None or any(c in opinions for c in opinion_set(i))),
            ('undecided', lambda i: not args.get('undecided') or not i['decision']),
            ('kind', lambda i: args.get('kind','all') in ('all',i.get('kind'),i.get('detector_kind'))),
            ('image_type', lambda i: args.get('image_type','all') in ('all',i.get('image_type') or 'untyped')),
            ('lookalike', lambda i: args.get('lookalike','all') in ('all','yes' if (i.get('rank') or {}).get('lookalike') else 'no')),
            ('transformation', lambda i: (transformation_kind(i) in SUSPICIOUS_TRANSFORMATIONS if args.get('transformation') == 'any_suspicious'
                                          else args.get('transformation', 'all') in ('all', transformation_kind(i)))),
            ('coverage', lambda i: args.get('coverage', 'all') in ('all', i.get('coverage_status', 'unknown'))),
            ('figure_span', lambda i: args.get('figure_span', 'all') in ('all', figure_span(i))),
            ('match_region', lambda i: region_mode == 'all' or region_kind(i['region_coverage'], region_max) == region_mode),
            ('q', lambda i: matches_paper_folder(i, args.get('q'))),
        )
        bit={name:1<<n for n,(name,_) in enumerate(facets)}
        everything=(1<<len(facets))-1
        masks=[]
        for item in items:
            mask=0
            for name,ok in facets:
                if ok(item): mask|=bit[name]
            masks.append(mask)

        def others_pass(name):
            """The items passing every filter EXCEPT `name`'s own."""
            own=bit[name]
            return [i for i,mask in zip(items,masks) if (mask|own)==everything]

        kind_base=others_pass('kind')
        kind_counts=Counter(i['detector_kind'] for i in kind_base if i.get('detector_kind'))
        kinds=[{'value': value, 'count': kind_counts[value]} for value in sorted(kind_counts)]
        image_types=Counter(i.get('image_type') or 'untyped' for i in others_pass('image_type'))
        # A lookalike is a MEASURED control failure (or a channel/merge pair
        # across figures). `not_measured` is not a failure, so an unmeasured
        # group counts as 'no' -- the same asymmetry `triage_rank` applies to
        # the score, where absence of a measurement must not move anything.
        lookalikes=Counter('yes' if (i.get('rank') or {}).get('lookalike') else 'no'
                           for i in others_pass('lookalike'))
        outputs = Counter(adjudicator_output(i) for i in others_pass('adjudicator'))
        regions = Counter(region_kind(i['region_coverage'], region_max) for i in others_pass('match_region'))
        spans = Counter(figure_span(i) for i in others_pass('figure_span'))
        judgment_counts = Counter(judgment_decision(i) for i in others_pass('judgments'))
        model_opinion_counts = Counter(c for i in others_pass('model_opinions') for c in opinion_set(i))
        # The kind select's own "all" and "cross" options, on the same base as
        # its other numbers. `counts` below stays WHOLE-RUN: it feeds the run
        # summary line and the "N saved results exist but none match" message,
        # both of which mean the run, not the current filter.
        facet_totals=dict(kind=len(kind_base),
                          kind_cross=sum(1 for i in kind_base if i.get('kind')=='cross'))
        counts=dict(items=len(items),unexplained=sum(i['publication_status']=='published' for i in items),
                    unscreened=sum(i['publication_status']=='unscreened' for i in items),decided=sum(bool(i['decision']) for i in items),within=sum(i.get('kind')=='within' for i in items),cross=sum(i.get('kind')=='cross' for i in items),papers=len({i['paper']['dir'] for i in items}))
        filtered=[i for i,mask in zip(items,masks) if mask==everything]
        sort_feed_items(filtered, args.get('sort'), args.get('direction'))
        if args.get('focus'):
            at=next((n for n,i in enumerate(filtered) if i['id']==args['focus']),0)
            args={**args,'offset':max(0,at-20)}
        result,pagination=page(filtered,args)
        result=[{**i,'figure_span':figure_span(i)} for i in result]
        retired=any(r.get('retired_at') for r in selected)
        reset=any(r.get('retirement_reason')=='user_requested_rerun' for r in
                  (selected or self.runs_by_project.get(project,[]))) if kind=='image_forensics' else False
        retirement_note=('Image results removed at the user’s request; awaiting a new analysis.' if reset
                         else 'Superseded image details were retired; select the newer run.')
        empty_reason = None
        if retired or reset:
            empty_reason = retirement_note
        elif not filtered:
            empty_reason = ('No accepted findings in this selection. Inspect candidates or recorded run status.'
                            if not items else
                            f'{len(items)} saved results exist in this run selection, but none match the current filters.')
            query = str(args.get('q') or '').strip()
            if query:
                # Test ONLY the folder predicate. A different filter may be
                # hiding every result from a folder that really does match.
                folder_matches = sum(bool(mask & bit['q']) for mask in masks)
                empty_reason += (f' {folder_matches} saved results match paper folder "{query}", but other filters hide them.'
                                 ' Adjust the other filters to show them.' if folder_matches else
                                 f' No saved results in this run selection match paper folder "{query}".'
                                 ' Check the run selection or synchronize newer saved analyses.')
            elif items:
                empty_reason += ' Adjust the filters, or reset them to show Issue and Unresolved judgments.'
        state_counts={}
        for r in selected:
            state=r.get('execution_status') or r.get('status') or 'unknown'
            state_counts[state]=state_counts.get(state,0)+1
        # WHAT "LATEST" ACTUALLY RESOLVED TO, so the selector can say it. The
        # queue header used to print only `built_at` -- the time the projection
        # was rebuilt -- which read as "fresh" while the underlying runs were a
        # day stale (2026-09-14: two newer sweeps sat on disk unsynced and the
        # viewer showed the previous one as current).
        #
        # The unit of "mixing" is the CONFIGURATION, not the execution. An
        # execution here is per paper (median one run each; 661 on one day of
        # one corpus), so counting executions said "761 sweeps" for a view that
        # was one sweep. What makes two runs comparable is the stamp -- the
        # detector code fingerprint plus the flag parameters -- which is what the
        # sweep's own resume logic keys on. A view whose papers all carry one
        # stamp is one run; a view carrying two stamps is showing two.
        run_options=self.catalog_runs(project,kind,limit=100)['runs']
        def stamp(r):
            prov=((r.get('history_record') or {}).get('provenance') or {})
            params=prov.get('parameters')
            if not isinstance(params,dict) or not params:
                # Not a detection run. `preserve_image` seals a `saved_*`
                # snapshot of the previous answer before every detection, and
                # it carries no parameters. Counted as a stamp, 759 such
                # snapshots made the real corpus read "MIXES 2 configurations"
                # for what was one sweep. A snapshot is not a configuration.
                return None
            return (prov.get('code_fingerprint'),json.dumps(params,sort_keys=True,default=str))
        stamps={st for st in (stamp(r) for r in selected) if st is not None}
        newest_run=max((r for r in selected if run_time(r)),key=lambda r:(run_time(r),db_primary_key(r)),default=None)
        newest_params=(((newest_run or {}).get('history_record') or {}).get('provenance') or {}).get('parameters') or {}
        latest_info=dict(newest_run_at=run_time(newest_run) if newest_run else None,
                         configurations_in_view=len(stamps),
                         papers_in_view=len({r.get('paper_id') for r in selected}),
                         newest_run={'run_uid':newest_run['run_uid'],'execution_uid':newest_run.get('execution_uid')} if newest_run else None,
                         configuration={k:newest_params.get(k) for k in ('panel_detector','rendered_regions','segment_montages','keypoint_mode','low_texture_keypoints') if k in newest_params})
        return dict(project=project,items=result,counts=counts,kinds=kinds,pagination=pagination,latest_info=latest_info,
                    revision=json.dumps(self.version),
                    judgment_counts=dict(judgment_counts),
                    model_opinion_counts=dict(sorted(model_opinion_counts.items())),
                    adjudicator_outputs=[{'value': value, 'count': outputs[value]} for value in sorted(outputs)],
                    image_types=[{'value': value, 'count': image_types[value]} for value in sorted(image_types)],
                    lookalike_counts=[{'value': value, 'count': lookalikes[value]} for value in sorted(lookalikes)],
                    match_region_counts=[{'value': value, 'count': regions[value]} for value in REGION_MODES],
                    figure_span_counts=[{'value': value, 'count': spans[value]} for value in sorted(spans)],
                    facet_totals=facet_totals,
                    selection=selection,runs=run_options,
                    coverage={'runs':len(selected),'states':state_counts},notes=[retirement_note] if retired or reset else [],built_at=now(),seconds=0,
                    empty_reason=empty_reason,
                    sync=self.catalog.status())

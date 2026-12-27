"""Image methods of the workbench's JSON-lines service.

Mixed into the host's `Service` (and so into the local image worker built
on it). They read the service's `catalog`, `repo`, `projection`, `videos`,
`detail`, `artifact` and caches; media resolution and dispatch stay with the
host, which calls these at the same points it used to run them inline.
"""
from __future__ import annotations

import json
from pathlib import Path

#: Shared-storage image queue requests (the `METASCIENCE_IMAGE_STORAGE=shared`
#: rollback), answered from the projection the host has just refreshed.
SHARED_QUEUE_METHODS = ('feed', 'feed_facets', 'image_run_options', 'image_navigation')


class ImageServiceMixin:
    def image_media(self, project, args, ref):
        """A generated video or a diagnostic sidecar's media, else None."""
        if ref.startswith('__videos/'):
            return self.videos.artifact(project,args['dir'],ref)
        if ref.startswith('__diagnostics/'):
            from .content_support import artifact
            return artifact(self.catalog, project, ref)
        return None

    def colour_panel(self, project, args, record, found, sha):
        """A complete-workflow panel's colour display copy, or None to serve
        the verified analysis pixels as they are."""
        if record.get('role') == 'panel' and str(record.get('original_path', '')).startswith('panels/complete_sources/'):
            from metascience_observatory_image_analysis.image_forensics.display_pixels import source_color
            if self.achromatic(found):
                directory=record.get('paper') or args['dir']
                base=self.catalog.paper_path(project,directory).resolve()
                if not (base/'panels/inventory/manifest.json').is_file() and (base/'panels/inventory_cleared.json').is_file():
                    # The inventory was removed to save disk (panel_reclaim):
                    # serve the verified analysis pixels, as for a colour panel.
                    return None
                color,color_sha=source_color(found,sha,base/'panels/inventory/manifest.json')
                # A verified catalog row whose stat still matches is the same
                # bytes; only a new or changed file is hashed again.
                known=self.catalog.file_for(color_sha)
                found=known if known==str(color.resolve()) else self.catalog.register_file(color,color_sha,base)
                return dict(path=found,record={**record,'name':color.name},availability='verified',sha256=color_sha,analysis_sha256=sha)
        return None

    def achromatic(self, path):
        """Whether a panel's pixels are grey, cached by file identity.

        Every media, thumbnail and item_core call on a complete-workflow panel
        used to decode it with PIL to ask this, and then re-hash and re-write
        the colour copy's catalog row. The answer is a function of the bytes,
        so (path, size, mtime, ctime) keys it; a changed file is decoded again.
        """
        st=Path(path).stat()
        key=(str(path),st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        with self.source_cache_lock:
            cached=self.achromatic_cache.get(key)
        if cached is not None: return cached
        from PIL import Image, ImageChops
        with Image.open(path) as im:
            r,g,b=im.convert('RGB').split()
            value=ImageChops.difference(r,g).getbbox() is None and ImageChops.difference(r,b).getbbox() is None
        with self.source_cache_lock:
            self.achromatic_cache[key]=value
            while len(self.achromatic_cache)>4096: self.achromatic_cache.pop(next(iter(self.achromatic_cache)))
        return value

    def image_video(self, method, args):
        if not args.get('run') or args['run']=='latest':
            raise ValueError('An exact owning run is required for video generation')
        item=self.handle('item',args)
        if method=='video_generate': return self.videos.submit(args['project'],item)
        return item['video_generation']

    def image_item(self, method, args):
        with self.projection:
            self.repo.refresh(args.get('project',''),args.get('run') or 'latest',args.get('component'))
            raw=self.repo.find_item(args); key=json.dumps([raw['id']])
            token=self.catalog.record_token('component_items',key)
        full=self.detail('component_items',key)['record']
        with self.projection:
            self.repo.refresh(args.get('project',''),args.get('run') or 'latest',args.get('component'))
            current=self.repo.find_item(args)
            if current['id']!=raw['id'] or token!=self.catalog.record_token('component_items',key):
                raise RuntimeError('Record changed while loading; retry')
            item=self.repo.item_view(current,args.get('run') or 'latest',full)
            item['record_revision']=token
        if method=='item_diagnostics':
            try:
                from .content_support import detail as content_support_detail
                support=content_support_detail(self.catalog,args['project'],item)
            except Exception as exc:
                support={'status':'unavailable','reason':f'{type(exc).__name__}: {exc}'}
            if token!=self.catalog.record_token('component_items',key):
                raise RuntimeError('Record changed while loading; retry')
            return {'content_support':support,'record_revision':token}
        from .image_geometry import recover_item_geometry
        recover_item_geometry(item, lambda directory, ref: self.artifact({**args, 'dir': directory, 'f': ref}))
        item['video_generation']=self.videos.view(args['project'],item)
        if item['video_generation'].get('video'):
            item['video']=item['video_generation']['video']
            item['video_revision']=None
        return item

    def shared_image_queue(self, method, args):
        """Caller has refreshed the projection inside `self.projection`."""
        if method=='feed': return self.repo.feed(args)
        # The shared-storage rollback answers the split queue requests from
        # its single feed (it has no separate facet cache).
        if method=='feed_facets': return {k:v for k,v in self.repo.feed({**args,'limit':1}).items() if k not in ('items','pagination')}
        if method=='image_run_options': return {'runs':self.repo.feed({**args,'limit':1}).get('runs',[])}
        if method=='image_navigation':
            feed=self.repo.feed({**args,'focus':args['item'],'limit':100})
            rows=feed['items'];at=next((n for n,i in enumerate(rows) if i['id']==args['item'] and (not args.get('owner') or i['run_id']==args['owner'])),None)
            def ref(i):return {'id':i['id'],'run_id':i['run_id']} if i else None
            return dict(prev=ref(rows[at-1]) if at is not None and at>0 else None,
                        next=ref(rows[at+1]) if at is not None and at+1<len(rows) else None,
                        next_undecided=ref(next((i for i in rows[at+1:] if not i.get('decision')),None)) if at is not None else None,
                        position=feed['pagination']['offset']+at+1 if at is not None else None,total=feed['pagination']['total'])
        raise ValueError('Unknown workbench method')

"""Explicit, reversible grouping of duplicate detections; archives stay intact."""
from .common import encode, now

# An alias stops applying if its immutable run changes or its canonical row is
# retired/missing. This clause is shared by queue counts, facets and navigation.
ALIAS_SCOPE = '''from image_equivalences e
 join image_imports i on i.project=e.project and i.run=e.run and i.digest=e.run_digest and i.state='complete'
 join image_queue q on q.project=e.project and q.run=e.run and q.item=e.canonical and q.retired=0'''
QUEUE_UNIQUE = f'''not exists (select 1 {ALIAS_SCOPE}
 where e.project=image_queue.project and e.run=image_queue.run and e.item=image_queue.item)'''


def canonical(catalog, project, run, item):
    row=catalog.reader.execute(f'''select e.canonical {ALIAS_SCOPE}
      where e.project=? and e.run=? and e.item=?''',[project,run,item]).fetchone()
    return row[0] if row else item


def _iou(a,b):
    area=lambda r:max(0,r[2]-r[0])*max(0,r[3]-r[1])
    intersection=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    union=area(a)+area(b)-intersection
    return intersection/union if union>0 else 0


def prove_equivalence(a,b,resolve):
    """Both physical regions, on the same archived PDFs, must agree."""
    if a.get('run_id')!=b.get('run_id') or a.get('id')==b.get('id'):
        raise ValueError('Two distinct items in one exact run are required')
    if len(a.get('panels',[]))!=2 or len(b.get('panels',[]))!=2:
        raise ValueError('Equivalence requires two-panel pairs')
    def locations(item):
        out=[]
        for p in item['panels']:
            placements=p.get('placements') or []
            if len(placements)!=1 or placements[0].get('bbox_kind') not in ('crop_exact','stream_exact') or placements[0].get('geometry_gap'):
                raise ValueError('Every panel needs one verified exact PDF placement')
            pl=placements[0];ref=(p.get('document') or {}).get('path')
            source=resolve(p['paper_dir'],ref)
            if source.get('availability')!='verified' or not source.get('sha256'):
                raise ValueError('Equivalence requires archived PDF hashes')
            out.append(dict(paper=p['paper_dir'],sha256=source['sha256'],page=pl['page'],bbox=pl['bbox'],uid=p['uid']))
        return out
    left,right=locations(a),locations(b)
    for candidate in (right,right[::-1]):
        overlaps=[_iou(x['bbox'],y['bbox']) if all(x[k]==y[k] for k in ('paper','sha256','page')) else 0 for x,y in zip(left,candidate)]
        if min(overlaps)>=.95:
            return dict(method='same_archived_pdf_regions',minimum_iou=.95,overlaps=overlaps,duplicate=left,canonical=candidate)
    raise ValueError('The two items do not locate the same two physical regions')


def register(service,project,run,duplicate,keep):
    """Operator-invoked only: no corpus scans or grouping during browsing."""
    c=service.catalog
    if canonical(c,project,run,keep)!=keep:
        raise ValueError('Canonical item cannot itself be an alias')
    args=dict(project=project,run=run)
    # Read the immutable items, then apply the same verified geometry recovery.
    from .image_geometry import recover_item_geometry
    resolve=lambda d,r:service.artifact(dict(args,dir=d,f=r))
    a=recover_item_geometry(service.images.item(dict(args,item=duplicate)),resolve)
    b=recover_item_geometry(service.images.item(dict(args,item=keep)),resolve)
    proof=prove_equivalence(a,b,resolve)
    reviews=[c.events(project,run,i) for i in (duplicate,keep)]
    decisions={r['decision']['decision'] for r in reviews if r['decision']}
    if any(r['conflict'] for r in reviews) or len(decisions)>1:
        raise ValueError('Conflicting reviews must be resolved before grouping')
    imported=c.reader.execute("select digest from image_imports where project=? and run=? and state='complete'",[project,run]).fetchone()
    if not imported or not imported[0]:raise ValueError('A sealed imported run is required')
    with c.lock,c.db:
        c.db.execute('insert or replace into image_equivalences values(?,?,?,?,?,?,?)',
                     [project,run,duplicate,keep,imported[0],encode(proof),now()])
        c.bump(project)
    return proof

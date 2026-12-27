"""Source-section previews for videos, using recorded geometry and resolved media."""
import re

import numpy as np


def native_pixels(path):
    # Match the harvest decoder: libjpeg rounding can differ from OpenCV by 1.
    import cv2
    import fitz
    pix = fitz.Pixmap(path)
    return cv2.imdecode(np.frombuffer(pix.tobytes('png'), np.uint8), cv2.IMREAD_COLOR)


def prepare(service, project, item):
    """Resolve through the workbench's scoped/hash-checked media authority."""
    from .on_demand_video import file_sha
    import cv2

    sections = {}
    articles = {}
    for side, panel in enumerate(item['panels']):
        directory = panel['paper_dir']
        native = re.match(r'^(pmc_figures:pmc:|publisher_figures:pub:)(.+?)(?:-(?:seg|visible)\d+)?$', panel['uid'])
        if native:
            if directory not in articles:
                articles[directory] = service.source(dict(project=project, dir=directory,
                    run=item['run_id'], component='image_forensics')).get('article', {})
            matches = [(fig, g) for fig in articles[directory].get('figures', [])
                for g in fig.get('graphics', []) if g.get('relpath') and
                (g['relpath'] == native[1].split(':')[0] + '/' + native[2] or
                 (g.get('status') == 'verified' and g.get('reference', '').split('/')[-1] == native[2]))]
            if len(matches) != 1:
                raise ValueError('Source context: native figure could not be uniquely located in XML')
            fig, graphic = matches[0]
            source = service.artifact(dict(project=project, dir=directory, f=graphic['relpath']))
            image = native_pixels(source['path'])
            if image is None:
                raise ValueError('Source context: figure could not be decoded')
            h, w = image.shape[:2]
            crop = panel.get('crop_box') or [0, 0, h, w]
            r0, c0, r1, c1 = crop
            if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
                raise ValueError('Source context: crop exceeds native figure')
            # A same-name contemporary image is not proof of the old coordinate frame.
            saved = service.artifact(dict(project=project, dir=directory, f=panel['image']))
            pixels = cv2.imread(saved['path'])
            cut = image[int(r0):int(r1), int(c0):int(c1)]
            if pixels is None or pixels.shape != cut.shape or not np.array_equal(pixels, cut):
                raise ValueError('Source context: native figure pixels differ from the recorded panel')
            ms = item.get('measurements', {})
            region = ms.get('inlier_box_a' if side == 0 else 'inlier_box_b')
            box = [c0, r0, c1, r1]
            if region is not None:
                x0, y0, x1, y1 = region
                pw, ph = ms.get('panel_px_a' if side == 0 else 'panel_px_b') or [c1-c0, r1-r0]
                if not (0 <= x0 < x1 <= pw and 0 <= y0 < y1 <= ph):
                    raise ValueError('Source context: invalid measured region')
                if side == 1 and ms.get('flip'):
                    x0, x1 = pw-x1, pw-x0
                box = [c0+x0/pw*(c1-c0), r0+y0/ph*(r1-r0),
                       c0+x1/pw*(c1-c0), r0+y1/ph*(r1-r0)]
            key = (source['path'], None)
            rec = sections.setdefault(key, dict(path=source['path'], sha256=file_sha(source['path']),
                kind='xml', label=fig['label'], boxes=[]))
            rec['boxes'].append(box)
        else:
            for pl in panel.get('placements', []):
                ref = pl.get('document_path') or panel.get('document', {}).get('path')
                if not ref or not (ref.lower().endswith('.pdf') or ref.startswith('__runs/')):
                    continue
                if not pl.get('page') or pl.get('bbox_kind') not in ('crop_exact', 'stream_exact') or pl.get('geometry_gap'):
                    continue
                source = service.artifact(dict(project=project, dir=directory, f=ref))
                key = (source['path'], pl['page'])
                rec = sections.setdefault(key, dict(path=source['path'], sha256=file_sha(source['path']),
                    kind='pdf', page=pl['page'], label=pl.get('figure_label') or 'Source page', boxes=[], polygons=[]))
                rec['boxes'].append(pl['bbox'])
                rec['polygons'].append(pl.get('polygon'))
                break
            else:
                if panel.get('document'):
                    raise ValueError('Source context: no exact PDF location is available for this panel')
    return list(sections.values())


def render(sections, size=(1600, 900)):
    """Render a cropped source section; multiple documents share the 2.5s frame."""
    import cv2
    from .on_demand_video import file_sha
    from .review_media import video_figure_label

    tiles = []
    for source in sections:
        if file_sha(source['path']) != source['sha256']:
            raise ValueError('Source context changed before rendering')
        boxes = np.asarray(source['boxes'], dtype=float)
        if not np.isfinite(boxes).all():
            raise ValueError('Source context has non-finite geometry')
        if source['kind'] == 'pdf':
            import fitz
            with fitz.open(source['path']) as doc:
                page = doc[source['page']-1]
                page.set_rotation(0)
                for box, poly in zip(boxes, source['polygons']):
                    if poly:
                        page.draw_polyline([fitz.Point(*p) for p in poly + [poly[0]]], color=(0, .8, .7), width=2)
                    else:
                        page.draw_rect(fitz.Rect(box.tolist()), color=(0, .8, .7), width=2)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.height,pix.width,3), cv2.COLOR_RGB2BGR)
                boxes *= 2
        else:
            image = native_pixels(source['path'])
            for box in boxes:
                x0,y0,x1,y1 = np.round(box).astype(int)
                cv2.rectangle(image, (x0,y0), (x1,y1), (221,255,0), max(3, round(image.shape[1]/250)))
        h,w = image.shape[:2]
        # Include the figure's full width so printed condition labels remain visible.
        top = max(0, int(boxes[:,1].min()-max(100,h*.07)))
        bottom = min(h, int(boxes[:,3].max()+max(80,h*.05)))
        tiles.append((image[top:bottom, :], video_figure_label(source['label'])))
    frame = np.full((size[1],size[0],3),255,np.uint8)
    if not tiles:
        return None
    slot = size[0]//len(tiles)
    for i,(tile,label) in enumerate(tiles):
        scale = min((slot-40)/tile.shape[1], (size[1]-100)/tile.shape[0])
        tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
        x=i*slot+(slot-tile.shape[1])//2
        y=80+(size[1]-100-tile.shape[0])//2
        frame[y:y+tile.shape[0], x:x+tile.shape[1]]=tile
        cv2.putText(frame,label,(i*slot+30,45),cv2.FONT_HERSHEY_SIMPLEX,1,(35,35,35),2,cv2.LINE_AA)
    return frame

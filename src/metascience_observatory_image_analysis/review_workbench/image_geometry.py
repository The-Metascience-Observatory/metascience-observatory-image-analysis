"""Read-time PDF placement recovery for retained page-render crops.

Archives and detector answers stay immutable. A missing xref is normal for a
rendered region: reproduce its recorded 150-dpi clip and require exact retained
pixels before exposing a precise placement. Never extrapolate from a parent box.
"""
from functools import lru_cache
from pathlib import Path
import math


def _stamp(path):
    path = Path(path)
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def _rect(values):
    return (isinstance(values, (list, tuple)) and len(values) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
            and values[2] > values[0] and values[3] > values[1])


@lru_cache(maxsize=128)
def _recover(pdf_stamp, image_stamp, page_number, parent_box, crop):
    import fitz
    import numpy as np
    from PIL import Image
    from metascience_observatory_image_analysis.image_forensics.panels import _luma_gray

    with fitz.open(pdf_stamp[0]) as document:
        if not isinstance(page_number, int) or not 1 <= page_number <= len(document):
            raise ValueError('Recorded PDF page is unavailable')
        page = document[page_number - 1]
        # Old render records lack the frame metadata needed to safely recover
        # rotated pages; exact xref placements already handle those separately.
        if page.rotation:
            raise ValueError('Legacy render has no recorded rotated-page frame')
        clip = fitz.Rect(parent_box)
        zoom = 150 / 72
        if not page.rect.contains(clip) or clip.width * clip.height * zoom**2 > 24_000_000:
            raise ValueError('Recorded render region is outside the page or too large')
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
        r0, c0, r1, c1 = crop
        if any(v != int(v) for v in crop) or not (0 <= r0 < r1 <= pix.height and 0 <= c0 < c1 <= pix.width):
            raise ValueError('Recorded crop is outside the reproduced render')
        r0, c0, r1, c1 = map(int, crop)
        pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        region = pixels[r0:r1, c0:c1, :3]
        with Image.open(image_stamp[0]) as image:
            if image.size != (c1-c0, r1-r0):
                raise ValueError('Retained panel size differs from the recorded crop')
            saved = np.array(image.convert('RGB'))
        gray = _luma_gray(region)
        saved_gray = np.repeat(gray[:, :, None], 3, axis=2)
        if not np.array_equal(saved, region) and not np.array_equal(saved, saved_gray):
            raise ValueError('Reproduced PDF crop does not equal the retained panel pixels')
        if np.ptp(gray) == 0:
            raise ValueError('Uniform pixels cannot verify a PDF location')
        # MuPDF rounds the clip outward to integer device pixels. Using the
        # nominal clip boundary would shift the crop by up to one render pixel.
        matrix = [pix.width/zoom, 0, 0, pix.height/zoom, pix.x/zoom, pix.y/zoom]
        bounds = [(pix.x+c0)/zoom, (pix.y+r0)/zoom, (pix.x+c1)/zoom, (pix.y+r1)/zoom]
        x0, y0, x1, y1 = bounds
        return dict(transform=matrix, parent_size=[pix.width, pix.height],
                    page_size=[page.rect.width, page.rect.height], page_rotation=0,
                    bbox=bounds, crop_bbox=bounds,
                    polygon=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]], bbox_kind='crop_exact',
                    bbox_source='verified_render_pixels', geometry_gap=None)


def recover_item_geometry(item, resolve):
    """Enrich this detail response only, using the service's validated resolver."""
    for side, panel in enumerate(item.get('panels') or []):
        if not str(panel.get('uid', '')).startswith('render_region:') or not _rect(panel.get('crop_box')):
            continue
        document = panel.get('document') or {}
        paper = next((p for p in item.get('papers', [item.get('paper', {})])
                      if p.get('dir') == panel.get('paper_dir')), {})
        # The fallback PDF must explicitly be this panel's main document.
        ref = document.get('path') if str(document.get('path', '')).startswith('__runs/') else (
            paper.get('pdf') if document.get('role') == 'main' else None)
        for index, placement in enumerate(panel.get('placements') or []):
            if placement.get('bbox_kind') != 'parent_approximate':
                continue
            try:
                if not ref or not panel.get('image'):
                    raise ValueError('No retained PDF/panel reference for geometry recovery')
                pdf = resolve(panel['paper_dir'], ref)
                image = resolve(panel['paper_dir'], panel['image'])
                if pdf.get('availability') != 'verified' or image.get('availability') != 'verified':
                    raise ValueError('Geometry recovery requires hash-verified archived media')
                box = placement.get('parent_bbox') or placement.get('bbox')
                if not _rect(box):
                    raise ValueError('No recorded parent render rectangle')
                recovered = _recover(_stamp(pdf['path']), _stamp(image['path']), placement.get('page'),
                                     tuple(box), tuple(panel['crop_box']))
                placement.update(recovered, document_path=ref)
                panel['document'] = {**document, 'path': ref, 'status': 'present'}
                # Narrow the navigation locator as well as the match overlay.
                tid = f"{item['id']}:{'a' if side == 0 else 'b'}:{index}"
                x0, y0, x1, y1 = recovered['bbox']
                for target in item.get('targets') or []:
                    if target.get('id') == tid and target.get('paper_dir') == panel['paper_dir']:
                        target.update(document_path=ref, bbox_kind='crop_exact', polygon=recovered['polygon'],
                                      boxes=[dict(page=placement['page'],x0=x0,y0=y0,x1=x1,y1=y1,tid=tid)])
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                placement['geometry_gap'] = f'Render placement unverified: {exc}'
                tid = f"{item['id']}:{'a' if side == 0 else 'b'}:{index}"
                for target in item.get('targets') or []:
                    if target.get('id') == tid and target.get('paper_dir') == panel['paper_dir']:
                        target.update(boxes=[], polygon=None, method='placement_page', confidence='page')
    return item

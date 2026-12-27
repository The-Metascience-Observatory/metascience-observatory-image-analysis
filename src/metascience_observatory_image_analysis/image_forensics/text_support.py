"""Conservative OCR second opinion on the ORIGINAL geometric correspondences.

Text boxes are localization evidence, never a clean-paper verdict. Diagnostic
mode is the default until the real positive/negative regression gate is passed.
Coordinates are in decoded panel pixels, before any matcher mirror operation.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..extraction.ocr import engine_status, ocr_words

POLICY = "diagnostic"
VERSION = 1
MIN_CONFIDENCE = 85
MIN_TEXT_SHARE = 0.90
MAX_MASK_FRACTION = 0.25
CONFIG = "--psm 11"


@lru_cache(maxsize=1)
def capability() -> tuple[str | None, str]:
    status = engine_status()
    available = any(e['engine'] == 'pytesseract' and e['available']
                    for e in status['engines'])
    if not available:
        return None, 'Tesseract word localization unavailable'
    try:
        import pytesseract
        return 'pytesseract', str(pytesseract.get_tesseract_version())
    except Exception as exc:
        return None, f'OCR version probe failed: {type(exc).__name__}'


def signature() -> dict:
    engine, version = capability()
    return dict(version=VERSION, policy=POLICY, engine=engine,
                engine_version=version, config=CONFIG, confidence=MIN_CONFIDENCE,
                text_share=MIN_TEXT_SHARE, max_mask_fraction=MAX_MASK_FRACTION)


def _unrotate(box, turns, width, height):
    x0, y0, x1, y1 = box
    if turns == 1:
        return [width-y1, x0, width-y0, x1]
    if turns == 2:
        return [width-x1, height-y1, width-x0, height-y0]
    if turns == 3:
        return [y0, height-x1, y1, height-x0]
    return [x0, y0, x1, y1]


@lru_cache(maxsize=128)
def _localize(encoded: bytes, engine: str, engine_version: str) -> dict:
    image = Image.open(io.BytesIO(encoded)).convert('RGB')
    width, height = image.size
    # Preserve RGB: a max-channel conversion degraded the archived green label.
    plane = np.asarray(image)
    boxes = []
    scale = min(2.0, 1600 / max(width, height))
    with tempfile.TemporaryDirectory(prefix='metascience-text-') as folder:
        path = Path(folder) / 'ocr.png'
        for turns in range(4):
            rotated = Image.fromarray(np.rot90(plane, turns).copy())
            rotated.resize((max(1,round(rotated.width*scale)), max(1,round(rotated.height*scale)))).save(path)
            result = ocr_words(path, engine=engine, config=CONFIG, timeout=10)
            if 'error' in result:
                return dict(status='abstained', reason=result['error'], boxes=[],
                            engine=engine, engine_version=engine_version)
            for word in result['words']:
                if word.conf is None or word.conf < MIN_CONFIDENCE:
                    continue
                if sum(c.isalnum() for c in word.text) < 3:
                    continue
                raw = _unrotate([word.x/scale, word.y/scale, word.x1/scale, word.y1/scale],
                                turns, width, height)
                # Small padding includes antialiased glyph edges, not margins.
                x0,y0,x1,y1 = raw
                pad = min(8, max(2, word.h / scale / 4))
                box = [max(0,x0-pad), max(0,y0-pad), min(width,x1+pad), min(height,y1+pad)]
                boxes.append(dict(box=box, text=word.text, confidence=word.conf,
                                  rotation=turns*90))
    mask = np.zeros((height,width), bool)
    for row in boxes:
        x0,y0,x1,y1 = row['box']
        mask[int(y0):int(np.ceil(y1)),int(x0):int(np.ceil(x1))] = True
    fraction = float(mask.mean())
    return dict(status='measured' if fraction <= MAX_MASK_FRACTION else 'abstained',
                reason=('excessive_text_mask' if fraction > MAX_MASK_FRACTION else
                        'text_localized' if boxes else 'no_confident_text'),
                boxes=boxes, mask_fraction=round(fraction,6), size=[width,height],
                engine=engine, engine_version=engine_version,
                image_sha256=hashlib.sha256(encoded).hexdigest())


def localize(bgr: np.ndarray | None, region=None) -> dict:
    engine, version = capability()
    if engine is None or bgr is None:
        return dict(status='abstained', reason=version if engine is None else 'pixels_unavailable', boxes=[])
    rgb = bgr[:,:,::-1] if bgr.ndim == 3 else bgr
    stream = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(stream, format='PNG')
    whole = _localize(stream.getvalue(), engine, version)
    if region is None or whole['status'] != 'measured':
        return whole
    # A narrow label can be lost in full-panel page segmentation. Retry the
    # candidate region with context padding, still requiring confident OCR.
    h,w = bgr.shape[:2]
    x0,y0,x1,y1 = region
    pad = max(12, min(x1-x0,y1-y0))
    x0,y0,x1,y1 = max(0,int(x0-pad)),max(0,int(y0-pad)),min(w,int(x1+pad)),min(h,int(y1+pad))
    if x1<=x0 or y1<=y0:
        return dict(whole,status='abstained',reason='invalid_match_region')
    crop = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb[y0:y1,x0:x1])).save(crop,format='PNG')
    patch = _localize(crop.getvalue(),engine,version)
    # The patch's mask fraction is intentionally NOT used as the denominator:
    # the selected patch may be all text while almost all the panel is retained.
    if patch.get('reason') not in ('text_localized','no_confident_text','excessive_text_mask'):
        return dict(whole,status='abstained',reason='region_ocr_failed')
    boxes = list(whole['boxes'])
    for row in patch['boxes']:
        a,b,c,d = row['box']
        boxes.append(dict(row,box=[a+x0,b+y0,c+x0,d+y0],source='match_region'))
    mask = np.zeros((h,w),bool)
    for row in boxes:
        a,b,c,d = row['box']
        mask[int(b):int(np.ceil(d)),int(a):int(np.ceil(c))] = True
    fraction = float(mask.mean())
    return dict(whole, boxes=boxes, mask_fraction=round(fraction,6),
                status='measured' if fraction<=MAX_MASK_FRACTION else 'abstained',
                reason='excessive_text_mask' if fraction>MAX_MASK_FRACTION else
                       'text_localized' if boxes else 'no_confident_text')


def _inside(points, boxes):
    hit = np.zeros(len(points), bool)
    for row in boxes:
        x0,y0,x1,y1 = row['box']
        hit |= ((points[:,0]>=x0) & (points[:,0]<=x1) &
                (points[:,1]>=y0) & (points[:,1]<=y1))
    return hit


def measure(a: dict, b: dict, points_a, points_b, *, floor: int,
            flip: bool = False) -> dict:
    out = dict(version=VERSION, policy=POLICY, status='abstained', reason='',
               a=a, b=b, would_demote=False, demote=False)
    if a.get('status') != 'measured' or b.get('status') != 'measured':
        out['reason'] = 'localization_unavailable_or_excessive'
        return out
    pa, pb = np.asarray(points_a, dtype=float), np.asarray(points_b, dtype=float)
    if pa.ndim != 2 or pb.shape != pa.shape or pa.shape[1] != 2 or not len(pa):
        out['reason'] = 'original_inliers_unavailable'
        return out
    if not np.isfinite(pa).all() or not np.isfinite(pb).all():
        out['reason'] = 'invalid_inlier_coordinates'
        return out
    if flip:
        pb = pb.copy()
        pb[:,0] = b['size'][0]-1-pb[:,0]
    ta, tb = _inside(pa,a['boxes']), _inside(pb,b['boxes'])
    both = int((ta & tb).sum())
    outside = int((~ta & ~tb).sum())
    # Count only correspondences from the accepted transform; do not fit a
    # different affine through whatever remains after masking.
    would = both/len(pa) >= MIN_TEXT_SHARE and outside < floor
    out.update(status='measured', reason='text_label_only' if would else 'content_or_uncertain_support',
               n_inliers=len(pa), text_inliers_both=both, nontext_inliers=outside,
               text_share=round(both/len(pa),6), inlier_floor=floor,
               would_demote=would, demote=would and POLICY=='demote')
    return out

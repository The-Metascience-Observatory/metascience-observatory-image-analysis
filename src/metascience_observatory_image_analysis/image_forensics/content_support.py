"""Read-only scientific-content diagnostics; never a detection or clearance gate.

Run explicitly with --packet and --output. Output can be the corpus's
.image_track/content_support directory for workbench discovery. Production
screening and detector fingerprints deliberately do not import this module.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from ..atomicio import atomic_write_text

SCHEMA = 'image-content-support-v1'
CONFIG = dict(ratio=0.6, reprojection_px=3.0, descriptor_radius_sizes=3.0,
              max_furniture_overlap=0.05, minimum_eligible_fraction=0.05,
              ncc_window=15, ncc_min=0.8, closing_px=9, ocr_confidence=60)
NOTE = ('Diagnostic only: excluded pixels may contain genuine data. A missing or weak '
        'content match does not clear this candidate. Originals and baseline review remain authoritative.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def code_sha():
    here = Path(__file__).parent
    return digest({str(p.name): file_sha(p) for p in
                   [Path(__file__), here/'chrome_mask.py', here/'panels.py',
                    here/'match_control.py', here.parent/'extraction/ocr.py']})


def _ocr(panel):
    from ..extraction.ocr import ocr_words
    try:
        result = ocr_words(panel['path'])
        if 'words' not in result:
            return dict(status='unavailable', reason=result.get('error', 'OCR unavailable'), boxes=[])
        boxes = [[w.x, w.y, w.x1, w.y1] for w in result['words']
                 if w.conf is not None and w.conf >= CONFIG['ocr_confidence'] and w.text.strip()]
        return dict(status='measured', engine=result['engine'], boxes=boxes,
                    note='Provisional raster text regions, not verified scientific labels.')
    except Exception as exc:
        return dict(status='failed', reason=f'{type(exc).__name__}: {exc}', boxes=[])


def _pdf_text(panel, source_root):
    """Use PDF words only with verified document/stream and exact placement affine."""
    doc = panel.get('document') or {}
    if source_root is None or not str(doc.get('path', '')).lower().endswith('.pdf'):
        return dict(status='unavailable', reason='No verified PDF source mapping', boxes=[])
    try:
        import fitz
        import re
        root=Path(source_root).resolve()
        path=(root/panel['paper_dir']/doc['path']).resolve()
        if not path.is_relative_to(root) or not doc.get('sha256') or file_sha(path)!=doc['sha256']:
            raise ValueError('PDF source hash or containment mismatch')
        match=re.search(r':xref(\d+)', panel['uid'])
        if not match or not panel.get('stream_sha256'):
            raise ValueError('No verified original PDF stream identity')
        xref=int(match.group(1)); boxes=[]
        with fitz.open(path) as pdf:
            if hashlib.sha256(pdf.extract_image(xref)['image']).hexdigest()!=panel['stream_sha256']:
                raise ValueError('PDF stream hash mismatch')
            with Image.open(panel['path']) as im: width,height=im.size
            count=0
            for pl in panel.get('placements',[]):
                if pl.get('bbox_kind') not in ('crop_exact','stream_exact') or not pl.get('transform'):
                    continue
                if pl.get('document_id')!=doc.get('id'): continue
                page=pdf[int(pl['page'])-1]
                m=pl['transform']
                if not any(np.allclose(list(actual),m,atol=1e-6) for _,actual in page.get_image_rects(xref,transform=True)):
                    raise ValueError('PDF placement no longer matches recorded transform')
                pw,ph=pl['parent_size']; a,b,c,d,e,f=m
                inverse=np.linalg.inv(np.array([[a/pw,c/ph,e],[b/pw,d/ph,f],[0,0,1]],float))
                r0,c0,r1,c1=panel.get('crop_box') or [0,0,ph,pw]
                sx,sy=width/(c1-c0),height/(r1-r0)
                for x0,y0,x1,y1,*_ in page.get_text('words'):
                    pts=np.array([[x0,y0,1],[x1,y0,1],[x1,y1,1],[x0,y1,1]]) @ inverse.T
                    xs=(pts[:,0]-c0)*sx; ys=(pts[:,1]-r0)*sy
                    if xs.max()>0 and ys.max()>0 and xs.min()<width and ys.min()<height:
                        boxes.append([float(xs.min()),float(ys.min()),float(xs.max()),float(ys.max())])
                count+=1
        if not count: raise ValueError('No exact PDF placement available')
        return dict(status='measured',engine='pymupdf_text',document_sha256=doc['sha256'],boxes=boxes,
                    note='PDF word geometry verified against document, stream and placement hashes/affine.')
    except Exception as exc:
        return dict(status='unavailable',reason=f'{type(exc).__name__}: {exc}',boxes=[])


def _text_regions(panel, source_root):
    pdf=_pdf_text(panel, source_root)
    # Raster text can be baked into an embedded image and absent from PDF words.
    raster=_ocr(panel)
    return dict(status='measured' if pdf['status']=='measured' or raster['status']=='measured' else 'unavailable',
                engine='+'.join(r.get('engine','') for r in (pdf,raster) if r['status']=='measured'),
                boxes=pdf['boxes']+raster['boxes'],sources=[pdf,raster],
                reason=raster.get('reason') if raster['status']!='measured' else None)


def _mask(rgb, text, cv2):
    from .chrome_mask import chrome_mask
    keep = chrome_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2)
    fallback = keep is None
    furniture = np.zeros(rgb.shape[:2], np.uint8) if fallback else (keep == 0).astype(np.uint8)
    h, w = furniture.shape
    for x0, y0, x1, y1 in text.get('boxes', []):
        x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
        x1, y1 = min(w, math.ceil(x1)), min(h, math.ceil(y1))
        if x1 > x0 and y1 > y0:
            furniture[y0:y1, x0:x1] = 1
    if text.get('shared_localization'):
        from .text_regions import decode_mask
        localized = decode_mask(text['record'])
        if localized.shape != furniture.shape:
            raise ValueError('Retained text mask and diagnostic image dimensions differ')
        furniture |= localized.astype(np.uint8)
    excluded = int(furniture.sum())
    return furniture, dict(total_px=h*w, excluded_px=excluded, eligible_px=h*w-excluded,
        eligible_fraction=(h*w-excluded)/(h*w), text=text,
        chrome_status='no_mask_or_protective_fallback' if fallback else 'measured',
        note='Legacy mask does not distinguish nothing excluded from protective fallback.' if fallback else '')


def _features(gray, furniture, detector, cv2, strict=False):
    kps, desc = detector.detectAndCompute(gray, None)
    kps = kps or []
    integral = cv2.integral(furniture)
    h, w = gray.shape
    eligible = []
    for kp in kps:
        radius = CONFIG['descriptor_radius_sizes'] * kp.size
        x, y = kp.pt
        x0, y0 = max(0, int(x-radius)), max(0, int(y-radius))
        x1, y1 = min(w, math.ceil(x+radius+1)), min(h, math.ceil(y+radius+1))
        area = (x1-x0)*(y1-y0)
        excluded = integral[y1,x1]-integral[y0,x1]-integral[y1,x0]+integral[y0,x0]
        eligible.append(bool(area and excluded/area <= (0 if strict else CONFIG['max_furniture_overlap'])))
    return kps, desc, np.asarray(eligible, bool)


def _pairs(features_a, features_b, cv2, masked=False):
    ka, da, ea = features_a
    kb, db, eb = features_b
    ia = np.flatnonzero(ea) if masked else np.arange(len(ka))
    ib = np.flatnonzero(eb) if masked else np.arange(len(kb))
    if da is None or db is None or len(ia) < 1 or len(ib) < 2:
        return []
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da[ia], db[ib], k=2)
    return [(int(ia[m.queryIdx]), int(ib[m.trainIdx])) for pair in matches if len(pair)==2
            for m, n in [pair] if m.distance < CONFIG['ratio']*n.distance]


def _support(pairs, fa, fb, transform, width_b, flip):
    rows = []
    for a, b in pairs:
        pa, pb = np.asarray(fa[0][a].pt), np.asarray(fb[0][b].pt)
        projected = transform[:, :2] @ pa + transform[:, 2]
        error = float(np.linalg.norm(projected-pb))
        original_b = [float(width_b-1-pb[0]) if flip else float(pb[0]), float(pb[1])]
        rows.append(dict(a=pa.tolist(), b=original_b, residual_px=error,
                         supports_saved=error <= CONFIG['reprojection_px'],
                         eligible=bool(fa[2][a] and fb[2][b])))
    return rows


def _segments(gray):
    from .panels import segment_gray
    try:
        result = segment_gray(gray)
        boxes = result['boxes']
        ys, xs = sorted({b[0] for b in boxes}), sorted({b[1] for b in boxes})
        cells = [dict(box=[c0,r0,c1,r1], row=ys.index(r0)+1, column=xs.index(c0)+1)
                 for r0,c0,r1,c1 in boxes]
        return dict(status='inconclusive' if result['segmentation_uncertain'] else 'measured',
                    reason=result['reason'], cells=cells,
                    note='Geometric row/column positions only; not scientific panel labels.')
    except Exception as exc:
        return dict(status='failed', reason=str(exc), cells=[])


def _cell_index(point, cells):
    x,y = point
    return next((i for i,c in enumerate(cells) if c['box'][0]<=x<c['box'][2]
                 and c['box'][1]<=y<c['box'][3]), None)


def _agreement(grays, furniture, matrix, cv2):
    from .match_control import _local_ncc
    from .sample_validity import aligned, neighborhood
    a,b = grays
    size = (b.shape[1], b.shape[0])
    cover = cv2.warpAffine(np.ones(a.shape,np.uint8), matrix, size, flags=cv2.INTER_NEAREST)>0
    eligible = aligned(neighborhood(furniture[0]==0, 1), furniture[1]==0,
                       matrix, a.shape, b.shape) & cover
    eligible = neighborhood(eligible, CONFIG['ncc_window']//2)
    warped = cv2.warpAffine(a,matrix,size)
    raw = (_local_ncc(warped,b,CONFIG['ncc_window']) >= CONFIG['ncc_min']) & eligible
    # The closing is a visualization aid; never count its added pixels as agreement.
    closed = (cv2.morphologyEx(raw.astype(np.uint8),cv2.MORPH_CLOSE,
                              np.ones((CONFIG['closing_px'],)*2,np.uint8))>0) & eligible
    return dict(overlap_px=int(cover.sum()), eligible_overlap_px=int(eligible.sum()),
                original_agree_px=int(raw.sum()), closed_region_px=int(closed.sum()),
                closing_added_px=int((closed & ~raw).sum()),
                note='Local correlation is not proof of duplication; masks may remove scientific data.')


def measure(packet, text_regions=None, source_root=None):
    """No writes; all outcomes retain the input candidate. Coordinates are native pixels."""
    started = time.monotonic()
    result = dict(schema=SCHEMA, candidate_id=packet.get('id'), status='unavailable', note=NOTE,
                  config=deepcopy(CONFIG), code_sha=code_sha(), panels=[], artifacts=[])
    arrays = []
    try:
        import cv2
        result['engine'] = dict(name='SIFT', opencv=cv2.__version__, numpy=np.__version__)
        panels = packet.get('panels', [])
        if len(panels)!=2:
            raise ValueError('Diagnostics require exactly two candidate images; clone/group contracts are unchanged')
        stats = packet.get('measurements') or {}
        matrix = np.asarray(stats.get('affine'),dtype=float)
        if matrix.shape!=(2,3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:,:2]))<1e-12:
            raise ValueError('Saved affine is missing, nonfinite or singular')
        flip = bool(stats.get('flip'))
        result.update(saved_transform=matrix.tolist(), flip=flip)
        texts=[]
        for i,p in enumerate(panels):
            path=Path(p['path']); expected=p.get('sha256')
            if not expected or not path.is_file() or file_sha(path)!=expected:
                raise ValueError(f'Candidate {i+1}: missing source or archived hash mismatch')
            with Image.open(path) as im:
                rgb=np.array(im.convert('RGB'))
            arrays.append(rgb)
            from .text_regions import policy, support_eligibility, encode_mask
            if text_regions is not None:
                texts.append(deepcopy(text_regions[i]))
            elif policy('transformed') == 'off':
                texts.append(_text_regions(p,source_root))
            else:
                shared = support_eligibility(stats, 'transformed', 'a' if i==0 else 'b')
                if shared.reason or shared.mask is None:
                    raise ValueError(f'Shared text localization unavailable: {shared.reason}')
                saved = dict(shared.record, mask_bits=encode_mask(shared.mask))
                texts.append(dict(status='measured', shared_localization=True, record=saved,
                                  engine='craft', boxes=[], sources=[]))
            result['panels'].append(dict(uid=p['uid'], sha256=expected, path=str(path),
                                         width=rgb.shape[1],height=rgb.shape[0]))
        masks=[]; grays=[]; features=[]
        det=cv2.SIFT_create()
        for i,rgb in enumerate(arrays):
            mask, record = _mask(rgb,texts[i],cv2)
            result['panels'][i]['mask']=record
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            result['panels'][i]['segmentation']=_segments(gray)
            if i==1 and flip:
                gray=np.ascontiguousarray(np.fliplr(gray)); mask=np.ascontiguousarray(np.fliplr(mask))
            masks.append(mask); grays.append(gray)
            features.append(_features(gray,mask,det,cv2,strict=bool(texts[i].get('shared_localization'))))
            result['panels'][i]['keypoints']=len(features[-1][0])
            result['panels'][i]['eligible_keypoints']=int(features[-1][2].sum())
        pairs=_pairs(*features,cv2)
        rows=_support(pairs,*features,matrix,arrays[1].shape[1],flip)
        result['correspondences']=rows
        result['saved_support']=dict(tentative_pairs=len(rows),
            supporting_pairs=sum(r['supports_saved'] for r in rows),
            eligible_supporting_pairs=sum(r['supports_saved'] and r['eligible'] for r in rows),
            note='Recomputed correspondences, not the historical detector keypoint list.')
        masked_pairs=_pairs(*features,cv2,masked=True)
        independent=dict(status='insufficient_correspondences', tentative_pairs=len(masked_pairs),
                         transform=None, inliers=None, correspondences=[])
        if len(masked_pairs)>=4:
            pa=np.float32([features[0][0][a].pt for a,b in masked_pairs])
            pb=np.float32([features[1][0][b].pt for a,b in masked_pairs])
            fitted, inliers=cv2.estimateAffinePartial2D(pa,pb,method=cv2.RANSAC,
                                                       ransacReprojThreshold=CONFIG['reprojection_px'])
            if fitted is not None and inliers is not None:
                independent.update(status='measured',transform=fitted.tolist(),inliers=int(inliers.sum()),
                    correspondences=[dict(a=a.tolist(),b=[float(arrays[1].shape[1]-1-b[0]) if flip else float(b[0]),float(b[1])],
                                          inlier=bool(ok)) for a,b,ok in zip(pa,pb,inliers.ravel())])
            else:
                independent['status']='fit_failed'
        result['independent_masked_fit']=independent
        result['agreement']=_agreement(grays,masks,matrix,cv2)
        cell_pairs={}
        for row in rows:
            if not row['supports_saved']: continue
            a,b=(_cell_index(row[s],result['panels'][i]['segmentation']['cells']) for i,s in enumerate(('a','b')))
            if a is None or b is None: continue
            record=cell_pairs.setdefault((a,b),dict(a=a,b=b,supporting_pairs=0,eligible_supporting_pairs=0))
            record['supporting_pairs']+=1
            record['eligible_supporting_pairs']+=int(row['eligible'])
        result['cell_pairs']=list(cell_pairs.values())
        for p in panels:
            if file_sha(p['path'])!=p['sha256']:
                raise ValueError('Source changed during measurement')
        result['status']='measured'
        limitations=[]
        for p in result['panels']:
            m=p['mask']
            if m['eligible_fraction']<CONFIG['minimum_eligible_fraction']:
                limitations.append('Excessive masking: retain original evidence')
            if m['chrome_status']!='measured': limitations.append(m['note'])
            if m['text']['status']!='measured': limitations.append('Text detection unavailable or failed')
            if p['segmentation']['status']!='measured': limitations.append('Segmentation incomplete; use parent evidence')
        if limitations: result['status']='inconclusive'
        result['limitations']=sorted(set(limitations))
        # Private arrays are consumed only by the explicit artifact writer.
        return result, arrays, masks
    except Exception as exc:
        result['status']='unavailable'
        result['reason']=f'{type(exc).__name__}: {exc}'
        return result, [], []
    finally:
        result['wall_seconds']=round(time.monotonic()-started,3)


def _render(result, arrays, masks, destination):
    artifacts=[]
    def save(im, role, side, **extra):
        temp=destination/f'{role}_{side}.png'
        im.save(temp)
        sha=file_sha(temp); target=destination/f'{sha}.png'
        temp.replace(target)
        artifacts.append(dict(role=role,side=side,sha256=sha,file=target.name,**extra))
    for i,rgb in enumerate(arrays):
        side='ab'[i]; original=Image.fromarray(rgb)
        save(original,'original',side)
        mask=np.fliplr(masks[i]) if i==1 and result['flip'] else masks[i]
        tinted=rgb.copy(); tinted[mask>0]=(0.45*tinted[mask>0]+0.55*np.array([255,160,0])).astype(np.uint8)
        save(Image.fromarray(tinted),'furniture',side)
        for role in ('matched_points','content_support'):
            im=original.copy(); draw=ImageDraw.Draw(im)
            for row in result['correspondences']:
                if not row['supports_saved'] or (role=='content_support' and not row['eligible']): continue
                x,y=row[side]; color='lime' if row['eligible'] else 'orange'
                draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
            save(im,role,side)
        cells=result['panels'][i]['segmentation']['cells']
        for n,c in enumerate(cells):
            save(original.crop(c['box']),f'cell_{n}',side,cell=n,box=c['box'])
    return artifacts


def generate(packet_path, output, source_root=None):
    packet_path,output=Path(packet_path),Path(output)
    packet_bytes=packet_path.read_bytes(); packet=json.loads(packet_bytes)
    # Production evidence references hash canonical JSON, not formatted file bytes.
    packet_sha=digest(packet)
    result,arrays,masks=measure(packet,source_root=source_root)
    result['packet_sha256']=packet_sha
    identity={k:result.get(k) for k in ('schema','candidate_id','packet_sha256','config','code_sha',
                                       'saved_transform','flip','engine','panels')}
    key=digest(identity); result['key']=key
    destination=output/key; destination.mkdir(parents=True,exist_ok=True)
    result['artifacts']=_render(result,arrays,masks,destination)
    content=json.dumps(result,indent=2,allow_nan=False)
    atomic_write_text(destination/'diagnostic.json',content)
    atomic_write_text(output/f'{packet_sha}.json',json.dumps(dict(key=key,sha256=file_sha(destination/'diagnostic.json'))))
    return result


def load_sidecar(root, packet_sha, candidate_id=None):
    """Bounded read of an explicit packet reference, never a scan or regeneration."""
    if not isinstance(packet_sha,str) or len(packet_sha)!=64 or any(c not in '0123456789abcdef' for c in packet_sha):
        raise ValueError('Invalid packet hash')
    base=Path(root)/'.image_track/content_support'
    pointer=json.loads((base/f'{packet_sha}.json').read_text())
    key=pointer['key']
    if len(key)!=64 or any(c not in '0123456789abcdef' for c in key): raise ValueError('Invalid diagnostic key')
    path=(base/key/'diagnostic.json').resolve()
    if not path.is_relative_to(base.resolve()) or file_sha(path)!=pointer['sha256']:
        raise ValueError('Diagnostic integrity mismatch')
    result=json.loads(path.read_text())
    if result['packet_sha256']!=packet_sha or result['key']!=key or (candidate_id and result['candidate_id']!=candidate_id):
        raise ValueError('Diagnostic identity mismatch')
    return result,path.parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-root',type=Path,help='Optional corpus root for hash-verified PDF text geometry')
    args=parser.parse_args()
    result=generate(args.packet,args.output,args.source_root)
    print(json.dumps({k:result.get(k) for k in ('candidate_id','status','reason','key','saved_support','limitations','wall_seconds')},indent=2))


if __name__=='__main__': main()

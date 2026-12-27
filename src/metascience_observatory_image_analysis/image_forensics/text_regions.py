"""Persistent, image-scoped text geometry. Localization never changes pixels.

The cache is disposable; records copied into a run are its immutable evidence.
No recognition, network downloads, match boxes, or host-package imports.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import os
import time
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..atomicio import atomic_write_text, file_lock
from .search_checkpoint import array_hash

VERSION = 1
CONFIG = dict(text_threshold=.7, link_threshold=.4, low_text=.4,
              magnification=2., canvas=1600, rotations=[0, 90], max_mask_fraction=.25)
# Operator-approved rollout on 2026-09-24. Enabling exclusion does not certify
# scientific acceptance; the acceptance ledger below remains independent.
DEFAULT_POLICY = 'enforce'
# Filled only by separately measured consumer acceptance. No unit-test promotion.
ACCEPTED_CONSUMERS: frozenset[str] = frozenset()
CONSUMERS = ('transformed', 'perceptual', 'clones', 'overlap', 'channels',
             'match_control', 'frequency', 'seams', 'cross_paper')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def signature(execution=None):
    from ..compute.devices import resolve
    execution = execution or resolve('craft')
    path = model_path()
    try:
        package = importlib.metadata.version('easyocr')
    except importlib.metadata.PackageNotFoundError:
        package = None
    libraries = {}
    for name in ('torch', 'numpy', 'opencv-python', 'opencv-python-headless'):
        try:
            libraries[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libraries[name] = None
    return dict(version=VERSION, engine='craft', package=package, config=CONFIG,
                device=execution.device, execution=execution.identity(), libraries=libraries,
                model_sha256=_weights_hash(str(path), path.stat().st_mtime_ns, path.stat().st_size)
                if path.is_file() else None,
                implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


@lru_cache(maxsize=8)
def _weights_hash(path, mtime, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_path():
    return Path(os.environ.get('METASCIENCE_CRAFT_WEIGHTS',
                               str(Path.home()/'.EasyOCR/model/craft_mlt_25k.pth')))


def policy(consumer, mode=None):
    mode = mode or os.environ.get('METASCIENCE_TEXT_EXCLUSION', DEFAULT_POLICY)
    if mode not in ('off', 'diagnostic', 'validated', 'enforce'):
        raise ValueError('text exclusion must be off, diagnostic, validated or enforce')
    if consumer not in CONSUMERS:
        raise ValueError(f'Unknown text consumer: {consumer}')
    return ('enforce' if consumer in ACCEPTED_CONSUMERS else 'diagnostic') if mode == 'validated' else mode


def rollout_status():
    return dict(default_policy=DEFAULT_POLICY,
                policies={consumer: policy(consumer) for consumer in CONSUMERS},
                accepted_consumers=sorted(ACCEPTED_CONSUMERS),
                scientific_acceptance='complete' if set(CONSUMERS) <= ACCEPTED_CONSUMERS else 'incomplete')


@dataclass(frozen=True)
class PreparedImage:
    pixels: np.ndarray
    pixel_sha256: str
    source: dict

    @classmethod
    def from_bgr(cls, pixels, source=None):
        if pixels is None:
            raise ValueError('pixels_unavailable')
        value = np.array(pixels, dtype=np.uint8, order='C', copy=True)
        if value.ndim == 2:
            value = np.repeat(value[:, :, None], 3, axis=2)
        if value.ndim != 3 or value.shape[2] != 3 or not value.size:
            raise ValueError('invalid_image_shape')
        value.setflags(write=False)
        return cls(value, array_hash(value), dict(source or {}))


def rasterize(polygons, shape):
    import cv2
    result = np.zeros(shape, np.uint8)
    for polygon in polygons:
        pts = np.asarray(polygon, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
            raise ValueError('invalid_text_polygon')
        pts = np.clip(pts, [0, 0], [shape[1]-1, shape[0]-1])
        cv2.fillPoly(result, [np.rint(pts).astype(np.int32)], 1)
    return result.astype(bool)


def encode_mask(mask):
    return base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode('ascii')


def decode_mask(record):
    w, h = record['size']
    if (type(w) is not int or type(h) is not int or w < 1 or h < 1 or w*h > 200_000_000):
        raise ValueError('invalid_text_mask_dimensions')
    expected = (w*h+7)//8
    decompressor = zlib.decompressobj()
    payload = decompressor.decompress(base64.b64decode(record['mask_bits'], validate=True), expected+1)
    if len(payload) != expected or not decompressor.eof or decompressor.unused_data:
        raise ValueError('text_mask_size_mismatch')
    mask = np.unpackbits(np.frombuffer(payload, np.uint8))[:w*h].reshape(h, w).astype(bool)
    if array_hash(mask) != record['mask_sha256']:
        raise ValueError('text_mask_hash_mismatch')
    fraction = float(record.get('mask_fraction', mask.mean()))
    if not np.isfinite(fraction) or abs(float(mask.mean())-fraction) > 1e-12:
        raise ValueError('text_mask_fraction_mismatch')
    return mask


def _adjust_polygons(polys, ratio_w, ratio_h, ratio_net=2):
    # EasyOCR 1.7.2 stacks ragged polygons, which NumPy 2 refuses. The original
    # operation is independent scaling, not stacking or altered localization.
    return [None if p is None else np.asarray(p)*[ratio_w*ratio_net, ratio_h*ratio_net] for p in polys]


def _det_boxes_core(textmap, linkmap, text_threshold, link_threshold, low_text, estimate_num_chars=False):
    """EasyOCR 1.7.2 `craft_utils.getDetBoxes_core`, with each component's
    work confined to its own bounding box (plus the dilation margin).

    The original allocated, filled, masked and scanned a FULL-SIZE map for
    every connected component -- half of each CRAFT call on the RTX 5090
    (45 of 93 ms), on CPU and GPU alike. Every pixel it reads or writes for
    component k lies in that box: `labels == k` only inside the component's
    stats rectangle, the dilation is applied to the [sy:ey, sx:ex] slice
    only, and outside it the map is zero. Restricted to the box, the maximum
    is over the same pixels, the dilation sees the same values, and
    `np.where` lists the same points in the same row-major order, so
    `minAreaRect` and every box are identical (compared exactly in tests and
    by `compute-calibrate`'s mask check). The character-count variant, which
    this detector never requests, keeps the original."""
    import math
    import cv2
    if estimate_num_chars:
        from easyocr import craft_utils
        return craft_utils._metascience_original_det_boxes_core(
            textmap, linkmap, text_threshold, link_threshold, low_text, estimate_num_chars)
    linkmap = linkmap.copy()
    textmap = textmap.copy()
    img_h, img_w = textmap.shape
    ret, text_score = cv2.threshold(textmap, low_text, 1, 0)
    ret, link_score = cv2.threshold(linkmap, link_threshold, 1, 0)
    text_score_comb = np.clip(text_score + link_score, 0, 1)
    nLabels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        text_score_comb.astype(np.uint8), connectivity=4)
    link_only = np.logical_and(link_score == 1, text_score == 0)
    det, mapper = [], []
    for k in range(1, nLabels):
        size = stats[k, cv2.CC_STAT_AREA]
        if size < 10:
            continue
        x, y = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
        w, h = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        inside = labels[y:y + h, x:x + w] == k
        if np.max(textmap[y:y + h, x:x + w][inside]) < text_threshold:
            continue
        mapper.append(k)
        niter = int(math.sqrt(size * min(w, h) / (w * h)) * 2)
        sx, ex, sy, ey = x - niter, x + w + niter + 1, y - niter, y + h + niter + 1
        if sx < 0:
            sx = 0
        if sy < 0:
            sy = 0
        if ex >= img_w:
            ex = img_w
        if ey >= img_h:
            ey = img_h
        segmap = np.zeros((ey - sy, ex - sx), dtype=np.uint8)
        segmap[labels[sy:ey, sx:ex] == k] = 255
        segmap[link_only[sy:ey, sx:ex]] = 0                     # remove link area
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1 + niter, 1 + niter))
        segmap = cv2.dilate(segmap, kernel)
        rows, cols = np.where(segmap != 0)
        np_contours = np.roll(np.array((rows + sy, cols + sx)), 1, axis=0).transpose().reshape(-1, 2)
        rectangle = cv2.minAreaRect(np_contours)
        box = cv2.boxPoints(rectangle)
        w, h = np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])
        box_ratio = max(w, h) / (min(w, h) + 1e-5)
        if abs(1 - box_ratio) <= 0.1:
            l, r = min(np_contours[:, 0]), max(np_contours[:, 0])
            t, b = min(np_contours[:, 1]), max(np_contours[:, 1])
            box = np.array([[l, t], [r, t], [r, b], [l, b]], dtype=np.float32)
        startidx = box.sum(axis=1).argmin()
        box = np.roll(box, 4 - startidx, 0)
        det.append(np.array(box))
    return det, labels, mapper


def _install_det_boxes_core():
    from easyocr import craft_utils
    if not hasattr(craft_utils, "_metascience_original_det_boxes_core"):
        craft_utils._metascience_original_det_boxes_core = craft_utils.getDetBoxes_core
    craft_utils.getDetBoxes_core = _det_boxes_core


def _test_net_on_device(canvas_size, mag_ratio, net, image, text_threshold, link_threshold, low_text,
                        poly, device):
    """EasyOCR 1.7.2 `detection.test_net` for one image on an accelerator,
    with `normalizeMeanVariance` (and the HWC->CHW transpose) done on the
    device: ~10 ms of CPU per call (2026-10-01 profile, 55 ms per call).
    The resized canvas is float32 already; subtracting and dividing by the
    same float32 constants are single correctly rounded IEEE operations on
    both sides, so the network sees bit-identical input. The score maps come
    back in one copy instead of two. Everything else is EasyOCR's own code."""
    import cv2
    import torch
    from easyocr import detection
    from easyocr.craft_utils import getDetBoxes
    from easyocr.imgproc import resize_aspect_ratio
    img_resized, target_ratio, size_heatmap = resize_aspect_ratio(
        image, canvas_size, interpolation=cv2.INTER_LINEAR, mag_ratio=mag_ratio)
    ratio_h = ratio_w = 1 / target_ratio
    mean = np.array([0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0], dtype=np.float32)
    variance = np.array([0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0], dtype=np.float32)
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(img_resized, dtype=np.float32)).to(device)
        x = (x - torch.from_numpy(mean).to(device)) / torch.from_numpy(variance).to(device)
        x = x.permute(2, 0, 1).unsqueeze(0).contiguous()
        y, feature = net(x)
        out = y[0].cpu().numpy()
    score_text = np.ascontiguousarray(out[:, :, 0])
    score_link = np.ascontiguousarray(out[:, :, 1])
    boxes, polys, mapper = getDetBoxes(score_text, score_link, text_threshold, link_threshold,
                                       low_text, poly, False)
    boxes = detection.adjustResultCoordinates(boxes, ratio_w, ratio_h)
    polys = detection.adjustResultCoordinates(polys, ratio_w, ratio_h)
    for k in range(len(polys)):
        if polys[k] is None:
            polys[k] = boxes[k]
    return [boxes], [polys]


class CraftDetector:
    def __init__(self, threads=4, device='cpu'):
        import torch
        import easyocr
        import easyocr.detection
        path = model_path()
        if path.name != 'craft_mlt_25k.pth':
            raise ValueError('CRAFT weights must use the canonical craft_mlt_25k.pth filename')
        if not path.is_file():
            raise FileNotFoundError('CRAFT weights unavailable; install explicitly')
        torch.set_num_threads(max(1, threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            if torch.get_num_interop_threads() != 1:
                raise
        easyocr.detection.adjustResultCoordinates = _adjust_polygons
        _install_det_boxes_core()
        self.device = device
        if device.startswith('cuda'):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        self.reader = easyocr.Reader(['en'], gpu=False if device == 'cpu' else device, recognizer=False,
                                    model_storage_directory=str(path.parent),
                                    download_enabled=False, verbose=False)
        self.torch = torch

    def __call__(self, bgr):
        from easyocr.detection import test_net
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        width = rgb.shape[1]
        polygons = []
        with self.torch.inference_mode():
            for turns in (0, 1):
                view = np.ascontiguousarray(np.rot90(rgb, turns))
                # CUDA only: Metal compiles with fast math, whose division is
                # not guaranteed correctly rounded, so MPS keeps EasyOCR's own.
                net = _test_net_on_device if self.device.startswith('cuda') else test_net
                _, groups = net(CONFIG['canvas'], CONFIG['magnification'],
                                self.reader.detector, view, CONFIG['text_threshold'],
                                CONFIG['link_threshold'], CONFIG['low_text'], True, self.device)
                for polygon in groups[0]:
                    p = np.asarray(polygon, dtype=float).reshape(-1, 2)
                    if turns:
                        p = np.column_stack([width-1-p[:, 1], p[:, 0]])
                    polygons.append(p.tolist())
        return polygons


class TextRegionStore:
    def __init__(self, root=None, detector=None, engine_signature=None):
        from ..compute.devices import cache_root
        self.root = Path(root or os.environ.get('METASCIENCE_TEXT_CACHE') or cache_root().parent/'text-regions')
        self.detector = detector
        self.signature = engine_signature if engine_signature is not None else signature()

    def lookup(self, pixel_sha256):
        """Read a verified reusable result without importing an inference runtime."""
        key = digest([pixel_sha256, self.signature])
        path = self.root/key[:2]/(key+'.json')
        try:
            record = json.loads(path.read_text())
            if (record['key'] != key or record['pixel_sha256'] != pixel_sha256
                    or record.get('provenance') != self.signature or record.get('status') != 'measured'):
                return None
            decode_mask(record)
            return record
        except (OSError, ValueError, TypeError, OverflowError, KeyError, zlib.error):
            return None

    def localize(self, image: PreparedImage):
        key = digest([image.pixel_sha256, self.signature])
        path = self.root/key[:2]/(key+'.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with file_lock(path.with_suffix('.lock')):
            record = self.lookup(image.pixel_sha256)
            lookup_seconds = time.monotonic()-started
            if record is not None:
                return record, dict(cache_hit=True, seconds=time.monotonic()-started,
                                    cache_lookup_seconds=lookup_seconds, localization_seconds=0.)
            localization_started = time.monotonic()
            h, w = image.pixels.shape[:2]
            record = dict(schema_version=VERSION, key=key, pixel_sha256=image.pixel_sha256,
                          size=[w, h], provenance=self.signature, polygons=[])
            try:
                if self.detector is None:
                    self.detector = CraftDetector(device=self.signature.get('device', 'cpu'))
                polygons = self.detector(image.pixels)
                mask = rasterize(polygons, (h, w))
                record.update(status='measured', reason='text_localized' if polygons else 'no_text_detected',
                              polygons=polygons, mask_fraction=float(mask.mean()),
                              mask_bits=encode_mask(mask), mask_sha256=array_hash(mask))
                atomic_write_text(path, json.dumps(record, allow_nan=False))
            except Exception as exc:
                record.update(status='unavailable', reason=f'{type(exc).__name__}: {exc}')
                # Failed attempts belong to the run, not the reusable cache.
            return record, dict(cache_hit=False, seconds=time.monotonic()-started,
                                cache_lookup_seconds=lookup_seconds,
                                localization_seconds=time.monotonic()-localization_started)

    @staticmethod
    def retain(record, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        content = json.dumps(record, sort_keys=True, allow_nan=False)
        sha = hashlib.sha256(content.encode()).hexdigest()
        path = directory/(sha+'.json')
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('Existing immutable localization artifact is corrupt')
        if not path.exists():
            atomic_write_text(path, content)
        return dict(file=path.name, sha256=sha, key=record['key'])


class Eligibility:
    """A valid localization plus a particular consumer's explicit policy."""
    def __init__(self, record, consumer, mode=None):
        self.record, self.consumer = record, consumer
        self.mode = policy(consumer, mode)
        self.mask = None
        self.reason = None
        if self.mode == 'off':
            return
        if not record or record.get('status') != 'measured':
            self.reason = 'text_localization_unavailable'
        else:
            try:
                self.mask = decode_mask(record)
                if float(self.mask.mean()) > CONFIG['max_mask_fraction']:
                    self.reason = 'excessive_text_mask'
            except (ValueError, TypeError, KeyError, zlib.error) as exc:
                self.reason = f'invalid_text_mask:{exc}'

    def require(self):
        if self.mode == 'enforce' and self.reason:
            raise TextExclusionIncomplete(self.reason)

    def valid(self, radius=0, *, shape=None, flip=False):
        import cv2
        self.require()
        if self.mode != 'enforce' or self.mask is None:
            return None
        mask = self.mask.astype(np.uint8)
        if shape is not None and tuple(shape) != mask.shape:
            # Area interpolation preserves any text contributing to a downsample.
            mask = (cv2.resize(mask.astype(np.float32), (shape[1], shape[0]),
                               interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        if flip:
            mask = np.ascontiguousarray(mask[:, ::-1])
        r = int(np.ceil(radius))
        if r:
            mask = cv2.dilate(mask, np.ones((2*r+1, 2*r+1), np.uint8))
        return mask == 0

    def keypoints(self, keys, descriptors, *, flip=False):
        self.require()
        if self.mode != 'enforce' or self.mask is None or not keys:
            return keys, descriptors
        import cv2
        mask = self.mask[:, ::-1] if flip else self.mask
        integral = cv2.integral(mask.astype(np.uint8))
        h, w = mask.shape
        keep = []
        for i, kp in enumerate(keys):
            x, y = kp.pt
            r = int(np.ceil(3*kp.size))
            x0, y0 = max(0, int(x)-r), max(0, int(y)-r)
            x1, y1 = min(w, int(x)+r+1), min(h, int(y)+r+1)
            if 0 <= x < w and 0 <= y < h and integral[y1,x1]-integral[y0,x1]-integral[y1,x0]+integral[y0,x0] == 0:
                keep.append(i)
        return [keys[i] for i in keep], descriptors[keep] if descriptors is not None else None

    def ledger(self):
        return dict(consumer=self.consumer, policy=self.mode, applied=self.mode == 'enforce' and not self.reason,
                    status='incomplete' if self.reason else 'measured' if self.mask is not None else 'not_measured',
                    reason=self.reason, localization_key=(self.record or {}).get('key'),
                    mask_fraction=(self.record or {}).get('mask_fraction'))


class TextExclusionIncomplete(RuntimeError):
    pass


def pair_diagnostic(a, b, points, *, flip=False):
    """Retained full-panel geometry, never a second localization or a verdict."""
    def public(e):
        return {k: v for k, v in (e.record or {}).items() if k != 'mask_bits'} | {'eligibility': e.ledger()}
    result = dict(version=VERSION, policy=a.mode, a=public(a), b=public(b),
                  status='measured' if a.mask is not None and b.mask is not None else 'not_measured',
                  reason='pre_detection_text_localization', demote=False, would_demote=False)
    if not points or result['status'] != 'measured':
        return result
    hits = []
    for side, e in [('a', a), ('b', b)]:
        p = np.asarray(points[side], dtype=float).copy()
        h, w = e.mask.shape
        if side == 'b' and flip:
            p[:, 0] = w-1-p[:, 0]
        valid = np.isfinite(p).all(axis=1) & (p[:,0]>=0) & (p[:,0]<w) & (p[:,1]>=0) & (p[:,1]<h)
        selected = np.zeros(len(p), bool)
        indices = p[valid].astype(int)
        selected[valid] = e.mask[indices[:,1],indices[:,0]]
        hits.append(selected)
    result.update(n_inliers=len(hits[0]), text_inliers_both=int((hits[0]&hits[1]).sum()),
                  nontext_inliers=int((~hits[0]&~hits[1]).sum()))
    return result


def require_spatial_eligibility(consumer, *masks):
    """Public raw-array consumers cannot silently bypass an activated policy."""
    if policy(consumer) == 'enforce' and any(mask is None for mask in masks):
        raise TextExclusionIncomplete(f'{consumer}:required_spatial_eligibility_missing')


def support_eligibility(stats, consumer, side):
    """Decode retained geometry for ancillary measurements, without OCR.

    Compact candidate records omit the bitmap payload. Reconstructing its exact
    raster is allowed only when it matches the retained bitmap's cryptographic
    hash; historical/changed geometry becomes unavailable, never an empty mask.
    """
    record = dict(((stats.get('text_support') or {}).get(side)) or {})
    if record.get('status') == 'measured' and 'mask_bits' not in record:
        try:
            w, h = record['size']
            mask = rasterize(record['polygons'], (h,w))
            if array_hash(mask) != record['mask_sha256']:
                raise ValueError('retained_polygon_raster_mismatch')
            record['mask_bits'] = encode_mask(mask)
        except (KeyError, ValueError, TypeError) as exc:
            record = dict(status='unavailable', reason=f'retained_text_geometry_unavailable:{exc}')
    return Eligibility(record, consumer)

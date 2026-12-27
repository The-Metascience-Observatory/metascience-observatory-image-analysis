"""Transform-aware, multi-result clone search. Results are candidates, not verdicts.

All reported geometry is in the input image's coordinates. A/B are arbitrary
display labels; this instrument cannot establish which region came first.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

VERSION = "3"
SCALE_RANGE = (0.25, 4.0)
PYRAMID = (1.0, 2 ** -0.5, 0.5, 2 ** -1.5, 0.25)


def _polygon(mask, cv2):
    contours, _ = cv2.findContours(np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    points = np.concatenate(contours)
    hull = cv2.convexHull(points)
    return cv2.approxPolyDP(hull, 1.0, True).reshape(-1, 2).astype(float).tolist()


def _region(mask, label, cv2):
    from .clone_regions import RegionMask
    compact = isinstance(mask, RegionMask)
    pixels = mask.pixels if compact else np.asarray(mask, dtype=np.uint8)
    ox, oy = (mask.x, mask.y) if compact else (0, 0)
    x, y, width, height = cv2.boundingRect(pixels)
    return {"role": label, "bbox": [x+ox, y+oy, x+width+ox, y+height+oy],
            "polygon": [[px+ox, py+oy] for px, py in _polygon(pixels, cv2)],
            "area_px": int(np.count_nonzero(pixels))}


def _verify(gray, matrix, points, cv2, *, verifier=None):
    from .clone_regions import RegionVerifier
    return (verifier or RegionVerifier(gray, cv2))(matrix, points)


def _models(src, dst, cv2, *, mirrored=False, width=0):
    """Peel independent transforms. No first-hit or fixed model-count cap."""
    src, dst = np.float32(src), np.float32(dst)
    while len(src) >= 6:
        matrix, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0,
            maxIters=3000, confidence=0.999, refineIters=10)
        if matrix is None or mask is None:
            break
        keep = mask.ravel().astype(bool)
        if keep.sum() < 6:
            break
        support = dst[keep].copy()
        source_support = src[keep]
        n = int(keep.sum())
        src, dst = src[~keep], dst[~keep]
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if not SCALE_RANGE[0] - 0.01 <= scale <= SCALE_RANGE[1] + 0.01:
            continue
        if abs(cv2.contourArea(cv2.convexHull(source_support))) < 16:
            continue
        if mirrored:
            matrix = np.array([[-1., 0., width - 1.], [0., 1., 0.],
                               [0., 0., 1.]]) @ np.vstack([matrix, [0, 0, 1]])
            matrix = matrix[:2]
            support[:, 0] = width - 1 - support[:, 0]
        yield matrix, support, n


class EngineNotSearched(Exception):
    """One proposal engine had nothing it could search: a NAMED outcome.

    Raised only for deterministic causes. The engine is recorded as completed
    with `searched: False` and the reason, the other engines still run, and the
    search stays cacheable -- recording it as a failure made every rerun repeat
    every dense engine and fail identically (2026-10-01).
    """
    def __init__(self, reason, detail, *, pass_='all'):
        super().__init__(f'{reason}: {detail}')
        self.reason, self.detail, self.pass_ = reason, detail, pass_


def _keypoint_models(gray, cv2, allowed=None):
    detector = cv2.SIFT_create(contrastThreshold=0.005, edgeThreshold=15)
    keys, desc = detector.detectAndCompute(gray, None)
    def select(keys, descriptors, reflected=False):
        if descriptors is None or allowed is None:
            return keys, descriptors
        keep = []
        for i, key in enumerate(keys):
            x, y = key.pt
            if reflected: x = gray.shape[1]-1-x
            radius = int(np.ceil(3*key.size))
            x0,y0=max(0,int(x)-radius),max(0,int(y)-radius)
            x1,y1=min(gray.shape[1],int(x)+radius+1),min(gray.shape[0],int(y)+radius+1)
            if allowed[y0:y1,x0:x1].all(): keep.append(i)
        from .eligibility_audit import features
        features('clone_keypoints', keys, keep, gray.shape, reflected=reflected)
        if len(keep) < 6 and len(keep) < len(keys):
            # Deterministic for these pixels and this mask: rerunning cannot
            # add features, so this is a named no-search outcome, not a failure.
            raise EngineNotSearched(
                'insufficient_nontext_keypoints',
                f'{len(keep)} of {len(keys)} SIFT features lie outside text regions; '
                'a keypoint correspondence needs 6', pass_='reflected' if reflected else 'all')
        return [keys[i] for i in keep], descriptors[keep]
    keys, desc = select(keys, desc)
    if desc is None or len(keys) < 6:
        return
    pts = np.float32([k.pt for k in keys])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for mirror in (False, True):
        image = np.ascontiguousarray(gray[:, ::-1]) if mirror else gray
        other, descriptors = detector.detectAndCompute(image, None) if mirror else (keys, desc)
        if mirror:
            other, descriptors = select(other, descriptors, True)
        if descriptors is None:
            continue
        other_pts = np.float32([k.pt for k in other])
        src, dst = [], []
        for i, matches in enumerate(matcher.knnMatch(desc, descriptors, k=min(16, len(other)))):
            usable = []
            for m in matches:
                point = other_pts[m.trainIdx].copy()
                if mirror:
                    point[0] = gray.shape[1] - 1 - point[0]
                if np.linalg.norm(point - pts[i]) >= 8:
                    usable.append(m)
            if len(usable) < 2:
                continue
            # Multiple near-identical partners are allowed: three cloned regions
            # must not fail the usual unique-best-neighbour ratio test.
            reference = max(usable[-1].distance, 1e-6)
            for m in usable[:-1]:
                if m.distance <= 0.72 * reference:
                    src.append(pts[i]); dst.append(other_pts[m.trainIdx])
        if src:
            yield from _models(src, dst, cv2, mirrored=mirror, width=gray.shape[1])


def _dense_models(gray, cv2, allowed=None):
    """Multiscale rotation/reflection-invariant local moment correspondences.

The sampled lattice is recorded as a search limitation. It complements SIFT;
neither the lattice nor a descriptor nearest-neighbour shortlist is exhaustive
over every possible region correspondence.
"""
    from scipy.spatial import cKDTree
    from .copy_move_dense import _feature_field, _zernike_bank
    original_width = gray.shape[1]
    base_scale = min(1., 900 / max(gray.shape))
    if base_scale < 1:
        gray = cv2.resize(gray, (round(gray.shape[1] * base_scale), round(gray.shape[0] * base_scale)), interpolation=cv2.INTER_AREA)
    points, descriptors = [], []
    for scale in PYRAMID:
        h, w = (max(1, int(round(v * scale))) for v in gray.shape)
        if min(h, w) < 24:
            continue
        resized = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        hi = resized - cv2.GaussianBlur(resized, (0, 0), 2.0)
        field, margin = _feature_field(hi, _zernike_bank())
        yy, xx = np.mgrid[margin:h-margin:4, margin:w-margin:4]
        if not yy.size:
            continue
        values = field[yy, xx].reshape(-1, field.shape[-1])
        norms = np.linalg.norm(values, axis=1)
        valid = norms > 1e-5
        if allowed is not None:
            from .sample_validity import resize_valid, neighborhood
            safe = neighborhood(resize_valid(allowed, resized.shape), margin+8)
            from .eligibility_audit import grid
            grid('clone_multiscale_centers', safe, {'radius':margin+8,'units':'grid pixels'})
            valid &= safe[yy, xx].ravel()
        points.append(np.column_stack([xx.ravel(), yy.ravel()])[valid] / (scale * base_scale))
        descriptors.append(values[valid] / norms[valid, None])
    if not points:
        return
    pts, features = np.concatenate(points), np.concatenate(descriptors)
    if len(pts) < 8:
        return
    tree = cKDTree(features)
    # Stream queries so the result matrix never grows with the whole inventory.
    # The query point is excluded by INDEX, never by position in the answer.
    # A bit-identical descriptor ties at distance 0 and cKDTree then returns
    # either twin first (50% on random duplicated rows), so dropping column
    # 0 would discard the true partner half the time. MEASURED 2026-10-01:
    # the FFT fields of four images (one synthetic exact paste, BioFors
    # 471/020001, 379/020000, 65/060201) held no bit-identical twins, and
    # the yielded models were identical before and after this change -- the
    # rule must not depend on that. One extra neighbour keeps the same 11
    # partners when the query is not first. Neighbours do not depend on the
    # reflection, so the tree is queried once for both passes (12% faster).
    partners = min(12, len(pts)) - 1
    k = min(partners + 2, len(pts))
    src, dst = [], []
    for start in range(0, len(pts), 1024):
        dist, indices = tree.query(features[start:start+1024], k=k)
        for local, (ds, js) in enumerate(zip(dist, indices)):
            i = start + local
            kept = 0
            for distance, j in zip(ds, js):
                if j == i:
                    continue
                if kept == partners:
                    break
                kept += 1
                if distance > 0.15 or np.linalg.norm(pts[j] - pts[i]) < 12:
                    continue
                src.append(pts[i]); dst.append(pts[j])
    unmirrored = dst
    for mirror in (False, True):
        if mirror:
            dst = [np.array([original_width - 1 - p[0], p[1]]) for p in unmirrored]
        if src:
            yield from _models(src, dst, cv2, mirrored=mirror, width=original_width)
            src_array, dst_array = np.asarray(src), np.asarray(dst)
            for shift in ((0,0),(48,0),(0,48),(48,48)):
                tiles = np.floor((src_array + shift) / 96).astype(np.int32)
                for tile in np.unique(tiles, axis=0):
                    selected = np.all(tiles == tile, axis=1)
                    if selected.sum() >= 6:
                        yield from _models(src_array[selected], dst_array[selected], cv2,
                                           mirrored=mirror, width=original_width)


def _dense_field_models(gray, cv2, allowed=None):
    """Keep the proven dense field search, returning every coherent component.

No size/layout/flatness verdict is borrowed from the older detector. The common
pixel verifier below decides whether a region pair supports this mapping.
"""
    from scipy.ndimage import gaussian_filter, label
    from . import copy_move_dense as d
    factor = min(1.0, d._MAX_SIDE / max(gray.shape))
    img = cv2.resize(gray, None, fx=factor, fy=factor).astype(np.float32)
    if min(img.shape) < d._MIN_SIDE:
        return
    feat, margin = d._feature_field(img - gaussian_filter(img, 2), d._zernike_bank())
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    from .sample_validity import resize_valid, neighborhood
    safe = neighborhood(resize_valid(allowed, img.shape), margin+8)
    from .eligibility_audit import grid
    grid('clone_dense_field_centers', safe, {'radius':margin+8,'units':'grid pixels'})
    for _, off, distance in d._offset_fields(feat, margin, 13, np.random.default_rng(20260922), valid=safe):
        off = d._regularise(off)
        residual, det, _ = d._local_affine(off)
        _, _, npx = d._fit_kernels(d._FIT_RADIUS)
        keep = ((residual <= d._MAX_FIT_RESIDUAL_PER_PX * npx)
                & (np.abs(det) >= 0.0625) & (np.abs(det) <= 16)
                & d._valid(off, yy, xx, *img.shape, margin, 13))
        if safe is not None:
            keep &= neighborhood(np.isfinite(distance), d._FIT_RADIUS+d._REGULARISE_RADIUS)
        labels, n = label(keep, np.ones((3, 3)))
        for i in range(1, n + 1):
            ys, xs = np.where(labels == i)
            if len(xs) < 60:
                continue
            src = np.column_stack([xs, ys]).astype(np.float32) / factor
            dst = np.column_stack([xs + off[ys, xs, 1], ys + off[ys, xs, 0]]).astype(np.float32) / factor
            matrix, mask = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=2,
                                               maxIters=3000, confidence=0.999)
            if matrix is not None and mask is not None and int(mask.sum()) >= 6:
                yield matrix, dst[mask.ravel().astype(bool)], int(mask.sum())


def _dense_scaled_field_models(gray, cv2, allowed=None):
    """Propagate correspondences between independently computed scale fields.

    Coordinates supplied to PatchMatch map each scaled view back to the
    original image. Propagation runs where the two patches have equal size;
    the recovered geometry and verification remain in original pixels.
    """
    from scipy.ndimage import gaussian_filter, label
    from . import copy_move_dense as d
    factor = min(1., 600 / max(gray.shape))
    img = cv2.resize(gray, None, fx=factor, fy=factor).astype(np.float32)
    if min(img.shape) < d._MIN_SIDE:
        return
    bank = d._zernike_bank()
    feat, margin = d._feature_field(img - gaussian_filter(img, 2), bank)
    feat /= np.maximum(np.linalg.norm(feat, axis=2, keepdims=True), 1e-6)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    from .sample_validity import resize_valid, neighborhood
    safe = neighborhood(resize_valid(allowed, img.shape), margin+8)
    from .eligibility_audit import grid
    grid('clone_scaled_field_centers', safe, {'radius':margin+8,'units':'grid pixels'})
    for scale in PYRAMID[1:]:
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if min(small.shape) < 2 * margin + 2:
            continue
        other, _ = d._feature_field(small - gaussian_filter(small, 2), bank)
        other /= np.maximum(np.linalg.norm(other, axis=2, keepdims=True), 1e-6)
        gy, gx = np.mgrid[:small.shape[0], :small.shape[1]]
        gy, gx = np.rint(gy / scale).astype(np.int32), np.rint(gx / scale).astype(np.int32)
        for view in d._DIHEDRAL:
            off, distance = d._match_field(feat, d._view(other, view), d._view(gy, view), d._view(gx, view),
                                    margin, 8, np.random.default_rng(20260922), valid=safe,
                                    gvalid=d._view(neighborhood(resize_valid(allowed, small.shape), margin+8), view) if allowed is not None else None)
            off = d._regularise(off)
            residual, det, _ = d._local_affine(off)
            _, _, npx = d._fit_kernels(d._FIT_RADIUS)
            keep = ((residual <= d._MAX_FIT_RESIDUAL_PER_PX * npx)
                    & (np.abs(det) >= .0625) & (np.abs(det) <= 16)
                    & d._valid(off, yy, xx, *img.shape, margin, 8))
            if safe is not None:
                keep &= neighborhood(np.isfinite(distance), d._FIT_RADIUS+d._REGULARISE_RADIUS)
            labels, count = label(keep, np.ones((3,3)))
            for component in range(1, count + 1):
                ys, xs = np.where(labels == component)
                if len(xs) < 24:
                    continue
                src = np.column_stack([xs, ys]).astype(np.float32) / factor
                dst = np.column_stack([xs + off[ys,xs,1], ys + off[ys,xs,0]]).astype(np.float32) / factor
                matrix, mask = cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=2, maxIters=3000)
                if matrix is not None and mask is not None and int(mask.sum()) >= 6:
                    yield matrix, dst[mask.ravel().astype(bool)], int(mask.sum())
                # The fitted correspondence is in original coordinates, so
                # reflection needs its own similarity fit after unmirroring.
                reflected = dst.copy(); reflected[:,0] = gray.shape[1] - 1 - reflected[:,0]
                yield from _models(src,reflected,cv2,mirrored=True,width=gray.shape[1])


#: The `fast` profile's template views: unit scale, no rotation, no reflection.
#: `clone_gate_v3` refuses every rotated, rescaled or reflected hit proposed
#: ONLY by this engine (`transformed_proposal_only`), and the template engine
#: runs last, so a transformed template proposal can only (a) be refused or
#: (b) re-find a hit another engine already holds. MEASURED 2026-12-03 on two
#: 1.3-1.4 MP panels (one core): the 120-view lattice was 129 of 203 s on a
#: micrograph and 258 of 500 s on a blot scan.
TRANSLATION_TEMPLATE_VIEWS = {"scales": (1.0,), "angles": (0,), "flips": (False,)}


def _template_models(gray, cv2, allowed=None, views=None):
    """Bounded patch proposals complement moment matches on resized bands.

    The angle/scale lattice proposes mappings; ECC refines them continuously.
    This is a finite search, not exhaustive correspondence enumeration.
    `views` restricts the lattice (`TRANSLATION_TEMPLATE_VIEWS`); None is the
    full lattice, unchanged.
    """
    scales = PYRAMID if views is None else views["scales"]
    angles = range(0, 360, 30) if views is None else views["angles"]
    flips = (False, True) if views is None else views["flips"]
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    factor = min(1., 480 / max(gray.shape))
    img = cv2.resize(gray, None, fx=factor, fy=factor)
    from .sample_validity import resize_valid, neighborhood
    eligible = resize_valid(allowed, img.shape)
    warped_input_valid = None if eligible is None else neighborhood(eligible, 7).astype(np.float32)
    floating = img.astype(np.float64)
    h, w = img.shape
    if min(h, w) < 24:
        return
    for scale in scales:
        side = 12 if scale <= .3536 else 24
        radius = side // 2
        safe = None if eligible is None else neighborhood(eligible, radius+7)
        from .eligibility_audit import grid
        grid('clone_template_centers', safe, {'radius':radius+7,'units':'grid pixels'})
        stride = side // 4 if scale < 1 else radius
        yy, xx = np.mgrid[:h-side+1, :w-side+1]
        for angle in angles:
            for flip in flips:
                matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
                if flip:
                    matrix = (np.vstack([matrix, [0,0,1]]) @ np.array([[-1,0,w-1],[0,1,0],[0,0,1]]))[:2]
                corners = np.array([[0,0],[w,0],[w,h],[0,h]]) @ matrix[:,:2].T + matrix[:,2]
                lo, hi = corners.min(0), corners.max(0)
                matrix[:,2] -= lo
                size = tuple(np.ceil(hi-lo).astype(int))
                view = cv2.warpAffine(img, matrix, size)
                valid = cv2.warpAffine(np.ones_like(img) if warped_input_valid is None else warped_input_valid, matrix, size, flags=cv2.INTER_LINEAR) >= 1.-1e-7
                inverse = cv2.invertAffineTransform(matrix)
                for y in range(radius, size[1]-radius, stride):
                    for x in range(radius, size[0]-radius, stride):
                        patch = view[y-radius:y+radius,x-radius:x+radius]
                        if not valid[y-radius:y+radius,x-radius:x+radius].all() or patch.std() < 3:
                            continue
                        score = cv2.matchTemplate(img, patch, cv2.TM_CCOEFF_NORMED)
                        if eligible is not None:
                            score[~safe[radius:radius+score.shape[0],radius:radius+score.shape[1]]] = -1
                        center = inverse[:,:2] @ [x,y] + inverse[:,2]
                        # Only positions within 8 px can fall inside the disk;
                        # the same expression on that window (with a spare
                        # pixel each side) marks exactly the same positions.
                        near = np.s_[max(0, math.floor(center[1]-radius-8)-1):max(0, math.ceil(center[1]-radius+8)+2),
                                     max(0, math.floor(center[0]-radius-8)-1):max(0, math.ceil(center[0]-radius+8)+2)]
                        window = score[near]
                        window[(xx[near]+radius-center[0])**2 + (yy[near]+radius-center[1])**2 < 64] = -1
                        for _ in range(2):
                            py, px = np.unravel_index(np.argmax(score), score.shape)
                            if score[py,px] < .95:
                                break
                            proposal = matrix.copy()
                            proposal[:,2] += [px-x+radius, py-y+radius]
                            # ECC's warp maps template coordinates into the input.
                            initial = cv2.invertAffineTransform(proposal)
                            initial[:,2] += initial[:,:2] @ [px,py]
                            support = (np.array([[px+side*.25,py+side*.25],[px+side*.75,py+side*.25],
                                                 [px+side*.75,py+side*.75],[px+side*.25,py+side*.75]], float) / factor)
                            raw = proposal.copy()
                            raw[:,2] /= factor
                            yield raw, support, 0
                            # Refine translation while retaining the searched
                            # scale/angle. A full affine fit to a tiny smooth
                            # band can overfit its shape and erase a good seed.
                            gy, gx = np.mgrid[:side, :side]
                            coords = np.column_stack([gx.ravel(), gy.ravel()]) @ initial[:,:2].T + initial[:,2]
                            target = floating[py:py+side, px:px+side].ravel()
                            def residual(delta):
                                moved = coords + delta
                                return map_coordinates(floating, [moved[:,1], moved[:,0]],
                                    order=1, mode='constant', cval=0, prefilter=False) - target
                            solution = least_squares(residual, [0., 0.], bounds=(-6, 6),
                                loss='soft_l1', f_scale=3, max_nfev=30, diff_step=1e-3)
                            fixed = initial.copy()
                            fixed[:,2] += solution.x
                            fixed = cv2.invertAffineTransform(fixed)
                            fixed[:,2] += [px, py]
                            fixed[:,2] /= factor
                            yield fixed, support, 0
                            try:
                                _, refined = cv2.findTransformECC(
                                    img[py:py+side,px:px+side], img, initial.astype(np.float32),
                                    cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-4),
                                    inputMask=None if eligible is None else eligible.astype(np.uint8)*255)
                            except cv2.error:
                                refined = initial
                            refined = cv2.invertAffineTransform(refined)
                            refined[:,2] += [px,py]
                            # Restore both coordinate systems from the working scale.
                            refined[:,2] /= factor
                            yield refined, support, 0
                            score[max(0,py-12):py+13,max(0,px-12):px+13] = -1


def _overlap(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, x1-x0) * max(0, y1-y0)
    return area / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area)


def _overlap_many(a, boxes):
    """`_overlap(a, box)` for each row of `boxes`, in float64: the same
    operations in the same order as the scalar version, so float boxes agree
    bit for bit, and integer boxes (exact below 2**53) divide with the same
    correctly rounded result as Python's int / int."""
    x0, y0 = np.maximum(a[0], boxes[:, 0]), np.maximum(a[1], boxes[:, 1])
    x1, y1 = np.minimum(a[2], boxes[:, 2]), np.minimum(a[3], boxes[:, 3])
    area = np.maximum(0, x1-x0) * np.maximum(0, y1-y0)
    union = (a[2]-a[0])*(a[3]-a[1]) + (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1]) - area
    return area / np.maximum(1, union)


def _same_discovery(matrix, regions, previous):
    """Overlap alone cannot merge two distinct transforms inside large regions."""
    for order in ((0, 1), (1, 0)):
        if not all(_overlap(regions[k]["bbox"], previous["regions"][order[k]]["bbox"]) > .7
                   for k in (0, 1)):
            continue
        old = np.vstack([np.asarray(previous["affine"]), [0., 0., 1.]])
        transform = old if order == (0, 1) else np.linalg.inv(old)
        x0, y0, x1, y1 = regions[0]["bbox"]
        probes = np.array([[x0,y0,1], [x1,y0,1], [x1,y1,1], [x0,y1,1]])
        difference = probes @ (np.asarray(matrix) - transform[:2]).T
        # A fixed pixel tolerance ties equivalence to geometric fit precision,
        # not a fraction of a large lane which could conceal a distinct paste.
        if np.max(np.linalg.norm(difference, axis=1)) <= 3:
            return True
    return False


class _Discoveries:
    """Spatial prefilter preserving the exact bidirectional equivalence rule.

    IoU > .7 requires each side length to be within [.7, 1/.7] of the
    query, and center displacement < (1-.7)/(2*.7) times that side length.
    The slightly wider .215 bound admits every such rectangle. Candidates
    still pass _same_discovery, in original insertion order.
    """
    def __init__(self):
        self.hits = []
        self.grid = defaultdict(set)
        # Region A and B boxes of every hit, for a vectorised overlap screen.
        self.boxes = np.empty((0, 2, 4), dtype=np.float64)

    def _near(self, box):
        x0, y0, x1, y1 = box
        width, height = x1-x0, y1-y0
        cx, cy = (x0+x1)/2, (y0+y1)/2
        found = set()
        for kw in range(math.floor(math.log2(max(1, width*.7))),
                        math.floor(math.log2(max(1, width/.7)))+1):
            for kh in range(math.floor(math.log2(max(1, height*.7))),
                            math.floor(math.log2(max(1, height/.7)))+1):
                for x in range(math.floor((cx-.215*width)/2**kw),
                               math.floor((cx+.215*width)/2**kw)+1):
                    for y in range(math.floor((cy-.215*height)/2**kh),
                                   math.floor((cy+.215*height)/2**kh)+1):
                        found.update(self.grid.get((kw, kh, x, y), ()))
        return found

    def equivalent(self, matrix, regions):
        candidates = sorted(self._near(regions[0]['bbox']) & self._near(regions[1]['bbox']))
        if not candidates:
            return None
        # _same_discovery first requires IoU > .7 for both regions in one of
        # the two pairings. The same integer areas and one division per box,
        # vectorised, skip candidates it would reject; survivors still go
        # through _same_discovery in insertion order.
        boxes = self.boxes[:len(self.hits)][candidates]
        a, b = (np.asarray(region["bbox"], dtype=np.float64) for region in regions)
        passes = [[_overlap_many(query, boxes[:, k]) > .7 for k in (0, 1)] for query in (a, b)]
        possible = (passes[0][0] & passes[1][1]) | (passes[0][1] & passes[1][0])
        for i, keep in zip(candidates, possible):
            if keep and _same_discovery(matrix, regions, self.hits[i]):
                return self.hits[i]
        return None

    def append(self, hit):
        index = len(self.hits)
        if index == len(self.boxes):
            grown = np.empty((max(64, 2 * index), 2, 4), dtype=np.float64)
            grown[:index] = self.boxes
            self.boxes = grown
        self.boxes[index] = [region['bbox'] for region in hit['regions']]
        for region in hit['regions']:
            x0, y0, x1, y1 = region['bbox']
            kw = math.floor(math.log2(max(1, x1-x0)))
            kh = math.floor(math.log2(max(1, y1-y0)))
            self.grid[kw, kh, math.floor((x0+x1)/2/2**kw),
                      math.floor((y0+y1)/2/2**kh)].add(index)
        self.hits.append(hit)


#: Pre-verification skips of the `fast` profile. Each is an APPROXIMATION and
#: is counted per engine in the coverage (`skipped_before_verification`).
#: MEASURED 2026-12-03 (one 1918x526 blot scan, one core): 32,000 proposals
#: were verified twice each at full resolution for 11,861 hits -- 317 of the
#: 500 s. Most were the same region pair re-proposed by another lattice point.
PREFILTER_MARGIN_PX = 4      # support box must lie inside a held region, +- this
PREFILTER_AGREE_PX = 3       # the equivalence tolerance `_same_discovery` uses
UNVERIFIED_AGREE_PX = 1      # a repeat of a proposal that verified nothing


class _Prefilter:
    """Skip verifying a proposal whose answer is already known.

    `covered`: the proposal's support (B side) and its pre-image (A side) lie
    inside the two regions of a hit already held, under a transform that
    agrees with that hit's within `PREFILTER_AGREE_PX` at the support box's
    corners (either pairing). Verification seeds connected components at the
    support points, so it would re-grow that same pair and `_same_discovery`
    would merge it; the engine name is credited to the held hit, exactly as
    that merge would.
    `repeat_unverified`: the support box lies inside the support box of an
    earlier proposal that verified NOTHING, under a transform agreeing within
    `UNVERIFIED_AGREE_PX` -- the same correlation window under the same
    mapping. Neither skip changes a proposal that reaches verification.
    """

    def __init__(self, discoveries):
        self.discoveries = discoveries
        self.unverified = defaultdict(list)

    @staticmethod
    def _box(points):
        points = np.asarray(points, dtype=np.float64)
        return np.array([points[:, 0].min(), points[:, 1].min(),
                         points[:, 0].max(), points[:, 1].max()])

    @staticmethod
    def _agree(matrix, other, box, tolerance):
        x0, y0, x1, y1 = box
        probes = np.array([[x0, y0, 1.], [x1, y0, 1.], [x1, y1, 1.], [x0, y1, 1.]])
        return float(np.max(np.linalg.norm(probes @ (matrix - other).T, axis=1))) <= tolerance

    @staticmethod
    def _key(matrix):
        linear = tuple(np.round(matrix[:, :2].ravel() / .02).astype(int))
        return linear, int(math.floor(matrix[0, 2] / 8)), int(math.floor(matrix[1, 2] / 8))

    def skip(self, engine, matrix, points, reverse_points):
        pb, pa = self._box(points), self._box(reverse_points)
        hits = self.discoveries.hits
        if hits:
            boxes = self.discoveries.boxes[:len(hits)]
            m = PREFILTER_MARGIN_PX
            def inside(box, k):
                return ((boxes[:, k, 0] - m <= box[0]) & (boxes[:, k, 1] - m <= box[1])
                        & (boxes[:, k, 2] + m >= box[2]) & (boxes[:, k, 3] + m >= box[3]))
            for order, candidates in ((0, np.flatnonzero(inside(pa, 0) & inside(pb, 1))),
                                      (1, np.flatnonzero(inside(pa, 1) & inside(pb, 0)))):
                for i in candidates:
                    held = np.vstack([np.asarray(hits[i]["affine"], dtype=np.float64), [0., 0., 1.]])
                    held = held if order == 0 else np.linalg.inv(held)
                    if self._agree(matrix, held[:2], pa, PREFILTER_AGREE_PX):
                        if engine not in hits[i]["engines"]:
                            hits[i]["engines"].append(engine)
                        return "covered"
        linear, tx, ty = self._key(matrix)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other, box in self.unverified.get((linear, tx + dx, ty + dy), ()):
                    if (box[0] - 1 <= pb[0] and box[1] - 1 <= pb[1] and box[2] + 1 >= pb[2]
                            and box[3] + 1 >= pb[3]
                            and self._agree(matrix, other, pb, UNVERIFIED_AGREE_PX)):
                        return "repeat_unverified"
        return None

    def record_unverified(self, matrix, points):
        self.unverified[self._key(matrix)].append((np.array(matrix, dtype=np.float64), self._box(points)))


#: Two hypotheses whose A and B regions overlap at IoU above this (in either
#: pairing) describe the same region pair, whatever transform each recovered.
#: `_same_discovery` stays the exact-equivalence rule (3 px at the corners);
#: this is the coarser REVIEW unit on top of it. MEASURED 2026-10-01 on
#: BioFors IDD 471/020001: 17 hypotheses in one region-pair cluster -- the
#: plain copy, 4 mirrored variants (a band is near mirror-symmetric) and
#: scale 0.97-1.03 neighbours that the 3 px rule keeps apart.
REGION_PAIR_IOU = 0.5


def _complexity(hit):
    """Lower is the more parsimonious account of the same region pair."""
    return (bool(hit["flip"]), abs(hit["rotation_deg"]) >= 1,
            abs(math.log(max(hit["scale"], 1e-6))) >= .02,
            -float(hit.get("mean_ncc") or 0), -int(hit.get("area_px") or 0))


def _collapse_region_pairs(hits):
    """One review candidate per region pair; the other transforms ride along.

    The representative is the simplest transform that verified (a plain
    translation before a rotation, scale change or reflection), so a mirrored
    alternate of a symmetric band can no longer outrank the copy itself.
    Every alternate keeps its own transform, regions, engines and support in
    `alternate_hypotheses`; none is discarded. Clusters are formed against
    their representative only, so overlap never chains across the panel, and
    are emitted in order of their earliest member, which keeps candidate
    order stable. Returns (hits, n_hypotheses).
    """
    if not hits:
        return hits, 0
    order = sorted(range(len(hits)), key=lambda i: (_complexity(hits[i]), i))
    reps, members, boxes = [], [], np.empty((0, 2, 4))
    for i in order:
        a, b = (np.asarray(r["bbox"], dtype=np.float64) for r in hits[i]["regions"])
        found = None
        if len(reps):
            same = ((_overlap_many(a, boxes[:, 0]) > REGION_PAIR_IOU)
                    & (_overlap_many(b, boxes[:, 1]) > REGION_PAIR_IOU))
            swap = ((_overlap_many(a, boxes[:, 1]) > REGION_PAIR_IOU)
                    & (_overlap_many(b, boxes[:, 0]) > REGION_PAIR_IOU))
            matched = np.flatnonzero(same | swap)
            found = int(matched[0]) if matched.size else None
        if found is None:
            reps.append(i)
            members.append([i])
            boxes = np.concatenate([boxes, [[a, b]]])
        else:
            members[found].append(i)
    out = []
    for rep, group in sorted(zip(reps, members), key=lambda item: min(item[1])):
        hit = hits[rep]
        hit["alternate_hypotheses"] = [
            {key: hits[j][key] for key in ("regions", "affine", "scale", "rotation_deg", "flip",
                                           "engines", "n_inliers", "mean_ncc", "area_px")}
            for j in sorted(group) if j != rep]
        if hit["alternate_hypotheses"]:
            hit["review_annotations"] = list(hit["review_annotations"]) + [{
                "reason": "alternate_transforms",
                "detail": (f"{len(group) - 1} other transform(s) also verified on this region pair "
                           "(see alternate_hypotheses); symmetric content admits mirrored or "
                           "rescaled readings, so they are one candidate, not several.")}]
        out.append(hit)
    return out, len(hits)


def detect_copy_move_hybrid(gray: np.ndarray, *, dense: bool = True, checkpoint=None, valid=None, proposal_profile="all") -> dict[str, Any]:
    """Return all verified A/B candidates, with named search coverage."""
    if proposal_profile not in {"all", "core", "fast"}:
        raise ValueError("proposal_profile must be all, core or fast")
    # `fast` searches every engine `all` does, with the template lattice cut to
    # the translation views and two pre-verification skips (`_Prefilter`). It
    # is built for use behind `clone_gate_v3`: without that gate the views it
    # drops are hits it no longer reports.
    fast = proposal_profile == "fast"
    full = proposal_profile in {"all", "fast"}
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('clones', valid)
    coverage = {"engine": "hybrid", "version": VERSION, "proposal_profile": proposal_profile, "rotation_degrees": [0, 360],
                "scale_range": list(SCALE_RANGE), "reflections": True,
                "dense_pyramid": list(PYRAMID) if dense and full else [],
                "dense_grid_step": 4, "keypoint_neighbours": 16,
                "dense_neighbours": 12, "minimum_region_area_px": 64,
                "minimum_displacement_px": 8, "minimum_correspondences": 6, "original_size": None,
                "invalid_geometry_proposals": 0, "engine_rng_seed": 20260922,
                "limitations": ["Descriptor shortlists and finite texture limit recall; "
                                "matching is not exhaustive over pixel subsets."]}
    if gray is None or getattr(gray, "ndim", 0) != 2 or min(gray.shape) < 8:
        return {"found": False, "searched": False, "reason": "image too small",
                "hits": [], "coverage": coverage}
    try:
        import cv2
    except ImportError as exc:
        return {"found": False, "searched": False, "reason": f"OpenCV unavailable: {exc}",
                "hits": [], "coverage": coverage}
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    coverage["original_size"] = [gray.shape[1], gray.shape[0]]
    coverage["dense_field_max_side"] = 900 if dense else None
    coverage["dense_multiscale_max_side"] = 900 if dense and full else None
    coverage["dense_scaled_field_max_side"] = 600 if dense else None
    coverage["template_search"] = {"max_side": 480, "patch_sides": [12, 24], "stride": "quarter patch side below unit scale; half otherwise",
        "angle_step": 30, "proposal_ncc": .95, "minimum_patch_std": 3,
        "partners_per_patch": 2, "continuous_refinement": ["robust translation", "ECC affine"],
        "retains_unrefined_proposal": True} if dense and full else None
    if fast and coverage["template_search"]:
        coverage["template_search"]["views"] = {k: list(v) for k, v in TRANSLATION_TEMPLATE_VIEWS.items()}
        coverage["template_search"]["angle_step"] = None
        coverage["limitations"].append(
            "Fast profile: the template lattice searches translation views only (unit scale, no rotation, "
            "no reflection); a rotated, rescaled or reflected paste must be proposed by another engine. "
            "Proposals already covered by a held hit, or repeating one that verified nothing, are not "
            "re-verified (counted per engine as skipped_before_verification).")
    coverage["extent_estimates"] = ["local correlation", "local correlation with raw pixel residual <= 3"]
    coverage["verification_resolution"] = "original pixels"
    coverage["dense_field_scale"] = min(1., 900 / max(gray.shape)) if dense else None
    from .clone_regions import RegionVerifier, INITIAL_RADIUS
    verifier = RegionVerifier(gray, cv2, valid=valid)
    coverage["verification_window"] = {"initial_radius": INITIAL_RADIUS,
        "expands_connected_components": True, "maximum_extent": "whole image"}
    discoveries = _Discoveries()
    hits = discoveries.hits
    engines = [("keypoints", _keypoint_models)]
    if dense:
        engines.append(("dense_field", _dense_field_models))
        if full:
            engines.append(("dense_multiscale", _dense_models))
        engines.append(("dense_scaled_field", _dense_scaled_field_models))
        if proposal_profile == "all":
            engines.append(("dense_templates", _template_models))
        elif fast:
            from functools import partial
            engines.append(("dense_templates", partial(_template_models, views=TRANSLATION_TEMPLATE_VIEWS)))
    coverage["engines_not_run"] = [
        {"engine": name, "reason": "not selected by core proposal profile"}
        for name in ("dense_multiscale", "dense_templates")
    ] if dense and proposal_profile == "core" else []
    if coverage["engines_not_run"]:
        coverage["limitations"].append(
            "Core profile omits experimental multiscale and template proposals; "
            "duplicates detectable only by those engines remain unmeasured.")
    coverage["engines"] = []
    identity = None
    completed_prefix = 0
    if checkpoint is not None:
        from .search_checkpoint import array_hash
        identity = {"pixels": array_hash(gray), "dense": dense, "proposal_profile": proposal_profile}
        if valid is not None:
            identity["eligibility"] = array_hash(valid)
        saved = checkpoint.load_progress(identity)
        if saved:
            if valid is not None:
                from .eligibility_audit import restore
                restore(saved.get('eligibility_audit', []))
            records = saved["engines"]
            if ([r["engine"] for r in records] != [name for name, _ in engines[:len(records)]]
                    or not all(r["completed"] for r in records)):
                raise ValueError("clone checkpoint has an invalid engine prefix")
            coverage["engines"] = records
            coverage["invalid_geometry_proposals"] = saved["invalid_geometry_proposals"]
            for hit in saved["hits"]:
                hit["search_coverage"] = coverage
                discoveries.append(hit)
            completed_prefix = len(records)
    def guarded(name, generator):
        record = {"engine": name, "completed": False}
        coverage["engines"].append(record)
        try:
            yield from generator(gray, cv2) if valid is None else generator(gray, cv2, allowed=valid)
        except EngineNotSearched as exc:
            # The reflected pass runs last, so proposals already yielded by
            # the unreflected pass stand; nothing after the raise is lost.
            record["completed"] = True
            record["not_searched"] = {"reason": exc.reason, "detail": exc.detail, "pass": exc.pass_}
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        else:
            record["completed"] = True

    prefilter = _Prefilter(discoveries) if fast else None
    prefix_complete = True
    for engine, models in engines[completed_prefix:]:
        # Independent seeds make skipping a completed engine exactly reproducible.
        # Replaying a prefix must not change the next engine's RANSAC stream.
        cv2.setRNGSeed(20260922)
        for matrix, points, n in guarded(engine, models):
            try:
                matrix = np.asarray(matrix, dtype=float)
                points = np.asarray(points, dtype=float)
                if (matrix.shape != (2, 3) or not np.isfinite(matrix).all()
                        or points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()):
                    raise ValueError("invalid mapping or support points")
                singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
                if min(singular) < .24 or max(singular) > 4.01:
                    raise ValueError("singular or out-of-range mapping")
            except (TypeError, ValueError, np.linalg.LinAlgError):
                coverage["invalid_geometry_proposals"] += 1
                continue
            inverse = cv2.invertAffineTransform(matrix)
            reverse_points = np.asarray(points) @ inverse[:, :2].T + inverse[:, 2]
            if prefilter is not None:
                record = coverage["engines"][-1]
                record["proposals"] = record.get("proposals", 0) + 1
                skipped = prefilter.skip(engine, matrix, points, reverse_points)
                if skipped:
                    counts = record.setdefault("skipped_before_verification", {})
                    counts[skipped] = counts.get(skipped, 0) + 1
                    continue
            verified = _verify(gray, matrix, points, cv2, verifier=verifier)
            verified.extend((b, a, ncc) for a, b, ncc in _verify(gray, inverse, reverse_points, cv2, verifier=verifier))
            if prefilter is not None and not verified:
                prefilter.record_unverified(matrix, points)
            for a, b, ncc in verified:
                regions = [_region(a, "A", cv2), _region(b, "B", cv2)]
                duplicate = discoveries.equivalent(matrix, regions)
                if duplicate is not None:
                    if engine not in duplicate["engines"]:
                        duplicate["engines"].append(engine)
                    continue
                determinant = float(np.linalg.det(matrix[:, :2]))
                scale = math.sqrt(abs(determinant))
                rotation = matrix[:, :2] @ np.diag([-1., 1.]) if determinant < 0 else matrix[:, :2]
                angle = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
                discoveries.append({"found": True, "engine": "hybrid", "engine_version": VERSION,
                             "engines": [engine], "regions": regions,
                             "affine": matrix.tolist(), "scale": scale,
                             "rotation_deg": angle, "flip": determinant < 0,
                             "direction_determined": False, "n_inliers": n,
                             "mean_ncc": ncc, "area_px": min(int(a.sum()), int(b.sum())),
                             "source_size": coverage["original_size"],
                             "review_annotations": ([{"reason": "dense_correspondence",
                                 "detail": "Dense low-texture correspondences can also describe repeated bands or annotations; requires review."}]
                                 if engine.startswith("dense") else []), "search_coverage": coverage,
                             "sentence": "Two regions A and B inside this panel match under a measured transform; copying direction is unknown."})
        prefix_complete = prefix_complete and coverage["engines"][-1]["completed"]
        if checkpoint is not None and prefix_complete:
            from .eligibility_audit import snapshot
            checkpoint.save_progress(identity, {
                **({'eligibility_audit':snapshot()} if valid is not None else {}),
                "engines": coverage["engines"],
                "invalid_geometry_proposals": coverage["invalid_geometry_proposals"],
                # Every hit shares the same coverage; avoid storing N copies.
                "hits": [{k: v for k, v in hit.items() if k != "search_coverage"} for hit in hits]})
    for record in coverage["engines"]:
        # Derived from the records, so a resumed checkpoint states it too.
        if record.get("not_searched"):
            coverage["limitations"].append(
                f"{record['engine']} engine ({record['not_searched']['pass']} pass) not searched: "
                f"{record['not_searched']['reason']} ({record['not_searched']['detail']}).")
    hits, coverage["hypotheses_verified"] = _collapse_region_pairs(list(hits))
    coverage["region_pair_collapse"] = {"iou": REGION_PAIR_IOU, "candidates": len(hits)}
    complete = all(e["completed"] for e in coverage["engines"])
    searched = any(e["completed"] and not e.get("not_searched") for e in coverage["engines"])
    if not complete:
        reason = "partial search; engine failure"
    elif not searched:
        reason = "not searched: " + "; ".join(
            e["not_searched"]["reason"] for e in coverage["engines"] if e.get("not_searched"))
    else:
        reason = "" if hits else "searched; no verified region pair"
    return {"found": bool(hits), "searched": searched, "complete": complete,
            "reason": reason, "hits": hits, "coverage": coverage}

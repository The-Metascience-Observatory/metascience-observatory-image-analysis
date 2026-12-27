"""Original-resolution connected clone regions with adaptive local computation.

The window is computational, not an image exclusion or a region-size limit.
A seeded component reaching a window edge expands that edge until the complete
component is known, potentially over the entire image. Input-side statistics
are reused across proposals; fitted transforms still verify original pixels.
"""
from __future__ import annotations

from collections import OrderedDict
import math

import numpy as np

INITIAL_RADIUS = 32


class RegionMask:
    """A mask in original pixel coordinates, stored only over its local extent."""
    def __init__(self, pixels, x, y, shape):
        self.pixels = pixels
        self.x, self.y, self.shape = x, y, shape
        self.area = int(np.count_nonzero(pixels))

    def sum(self):
        return self.area

    def full(self):
        result = np.zeros(self.shape, dtype=bool)
        height, width = self.pixels.shape
        result[self.y:self.y+height, self.x:self.x+width] = self.pixels
        return result


def compact_masks_supported(cv2):
    # The integer warp below was checked against this OpenCV series on 4,200
    # randomized/discrete transforms and a full 46,024-hypothesis search.
    # Other versions use their native warp until equivalent pixels are measured.
    return cv2.__version__.startswith('4.12.')


def compact_pair(local, origin, inverse, shape, cv2):
    """Preserve native nearest-neighbour pixels without two page-sized masks.

    OpenCV quantizes affine coordinates in the global frame. Translating the
    matrix into the cropped frame first changes boundary pixels. Its 4.12 CPU
    warp uses ten fixed-point bits and rounds before shifting by the crop origin:
    https://github.com/opencv/opencv/blob/4.12.0/modules/imgproc/src/imgwarp.cpp
    """
    height, width = shape
    x, y, local_width, local_height = cv2.boundingRect(local.astype(np.uint8))
    target = local[y:y+local_height, x:x+local_width].astype(np.uint8)
    tx, ty = origin[0]+x, origin[1]+y
    # Include complete pixel footprints, including rotated fourfold enlargements.
    corners = np.array([[tx-1, ty-1], [tx+local_width, ty-1],
                        [tx+local_width, ty+local_height], [tx-1, ty+local_height]])
    corners = corners @ inverse[:, :2].T + inverse[:, 2]
    lo = np.maximum(0, np.floor(corners.min(0))-2).astype(int)
    hi = np.minimum([width, height], np.ceil(corners.max(0))+2).astype(int)
    if np.any(hi <= lo):
        return (RegionMask(np.zeros((0, 0), dtype=np.uint8), 0, 0, shape),
                RegionMask(target, tx, ty, shape))
    back = cv2.invertAffineTransform(np.asarray(inverse, dtype=np.float64))
    yy, xx = np.ogrid[lo[1]:hi[1], lo[0]:hi[0]]
    sx = ((np.rint(back[0, 0]*xx*1024).astype(np.int64)
           + np.rint((back[0, 1]*yy+back[0, 2])*1024).astype(np.int64)+512) >> 10)-tx
    sy = ((np.rint(back[1, 0]*xx*1024).astype(np.int64)
           + np.rint((back[1, 1]*yy+back[1, 2])*1024).astype(np.int64)+512) >> 10)-ty
    valid = (sx >= 0) & (sx < local_width) & (sy >= 0) & (sy < local_height)
    source = np.zeros(tuple((hi-lo)[::-1]), np.uint8)
    source[valid] = target[sy[valid], sx[valid]]
    return (RegionMask(source, int(lo[0]), int(lo[1]), shape),
            RegionMask(target, tx, ty, shape))


class RegionVerifier:
    def __init__(self, gray, cv2, valid=None):
        self.valid = valid
        self.cv2 = cv2
        self.gray = gray.astype(np.float32)
        self.ones = np.ones_like(self.gray)
        self.smooth = cv2.GaussianBlur(self.gray, (0, 0), .8)
        self.statistics = OrderedDict()
        self.valid_windows = OrderedDict()

    def _input_statistics(self, window):
        if window not in self.statistics:
            mean = self.cv2.boxFilter(self.smooth, -1, (window, window), normalize=True)
            variance = np.maximum(self.cv2.boxFilter(self.smooth*self.smooth, -1,
                (window, window), normalize=True)-mean*mean, 0)
            self.statistics[window] = mean, variance
            # Bounded cached planes, even when continuous refinements change
            # scale and thus the verification window size.
            if len(self.statistics) > 2:
                self.statistics.popitem(last=False)
        self.statistics.move_to_end(window)
        return self.statistics[window]

    def __call__(self, matrix, points):
        cv2 = self.cv2
        h, w = self.gray.shape
        points = np.asarray(points)
        if not len(points):
            return []
        scale = math.sqrt(abs(float(np.linalg.det(matrix[:, :2]))))
        window = max(3, int(round(9*min(1., scale))) | 1)
        kernel = 3 if scale < .5 else 5
        # More than the combined Gaussian, local-statistic and two morphology
        # radii. Window boundaries must not manufacture component boundaries.
        halo = 12 + window//2 + kernel
        inverse = cv2.invertAffineTransform(matrix)
        ma_full, va_full = self._input_statistics(window)
        x0 = max(0, int(np.floor(points[:, 0].min()))-INITIAL_RADIUS)
        y0 = max(0, int(np.floor(points[:, 1].min()))-INITIAL_RADIUS)
        x1 = min(w, int(np.ceil(points[:, 0].max()))+INITIAL_RADIUS+1)
        y1 = min(h, int(np.ceil(points[:, 1].max()))+INITIAL_RADIUS+1)
        if x1 <= x0 or y1 <= y0:
            return []
        while True:
            hx0, hy0 = max(0, x0-halo), max(0, y0-halo)
            hx1, hy1 = min(w, x1+halo), min(h, y1+halo)
            section = np.s_[hy0:hy1, hx0:hx1]
            core = np.s_[y0-hy0:y1-hy0, x0-hx0:x1-hx0]
            adjusted = matrix.copy()
            adjusted[:, 2] -= [hx0, hy0]
            shape = hx1-hx0, hy1-hy0
            warped = cv2.warpAffine(self.gray, adjusted, shape, flags=cv2.INTER_LINEAR)
            valid = cv2.warpAffine(self.ones, adjusted, shape) > .99
            a = self.smooth[section]
            b = cv2.GaussianBlur(warped, (0, 0), .8)
            mean = lambda value: cv2.boxFilter(value, -1, (window, window), normalize=True)
            ma, va = ma_full[section], va_full[section]
            mb = mean(b)
            vb = np.maximum(mean(b*b)-mb*mb, 0)
            corr = (mean(a*b)-ma*mb) / np.sqrt(np.maximum(va*vb, 1e-6))
            correlated = valid & (corr >= .85) & (va >= 2) & (vb >= 2)
            # Pixels mapped within 8 px of themselves are not a copy. Evaluated
            # only where correlation already holds, with the same float64
            # expressions per pixel as the dense form: identical mask, a
            # fraction of the arithmetic on large windows.
            ys, xs = np.nonzero(correlated)
            xx, yy = xs + hx0, ys + hy0
            sx = inverse[0, 0]*xx + inverse[0, 1]*yy + inverse[0, 2]
            sy = inverse[1, 0]*xx + inverse[1, 1]*yy + inverse[1, 2]
            near = (sx-xx)**2+(sy-yy)**2 < 64
            correlated[ys[near], xs[near]] = False
            eligible = None
            if self.valid is not None:
                from .sample_validity import neighborhood
                if window not in self.valid_windows:
                    base_valid = neighborhood(self.valid, 4+window//2)
                    from .eligibility_audit import grid
                    grid('clone_verification_centers', base_valid, {'radius':4+window//2,'units':'analysis pixels'})
                    self.valid_windows[window] = base_valid
                    if len(self.valid_windows)>2:
                        self.valid_windows.popitem(last=False)
                base_valid = self.valid_windows[window]
                warped_valid = cv2.warpAffine(base_valid.astype(np.float32), adjusted, shape,
                                              flags=cv2.INTER_LINEAR) >= 1.-1e-7
                eligible = warped_valid & base_valid[section]
                correlated &= eligible
            records, edges = [], [False]*4
            for mask in (correlated, correlated & (np.abs(self.gray[section]-warped) <= 3)):
                mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                       np.ones((kernel, kernel), np.uint8))[core]
                if eligible is not None:
                    mask &= eligible[core].astype(np.uint8)
                _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
                seeds = set()
                for x, y in points:
                    x, y = int(round(x))-x0, int(round(y))-y0
                    if 0 <= x < x1-x0 and 0 <= y < y1-y0:
                        seeds.update(np.unique(labels[max(0, y-4):y+5, max(0, x-4):x+5]))
                core_corr = corr[core]
                for component in sorted(seeds-{0}):
                    # A component touches a window edge exactly when its
                    # bounding box does; work inside that box, not the window.
                    left, top = stats[component, cv2.CC_STAT_LEFT], stats[component, cv2.CC_STAT_TOP]
                    right = left + stats[component, cv2.CC_STAT_WIDTH]
                    bottom = top + stats[component, cv2.CC_STAT_HEIGHT]
                    edges[0] |= x0 > 0 and left == 0
                    edges[1] |= y0 > 0 and top == 0
                    edges[2] |= x1 < w and right == labels.shape[1]
                    edges[3] |= y1 < h and bottom == labels.shape[0]
                    if stats[component, cv2.CC_STAT_AREA] < 64:
                        continue
                    box = np.s_[top:bottom, left:right]
                    inside = labels[box] == component
                    # Kept cropped to the component's own box: records from a
                    # window that must still grow are discarded, and both
                    # consumers below place the same pixels at the same place.
                    # cv2 stats are numpy int32; origins become bbox values
                    # that are serialised to JSON, so keep them Python ints.
                    records.append(((int(x0+left), int(y0+top)), inside,
                                    float(np.median(core_corr[box][inside]))))
            if not any(edges):
                result = []
                for (ox, oy), inside, ncc in records:
                    if h*w >= 1_000_000 and compact_masks_supported(cv2):
                        source, target = compact_pair(inside, (ox, oy), inverse, (h, w), cv2)
                    else:
                        target = np.zeros((h, w), np.uint8)
                        target[oy:oy+inside.shape[0], ox:ox+inside.shape[1]] = inside
                        source = cv2.warpAffine(target, inverse, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
                        target = target.astype(bool)
                    if source.sum() >= 64:
                        result.append((source, target, ncc))
                return result
            dx, dy = max(INITIAL_RADIUS, x1-x0), max(INITIAL_RADIUS, y1-y0)
            if edges[0]:
                x0 = max(0, x0-dx)
            if edges[1]:
                y0 = max(0, y0-dy)
            if edges[2]:
                x1 = min(w, x1+dx)
            if edges[3]:
                y1 = min(h, y1+dy)

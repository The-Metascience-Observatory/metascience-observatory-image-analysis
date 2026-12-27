#!/usr/bin/env python3
"""
Render a skeptic-first video demonstrating that one image panel duplicates
another under a transform (rotation, scale, translation and optional reflection).

Built for the image-duplication track's fired pairs: the side-by-side view of
a rotated, magnified duplicate looks like two different images to the unaided
eye -- that is what the transform DOES -- so the video walks the eye through
the evidence in the order a skeptic needs it:

  1. the panels as printed (they do not look alike; say so on screen),
  2. rotation and scaling, followed by a visible mirror turn when required,
  3. the blink comparison (structures that persist across blinks are shared).

THE SCRIPT CANNOT ANIMATE A NON-MATCH. It recomputes the transform from
scratch (SIFT + 0.6 ratio test + RANSAC similarity fit -- the same procedure
the verification used) and REFUSES to render below a floor of 30 inliers and
r = 0.5: a video is an argument, and this tool must not be able to make a
convincing one out of noise. All numbers shown on screen are computed in the
same run that renders the frames.

Usage:
  PYTHONPATH=src python examples/animate_panel_match.py A.png B.png \\
      --label-a "Fig. 3 h" --label-b "Fig. 3 i" \\
      --title "Acta Neuropathologica (1999)" --doi "10.1007/s004010051012" \\
      --quote "...SYN (e, f) and SP18 (h, i)" \\
      --second-pair E.png F.png --second-labels "Fig. 3 e" "Fig. 3 f" \\
      --out fig3_h_i_match.mp4

Output is H.264 when ffmpeg is on PATH (universal playback), mp4v otherwise;
~8 key frames are written beside the video for frame-level review.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Match estimation (the verification procedure, verbatim)
# ---------------------------------------------------------------------------

#: Below these, there is no defensible match and rendering REFUSES.
MIN_INLIERS = 30
MIN_PEARSON_R = 0.5


@dataclass
class Match:
    M: np.ndarray               # 2x3 affine, a-image px -> b-image px
    n_inliers: int
    n_ratio_matches: int
    rotation_deg: float
    scale: float
    pearson_r: float
    overlap_frac: float
    src_pts: np.ndarray         # inlier keypoints in a (N,2)
    dst_pts: np.ndarray         # inlier keypoints in b (N,2)
    flip: bool = False          # horizontal reflection AFTER the recorded rotation


def estimate_match(a: np.ndarray, b: np.ndarray) -> Match:
    # 2000, the detector's own `_MAX_KEYPOINTS`. At 1000 this re-derivation
    # refused a pair the detector had matched (`10.3390--ijms13078514`
    # IMGDUP-3, aligned r 0.81 -- well above the Pearson floor below), on a
    # keypoint-count gate: half the budget, a third of the ratio survivors.
    # The exhibit path now draws from the RECORDED affine and only falls back
    # to this when there is none, but the fallback should not disagree with
    # the detector for a reason that is only a parameter.
    sift = cv2.SIFT_create(nfeatures=2000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None:
        raise SystemExit("REFUSING: too few keypoints to attempt a match.")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.6 * n.distance]
    if len(good) < MIN_INLIERS:
        raise SystemExit(
            f"REFUSING: only {len(good)} ratio-test matches "
            f"(floor {MIN_INLIERS}). No defensible match to animate.")
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
    if M is None or inl is None or int(inl.sum()) < MIN_INLIERS:
        raise SystemExit(
            f"REFUSING: RANSAC kept {0 if inl is None else int(inl.sum())} "
            f"inliers (floor {MIN_INLIERS}). No defensible match to animate.")
    warped = cv2.warpAffine(a, M, (b.shape[1], b.shape[0]))
    mask = warped > 0
    if not mask.any():
        raise SystemExit("REFUSING: the recovered transform maps a fully "
                         "outside b -- nothing to compare.")
    r = float(np.corrcoef(warped[mask].astype(np.float64),
                          b[mask].astype(np.float64))[0, 1])
    if r < MIN_PEARSON_R:
        raise SystemExit(
            f"REFUSING: Pearson r = {r:.3f} on the overlap "
            f"(floor {MIN_PEARSON_R}). The geometry matched but the pixels "
            "do not -- this is not a duplication demonstration.")
    keep = inl.ravel().astype(bool)
    return Match(
        M=M,
        n_inliers=int(inl.sum()),
        n_ratio_matches=len(good),
        rotation_deg=math.degrees(math.atan2(M[1, 0], M[0, 0])),
        scale=float(math.hypot(M[0, 0], M[1, 0])),
        pearson_r=r,
        overlap_frac=float(mask.mean()),
        src_pts=src.reshape(-1, 2)[keep],
        dst_pts=dst.reshape(-1, 2)[keep],
    )


# ---------------------------------------------------------------------------
# Composition helpers
# ---------------------------------------------------------------------------

WHITE = (250, 250, 250)
INK = (40, 40, 40)
DIM = (120, 120, 120)
ACCENT = (60, 60, 180)          # BGR: a restrained red for evidence marks
#: Bright borders for the warp act: the MOVING copy wears amber, the TARGET
#: wears blue, so the eye can track both shapes through the whole gesture.
MOVING_BORDER = (0, 150, 255)   # BGR amber
TARGET_BORDER = (255, 140, 0)   # BGR blue
SHARED_BORDER = (60, 170, 60)   # BGR green: the region the two panels share
FONT = cv2.FONT_HERSHEY_SIMPLEX

#: Text/layout scale relative to the 720p design; set once from the
#: requested canvas height in main().
UI = 1.0

def rotation_label(deg: float) -> str:
    """Round the measured angle for display; alignment retains the full transform."""
    return f"{abs(deg) % 360:.0f} deg"


def ease(t: float) -> float:
    """Smoothstep: gentle in, gentle out."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


_ASCII_MAP = str.maketrans({"\u00b7": "-", "\u2013": "-", "\u2014": "-",
                            "\u00d7": "x", "\u00b5": "u", "\u03bc": "u",
                            "\u00b0": " deg", "\u2018": "'", "\u2019": "'",
                            "\u201c": '"', "\u201d": '"', "\u2026": "..."})


def hershey(text: str) -> str:
    """What the video font can draw. cv2's Hershey fonts render any
    non-ASCII code point as `??`: `panel_label`'s middle dot ("Figure 1 ·
    sub-panel 4") reached 100+ videos on the discovery corpus as
    "Figure 1 ?? sub-panel 4" before anyone looked. The exhibit PNG uses a
    PIL font and is unaffected."""
    return str(text).translate(_ASCII_MAP).encode("ascii", "ignore").decode()


def fit_scale(text: str, scale: float, avail: int, thick: int,
              floor: float = 0.45) -> float:
    """The largest font scale at or below `scale` that keeps `text` within
    `avail` px. Reviewer-supplied labels ("Fig 3I (MS, Duodenum)") are
    longer than the figure labels the frames were laid out for, and the
    first such video ran its blink label off the right edge."""
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    if tw <= avail or tw <= 0:
        return scale
    return max(floor * UI, scale * avail / tw)


def put_center(img, text, cy, scale=0.9, color=INK, thick=2):
    text = hershey(text)
    scale = fit_scale(text, scale, img.shape[1] - round(40 * UI), thick)
    scale = scale * UI
    thick = max(1, round(thick * UI))
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thick)
    cv2.putText(img, text, ((img.shape[1] - w) // 2, cy), FONT, scale,
                color, thick, cv2.LINE_AA)
    return h


def wrap_lines(text: str, scale: float, max_w: int) -> list[str]:
    text = hershey(text)
    words, lines, cur = text.split(), [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if cv2.getTextSize(trial, FONT, scale * UI, 2)[0][0] > max_w and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


@dataclass
class Box:
    """Where one panel lives on the canvas, and how image px map to it."""
    x: int
    y: int
    k: float                    # display scale: image px * k = canvas px

    def to_canvas(self, pts: np.ndarray) -> np.ndarray:
        return pts * self.k + np.array([self.x, self.y])

    def affine(self) -> np.ndarray:
        return np.float32([[self.k, 0, self.x], [0, self.k, self.y]])


def fit_box(img: np.ndarray, x0: int, y0: int, bw: int, bh: int) -> Box:
    # Fit the presentation viewport even for tiny source crops. This changes
    # display magnification only; matching and warping retain source geometry.
    k = min(bw / img.shape[1], bh / img.shape[0])
    w, h = img.shape[1] * k, img.shape[0] * k
    return Box(x=int(x0 + (bw - w) / 2), y=int(y0 + (bh - h) / 2), k=k)


def compose_similarity(theta: float, s: float, center_src: np.ndarray,
                       center_dst: np.ndarray) -> np.ndarray:
    """The similarity that rotates/scales about `center_src` and moves it to
    `center_dst` -- the natural pivot for an animated rigid gesture."""
    c, si = s * math.cos(theta), s * math.sin(theta)
    tx = center_dst[0] - (c * center_src[0] - si * center_src[1])
    ty = center_dst[1] - (si * center_src[0] + c * center_src[1])
    return np.float32([[c, -si, tx], [si, c, ty]])


def _as_bgr(grey: np.ndarray, colour) -> np.ndarray:
    """The colour original when the caller has one that still lines up with
    the grey the match was measured on; otherwise the grey expanded."""
    if colour is not None and colour.shape[:2] == grey.shape[:2]:
        return colour if colour.ndim == 3 else \
            cv2.cvtColor(colour, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


class Video:
    def __init__(self, out_path: Path, size: tuple[int, int], fps: int):
        self.size = size
        self.fps = fps
        self.out_path = out_path
        fd, tmp = tempfile.mkstemp(suffix=".mp4")
        import os
        os.close(fd)
        self.tmp = Path(tmp)
        self.writer = cv2.VideoWriter(
            str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.n = 0
        self.keyframes: list[tuple[str, np.ndarray]] = []

    def blank(self) -> np.ndarray:
        frame = np.empty((self.size[1], self.size[0], 3), np.uint8)
        frame[:] = WHITE
        return frame

    def emit(self, frame: np.ndarray, seconds: float, key: str = ""):
        if key:
            self.keyframes.append((key, frame.copy()))
        for _ in range(max(1, round(seconds * self.fps))):
            self.writer.write(frame)
            self.n += 1

    def emit_anim(self, seconds: float, draw, key_at: float | None = None,
                  key: str = ""):
        total = max(2, round(seconds * self.fps))
        for i in range(total):
            t = i / (total - 1)
            frame = draw(t)
            if key and key_at is not None and abs(t - key_at) < 0.5 / total:
                self.keyframes.append((key, frame.copy()))
            self.writer.write(frame)
            self.n += 1

    def close(self) -> Path:
        self.writer.release()
        final = self.out_path
        # Keep the old clip usable until its replacement has encoded AND decoded.
        with tempfile.TemporaryDirectory(prefix=".video-", dir=final.parent) as td:
            candidate = Path(td) / final.name
            from metascience_observatory_image_analysis.compute.video import encode, validate
            try:
                encoding = encode(self.tmp, candidate, fps=self.fps,
                                  validator=lambda p: validate(p,self.size,self.n,self.fps))
            finally:
                self.tmp.unlink(missing_ok=True)
            self.tmp.unlink(missing_ok=True)
            candidate.replace(final)
            from metascience_observatory_image_analysis.atomicio import atomic_write_text
            import json
            encoding.update(frame_count=self.n, fps=self.fps, dimensions=list(self.size),
                            validation='frame_count_dimensions_first_and_last_frame')
            atomic_write_text(final.with_suffix('.encoding.json'), json.dumps(encoding))
        stem = final.with_suffix("")
        for name, frame in self.keyframes:
            cv2.imwrite(f"{stem}_key_{name}.png", frame)
        return final


# ---------------------------------------------------------------------------
# The acts
# ---------------------------------------------------------------------------


class PairRenderer:
    """All acts for one (a, b) pair on a fixed two-box layout."""

    def __init__(self, vid: Video, a: np.ndarray, b: np.ndarray, m: Match,
                 label_a: str, label_b: str, speed: float = 1.0,
                 key_prefix: str = "", a_color=None, b_color=None):
        self.v = vid
        self.a, self.b, self.m = a, b, m
        # Dan, 2026-09-08: "the images are in black and white. please
        # maintain color ... that way they are the same as in the paper."
        # Matching, masks and the difference map stay on the grey arrays
        # (that is what the detector measured); every frame a viewer SEES is
        # composed from the colour originals when the caller has them.
        self.a_bgr = _as_bgr(a, a_color)
        self.b_bgr = _as_bgr(b, b_color)
        self.label_a, self.label_b = label_a, label_b
        self.speed = speed
        self.key_prefix = key_prefix
        W, H = vid.size
        gap, margin, top, bh = (round(v * UI) for v in (40, 60, 150, 420))
        bw = (W - 2 * margin - gap) // 2
        self.box_a = fit_box(a, margin, top, bw, bh)
        self.box_b = fit_box(b, margin + bw + gap, top, bw, bh)
        # b's display affine and the landing transform for a: display(b) . M
        Db = np.vstack([self.box_b.affine(), [0, 0, 1]])
        M3 = np.vstack([m.M, [0, 0, 1]])
        self.T_land = (Db @ M3)[:2]
        self.a_center = np.array([a.shape[1] / 2, a.shape[0] / 2])
        # Overlap mask of warped-a inside b, in b-image space.
        self.warped_b = cv2.warpAffine(a, m.M, (b.shape[1], b.shape[0]))
        self.mask_b = self.warped_b > 0
        self.warped_b_bgr = cv2.warpAffine(self.a_bgr, m.M,
                                           (b.shape[1], b.shape[0]))

    # -- shared drawing --------------------------------------------------

    def _draw_img(self, frame, img, box: Box, alpha=1.0):
        h = int(round(img.shape[0] * box.k))
        w = int(round(img.shape[1] * box.k))
        disp = cv2.resize(img, (w, h), interpolation=(
            cv2.INTER_NEAREST if box.k > 1 else cv2.INTER_AREA))
        if disp.ndim == 2:
            disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
        roi = frame[box.y:box.y + h, box.x:box.x + w]
        roi[:] = cv2.addWeighted(disp, alpha, roi, 1 - alpha, 0)
        cv2.rectangle(frame, (box.x - 1, box.y - 1),
                      (box.x + w + 1, box.y + h + 1), DIM, 1, cv2.LINE_AA)

    def _labels(self, frame, la=None, lb=None):
        W = self.v.size[0]
        avail_a = self.box_b.x - self.box_a.x - round(16 * UI)
        avail_b = W - self.box_b.x - round(16 * UI)
        for text, box, avail in ((la or self.label_a, self.box_a, avail_a),
                                 (lb or self.label_b, self.box_b, avail_b)):
            if text:
                text = hershey(text)
                thick = max(1, round(2 * UI))
                scale = fit_scale(text, 0.8 * UI, avail, thick)
                cv2.putText(frame, text, (box.x, box.y - round(12 * UI)),
                            FONT, scale, INK, thick, cv2.LINE_AA)

    def _headline(self, frame, text, sub=""):
        put_center(frame, text, round(70 * UI), 1.0)
        # Keep the main heading; omit small gray explanatory subtitles.

    def _footer(self, frame, text):
        # Compatibility for existing acts: explanatory footers are no longer shown.
        return None

    def _base(self, headline, sub="", alpha_a=1.0, alpha_b=1.0):
        frame = self.v.blank()
        self._draw_img(frame, self.a_bgr, self.box_a, alpha_a)
        self._draw_img(frame, self.b_bgr, self.box_b, alpha_b)
        self._labels(frame)
        self._headline(frame, headline, sub)
        return frame

    # -- b-space composites shown in b's display box ---------------------

    def _show_bspace(self, frame, img_b_space, alpha=1.0):
        self._draw_img(frame, img_b_space, self.box_b, alpha)

    def _draw_region_on_a(self, frame):
        """Mark, on the ORIGINAL panel a, the region that reappears as
        panel b: b's frame pulled back through the inverse transform. The
        box wears the target's blue so the eye pairs them."""
        minv = cv2.invertAffineTransform(self.m.M.astype(np.float64))
        hb, wb = self.b.shape
        corners = np.float64([[0, 0], [wb, 0], [wb, hb],
                              [0, hb]]).reshape(-1, 1, 2)
        on_a = cv2.transform(corners, minv).reshape(-1, 2)
        poly = self.box_a.to_canvas(on_a)
        cv2.polylines(frame, [np.round(poly).astype(np.int32)], True,
                      TARGET_BORDER, max(2, round(3 * UI)), cv2.LINE_AA)

    # -- acts ------------------------------------------------------------

    def act_side_by_side(self, headline, sub):
        self.v.emit(self._base(headline, sub), 4.0 / self.speed, key=self.key_prefix + "printed")

    def act_correspondences(self):
        pts_a = self.box_a.to_canvas(self.m.src_pts)
        pts_b = self.box_b.to_canvas(self.m.dst_pts)
        idx = np.linspace(0, len(pts_a) - 1,
                          min(40, len(pts_a))).astype(int)
        # One COLOR per correspondence, not connecting lines alone: a ~180
        # degree rotation makes every line pass through one pinch point (the
        # rotation center), which reads as a confusing starburst. A green dot
        # here = the green dot there is the statement a skeptic can check
        # structure by structure.
        colors = []
        for j in range(len(idx)):
            v = np.uint8([[int(255 * j / max(len(idx) - 1, 1))]])
            colors.append(tuple(int(c) for c in
                                cv2.applyColorMap(v, cv2.COLORMAP_TURBO)[0, 0]))

        def draw(t):
            frame = self._base(
                f"{self.m.n_inliers} keypoints match between them")
            overlay = frame.copy()
            n_show = max(1, int(ease(t) * len(idx)))
            for j, i in enumerate(idx[:n_show]):
                pa = tuple(np.round(pts_a[i]).astype(int))
                pb = tuple(np.round(pts_b[i]).astype(int))
                cv2.line(overlay, pa, pb, colors[j], 1, cv2.LINE_AA)
            frame[:] = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
            for j, i in enumerate(idx[:n_show]):
                for pt in (pts_a[i], pts_b[i]):
                    p = tuple(np.round(pt).astype(int))
                    cv2.circle(frame, p, round(5 * UI), (255, 255, 255),
                               -1, cv2.LINE_AA)
                    cv2.circle(frame, p, round(4 * UI), colors[j], -1,
                               cv2.LINE_AA)
            return frame

        self.v.emit_anim(5.0 / self.speed, draw, key_at=1.0, key=self.key_prefix + "lines")

    def flight_transform(self, progress: float) -> np.ndarray:
        """Rotate/scale/translate, then reflect in canvas x about the landing
        centre. The endpoint is the actual affine, also used by the blink.
        A reflection cannot be reconstructed from atan2 + a positive scale.
        """
        if progress >= 1:
            return self.T_land.copy()
        linear = self.T_land[:, :2].copy()
        if self.m.flip:
            linear[0] *= -1
        theta = math.atan2(linear[1, 0], linear[0, 0])
        scale = math.hypot(linear[0, 0], linear[1, 0])
        c0 = self.box_a.to_canvas(self.a_center[None, :])[0]
        c1 = self.T_land @ np.array([*self.a_center, 1.0])
        rotate_end = 0.65 if self.m.flip else 1.0
        e = ease(min(progress / rotate_end, 1.0))
        mt = compose_similarity(e * theta, self.box_a.k + e * (scale - self.box_a.k),
                                self.a_center, c0 + e * (c1 - c0)).astype(np.float64)
        if self.m.flip and progress > rotate_end:
            # Orthographic turn about the vertical axis: +1 -> edge-on -> -1.
            f = math.cos(math.pi * ease((progress - rotate_end) / (1 - rotate_end)))
            mt[0, :2] *= f
            mt[0, 2] = c1[0] + f * (mt[0, 2] - c1[0])
        return mt

    def act_warp(self):
        theta1 = math.radians(self.m.rotation_deg)
        rot_total = abs(math.degrees(theta1))
        a_color = self.a_bgr
        b_color = self.b_bgr
        ha, wa_px = self.a.shape
        hb, wb_px = self.b.shape
        corners_a = np.float64([[0, 0], [wa_px, 0], [wa_px, ha], [0, ha]])
        corners_b = np.float64([[0, 0], [wb_px, 0], [wb_px, hb], [0, hb]])
        Db3 = np.vstack([self.box_b.affine().astype(np.float64), [0, 0, 1]])

        def mt_at(e: float) -> np.ndarray:
            return self.flight_transform(e)

        # THE CAMERA. At full magnification the moving copy spills past the
        # target's frame; instead of hiding that, zoom OUT so the entire
        # gesture stays visible. One fixed zoomed-out framing is computed
        # from the union bbox of the whole flight (sampled) plus the target
        # box -- a per-frame fit would make the camera wobble.
        pts = [(Db3 @ np.array([*c, 1.0]))[:2] for c in corners_b]
        for u in np.linspace(0.0, 1.0, 25):
            M3 = np.vstack([mt_at(u), [0, 0, 1]])
            pts.extend((M3 @ np.array([*c, 1.0]))[:2] for c in corners_a)
        pts = np.array(pts)
        (bx0, by0), (bx1, by1) = pts.min(axis=0), pts.max(axis=0)
        W, H = self.v.size
        pad = 30 * UI
        top_reserve = 135 * UI      # the headline zone stays clear
        v_fit = min(1.0, (W - 2 * pad) / max(bx1 - bx0, 1),
                    (H - top_reserve - pad) / max(by1 - by0, 1))
        target_c = np.array([W / 2, top_reserve + (H - top_reserve - pad) / 2])
        scene_c = np.array([(bx0 + bx1) / 2, (by0 + by1) / 2])
        off_fit = target_c - v_fit * scene_c

        def cam3(tc: float) -> np.ndarray:
            vv = 1 + tc * (v_fit - 1)
            off = tc * off_fit
            return np.array([[vv, 0, off[0]], [0, vv, off[1]], [0, 0, 1]])

        thick = max(2, round(4 * UI))

        # Timeline within the act: the flight COMPLETES at FLIGHT_END, then
        # the two aligned prints BLINK for the rest of the act -- amber-boxed
        # copy opaque in front, then blue-boxed target opaque in front. The
        # act ENDS on that blink and cuts straight to the next comparison:
        # the old crossfade-to-clipped-composite put a stray half-second of
        # unrelated framing between the two blink sections.
        FLIGHT_END = 0.60
        ACT_SECONDS = (19.5 if self.m.flip else 15.5) / self.speed
        BLINK_PERIOD_T = 0.75 / ACT_SECONDS      # ~0.75s per side

        def draw(t):
            e = min(t / FLIGHT_END, 1.0)
            # Zoom out over the first quarter, hold; the landing crossfade
            # below returns to the standard framing.
            V3 = cam3(ease(min(t / 0.25, 1.0)))
            frame = self.v.blank()

            VDb = (V3 @ Db3)[:2]
            bg = cv2.warpAffine(b_color, VDb, self.v.size, borderValue=WHITE)
            bmask = cv2.warpAffine(
                np.full(self.b.shape, 255, np.uint8), VDb, self.v.size) > 0
            pb = cv2.transform(corners_b.reshape(-1, 1, 2), VDb)

            VMt = (V3 @ np.vstack([mt_at(e), [0, 0, 1]]))[:2]
            moving = cv2.warpAffine(a_color, VMt, self.v.size,
                                    borderValue=WHITE)
            mmask = cv2.warpAffine(
                np.full(self.a.shape, 255, np.uint8), VMt, self.v.size) > 0
            pa = cv2.transform(corners_a.reshape(-1, 1, 2), VMt)

            def border(poly, color):
                cv2.polylines(frame, [np.round(poly).astype(np.int32)], True,
                              color, thick, cv2.LINE_AA)

            if e < 1.0:
                # In flight: target faint beneath, copy translucent above,
                # so the landing can be watched THROUGH the moving print.
                frame[:] = cv2.addWeighted(bg, 0.45, frame, 0.55, 0)
                border(pb, TARGET_BORDER)
                blend = cv2.addWeighted(moving, 0.85, frame, 0.15, 0)
                frame[mmask] = blend[mmask]
                border(pa, MOVING_BORDER)
            else:
                # Aligned blink: full opacity, no transparency -- amber-boxed
                # copy in front, then blue-boxed target in front.
                phase = int((t - FLIGHT_END) / BLINK_PERIOD_T) % 2
                if phase == 0:
                    frame[bmask] = bg[bmask]
                    border(pb, TARGET_BORDER)
                    frame[mmask] = moving[mmask]
                    border(pa, MOVING_BORDER)
                else:
                    frame[mmask] = moving[mmask]
                    border(pa, MOVING_BORDER)
                    frame[bmask] = bg[bmask]
                    border(pb, TARGET_BORDER)

            # One tag only, on the stationary target -- a label chasing
            # the moving copy was clutter (user feedback).
            tbx, tby = pb.reshape(-1, 2).min(axis=0)
            tag = hershey(f"{self.label_b} (target)".strip())
            tag_thick = max(1, round(2 * UI))
            tag_scale = fit_scale(tag, 0.7 * UI,
                                  self.v.size[0] - int(tbx) - round(16 * UI),
                                  tag_thick)
            cv2.putText(frame, tag,
                        (int(tbx), int(pb.reshape(-1, 2)[:, 1].max())
                         + round(28 * UI)),
                        FONT, tag_scale, TARGET_BORDER,
                        tag_thick, cv2.LINE_AA)

            # NO text during the flight -- the moving image is the message.
            # Once aligned, the transformation is stated over TWO lines so it
            # fits the frame (one line cropped at both edges at 1080p).
            if self.m.flip and 0.65 <= e < 1.0:
                self._headline(frame, "Mirror horizontally", "after rotation and scaling")
            elif e >= 1.0:
                self._headline(
                    frame,
                    f"aligned: {rotation_label(rot_total)} rotation, "
                    f"{self.m.scale:.2f}x zoom" + (", mirrored" if self.m.flip else ""),
                    (f"the copy of {self.label_a} now sits on {self.label_b}"
                     if self.label_a and self.label_b else "the copy now sits on the target"))
            return frame

        if self.m.flip:
            self.v.keyframes.extend([
                (self.key_prefix + "rotated", draw(FLIGHT_END * 0.65)),
                (self.key_prefix + "mirror", draw(FLIGHT_END * 0.76)),
            ])
        self.v.emit_anim(ACT_SECONDS, draw, key_at=0.72,
                         key=self.key_prefix + "warp")

    def act_blink(self):
        wa = self.warped_b_bgr.copy()
        wa[~self.mask_b] = 255
        bb = self.b_bgr.copy()
        bb[~self.mask_b] = 255
        period = max(2, int(self.v.fps / 1.5))
        total = round(8.0 / self.speed * self.v.fps)
        # Give the aligned comparison its own viewport. Keeping the original
        # beside it wastes half the frame, especially for small source crops.
        W, H = self.v.size
        margin, top, bottom = (round(v * UI) for v in (60, 140, 80))
        box = fit_box(self.b, margin, top, W - 2 * margin, H - top - bottom)
        for i in range(total):
            show_a = (i // period) % 2 == 0
            frame = self.v.blank()
            self._draw_img(frame, wa if show_a else bb, box)
            label = (f"{self.label_a} (transformed)".strip() if show_a else self.label_b)
            self._headline(frame, "aligned blink comparison", label)
            self._footer(frame, "same aligned region; alternating panels"
                         + (" | enlarged source pixels" if box.k > 1 else ""))
            if i == period // 2:
                self.v.keyframes.append((self.key_prefix + "blink", frame.copy()))
            self.v.writer.write(frame)
            self.v.n += 1

    def act_diff(self):
        diff = cv2.absdiff(self.warped_b, self.b)
        diff = 255 - cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        diff[~self.mask_b] = 210
        frame = self.v.blank()
        self._draw_img(frame, self.a_bgr, self.box_a, alpha=0.25)
        self._show_bspace(frame, diff.astype(np.uint8))
        self._labels(frame, lb="difference (white = pixels agree)")
        self._headline(frame, "pixel difference over the overlap",
                       "near-blank means near-identical; the darkest mark "
                       "left is the printed panel LETTER, which only one "
                       "panel carries")
        self._footer(frame, f"gray border: the "
                            f"{(1 - self.m.overlap_frac):.0%} of the panel "
                            "the warped copy does not cover")
        self.v.emit(frame, 4.0 / self.speed, key=self.key_prefix + "diff")


def stats_card(vid: Video, m: Match, title: str, doi: str, quote: str,
               label_a: str, label_b: str):
    frame = vid.blank()
    y = round(120 * UI)
    put_center(frame, "the numbers", y, 1.0)
    y += round(70 * UI)
    for line in (
        f"{m.n_inliers} of {m.n_ratio_matches} matched keypoints are "
        f"geometrically consistent",
        f"recovered transform: rotation {rotation_label(m.rotation_deg)}, "
        f"scale {m.scale:.2f}x" + (", mirrored horizontally" if m.flip else ""),
        (f"the warped copy of {label_a} covers {m.overlap_frac:.1%} of "
         f"{label_b}" if label_a and label_b else
         f"the warped copy covers {m.overlap_frac:.1%} of the target"),
        f"Pearson r = {m.pearson_r:.3f} on the overlapping pixels",
    ):
        put_center(frame, line, y, 0.75, INK, 2)
        y += round(46 * UI)
    y += 20
    if quote:
        for line in wrap_lines(f'caption: "{quote}"', 0.65,
                               vid.size[0] - 240):
            put_center(frame, line, y, 0.65, DIM, 1)
            y += round(36 * UI)
        put_center(frame, "presented as parallel evidence; no magnification "
                          "relationship is stated", y, 0.65, DIM, 1)
        y += round(46 * UI)
    if title or doi:
        put_center(frame, "  ".join(x for x in (title, doi) if x), y,
                   0.65, INK, 1)
        y += round(50 * UI)
    for line in wrap_lines(
            "Quarantined signal, flagged for human review. Duplication is "
            "improbable, never impossible -- this demonstration shows what "
            "the pixels support, not a verdict about intent.",
            0.6, vid.size[0] - 200):
        put_center(frame, line, y, 0.6, DIM, 1)
        y += round(32 * UI)
    vid.emit(frame, 8.0, key="stats")


# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Static exhibit (PubPeer and similar): one PNG per pair
# ---------------------------------------------------------------------------


def pubpeer_figure(a, b, m: Match, label_a: str, label_b: str,
                   title: str, doi: str, out_path: Path,
                   a_color=None, b_color=None,
                   extra_lines=None) -> None:
    """Native-resolution colour panels with shared-region and inlier outlines.

    Identifying labels and explanations belong in the surrounding review UI
    and manifest, never in the raster. The legacy text arguments remain accepted
    for callers that also use them in their video or report.
    """
    margin, gap = 12, 18
    pw = a.shape[1] + b.shape[1] + 2 * margin + gap
    H = max(a.shape[0], b.shape[0]) + 2 * margin
    canvas = np.full((H, pw, 3), 250, np.uint8)
    ax, ay = margin, margin
    bx = margin + a.shape[1] + gap

    def _bgr(grey, colour):
        """The colour original when we have one that still lines up."""
        if colour is not None and colour.shape[:2] == grey.shape[:2]:
            return colour if colour.ndim == 3 else \
                cv2.cvtColor(colour, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

    for img, x0 in ((_bgr(a, a_color), ax), (_bgr(b, b_color), bx)):
        canvas[ay:ay + img.shape[0], x0:x0 + img.shape[1]] = img
        cv2.rectangle(canvas, (x0 - 1, ay - 1),
                      (x0 + img.shape[1] + 1, ay + img.shape[0] + 1),
                      DIM, 1, cv2.LINE_AA)

    # TWO REGIONS, and they answer different questions.
    #
    # GREEN: the region the two panels SHARE under the recovered transform --
    # each panel's own rectangle intersected with the other's, mapped. This
    # replaced the target's whole projected FRAME, which was drawn unclipped:
    # under a rotation and a scale under 1 that frame leaves the panel
    # entirely, and `10.1038--nn.3070` Figure S9 (rotation -7.3 deg, scale
    # 0.76) rendered it as two diagonals running off the corner of the image.
    # Dan, 2026-09-14, on exactly that exhibit: the finding is right and "the
    # relevant box for the transformation is actually larger" than what was
    # drawn. The shared region IS that larger extent, and clipping makes it
    # readable: it is always inside both panels.
    #
    # BLUE: the region the keypoints agreed on, which is where the fit's
    # EVIDENCE is. It is usually much smaller than the shared region, because
    # SIFT plants keypoints on corners: on that same pair the hull is a 32 px
    # strip down one nuclear layer of a retina section whose whole width
    # corresponds. Both are drawn, and the review UI names which is which, so a
    # reader is never left inferring the extent of a claim from the extent of
    # a keypoint cloud.
    minv = cv2.invertAffineTransform(m.M.astype(np.float64))
    hb, wb = b.shape
    ha, wa = a.shape

    def _rect(w, h):
        return np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)

    def _shared(frame_w, frame_h, other_w, other_h, matrix):
        """The other panel's rectangle mapped by `matrix` and intersected
        with this panel's own -- the region a reader can compare."""
        mapped = cv2.transform(_rect(other_w, other_h), matrix).reshape(-1, 1, 2)
        area, poly = cv2.intersectConvexConvex(_rect(frame_w, frame_h),
                                               mapped.astype(np.float32))
        if poly is None or area <= 0 or len(poly) < 3:
            return None
        return poly.reshape(-1, 2)

    for poly, ox in ((_shared(wa, ha, wb, hb, minv), ax),
                     (_shared(wb, hb, wa, ha, m.M.astype(np.float64)), bx)):
        if poly is None:
            continue
        pts = np.round(poly + np.array([ox, ay])).astype(np.int32)
        cv2.polylines(canvas, [pts], True, SHARED_BORDER, 2, cv2.LINE_AA)

    def _inlier_box(pts, ox, oy, shape):
        if pts is None or len(pts) < 3:
            return None
        arr = np.asarray(pts, np.float64).reshape(-1, 2)
        x0, y0 = arr.min(axis=0)
        x1, y1 = arr.max(axis=0)
        pad = 6
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        x1 = min(shape[1], x1 + pad); y1 = min(shape[0], y1 + pad)
        return (int(x0 + ox), int(y0 + oy), int(x1 + ox), int(y1 + oy))

    boxes = [_inlier_box(m.src_pts, ax, ay, a.shape),
             _inlier_box(m.dst_pts, bx, ay, b.shape)]
    for box in boxes:
        if box:
            cv2.rectangle(canvas, box[:2], box[2:], TARGET_BORDER, 3,
                          cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    print(f"wrote {out_path}  ({pw}x{H})", file=sys.stderr)



# ---------------------------------------------------------------------------
# Title slide (typeset with the website's face, not OpenCV's Hershey stroke)
# ---------------------------------------------------------------------------

#: Roboto Slab is what metascienceobservatory.org sets its headings in. The
#: system OTFs are used when present; there is no italic cut in the family
#: locally, so the journal name is sheared (a synthetic italic) rather than
#: swapped to a different family mid-line.
_SLAB = "/usr/share/fonts/opentype/roboto/slab/RobotoSlab-{}.otf"
BRAND_TEAL = (153, 122, 15)      # BGR, sampled from the site's accent rule


def _font(weight: str, size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(_SLAB.format(weight), size)
    except Exception:  # noqa: BLE001 -- fall back to PIL's default face
        from PIL import ImageFont as _IF
        return _IF.load_default()


def _shear(im, k: float = 0.22):
    """Synthetic italic: shear a rendered RGBA text image."""
    from PIL import Image
    w, h = im.size
    # PIL's AFFINE maps OUTPUT coords to INPUT coords, so the sign here is
    # counter-intuitive: `input_x = x + k*y - k*h` leans the TOP to the right
    # (a forward italic). The mirrored sign slants it backwards, which is what
    # shipped first.
    return im.transform((w + int(k * h), h), Image.AFFINE,
                        (1, k, -k * h, 0, 1, 0), resample=Image.BICUBIC)


def title_slide(vid: Video, args, *, _layout_scale: float = 1.0) -> np.ndarray:
    """Opening card: the Observatory lockup with the Herschel woodcut bled off
    the right edge, the full reference (journal italic, volume bold, then
    issue, pages, year), the render date and the agent version.

    Every field arrives by flag so the slide serves any paper; the reference is
    fetched once by the caller (CrossRef), never at render time -- the analysis
    machinery stays offline.
    """
    import numpy as _np
    from PIL import Image, ImageDraw

    UI = globals()["UI"] * _layout_scale
    W, H = vid.size
    frame = vid.blank()

    # The woodcut, full-bleed: flush to the right edge, top to bottom.
    text_right = W - round(60 * UI)
    if args.logo:
        art = cv2.imread(str(args.logo), cv2.IMREAD_COLOR)
        if art is not None:
            aw = max(1, round(art.shape[1] * H / art.shape[0]))
            art = cv2.resize(art, (aw, H), interpolation=cv2.INTER_AREA)
            x0 = max(0, W - aw)
            frame[:, x0:] = art[:, max(0, aw - (W - x0)):]
            text_right = x0 - round(56 * UI)

    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    rgb = lambda bgr: (bgr[2], bgr[1], bgr[0])          # noqa: E731
    _L = round(70 * UI)
    avail = text_right - _L

    def line(text, size, weight="Regular", color=INK, gap=10, italic=False,
             x=None):
        nonlocal y
        L = _L if x is None else x
        f = _font(weight, round(size * UI))
        for part in _pil_wrap(d, text, f, avail - (L - _L)):
            if italic:
                tw = int(d.textlength(part, font=f))
                th = round(size * UI * 1.5)
                tile = Image.new("RGBA", (tw + 8, th), (0, 0, 0, 0))
                ImageDraw.Draw(tile).text((0, 0), part, font=f,
                                          fill=rgb(color) + (255,))
                sh = _shear(tile)
                pil.paste(sh, (L, y), sh)
            else:
                d.text((L, y), part, font=f, fill=rgb(color))
            y += round(size * UI * 1.35)
        y += round(gap * UI)

    def mixed(segs, size, gap=10):
        """One line, several styles: (text, weight, italic)."""
        nonlocal y
        x = _L
        for text, weight, ital in segs:
            f = _font(weight, round(size * UI))
            tw = int(d.textlength(text, font=f))
            if ital:
                th = round(size * UI * 1.5)
                tile = Image.new("RGBA", (tw + 10, th), (0, 0, 0, 0))
                ImageDraw.Draw(tile).text((0, 0), text, font=f,
                                          fill=rgb(INK) + (255,))
                sh = _shear(tile)
                pil.paste(sh, (x, y), sh)
                x += tw + round(6 * UI)
            else:
                d.text((x, y), text, font=f, fill=rgb(INK))
                x += tw
        y += round(size * UI * 1.35) + round(gap * UI)

    # The lockup: brand mark at the left margin, vertically centred on the
    # two stacked title lines; the title indents to clear it, and everything
    # below returns to the mark's own left edge.
    # 56, was 76: real pipeline references (3-line title, 2-line
    # journal) ran the footer off an 900 px slide at 76.
    y = round(56 * UI)
    title_x = _L
    if args.brand_mark:
        # The mark ships as RGB on white; keyed to alpha from luminance and
        # re-inked, or it lands as a white rectangle on an off-white slide.
        src = Image.open(str(args.brand_mark)).convert("L")
        mh = round(112 * UI)
        mw = max(1, round(src.width * mh / src.height))
        src = src.resize((mw, mh), Image.LANCZOS)
        alpha = Image.eval(src, lambda v: 255 - v)
        mark = Image.new("RGBA", (mw, mh), rgb(INK) + (0,))
        mark.putalpha(alpha)
        title_x = _L + mw + round(30 * UI)
    # The title must stay TWO stacked lines; shrink to fit the indent rather
    # than wrap to three, which is what pushed the footer off the slide.
    title_size = 52
    while title_size > 30:
        f = _font("Bold", round(title_size * UI))
        if max(d.textlength(t, font=f)
               for t in ("The Metascience", "Observatory")) <= text_right - title_x:
            break
        title_size -= 2
    block_h = round(2 * title_size * UI * 1.35)
    if args.brand_mark:
        pil.paste(mark, (_L, y + (block_h - mark.height) // 2), mark)
    line("The Metascience", title_size, "Bold", gap=0, x=title_x)
    line("Observatory", title_size, "Bold", gap=16, x=title_x)
    # No rule under the lockup (user direction). The advance that used to
    # clear it is cut with it -- left at 34 it reads as a hole where the rule
    # was, not as deliberate space.
    y += round(12 * UI)
    line("metascienceobservatory.org", 21, color=BRAND_TEAL, gap=24)

    line("Image duplication in", 24, color=DIM, gap=12)
    if args.ref_authors:
        line(args.ref_authors, 21, color=INK, gap=6)
    if args.ref_title:
        # Keep the full title; the entire layout shrinks if the reference
        # would otherwise push the footer off the slide.
        tf = _font("Bold", round(25 * UI))
        parts = _pil_wrap(d, f'"{args.ref_title}"', tf, avail)
        for k, part in enumerate(parts):
            line(part, 25, "Bold", gap=10 if k == len(parts) - 1 else 0)

    segs = []
    if args.ref_journal:
        segs.append((args.ref_journal + " ", "Regular", True))
    if args.ref_volume:
        segs.append((args.ref_volume, "Bold", False))
    tail = f"({args.ref_issue})" if args.ref_issue else ""
    if args.ref_pages:
        tail += f"{', ' if tail else ''}pgs {args.ref_pages}"
    if args.ref_year:
        tail += f", {args.ref_year}"
    if tail:
        segs.append((tail, "Regular", False))
    if segs:
        # `mixed` draws left to right with no wrap, and a long journal name
        # ("American Journal of Physiology-Gastrointestinal and Liver
        # Physiology") ran under the woodcut. When the assembled line cannot
        # fit, the journal gets its own wrapped italic line and the
        # volume/issue/pages tail follows on the next.
        total = sum(int(d.textlength(t, font=_font(w, round(23 * UI))))
                    for t, w, _i in segs)
        if total <= avail:
            mixed(segs, 23, gap=8)
        else:
            if args.ref_journal:
                line(args.ref_journal, 23, gap=2, italic=True)
            rest = segs[1:] if args.ref_journal else segs
            if rest:
                mixed(rest, 23, gap=8)
    if args.doi:
        line(args.doi.upper(), 20, color=DIM, gap=12)

    # The footer sits at the BOTTOM, not wherever the reference ended: the
    # first pipeline render clipped "Forensic Metascience Agent v…" off the
    # slide. `max` keeps it below a reference that runs long.
    footer_h = round(2 * 19 * UI * 1.35 + 2 * UI + 30 * UI)
    y = max(y, H - footer_h)
    import datetime
    line(f"Video generated {datetime.date.today().isoformat()}", 19,
         color=DIM, gap=2)
    try:
        from metascience_observatory_image_analysis.version import __version__ as _v
    except Exception:  # noqa: BLE001 -- the slide must not need the package
        _v = None
    line("Forensic Metascience AI Toolkit" + (f" v{_v}" if _v else ""), 19,
         color=DIM)

    if y > H:
        if _layout_scale <= 0.5:
            raise ValueError("citation is too long to fit the title card")
        return title_slide(vid, args, _layout_scale=_layout_scale * 0.9)
    frame[:] = cv2.cvtColor(_np.array(pil), cv2.COLOR_RGB2BGR)
    vid.emit(frame, 5.0, key="title")
    return frame


def _pil_wrap(draw, text: str, font, max_w: int) -> list:
    words, lines, cur = text.split(), [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) > max_w and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[1],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panel_a")
    ap.add_argument("panel_b")
    ap.add_argument("--label-a", default="panel A")
    ap.add_argument("--label-b", default="panel B")
    ap.add_argument("--title", default="")
    ap.add_argument("--doi", default="")
    ap.add_argument("--quote", default="",
                    help="The figure caption's own words, shown on the card")
    ap.add_argument("--second-pair", nargs=2, metavar=("E", "F"),
                    help="A second pair replayed at 2x speed as act two")
    ap.add_argument("--second-labels", nargs=2, default=["panel E", "panel F"])
    ap.add_argument("--second-out", type=Path, default=None,
                    help="Output path for the second pair's own video "
                         "(default: <out>_pair2.mp4)")
    ap.add_argument("--pubpeer", type=Path, default=None,
                    help="Also write a static exhibit PNG for the pair "
                         "(original with the transformed region boxed, "
                         "target beside it, transformation stated on top)")
    ap.add_argument("--second-pubpeer", type=Path, default=None,
                    help="Static exhibit PNG for the second pair")
    ap.add_argument("--no-video", action="store_true",
                    help="Skip video rendering (stills only)")
    ap.add_argument("--logo", type=Path, default=None,
                    help="Artwork bled off the right edge of the title slide")
    ap.add_argument("--brand-mark", type=Path, default=None,
                    help="Small logo set left of the title lockup")
    ap.add_argument("--ref-authors", default="",
                    help="Author list for the title slide, e.g. 'Mallory M, ...'")
    ap.add_argument("--ref-title", default="")
    ap.add_argument("--ref-journal", default="", help="Rendered in italics")
    ap.add_argument("--ref-volume", default="", help="Rendered in bold")
    ap.add_argument("--ref-issue", default="")
    ap.add_argument("--ref-pages", default="")
    ap.add_argument("--ref-year", default="")
    ap.add_argument("--out", type=Path, default=Path("panel_match.mp4"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1920x1080",
                    help="canvas WxH; panels never display above "
                         "native resolution regardless")
    args = ap.parse_args()

    w, h = (int(v) for v in args.size.lower().split("x"))
    global UI
    UI = h / 720.0
    a = cv2.imread(args.panel_a, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(args.panel_b, cv2.IMREAD_GRAYSCALE)
    # the colour originals, for every frame a viewer sees (grey stays the
    # matching input, so the numbers printed below do not move)
    a_col = cv2.imread(args.panel_a, cv2.IMREAD_COLOR)
    b_col = cv2.imread(args.panel_b, cv2.IMREAD_COLOR)
    if a is None or b is None:
        print(f"cannot read {args.panel_a!r} or {args.panel_b!r}",
              file=sys.stderr)
        return 2

    m = estimate_match(a, b)
    print(f"match: {m.n_inliers}/{m.n_ratio_matches} inliers, rotation "
          f"{m.rotation_deg:.1f} deg, scale {m.scale:.3f}, overlap "
          f"{m.overlap_frac:.1%}, r={m.pearson_r:.3f}")

    def render_full(out_path, pa, pb, mm, la, lb, pa_col=None, pb_col=None):
        vid = Video(out_path, (w, h), args.fps)
        if args.logo or args.ref_title or args.ref_journal:
            title_slide(vid, args)
        pair = PairRenderer(vid, pa, pb, mm, la, lb,
                            a_color=pa_col, b_color=pb_col)
        pair.act_side_by_side("", "")
        pair.act_warp()
        pair.act_blink()
        # The closing "the numbers" card was cut (user direction); the same
        # numbers live in the --pubpeer exhibit and the console output.
        final = vid.close()
        print(f"wrote {final}  ({vid.n} frames, {vid.n / args.fps:.1f}s)", file=sys.stderr)
        for name, _ in vid.keyframes:
            print(f"  key frame: {final.with_suffix('')}_key_{name}.png")

    if args.pubpeer:
        pubpeer_figure(a, b, m, args.label_a, args.label_b,
                       args.title, args.doi, args.pubpeer,
                       a_color=a_col, b_color=b_col)
    if not args.no_video:
        render_full(args.out, a, b, m, args.label_a, args.label_b,
                    a_col, b_col)

    if args.second_pair:
        e = cv2.imread(args.second_pair[0], cv2.IMREAD_GRAYSCALE)
        f = cv2.imread(args.second_pair[1], cv2.IMREAD_GRAYSCALE)
        e_col = cv2.imread(args.second_pair[0], cv2.IMREAD_COLOR)
        f_col = cv2.imread(args.second_pair[1], cv2.IMREAD_COLOR)
        if e is None or f is None:
            print("second pair unreadable; skipped", file=sys.stderr)
        else:
            try:
                m2 = estimate_match(e, f)
            except SystemExit as exc:
                # The second video is optional -- a failed gate skips it
                # LOUDLY rather than aborting the finished first one.
                print(f"second pair failed the gate ({exc}); skipped",
                      file=sys.stderr)
            else:
                print(f"second pair: {m2.n_inliers} inliers, rotation "
                      f"{m2.rotation_deg:.1f} deg, scale {m2.scale:.3f}, "
                      f"r={m2.pearson_r:.3f}")
                la2, lb2 = args.second_labels
                if args.second_pubpeer:
                    pubpeer_figure(e, f, m2, la2, lb2, args.title,
                                   args.doi, args.second_pubpeer,
                                   a_color=e_col, b_color=f_col)
                if not args.no_video:
                    out2 = (args.second_out or
                            args.out.with_name(args.out.stem + "_pair2"
                                               + args.out.suffix))
                    render_full(out2, e, f, m2, la2, lb2, e_col, f_col)
    return 0


if __name__ == "__main__":
    sys.exit(main())

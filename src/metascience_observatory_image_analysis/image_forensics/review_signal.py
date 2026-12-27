"""Review signal: how likely an evidence group is a real reuse issue, and how
serious it would be -- a RANKING for the review queue, never a clearance.

WHY. The Retraction Watch first batch left 18,365 evidence items after every
rule-based context demotion (channel overlays, chart furniture, redeliveries,
zooms ...), all unscreened. `triage_rank` orders them with hand-weighted +2/+1
terms. Dan's own decisions (2,167 items, 209 true issues by 2026-12-02) are
enough to LEARN that ordering from the measurements the detector already
records, and to say how well it does.

TWO AXES, AS PROOFIG'S REVIEW ASSISTANT SEPARATES THEM:
  * SIGNAL -- a calibrated P(true issue | group) from a small model trained on
    Dan's labels (`scripts/review_signal/train.py`), cut into strong /
    moderate / weak at thresholds read off out-of-fold scores.
  * CONCERN -- rules, not learned: how serious the reuse would be IF real
    (cross-figure or cross-paper, a flip or rotation, acquired images on both
    sides, versus charts, low-texture pairs, a zoom inside one figure).
They combine into bands P1..P4. Nothing is hidden or cleared here: the
existing rule-based demotions stay exactly as they are, and this only orders
what survives them. An item this cannot score is `unscored` and sorts between
P2 and P3 -- never with the weakest, because unmeasured is not clean.

OUTSIDE THE DETECTOR FINGERPRINT (like `triage_rank`, `match_control`): it
reads records after detection and changes no detector answer. The MODEL FILE
is operator-supplied and local-only (it is trained on embargoed labels too):
found like `model_store` finds the panel detector, recorded by sha256 on every
score. No pickle: JSON coefficients, or an xgboost `.ubj` beside its JSON.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable, Optional

from .triage_rank import REAL_ROTATION_DEG

FEATURE_VERSION = 1
FORMAT = "review-signal-v1"
ENV_VAR = "METASCIENCE_REVIEW_SIGNAL_MODEL"
CANONICAL = "review_signal.json"

#: Detector kinds with their own indicator; anything else is `other`.
KINDS = ("transformed_match", "near_duplicate_phash", "shared_field_overlap", "identical_stream",
         "same_xref_reused", "intra_panel_clone", "cross_paper_image_reuse")
#: The splitter's panel classes (`panel_detector`), counted per group.
PANEL_TYPES = ("Microscopy", "Blots", "Body Imaging", "Graphs", "Flow Cytometry")
ACQUIRED_TYPES = ("Microscopy", "Blots", "Body Imaging")
CHART_TYPES = ("Graphs", "Flow Cytometry")
#: A same-figure match at this scale ratio or more is a magnified view.
ZOOM_SCALE = 1.5

#: Bands, stored as integers so SQL can sort them; lower is read first.
BANDS = {"P1": 10, "P2": 20, "unscored": 25, "P3": 30, "P4": 40}
BAND_NAME = {v: k for k, v in BANDS.items()}

NAN = float("nan")


def _num(value) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return NAN


def _record(item: dict) -> dict:
    """A queue `details` body, a review record, or a detector group: the record."""
    if isinstance(item.get("record"), dict):
        return item["record"]
    return item


def _measurements(rec: dict) -> dict:
    return rec.get("measurements") or rec.get("match_stats") or {}


def panel_types(rec: dict) -> list[Optional[str]]:
    return [p.get("panel_type") if isinstance(p, dict) else None for p in (rec.get("panels") or [])]


def features(item: dict, paper_evidence_items: Optional[int] = None) -> dict[str, float]:
    """One group's features, as floats. A value that was not measured is NaN,
    never 0: 0 would claim "measured and absent". Pure; never raises on a
    partial record."""
    rec = _record(item)
    m = _measurements(rec)
    kind = rec.get("detector_kind") or rec.get("kind_detail") or rec.get("tier_kind") or ""
    if rec.get("kind") == "cross" and not kind:
        kind = "cross_paper_image_reuse"
    f: dict[str, float] = {f"kind_{k}": float(kind == k) for k in KINDS}
    f["kind_other"] = float(kind not in KINDS)
    f["cross_paper"] = float(rec.get("kind") == "cross" or kind == "cross_paper_image_reuse")
    f["spans_figures"] = _num(rec.get("spans_figures")) if "spans_figures" in rec else NAN
    n = _num(m.get("n_inliers"))
    f["log_inliers"] = math.log1p(n) if n == n else NAN
    nm = _num(m.get("n_inliers_masked"))
    f["log_inliers_masked"] = math.log1p(nm) if nm == nm else NAN
    f["inlier_ratio"] = _num(m.get("inlier_ratio"))
    fracs = [v for v in (_num(m.get("matched_frac")), _num(m.get("matched_frac_a"))) if v == v]
    f["matched_min"] = min(fracs) if fracs else NAN
    f["matched_max"] = max(fracs) if fracs else NAN
    f["coverage_frac"] = _num(m.get("coverage_frac"))
    f["translation_frac"] = _num(m.get("translation_frac"))
    scale = _num(m.get("scale"))
    f["abs_log_scale"] = abs(math.log(scale)) if scale == scale and scale > 0 else NAN
    rot = _num(m.get("rotation_deg"))
    f["abs_rotation"] = min(abs(rot) % 360, 360 - abs(rot) % 360) if rot == rot else NAN
    f["abs_shear"] = abs(_num(m.get("shear_deg")))
    f["flip"] = _num(m.get("flip")) if "flip" in m else NAN
    f["same_registration"] = _num(m.get("same_registration")) if "same_registration" in m else NAN
    f["grain_r"] = _num(m.get("grain_residual_r"))
    sharp = [v for v in (_num(m.get("sharpness_a")), _num(m.get("sharpness_b"))) if v == v]
    f["sharpness_min"] = min(sharp) if sharp else NAN
    f["sharpness_ratio"] = (min(sharp) / max(sharp)) if len(sharp) == 2 and max(sharp) > 0 else NAN
    f["content_match_ratio"] = _num(m.get("content_match_ratio"))
    kept = [v for v in (_num(m.get("mask_kept_frac_a")), _num(m.get("mask_kept_frac_b"))) if v == v]
    f["mask_kept_min"] = min(kept) if kept else NAN
    f["colour_angle"] = _num(m.get("colour_angle_deg"))
    control = m.get("control") if isinstance(m.get("control"), dict) else {}
    for key in ("lift", "overlap_r", "control_r", "agree_frac", "agree_share"):
        f[f"control_{key}"] = _num(control.get(key))
    from .match_control import gate_state
    state = gate_state(control or None)
    for s in ("passed", "failed", "not_measured"):
        f[f"control_{s}"] = float(state == s)
    overlay = m.get("channel_overlay") if isinstance(m.get("channel_overlay"), dict) else {}
    f["overlay_r_channel"] = _num(overlay.get("r_channel"))
    f["overlay_cross_figure"] = float(bool(m.get("channel_overlay_cross_figure")))
    ts = m.get("text_support") if isinstance(m.get("text_support"), dict) else {}
    f["text_would_demote"] = _num(ts.get("would_demote")) if "would_demote" in ts else NAN
    f["low_texture_pair"] = float(bool(rec.get("low_texture_pair") or m.get("low_texture_pair")))
    types = panel_types(rec)
    f["n_panels"] = float(len(types)) if types else NAN
    for t in PANEL_TYPES:
        f["type_" + t.lower().replace(" ", "_")] = float(sum(x == t for x in types))
    f["type_unknown"] = float(sum(x not in PANEL_TYPES for x in types))
    f["log_paper_evidence_items"] = (math.log1p(paper_evidence_items)
                                     if paper_evidence_items is not None else NAN)
    return f


FEATURE_NAMES = tuple(features({}).keys())


def concern(item: dict) -> str:
    """How serious the reuse would be IF it is real: `high`, `moderate` or
    `low`. Rules, so a reviewer can disagree with a term. An unknown panel
    type is never a reason for `low`."""
    rec = _record(item)
    m = _measurements(rec)
    kind = rec.get("detector_kind") or ""
    types = panel_types(rec)
    acquired = bool(types) and all(t in ACQUIRED_TYPES for t in types)
    charts = bool(types) and all(t in CHART_TYPES for t in types)
    r = _num(m.get("rotation_deg"))
    r = 0.0 if r != r else abs(r) % 360
    rot = min(r, 360 - r)
    transformed = (rot > REAL_ROTATION_DEG or bool(m.get("flip"))) and kind != "intra_panel_clone"
    cross = rec.get("kind") == "cross" or kind == "cross_paper_image_reuse"
    if charts or rec.get("low_texture_pair") or m.get("low_texture_pair"):
        return "low"
    scale = _num(m.get("scale"))
    zoom = scale == scale and scale > 0 and max(scale, 1 / scale) >= ZOOM_SCALE
    if zoom and not rec.get("spans_figures") and not cross and not transformed:
        return "low"
    if cross or rec.get("spans_figures") or transformed or acquired:
        return "high"
    return "moderate"


def signal_level(p: float, thresholds: dict) -> str:
    if p >= thresholds["strong"]:
        return "strong"
    if p >= thresholds["moderate"]:
        return "moderate"
    return "weak"


def band(signal: Optional[str], concern_: str) -> int:
    """P1..P4 from signal and concern; `unscored` when there is no signal."""
    if signal is None:
        return BANDS["unscored"]
    if signal == "strong":
        return BANDS["P2"] if concern_ == "low" else BANDS["P1"]
    if signal == "moderate":
        return BANDS["P2"] if concern_ == "high" else BANDS["P3"]
    return BANDS["P3"] if concern_ == "high" else BANDS["P4"]


# ---------------------------------------------------------------- the model

def model_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base).expanduser() / "metascience-observatory" / "models" / "review_signal"


def discover_model(explicit: str | Path | None = None) -> tuple[Optional[Path], str]:
    """`(path, note)`: an explicit path or `$METASCIENCE_REVIEW_SIGNAL_MODEL` >
    `review_signal.json` in the model directory > the only `.json` there >
    nothing. Several and no canonical name REFUSES by name (as `model_store`)."""
    chosen = explicit or os.environ.get(ENV_VAR)
    if chosen:
        return Path(chosen).expanduser(), "explicit"
    folder = model_dir()
    if (folder / CANONICAL).is_file():
        return folder / CANONICAL, f"found {CANONICAL} in {folder}"
    found = sorted(folder.glob("*.json")) if folder.is_dir() else []
    if len(found) == 1:
        return found[0], f"the only model in {folder}"
    if len(found) > 1:
        return None, (f"ambiguous: {len(found)} models in {folder} and no {CANONICAL}; "
                      f"name one ({', '.join(p.name for p in found)})")
    return None, f"no review-signal model in {folder}"


def _sha256(paths: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for path in paths:
        h.update(Path(path).read_bytes())
    return h.hexdigest()


class Scorer:
    """A trained review-signal model. `score(item)` is pure given the file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads(self.path.read_text(encoding="utf-8"))
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"{self.path}: not a {FORMAT} model")
        if int(self.meta.get("feature_version", -1)) != FEATURE_VERSION:
            raise ValueError(f"{self.path}: trained on feature version {self.meta.get('feature_version')}, "
                             f"this code computes version {FEATURE_VERSION}; retrain")
        self.features = list(self.meta["features"])
        self.thresholds = self.meta["thresholds"]
        self.kinds = set(self.meta.get("kinds") or KINDS)
        files = [self.path]
        self.booster = None
        if self.meta["model"] == "xgboost":
            import xgboost
            booster_path = self.path.with_name(self.meta["booster"])
            self.booster = xgboost.Booster()
            self.booster.load_model(str(booster_path))
            files.append(booster_path)
        elif self.meta["model"] != "logistic":
            raise ValueError(f"{self.path}: unknown model {self.meta['model']!r}")
        self.sha256 = _sha256(files)

    def raw(self, rows: list[dict[str, float]]) -> list[tuple[float, list[tuple[str, float]]]]:
        """(uncalibrated logit, per-feature contributions) for each feature row."""
        out = []
        if self.booster is not None:
            import numpy as np
            import xgboost
            x = np.array([[r.get(k, NAN) for k in self.features] for r in rows], dtype=float)
            d = xgboost.DMatrix(x, feature_names=self.features, missing=NAN)
            contrib = self.booster.predict(d, pred_contribs=True)
            for row in contrib:
                out.append((float(row.sum()), list(zip(self.features, map(float, row[:-1])))))
            return out
        coef, mean, scale, median = (self.meta[k] for k in ("coef", "mean", "scale", "median"))
        for r in rows:
            parts = []
            for k in self.features:
                v = r.get(k, NAN)
                v = median[k] if v != v else v
                parts.append((k, coef[k] * (v - mean[k]) / (scale[k] or 1.0)))
            out.append((self.meta["intercept"] + sum(v for _, v in parts), parts))
        return out

    def calibrate(self, logit: float) -> float:
        a, b = self.meta["calibration"]["a"], self.meta["calibration"]["b"]
        z = a * logit + b
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))

    def score_many(self, items: list[dict], paper_counts: Optional[list[Optional[int]]] = None) -> list[dict]:
        paper_counts = paper_counts or [None] * len(items)
        rows = [features(it, n) for it, n in zip(items, paper_counts)]
        raws = self.raw(rows)
        results = []
        for it, row, (logit, parts) in zip(items, rows, raws):
            rec = _record(it)
            kind = rec.get("detector_kind") or ("cross_paper_image_reuse" if rec.get("kind") == "cross" else "")
            c = concern(it)
            base = {"concern": c, "model_sha256": self.sha256, "feature_version": FEATURE_VERSION,
                    "missing": sorted(k for k in self.features if row.get(k, NAN) != row.get(k, NAN))}
            if kind not in self.kinds:
                results.append({**base, "p": None, "signal": None, "band": band(None, c),
                                "reasons": [f"unscored: the model was not trained on kind {kind!r}"]})
                continue
            p = self.calibrate(logit)
            s = signal_level(p, self.thresholds)
            top = sorted(parts, key=lambda kv: -abs(kv[1]))[:4]
            results.append({**base, "p": round(p, 4), "signal": s, "band": band(s, c),
                            "reasons": [f"{k} {'raises' if v > 0 else 'lowers'} the signal ({v:+.2f})"
                                        for k, v in top if abs(v) > 1e-6]})
        return results

    def score(self, item: dict, paper_evidence_items: Optional[int] = None) -> dict:
        return self.score_many([item], [paper_evidence_items])[0]

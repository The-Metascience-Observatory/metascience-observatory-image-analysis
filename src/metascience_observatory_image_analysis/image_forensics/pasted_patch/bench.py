"""Null and recall for `patch_candidates` on real screened-clean panels.

    null    every Blots/Microscopy panel of the screened-clean papers in one
            labels split, as published and under each degradation; a fire
            is any candidate that passed the gates
    recall  the same panels with one synthetic edit (`inject.KINDS`) at
            each area fraction and degradation; a hit is a passed box with
            IoU >= `HIT_IOU` against the edit

The panels come from a swept corpus (`panels/panel_index.json`, its PNGs,
and its text masks). Papers are taken from ONE split of either a labels
file (its screened-clean papers and their recorded split) or a human review
fixture (`.jsonl`: every reviewed paper with no `true_issue` decision, split
in half by a hash of the paper id), so the dev split can be tuned on and the
holdout scored once. Read-only on the corpus.
"""
from __future__ import annotations

import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import detector as D
from .inject import KINDS, degrade, inject, iou

TYPES = ("Blots", "Microscopy")
FRACS = (0.01, 0.02, 0.05, 0.10)
SCALES = (1.0, 0.75, 0.5)
QUALITIES = (None, 95, 85, 75)
HIT_IOU = 0.3
#: An edit is "traceable" when the area it covers had at least this fraction
#: of the panel's background noise before the edit.
TRACEABLE_RATIO = 0.5
MAX_PER_PAPER = 20


def code_sha() -> str:
    h = hashlib.sha256()
    for name in ("detector.py", "inject.py", "bench.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:12]


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def clean_papers(labels_file: Path, split: str) -> list[str]:
    if Path(labels_file).suffix == ".jsonl":
        return review_negative_papers(labels_file, split)
    lab = json.loads(Path(labels_file).read_text(encoding="utf-8"))["labels"]
    return sorted(v["paper_dir"] for v in lab.values()
                  if v.get("screened_clean") and v.get("split") == split and v.get("paper_dir"))


def review_negative_papers(fixture: Path, split: str) -> list[str]:
    """Reviewed papers with no `true_issue` decision, halved by paper hash.
    A paper whose detector output was reviewed and found innocent is a
    negative for what the detector saw, not proof of a clean paper; the same
    holds for a screened-clean label."""
    papers: dict = {}
    for line in Path(fixture).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            papers[d["paper"]] = papers.get(d["paper"], False) or d.get("decision") == "true_issue"
    return sorted(p for p, bad in papers.items()
                  if not bad and ("dev", "holdout")[_seed("review-split", p) % 2] == split)


def panel_specs(corpus: Path, papers: list[str], types=TYPES,
                max_per_paper: int = MAX_PER_PAPER) -> tuple[list[dict], dict]:
    """One spec per usable panel (no pixels yet), and why the rest were skipped."""
    specs, skips = [], {}

    def skip(code):
        skips[code] = skips.get(code, 0) + 1

    for paper in papers:
        index = Path(corpus) / paper / "panels" / "panel_index.json"
        if not index.exists():
            skip("paper_not_swept")
            continue
        recs = json.loads(index.read_text(encoding="utf-8"))["panels"]
        byid = {r["panel_id"]: r for r in recs}
        mine = []
        for r in recs:
            if r.get("panel_type") not in types:
                continue
            if r.get("skip_reason"):
                skip("panel_skip_reason")
                continue
            src, crop = r, None
            if r.get("crop_box") and r.get("parent_panel_id"):
                src, crop = byid.get(r["parent_panel_id"]), r["crop_box"]
            path = _pixels(Path(corpus), paper, src) if src else None
            if path is None:
                skip("no_image")
                continue
            size = ([r["width"], r["height"]] if "width" in r else
                    [crop[3] - crop[1], crop[2] - crop[0]] if crop else None)
            tr = r.get("text_regions") or {}
            mine.append({"paper": paper, "uid": r["uid"], "type": r["panel_type"],
                         "path": str(path), "crop": crop, "size": size,
                         "text": (str(Path(corpus) / paper / "panels" / "text_regions" / tr["file"])
                                  if tr.get("file") else None)})
        rng = np.random.default_rng(_seed(paper))
        if len(mine) > max_per_paper:
            skips["over_per_paper_cap"] = skips.get("over_per_paper_cap", 0) + len(mine) - max_per_paper
            mine = [mine[i] for i in sorted(rng.choice(len(mine), max_per_paper, replace=False))]
        specs.extend(mine)
    return specs, skips


def _pixels(corpus: Path, paper: str, rec: dict) -> Optional[Path]:
    """The record's PNG in THIS copy of the corpus. Older sweeps stored an
    absolute `image_path` under the run's work directory; a scratch copy
    keeps the part after `/<paper>/`."""
    if rec.get("image_relpath"):
        return corpus / paper / rec["image_relpath"]
    absolute = rec.get("image_path") or ""
    marker = f"/{paper}/"
    if marker in absolute:
        local = corpus / paper / absolute.split(marker, 1)[1]
        if local.exists():
            return local
    return None


def load(spec: dict) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """(gray uint8, valid bool or None, skip code)."""
    g = cv2.imread(spec["path"], cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None, None, "unreadable_png"
    if spec["crop"]:
        y0, x0, y1, x1 = spec["crop"]
        g = g[y0:y1, x0:x1]
    if spec["size"] and [g.shape[1], g.shape[0]] != list(spec["size"]):
        return None, None, "size_mismatch"
    valid = None
    if spec["text"]:
        from ..text_regions import decode_mask
        try:
            rec = json.loads(Path(spec["text"]).read_text(encoding="utf-8"))
            if rec.get("status") == "measured":
                m = decode_mask(rec)
                if m.shape == g.shape:
                    valid = ~m
        except (OSError, ValueError, KeyError):
            return None, None, "text_mask_unreadable"
    return g, valid, ""


def _scaled_valid(valid, shape):
    if valid is None:
        return None
    return cv2.resize(valid.astype(np.uint8), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _passed(r: dict) -> list[tuple[str, list]]:
    return [(s, b) for s, bs in (r.get("boxes") or {}).items() for b in bs]


def _work(args) -> dict:
    spec, donor_spec = args
    g, valid, code = load(spec)
    if g is None:
        return {"uid": spec["uid"], "paper": spec["paper"], "skip": code}
    donor = load(donor_spec)[0] if donor_spec else None
    out = {"uid": spec["uid"], "paper": spec["paper"], "type": spec["type"], "skip": "",
           "null": {}, "recall": []}
    for scale in SCALES:
        for q in QUALITIES:
            dg, _ = degrade(g, scale=scale, quality=q)
            r = D.patch_candidates(dg, valid=_scaled_valid(valid, dg.shape))
            out["null"][f"{scale}|{q}"] = {
                "searched": r["searched"], "code": r.get("code", ""),
                "fires": [{"side": s, "box": b} for s, b in _passed(r)],
                "top": (r.get("candidates") or [None])[0]}
    # How textured the panel was where each edit lands: an edit on an area
    # that was already flat leaves no noise trace for ANY method, so recall
    # is also reported over edits on textured areas (`TRACEABLE_RATIO`).
    noise0, clipped0, _ = D.noise_map(g, valid)
    ok0 = np.isfinite(noise0) & (clipped0 < 0.5)
    background0 = float(np.median(noise0[ok0])) if ok0.any() else 0.0
    for kind in KINDS:
        if kind == "paste_other" and donor is None:
            continue
        for frac in FRACS:
            rng = np.random.default_rng(_seed(spec["uid"], kind, frac))
            edit = None
            for _ in range(10):
                edit = inject(g, kind, frac, rng, donor=donor)
                if edit is None:
                    break
                x0, y0, x1, y1 = edit[1]
                if valid is None or valid[y0:y1, x0:x1].mean() >= 0.9:
                    break
                edit = None
            if edit is None:
                out["recall"].append({"kind": kind, "frac": frac, "no_room": True})
                continue
            x0, y0, x1, y1 = edit[1]
            inner = noise0[D.cell_box(edit[1])]
            inner = inner[np.isfinite(inner)]
            orig_ratio = (float(np.median(inner)) / background0
                          if inner.size and background0 > 0 else None)
            for scale in SCALES:
                for q in QUALITIES:
                    dg, box = degrade(edit[0], scale=scale, quality=q, box=edit[1])
                    r = D.patch_candidates(dg, valid=_scaled_valid(valid, dg.shape))
                    hits = [s for s, b in _passed(r) if iou(b, box) >= HIT_IOU]
                    out["recall"].append({"kind": kind, "frac": frac, "scale": scale, "q": q,
                                          "box": box, "searched": r["searched"],
                                          "code": r.get("code", ""), "hit": bool(hits),
                                          "hit_sides": sorted(set(hits)),
                                          "orig_ratio": orig_ratio,
                                          "elsewhere": len(_passed(r)) - len(hits)})
    return out


def run(corpus: Path, labels_file: Path, split: str, *, workers: int = 8,
        max_per_paper: int = MAX_PER_PAPER, limit: Optional[int] = None) -> dict:
    papers = clean_papers(labels_file, split)
    specs, skips = panel_specs(corpus, papers, max_per_paper=max_per_paper)
    if limit:
        specs = specs[:limit]
    # The donor for paste_other is a panel from a DIFFERENT paper.
    jobs = []
    for i, s in enumerate(specs):
        donor = next((specs[(i + k) % len(specs)] for k in range(1, len(specs))
                      if specs[(i + k) % len(specs)]["paper"] != s["paper"]), None)
        jobs.append((s, donor))
    with Pool(workers) as pool:
        rows = pool.map(_work, jobs, chunksize=4)
    for r in rows:
        if r["skip"]:
            skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    rows = [r for r in rows if not r["skip"]]
    return {"code_sha": code_sha(), "corpus": str(corpus), "set": Path(corpus).name,
            "labels": str(labels_file), "split": split, "max_per_paper": max_per_paper, "constants": _constants(), "hit_iou": HIT_IOU, "traceable_ratio": TRACEABLE_RATIO,
            "n_papers_listed": len(papers), "n_papers_scored": len({r["paper"] for r in rows}),
            "n_panels": len(rows), "panel_types": _tally(r["type"] for r in rows),
            "skips": skips, "null": null_table(rows), "recall": recall_table(rows),
            "rows": rows}


def _constants() -> dict:
    return {k: getattr(D, k) for k in ("BLOCK", "STRIDE", "MIN_SIDE", "NOISE_FLOOR", "QUIET_RATIO", "MIN_BLOCKS",
                                       "MIN_SIDE_BLOCKS", "MIN_AREA_FRAC", "MAX_AREA_FRAC", "MIN_FILL",
                                       "LEVEL_STEP", "PEER_LEVEL", "PEER_QUIET_MAX", "CLIP_LO", "CLIP_HI",
                                       "NEAR_CLIP")}


def _tally(items) -> dict:
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def null_table(rows: list[dict], sides=("quiet",)) -> list[dict]:
    """Per degradation and side: panels searched, panels firing, papers firing."""
    table = []
    for key in rows[0]["null"] if rows else []:
        for side in sides + ("any",):
            searched = [r for r in rows if r["null"][key]["searched"]]
            fired = [r for r in searched
                     if any(side in ("any", f["side"]) for f in r["null"][key]["fires"])]
            papers = {r["paper"] for r in searched}
            table.append({"degradation": key, "side": side, "panels_searched": len(searched),
                          "panels_refused": len(rows) - len(searched), "panels_fired": len(fired),
                          "papers_searched": len(papers),
                          "papers_fired": len({r["paper"] for r in fired})})
    return table


def recall_table(rows: list[dict], side: str = "any") -> list[dict]:
    """Per kind x frac x degradation: edits, hits (refusals count as misses)."""
    cells: dict = {}
    for r in rows:
        for e in r["recall"]:
            if e.get("no_room"):
                continue
            k = (e["kind"], e["frac"], e["scale"], e["q"])
            c = cells.setdefault(k, {"n": 0, "hit": 0, "n_traceable": 0, "hit_traceable": 0,
                                     "hit_quiet": 0, "hit_loud": 0, "refused": 0})
            c["n"] += 1
            c["hit"] += e["hit"]
            if (e.get("orig_ratio") or 0) >= TRACEABLE_RATIO:
                c["n_traceable"] += 1
                c["hit_traceable"] += e["hit"]
            c["hit_quiet"] += "quiet" in e["hit_sides"]
            c["hit_loud"] += "loud" in e["hit_sides"]
            c["refused"] += not e["searched"]
    return [{"kind": k[0], "frac": k[1], "scale": k[2], "q": k[3], **v} for k, v in sorted(
        cells.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[0][2], -(kv[0][3] or 101)))]


def record_path(root: Path, result: dict) -> Path:
    return Path(root) / f"pasted_patch-{result['code_sha']}-{result['set']}-{result['split']}.json"


def write_record(root: Path, result: dict, *, overwrite: bool = False) -> Path:
    path = record_path(root, result)
    if path.exists() and not overwrite and result["split"] == "holdout":
        raise FileExistsError(f"{path} exists: a holdout is scored once per code")
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in result.items() if k != "rows"}
    path.write_text(json.dumps(slim, indent=1, default=str) + "\n", encoding="utf-8")
    rows_path = path.with_suffix(".rows.json")
    rows_path.write_text(json.dumps(result["rows"], default=str), encoding="utf-8")
    return path


def render(result: dict, specs_by_uid: dict, out_dir: Path, *, n: int = 20,
           degradation: str = "1.0|None") -> dict:
    """Draw up to `n` null fires (red) and `n` misses (blue, injected box) as
    PNGs, so the numbers can be eyeballed against the pixels."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale, q = degradation.split("|")
    scale, q = float(scale), (None if q == "None" else int(q))
    written = {"null_fires": 0, "misses": 0}
    rows = result["rows"]
    for r in rows:
        if written["null_fires"] >= n:
            break
        fires = r["null"][degradation]["fires"]
        if not fires:
            continue
        g, _, _ = load(specs_by_uid[r["uid"]])
        dg, _ = degrade(g, scale=scale, quality=q)
        img = cv2.cvtColor(dg, cv2.COLOR_GRAY2BGR)
        for f in fires:
            x0, y0, x1, y1 = f["box"]
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255) if f["side"] == "quiet" else (0, 165, 255), 1)
        cv2.imwrite(str(out_dir / f"null_{written['null_fires']:02d}_{_safe(r['uid'])}.png"), img)
        written["null_fires"] += 1
    rng = np.random.default_rng(0)
    misses = [(r, e) for r in rows for e in r["recall"]
              if not e.get("no_room") and not e["hit"] and e["scale"] == scale and e["q"] == q
              and e["frac"] >= 0.02 and e["kind"] in ("erase", "smudge")]
    for i in (rng.choice(len(misses), min(n, len(misses)), replace=False) if misses else []):
        r, e = misses[int(i)]
        g, valid, _ = load(specs_by_uid[r["uid"]])
        # Reproduce `_work`'s retry loop exactly, so this is the scored edit.
        rr = np.random.default_rng(_seed(r["uid"], e["kind"], e["frac"]))
        for _ in range(10):
            edit = inject(g, e["kind"], e["frac"], rr)
            if edit is None or valid is None or valid[edit[1][1]:edit[1][3], edit[1][0]:edit[1][2]].mean() >= 0.9:
                break
        dg, box = degrade(edit[0], scale=scale, quality=q, box=edit[1])
        img = cv2.cvtColor(dg, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(img, (box[0], box[1]), (box[2] - 1, box[3] - 1), (255, 0, 0), 1)
        cv2.imwrite(str(out_dir / f"miss_{written['misses']:02d}_{e['kind']}_{e['frac']}_{_safe(r['uid'])}.png"), img)
        written["misses"] += 1
    return written


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)[-80:]

"""Explicit, reproducible backend comparisons; no calibration during browsing.

Performance profiles and numerical qualifications are separate records. Neither
promotes text-exclusion consumers or changes their scientific acceptance gates.
"""

from __future__ import annotations

import contextlib
import json
import os
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..atomicio import atomic_write_text
from .contracts import digest
from .devices import cache_root, discover, qualification_key, resolve


def batch_policy(execution, hardware, shape):
    """A larger device admits only batch shapes measured on that device."""
    report = discover()
    key = qualification_key(execution.workload, report["runtime"], hardware)
    path = cache_root() / "profiles" / f"{key}.json"
    try:
        saved = json.loads(path.read_text())
        row = saved.get("batches", {}).get("x".join(map(str, shape)))
        if saved.get("passed") is True and row and row.get("identical_masks") is True:
            sizes = row["sizes"]
            limit = row.get("selected_size", 1)
            enabled = row.get("enabled_sizes", [1])
            if (
                limit in enabled
                and enabled[0] == 1
                and set(enabled) <= set(sizes)
                and sizes == [n for n in (1, 2, 4, 8, 16, 32) if n <= max(sizes)]
            ):
                return dict(
                    batch_limit=limit,
                    batch_sizes=[n for n in enabled if n <= limit],
                    shape=list(shape),
                    device_peak_bytes=int(row["incremental_bytes_per_image"]),
                )
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return dict(batch_limit=1, shape=list(shape))


@contextlib.contextmanager
def device_mode(device):
    keys = (
        "METASCIENCE_DEVICE",
        "METASCIENCE_CRAFT_DEVICE",
        "METASCIENCE_PANEL_DEVICE",
        "METASCIENCE_DOCUMENT_DEVICE",
        "METASCIENCE_MATCH_DEVICE",
        "METASCIENCE_OVERLAP_DEVICE",
        "METASCIENCE_BLOT_NCC_DEVICE",
        "METASCIENCE_VIDEO_DEVICE",
    )
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ["METASCIENCE_DEVICE"] = device
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def save_qualification(workload, report, device, evidence, *, model=None):
    """Only a completed, exact comparison can authorize automatic execution."""
    if evidence.get("passed") is not True or not evidence.get("unique_images"):
        raise ValueError("Cannot qualify missing, failed or empty evidence")
    key = qualification_key(workload, report["runtime"], device, model)
    record = dict(
        key=key,
        passed=True,
        workload=workload,
        device=device,
        evidence=evidence,
        created=time.time(),
    )
    path = cache_root() / "qualification" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(record, allow_nan=False))
    return str(path)


def _images(values, root):
    import cv2
    import numpy as np
    from ..image_forensics.text_regions import PreparedImage

    result, seen = [], set()
    for value in values:
        path = Path(value["path"] if isinstance(value, dict) else value).resolve()
        image = PreparedImage.from_bgr(cv2.imread(str(path)))
        if image.pixel_sha256 in seen:
            continue
        seen.add(image.pixel_sha256)
        target = root / (image.pixel_sha256 + ".npy")
        np.save(target, image.pixels, allow_pickle=False)
        result.append(
            dict(
                path=str(target),
                source=str(path),
                sha=image.pixel_sha256,
                shape=list(image.pixels.shape),
            )
        )
    if not result:
        raise ValueError("No decodable unique images supplied")
    return result


def calibrate_craft(images, device, output, *, save=False, rounds=2):
    try:
        return _calibrate_craft(images, device, output, save=save, rounds=rounds)
    except Exception as exc:
        path = Path(output)
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError):
            result = {}
        result.update(passed=False, status="incomplete", reason=f"{type(exc).__name__}: {exc}")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(result, allow_nan=False))
        raise


def _calibrate_craft(images, device, output, *, save=False, rounds=2):
    from ..image_forensics.image_resources import Coordinator, ResourceBudget
    from ..image_forensics.text_regions import signature
    from .execution import run
    from .broker import connect

    if rounds < 2:
        raise ValueError("At least two comparisons are required")
    values = json.loads(Path(images).read_text())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    budget = ResourceBudget.resolve()
    report = discover()
    hardware = next((x for x in report["devices"] if x["device"] == device), None)
    if hardware is None:
        raise ValueError(f"No working device {device}: {report['errors']}")
    trials, masks = [], []
    with tempfile.TemporaryDirectory(prefix="compute-calibration-") as directory:
        root = Path(directory)
        refs = _images(values, root)
        for repeat in range(rounds):
            # Alternate order; model/cache temperatures are reported separately.
            for selected in ("cpu", device) if repeat % 2 == 0 else (device, "cpu"):
                with device_mode(selected):
                    execution = resolve("craft")
                    sig = signature(execution)
                    cache = root / f"{repeat}-{selected.replace(':', '-')}"
                    cache.mkdir()
                    coordinator = Coordinator(budget) if selected == "cpu" else None
                    client = (
                        connect(cpus=budget.cpus, memory=budget.memory_bytes)
                        if selected != "cpu"
                        else None
                    )
                    try:
                        for temperature in ("cold_cache", "warm_model_uncached", "warm_cache"):
                            if temperature == "warm_model_uncached":
                                for path in cache.rglob("*.json"):
                                    path.unlink()
                            start = time.monotonic()
                            if coordinator:
                                # CPU workers inherit this disposable cache. The
                                # same production coordinator chooses their count.
                                original = os.environ.get("METASCIENCE_TEXT_CACHE")
                                os.environ["METASCIENCE_TEXT_CACHE"] = str(cache)
                                try:
                                    with ThreadPoolExecutor(coordinator.ocr_workers) as pool:
                                        results = list(
                                            pool.map(
                                                lambda r: coordinator.localize(
                                                    r["path"], os.getpid()
                                                ),
                                                refs,
                                            )
                                        )
                                finally:
                                    if original is None:
                                        os.environ.pop("METASCIENCE_TEXT_CACHE", None)
                                    else:
                                        os.environ["METASCIENCE_TEXT_CACHE"] = original
                            else:
                                results = []
                                for ref in refs:
                                    payload = run(
                                        "craft",
                                        {
                                            "path": ref["path"],
                                            "signature": sig,
                                            "cache_root": str(cache),
                                        },
                                        execution=execution,
                                        client=client,
                                    )
                                    results.append(
                                        (
                                            payload["record"],
                                            {**payload["timing"], "compute": payload["compute"]},
                                        )
                                    )
                            elapsed = time.monotonic() - start
                            valid = all(
                                r.get("status") == "measured" and r.get("mask_sha256")
                                for r, _ in results
                            )
                            masks.append(
                                tuple(
                                    (r["pixel_sha256"], r.get("mask_sha256"), r["status"])
                                    for r, _ in results
                                )
                            )
                            trial = dict(
                                round=repeat,
                                device=selected,
                                cache=temperature,
                                seconds=elapsed,
                                completed=valid,
                                workers=coordinator.ocr_workers if coordinator else 1,
                                threads=coordinator.threads if coordinator else 4,
                                cache_hits=sum(bool(t["cache_hit"]) for _, t in results),
                                results=[
                                    dict(source=ref["source"], record=r, timing=t)
                                    for ref, (r, t) in zip(refs, results)
                                ],
                            )
                            trials.append(trial)
                            atomic_write_text(
                                output,
                                json.dumps(
                                    {"passed": False, "status": "running", "trials": trials},
                                    allow_nan=False,
                                ),
                            )
                            print(
                                json.dumps({k: v for k, v in trial.items() if k != "results"}),
                                flush=True,
                            )
                    finally:
                        if coordinator:
                            coordinator.close()
                            coordinator.dispatcher.shutdown()
        passed = len(set(masks)) == 1 and all(row["completed"] for row in trials)
        medians = {
            selected: statistics.median(
                t["seconds"]
                for t in trials
                if t["device"] == selected and t["cache"] == "warm_model_uncached"
            )
            for selected in ("cpu", device)
        }
        result = dict(
            schema_version=1,
            workload="craft",
            passed=passed,
            status="completed",
            unique_images=len(refs),
            image_references=len(values),
            runtime=report,
            cpu_budget=budget.cpus,
            memory_bytes=budget.memory_bytes,
            accepted_batch_sizes=[1],
            median_uncached_seconds=medians,
            speedup=medians["cpu"] / medians[device],
            trials=trials,
        )
        if passed:
            from .batch_calibration import measure

            with device_mode(device):
                client = connect(cpus=budget.cpus, memory=budget.memory_bytes)
                result["batches"] = measure(
                    refs,
                    [r["record"] for r in trials[0]["results"]],
                    resolve("craft"),
                    hardware,
                    client,
                    root / "batches",
                    serial_seconds={
                        ref["sha"]: statistics.median(
                            trial["results"][index]["timing"]["compute"]["total_seconds"]
                            for trial in trials
                            if trial["device"] == device and trial["cache"] == "warm_model_uncached"
                        )
                        for index, ref in enumerate(refs)
                    },
                )
        if save and passed:
            evidence = dict(
                passed=True,
                unique_images=len(refs),
                reference_count=len(values),
                comparison="exact masks, statuses, repeated CPU-pool/GPU/cache trials",
                input_sha=digest([r["sha"] for r in refs]),
                report=str(output.resolve()),
            )
            result["qualification"] = save_qualification("craft", report, hardware, evidence)
            profile = (
                cache_root()
                / "profiles"
                / f"{qualification_key('craft', report['runtime'], hardware)}.json"
            )
            profile.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                profile,
                json.dumps({k: v for k, v in result.items() if k != "trials"}, allow_nan=False),
            )
            result["profile"] = str(profile)
        atomic_write_text(output, json.dumps(result, allow_nan=False))
        return result


def calibrate_match_workload(images, device, output, *, save=False, max_images=150):
    """Exact-equality evidence for the `match` workload, then (optionally) the
    qualification. `images` is the same JSON list `compute-calibrate` takes."""
    import cv2
    from .match import calibrate
    from .devices import discover

    paths = json.loads(Path(images).read_text())
    paths = [p["path"] if isinstance(p, dict) else p for p in paths][:max_images]
    sift = cv2.SIFT_create(nfeatures=2000)
    sets, used = [], []
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        _, des = sift.detectAndCompute(gray, None)
        if des is not None and len(des) >= 2:
            sets.append(des)
            # A mirrored copy is what the reflected orientation matches.
            _, des_r = sift.detectAndCompute(cv2.flip(gray, 1), None)
            if des_r is not None and len(des_r) >= 2:
                sets.append(des_r)
            used.append(str(path))
    # Exact duplicates: tied distances and certain survivors are exercised.
    sets += [sets[i].copy() for i in range(0, min(len(sets), 6), 2)]
    with device_mode(device):
        report = calibrate(sets, device=device)
    report["images"] = used
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    if save and report["passed"]:
        hw = discover()
        dev = next(d for d in hw["devices"] if d["device"] == device)
        report["qualification"] = save_qualification("match", hw, dev, report)
        atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    return report


#: Panel decision-equivalence (Dan, 2026-10-01): the GPU may differ from the
#: CPU only in the last digits of a confidence, never in a decision. These are
#: the fields every consumer reads; they must be identical.
PANEL_DECISION_FIELDS = ("boxes", "classes", "segmentation_uncertain", "reason",
                         "coverage", "n_overlapping_pairs", "unavailable")
PANEL_CONFIDENCE_TOLERANCE = 1e-4
PANEL_BOX_TOLERANCE_PX = 0.01
#: No confidence on either device may sit this close to a threshold the
#: decoder applies, or a last-digit difference could flip a keep/drop.
PANEL_THRESHOLD_MARGIN = 1e-3


def panel_equivalence(cpu: dict, gpu: dict) -> list:
    """Reasons two `detect_panels` results are NOT decision-equivalent; [] if they are."""
    from ..image_forensics.panel_detector import CONF_THRES

    problems = [f"{k}: {cpu.get(k)!r} != {gpu.get(k)!r}"
                for k in PANEL_DECISION_FIELDS if cpu.get(k) != gpu.get(k)]
    da, db = cpu.get("detections") or [], gpu.get("detections") or []
    if len(da) != len(db):
        problems.append(f"detections: {len(da)} != {len(db)}")
    for i, (x, y) in enumerate(zip(da, db)):
        if x.get("class") != y.get("class"):
            problems.append(f"detection {i}: class {x.get('class')} != {y.get('class')}")
        if any(abs(float(p) - float(q)) > PANEL_BOX_TOLERANCE_PX
               for p, q in zip(x.get("box") or [], y.get("box") or [])):
            problems.append(f"detection {i}: box {x.get('box')} vs {y.get('box')}")
        if abs(float(x["confidence"]) - float(y["confidence"])) > PANEL_CONFIDENCE_TOLERANCE:
            problems.append(f"detection {i}: confidence {x['confidence']} vs {y['confidence']}")
        for c in (x["confidence"], y["confidence"]):
            if abs(float(c) - CONF_THRES) < PANEL_THRESHOLD_MARGIN:
                problems.append(f"detection {i}: confidence {c} within "
                                f"{PANEL_THRESHOLD_MARGIN} of the {CONF_THRES} threshold")
    for k in ("confidences",):
        a, b = cpu.get(k) or [], gpu.get(k) or []
        if len(a) != len(b) or any(abs(float(p) - float(q)) > PANEL_CONFIDENCE_TOLERANCE
                                   for p, q in zip(a, b)):
            problems.append(f"{k}: {a} vs {b}")
    return problems


def calibrate_panel_workload(images, device, output, *, save=False, max_images=300):
    """Decision-equivalence evidence for the learned panel detector, CPU vs
    `device`, on real panels and whole figures; optionally the qualification."""
    import cv2
    from ..image_forensics.panel_detector import detect_panels
    from ..image_forensics.model_store import discover_panel_detector_onnx
    from .devices import discover

    weights, _ = discover_panel_detector_onnx()
    if weights is None:
        raise ValueError("No panel detector model installed")
    paths = json.loads(Path(images).read_text())
    paths = [p["path"] if isinstance(p, dict) else p for p in paths][:max_images]
    rows, seen = [], set()
    seconds = {"cpu": 0.0, device: 0.0}
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        import hashlib
        sha = hashlib.sha256(image.tobytes()).hexdigest()
        if sha in seen:
            continue
        seen.add(sha)
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        results = {}
        for selected in ("cpu", device):
            with device_mode(selected):
                t0 = time.perf_counter()
                results[selected] = detect_panels(rgb.copy(), weights)
                seconds[selected] += time.perf_counter() - t0
        problems = panel_equivalence(results["cpu"], results[device])
        rows.append({"path": str(path), "sha256": sha, "problems": problems,
                     "identical": results["cpu"].get("detections") == results[device].get("detections")})
    passed = bool(rows) and not any(r["problems"] for r in rows)
    report = {"passed": passed, "status": "completed", "workload": "panel",
              "contract": "decision_equivalence", "unique_images": len(rows),
              "bit_identical": sum(r["identical"] for r in rows),
              "not_equivalent": [r for r in rows if r["problems"]][:50],
              "tolerances": {"confidence": PANEL_CONFIDENCE_TOLERANCE,
                             "box_px": PANEL_BOX_TOLERANCE_PX,
                             "threshold_margin": PANEL_THRESHOLD_MARGIN},
              "seconds": {k: round(v, 2) for k, v in seconds.items()},
              "speedup": round(seconds["cpu"] / seconds[device], 2) if seconds[device] else None}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    if save and passed:
        hw = discover()
        dev = next(d for d in hw["devices"] if d["device"] == device)
        report["qualification"] = save_qualification("panel", hw, dev, report, model=weights)
        atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    return report


#: Tier-6 qualification (`overlap`): the device map may differ from numpy's
#: only in rounding. The four numbers read off it must agree to this, and the
#: argmax must be the same translation unless the CPU map itself has a tie.
OVERLAP_VALUE_TOLERANCE = 1e-9


def _overlap_pairs(paths, max_pairs, seed=0):
    """Real pixels, three kinds of pair: a panel against a shifted crop of
    itself (a true overlap: the peak is real), two unrelated panels (the peak
    is noise and its position is the fragile part), and either one under a
    random text-exclusion mask (the masked branch rounds the population)."""
    import cv2
    from ..image_forensics.overlap_field import MIN_SIDE_PX, _blur, dominant_channel
    from ..image_forensics.sample_validity import neighborhood

    rng = np.random.default_rng(seed)
    channels = []
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None or min(bgr.shape[:2]) < 2 * MIN_SIDE_PX:
            continue
        channels.append((str(path), bgr))
    pairs = []
    for k, (path, bgr) in enumerate(channels):
        if len(pairs) >= max_pairs:
            break
        h, w = bgr.shape[:2]
        dy, dx = int(rng.integers(0, h // 3)), int(rng.integers(0, w // 3))
        crop = bgr[dy:dy + int(h * 0.75), dx:dx + int(w * 0.75)]
        other = channels[(k + 1) % len(channels)][1]
        for kind, a_bgr, b_bgr in (("shifted_self", bgr, crop), ("unrelated", bgr, other)):
            valid_a = valid_b = None
            if k % 2:
                valid_a = rng.random(a_bgr.shape[:2]) > 0.02
                valid_b = np.ones(b_bgr.shape[:2], bool)
                y0, x0 = int(rng.integers(0, b_bgr.shape[0] // 2)), int(rng.integers(0, b_bgr.shape[1] // 2))
                valid_b[y0:y0 + 30, x0:x0 + 120] = False
            a = _blur(dominant_channel(a_bgr, valid_a), cv2)
            b = _blur(dominant_channel(b_bgr, valid_b), cv2)
            pairs.append((f"{path}|{kind}|{'masked' if k % 2 else 'plain'}", a, b,
                          neighborhood(valid_a, 8), neighborhood(valid_b, 8)))
    return pairs[:max_pairs]


def calibrate_overlap_workload(images, device, output, *, save=False, max_pairs=200):
    """CPU (numpy, the reference) vs `device` for tier 6's masked NCC map on
    real panels; the device qualifies when every pair reads off the same
    translation and the same values to `OVERLAP_VALUE_TOLERANCE`."""
    from ..image_forensics.overlap_field import masked_ncc_map, peak_on, reduce_map
    from .devices import discover

    paths = json.loads(Path(images).read_text())
    paths = [p["path"] if isinstance(p, dict) else p for p in paths]
    rows, seconds = [], {"cpu": 0.0, device: 0.0}
    peak_on(device, *_overlap_pairs(paths[:2], 1)[0][1:])          # device warm-up
    for name, a, b, va, vb in _overlap_pairs(paths, max_pairs):
        t0 = time.perf_counter()
        ncc, frac = masked_ncc_map(a, b, va, vb)
        cpu = reduce_map(ncc, frac)
        t1 = time.perf_counter()
        dev = peak_on(device, a, b, va, vb)
        t2 = time.perf_counter()
        seconds["cpu"] += t1 - t0
        seconds[device] += t2 - t1
        flat = np.sort(ncc.ravel())
        tie = bool(flat[-1] - flat[-2] <= OVERLAP_VALUE_TOLERANCE)
        deltas = [abs(x - y) for x, y in zip(cpu[2:], dev[2:])]
        problems = []
        if (cpu[0], cpu[1]) != (dev[0], dev[1]) and not tie:
            problems.append(f"argmax {cpu[:2]} vs {dev[:2]}")
        if max(deltas) > OVERLAP_VALUE_TOLERANCE:
            problems.append(f"values differ by {max(deltas):.3g}")
        if [round(x, 4) for x in cpu[2:]] != [round(x, 4) for x in dev[2:]]:
            problems.append("rounded block differs")
        rows.append({"pair": name, "shape": [list(a.shape), list(b.shape)], "cpu": list(cpu),
                     "device": list(dev), "max_delta": max(deltas), "tie": tie, "problems": problems})
    passed = bool(rows) and not any(r["problems"] for r in rows)
    report = {"passed": passed, "status": "completed", "workload": "overlap",
              "contract": "rounding_only (Dan, 2026-10-01: device result used directly, gate-measured)",
              "unique_images": len(rows), "n_pairs": len(rows),
              "max_delta": max((r["max_delta"] for r in rows), default=None),
              "argmax_differs": sum((r["cpu"][0], r["cpu"][1]) != (r["device"][0], r["device"][1])
                                    for r in rows),
              "not_equivalent": [r for r in rows if r["problems"]][:50],
              "tolerance": OVERLAP_VALUE_TOLERANCE,
              "seconds": {k: round(v, 2) for k, v in seconds.items()},
              "speedup": round(seconds["cpu"] / seconds[device], 2) if seconds[device] else None}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    if save and passed:
        hw = discover()
        dev_row = next(d for d in hw["devices"] if d["device"] == device)
        report["qualification"] = save_qualification("overlap", hw, dev_row, report)
        atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    return report


#: The device must beat the CPU on the same alignment searches by at least
#: this factor, or `auto` keeps the CPU: "use the GPU if it can" means a GPU
#: that is measured to help here, not any device that runs the kernel.
BLOT_MIN_SPEEDUP = 1.2


def _blot_items(papers, max_pairs):
    """Real strip alignment searches: every strip pair of each paper (first
    `max_pairs`), as the blot pass would ask for them, by paper."""
    import cv2
    from ..image_forensics.blots import regions as R, strips as ST
    out, images = [], 0
    for paper in papers:
        panels = Path(paper) / "panels"
        try:
            index = json.loads((panels / "panel_index.json").read_text())
        except (OSError, ValueError):
            continue
        parents, _ = R.select_parents(index, panels)
        strips = []
        for parent in parents:
            gray = cv2.imread(str(parent.png), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            images += 1
            # Text policy does not enter a numerical comparison: unmasked.
            strips += [(gray, s) for s in ST.find_strips(gray, cv2, text_mask=np.zeros(gray.shape, bool))]
        pairs = [(strips[i][0], strips[i][1], None, strips[j][0], strips[j][1], None)
                 for i in range(len(strips)) for j in range(i + 1, len(strips))][:max_pairs]
        items: list = []
        ST.compare_pairs(pairs, cv2, search=lambda batch: (items.extend(batch), ST.search_cpu(batch))[1])
        out.append((Path(paper).name, items))
    return out, images


def calibrate_blot_workload(papers, device, output, *, save=False, max_pairs=4000):
    """CPU (`strips.search_cpu`, the reference) vs `device`
    (`blot_ncc.pairs_on`) for the blot pass's strip alignment search on real
    strip pairs. The device qualifies when every candidate has the same
    alignment and shape_r to `OVERLAP_VALUE_TOLERANCE` -- a different offset
    at an equal value is a tie, and a candidate with no admissible offset on
    both sides has no alignment to compare -- AND the device is at least
    `BLOT_MIN_SPEEDUP` times faster than the CPU on the same searches."""
    from ..image_forensics.blots.strips import search_cpu
    from .blot_ncc import pairs_on
    from .devices import discover

    paths = json.loads(Path(papers).read_text())
    paths = [p["path"] if isinstance(p, dict) else p for p in paths]
    groups, images = _blot_items(paths, max_pairs)
    pairs_on(device, groups[0][1][:4] if groups and groups[0][1] else [])          # warm-up
    seconds = {"cpu": 0.0, device: 0.0}
    rows, n_items, ties, none_both = [], 0, 0, 0
    for name, items in groups:
        t0 = time.perf_counter()
        ref = search_cpu(items)
        t1 = time.perf_counter()
        dev = pairs_on(device, items)
        t2 = time.perf_counter()
        seconds["cpu"] += t1 - t0
        seconds[device] += t2 - t1
        n_items += len(items)
        problems = []
        for k, (x, y) in enumerate(zip(ref, dev)):
            if x[0] <= -1 and y[0] <= -1:
                none_both += 1
                continue
            if (x[0] <= -1) != (y[0] <= -1) or abs(x[0] - y[0]) > OVERLAP_VALUE_TOLERANCE:
                problems.append({"item": k, "cpu": list(x), "device": list(y)})
            elif x[1:] != y[1:]:
                ties += 1
        rows.append({"paper": name, "items": len(items), "problems": problems[:20],
                     "n_problems": len(problems)})
    speedup = round(seconds["cpu"] / seconds[device], 2) if seconds[device] else None
    equivalent = bool(n_items) and not any(r["n_problems"] for r in rows)
    passed = equivalent and speedup is not None and speedup >= BLOT_MIN_SPEEDUP
    report = {"passed": passed, "status": "completed", "workload": "blot_ncc",
              "contract": "rounding_only: same alignment and shape_r to 1e-9 on every candidate "
                          "(equal-value ties and no-offset candidates excepted), and faster than the CPU",
              "unique_images": images, "n_papers": len(groups), "n_items": n_items,
              "ties": ties, "no_admissible_offset_both": none_both, "equivalent": equivalent,
              "not_equivalent": [r for r in rows if r["n_problems"]][:20],
              "tolerance": OVERLAP_VALUE_TOLERANCE, "min_speedup": BLOT_MIN_SPEEDUP,
              "seconds": {k: round(v, 2) for k, v in seconds.items()}, "speedup": speedup}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    if save and passed:
        hw = discover()
        dev_row = next(d for d in hw["devices"] if d["device"] == device)
        report["qualification"] = save_qualification("blot_ncc", hw, dev_row, report)
        atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    return report


def document_differences(cpu: dict, dev: dict) -> list:
    """What a downstream consumer would read differently from two Docling
    extractions of one PDF: errors, body text, per-page text, references,
    and every table cell and caption. [] means identical."""
    problems = []
    if cpu.get("error") or dev.get("error"):
        if cpu.get("error") != dev.get("error"):
            problems.append(f"error: {cpu.get('error')!r} vs {dev.get('error')!r}")
        return problems
    for key in ("text", "references"):
        a, b = cpu.get(key) or "", dev.get(key) or ""
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            problems.append(f"{key}: {len(a)} vs {len(b)} chars, first difference at {first}: "
                            f"{a[first:first + 40]!r} vs {b[first:first + 40]!r}")
    pa, pb = cpu.get("pages") or [], dev.get("pages") or []
    if len(pa) != len(pb):
        problems.append(f"pages: {len(pa)} vs {len(pb)}")
    else:
        changed = [i + 1 for i, (x, y) in enumerate(zip(pa, pb)) if x != y]
        if changed:
            problems.append(f"page text differs on pages {changed[:10]}")
    ta, tb = cpu.get("tables") or [], dev.get("tables") or []
    if len(ta) != len(tb):
        problems.append(f"tables: {len(ta)} vs {len(tb)}")
    for i, (x, y) in enumerate(zip(ta, tb)):
        if x.get("caption") != y.get("caption"):
            problems.append(f"table {i + 1}: caption differs")
        cx, cy = x.get("cells") or [], y.get("cells") or []
        if cx != cy:
            n = sum(1 for r, s in zip(cx, cy) for u, v in zip(r, s) if u != v)
            shape = (len(cx), max((len(r) for r in cx), default=0)), (len(cy), max((len(r) for r in cy), default=0))
            problems.append(f"table {i + 1}: {n} cell(s) differ, shapes {shape[0]} vs {shape[1]}")
    return problems


def calibrate_document_workload(pdfs, device, output, *, save=False, max_pdfs=30):
    """Docling CPU vs `device` on real PDFs, each extracted from a SCRATCH COPY
    (extraction writes a cache beside its input, and a calibration must not
    replace the extraction real papers are read from). Exact contract: the
    device qualifies only when every PDF reads identically."""
    import shutil
    from ..extraction.docling_tables import extract_pdf_tables
    from .devices import discover

    paths = json.loads(Path(pdfs).read_text())
    paths = [p["path"] if isinstance(p, dict) else p for p in paths][:max_pdfs]
    rows, seconds = [], {"cpu": 0.0, device: 0.0}
    with tempfile.TemporaryDirectory(prefix="document-calibration-") as scratch:
        for k, path in enumerate(paths):
            results = {}
            for selected in ("cpu", device):
                copy = Path(scratch) / selected / str(k) / Path(path).name
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, copy)
                with device_mode(selected):
                    t0 = time.perf_counter()
                    results[selected] = extract_pdf_tables(copy, use_cache=False)
                    seconds[selected] += time.perf_counter() - t0
            problems = document_differences(results["cpu"], results[device])
            rows.append({"path": str(path), "problems": problems,
                         "n_tables": results["cpu"].get("n_tables"),
                         "n_text_chars": results["cpu"].get("n_text_chars"),
                         "device_error": results[device].get("error")})
    passed = bool(rows) and not any(r["problems"] for r in rows)
    report = {"passed": passed, "status": "completed", "workload": "document",
              "contract": "exact (text, pages, references, every table cell)",
              "unique_images": len(rows), "n_pdfs": len(rows),
              "identical": sum(not r["problems"] for r in rows),
              "rows": rows,
              "seconds": {k: round(v, 2) for k, v in seconds.items()},
              "speedup": round(seconds["cpu"] / seconds[device], 2) if seconds[device] else None}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    if save and passed:
        hw = discover()
        dev_row = next(d for d in hw["devices"] if d["device"] == device)
        report["qualification"] = save_qualification("document", hw, dev_row, report)
        atomic_write_text(Path(output), json.dumps(report, allow_nan=False))
    return report

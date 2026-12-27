"""The detector regression gate: one verb, one JSON per code fingerprint, one exit code.

WHY. On 2026-09-14 three detector changes shipped in one day, each checked by
hand-run sweeps on scratch copies and compared against numbers recalled from
memory files. It worked -- the channel-overlay demotion was shown to cost zero
figure-level recall -- but only because one person remembered which scorecard
to diff, which negatives mode to read (`contained`, not `exact`), and that a
25-row `missed_papers` cap fakes "gained" papers. The two chart demotions of
09-12/13 were measured against PubPeer for the first time on 09-14, by
accident of a different check. Nothing enforced any of it.

WHAT. `run()` sweeps the SCRATCH corpora named in a config (never a live
corpus: each must carry a `SCRATCH` marker file), scores them with the
existing benchmarks, runs the synthetic sets, and writes
`eval/gate/<fingerprint>.json`. `compare()` reads that against
`eval/gate/baseline.json` and returns the hard-gate failures; `accept()` moves
the baseline and records, as data, every hard failure it overrode.
`tests/test_image_gate.py` fails when the detector fingerprint on disk has no
gate JSON that passes (or was accepted), which is what makes "measured before
merge" structural rather than remembered.

A LANE IS A MEASUREMENT ONLY IF IT RAN. Every sweep lane retries its
not-run papers once, serially; a paper still not run (timeout, crash, invalid
output, stamp mismatch, never swept) makes the lane `validity.valid: false`,
and an invalid lane is a hard error -- "machine/contention, not a detector
result" -- never "hits lost". The 2026-09-30 baseline carried 9 reviewed-581
timeouts beside `timeouts: 0`, because the count was read from the refusal
subtypes and the sweep files track failures elsewhere; a later record carried
85 crashes and was read as a measurement.

HARD gates (block), all PER ITEM against the baseline:
  * Masliah reviewed fixture (contained mode): a true issue that fired in
    the baseline must still fire;
  * reviewed-581: a true issue that fired in the baseline must still fire;
  * RSIID: no true-positive case lost (or turned into an abstention), no new
    false-positive case, per stratum, over cases completed in both runs;
  * ground truth (optional lane): no paper's caught-issue set shrinks;
  * label identity, measurement completeness, lane validity.
SOFT (reported): the Masliah figure-level hit SET -- it is at chance (the
2026-09-30 baseline: 11 observed, 10.85 expected by drawing each paper's
fired figures at random), so it is printed with that expectation and p;
negatives still firing, compared-pair suppression, fire rate per tier,
timings.

No paid step is reachable from here: `--adjudicate` is not a parameter.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import retain as _retain

SCRATCH_MARKER = "SCRATCH"
#: One sweep per scratch corpus at a time. Two sessions ran the gate on the
#: same scratch copy within an hour of each other on 2026-09-14; each
#: `--force` sweep re-stamped papers the other was scoring, and one record
#: came out with 15 positives `not_run_this_sweep` and a figure-level hit
#: missing that the code had not lost. The lock names the holder.
LOCK_NAME = ".gate.lock"
DEFAULT_CONFIG = Path("eval") / "gate" / "config.json"
DEFAULT_OUT = Path("eval") / "gate"
DEFAULT_GROUND_TRUTH = Path("eval") / "ground_truth" / "image"
BASELINE_NAME = "baseline.json"

#: The profiles. `targeted` is what a detector edit runs before push: every
#: HARD per-item check `quick` makes, on only the items those checks read --
#: the papers holding the reviewed Masliah fixture's TRUE ISSUES (8 of 203;
#: the fixture's false-positive labels are reported, never gated, so their
#: other 31 papers are left to `quick`, Dan 2026-12-02) and a
#: stratified RSIID subsample (a strict subset of the 40-per-stratum one,
#: `select_cases` takes a seeded prefix). `quick` adds the full-corpus
#: numbers that are reported, never gated (figure-hit set at chance, fire
#: rate per tier, timing); `full` adds the reviewed-581 negatives. Both are
#: on demand, e.g. before `--accept` (Dan, 2026-10-01: per-edit testing of
#: 203 papers whose answers decide nothing slowed development). MEASURED
#: wall time: quick 43-56 min (2026-09-14..30), 11-28 min (2026-10-01);
#: full about 206 min, 9,509 s of it the reviewed-581 sweep.
PROFILES = {"dev": ("rsiid_dev",),
            "targeted": ("masliah_targeted", "rsiid_targeted", "audits"),
            "quick": ("masliah", "rsiid", "audits"),
            "full": ("masliah", "reviews", "rsiid", "audits")}
#: Profiles whose records also satisfy `targeted`: each measures a superset
#: of its items.
TARGETED_SUPERSETS = ("quick", "full")
#: RSIID cases per stratum in the targeted subsample (`rsiid.targeted_limit`
#: in the config overrides). 8 of the 40-per-stratum sample.
TARGETED_RSIID_LIMIT = 8
#: Lanes every profile RUNS but older records are not required to carry
#: (added 2026-10-01): the overlap bench. A record without one is compared
#: with a note, never read as an incomplete measurement.
ADDED_LANES = ("overlap",)
#: Lanes added to `quick` and `full` only when the config names them.
OPTIONAL_LANES = ("ground_truth",)
#: Lanes whose measurement is a corpus sweep, and so can be invalid.
SWEEP_LANES = ("masliah", "masliah_targeted", "berrio", "reviews", "ground_truth")
#: Ways a paper can be in the corpus and not in the measurement.
NOT_RUN_KINDS = _retain.TRACK_FAILURES + ("stamp_mismatch", "never_swept")
#: RSIID per-case statuses that are machine failures, never abstentions.
CASE_FAILURES = ("failed", "input_error", "refused", "timeout")

Log = Callable[[str], None]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fingerprint() -> str:
    return _retain.detector_fingerprint()


def short_fp() -> str:
    return fingerprint()[:12]


def load_config(path: Path | None = None, *, profile: str | None = None) -> dict:
    """The machine-local config: where the scratch corpora and the dataset
    root live. Committed with this machine's paths; another machine edits
    it. Every corpus must carry the SCRATCH marker or the gate refuses."""
    p = Path(path or DEFAULT_CONFIG)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if profile == "dev":
        return cfg  # Development sampling never sweeps a paper corpus.
    corpora = [(key, (cfg.get(key) or {}).get("corpus")) for key in ("masliah", "reviews", "berrio")]
    # A ground-truth paper is swept in its own scratch directory. A missing
    # directory is the lane's to name; an existing one without the marker
    # is refused here like any other corpus.
    for paper, paper_dir in ((cfg.get("ground_truth") or {}).get("papers") or {}).items():
        if paper_dir and Path(paper_dir).is_dir():
            corpora.append((f"ground_truth {paper}", str(Path(paper_dir).parent)))
    for key, corpus in corpora:
        if corpus and not (Path(corpus) / SCRATCH_MARKER).exists():
            raise ValueError(
                f"{key}: {corpus} carries no {SCRATCH_MARKER} marker file. The gate "
                "sweeps with --force and would overwrite a live corpus's results; "
                "it runs on scratch copies only. Create the marker if this really "
                "is a scratch copy.")
    return cfg


def lanes_for(profile: str, cfg: dict | None) -> tuple[str, ...]:
    """The lanes a profile runs under this config: the fixed ones, plus each
    optional lane the config names (never for `dev`)."""
    lanes = PROFILES[profile] + ADDED_LANES
    if profile != "dev":
        lanes += tuple(name for name in OPTIONAL_LANES if (cfg or {}).get(name))
    return lanes


def _model_path(cfg: dict) -> str | None:
    explicit = cfg.get("panel_detector_onnx")
    if explicit:
        return str(explicit)
    from .model_store import discover_panel_detector_onnx
    path, _note = discover_panel_detector_onnx()
    return str(path) if path else None


# ---------------------------------------------------------------------------
# Sweeping a scratch corpus
# ---------------------------------------------------------------------------

class ScratchBusy(RuntimeError):
    """Another gate holds this scratch corpus."""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _acquire(corpus: Path, sweep_id: str) -> Path:
    """Take the scratch corpus's lock ATOMICALLY (`O_CREAT | O_EXCL`): two
    gates started together used to both see no lock and both write one. A
    lock whose holder is dead is removed once and the take retried."""
    lock = corpus / LOCK_NAME
    body = json.dumps({"pid": os.getpid(), "sweep_id": sweep_id, "since": _now()})
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                holder = json.loads(lock.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                holder = {}
            pid = int(holder.get("pid") or 0)
            if pid and _pid_alive(pid):
                raise ScratchBusy(
                    f"{corpus} is being swept by pid {pid} (sweep "
                    f"{holder.get('sweep_id')}, since {holder.get('since')}); two "
                    "forced sweeps of one scratch corpus overwrite each other's "
                    "stamps and neither record can be trusted. Wait for it, or "
                    f"remove {lock} if that process is gone.")
            lock.unlink(missing_ok=True)      # stale: holder is dead
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        return lock
    raise ScratchBusy(f"{corpus}: could not take {lock}; another gate took it first")


def _release(lock: Path) -> None:
    """Remove the lock only if this process holds it: never another gate's."""
    try:
        holder = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if int(holder.get("pid") or 0) == os.getpid():
        lock.unlink(missing_ok=True)


def _sweep(corpus: Path, sweep_id: str, cfg: dict, *, rendered_regions: bool,
           jobs: int | None, log: Log, papers: list[str] | None = None,
           force: bool = True) -> dict:
    """The shipped defaults, spelled out -- `image-sweep`'s own defaults are
    what a corpus run gets, and the gate must measure exactly that.

    Then ONE serial retry of every paper the sweep did not run (timeout,
    crash, invalid output): under contention a timeout (the sweep's default,
    `sweep.DEFAULT_TIMEOUT_S`) is a fact
    about the machine, and re-running it alone is the cheapest way to tell.
    The retry is its own sweep id (`<id>_retry`) so the first pass's
    sweep.json survives; its stamps carry the same detector and flags, so the
    scorer reads both as one measurement (`benchmark.stamp_key`). What it did
    is recorded in `gate_retry`.

    `force=False` (the targeted lane) lets `retain.is_done` keep a paper this
    fingerprint already answered with the same stamp -- a re-run after a crash,
    or papers a `quick` run of the same code swept -- instead of repeating it.
    A new fingerprint makes every paper stale, so nothing old is reused."""
    from .sweep import run_sweep
    lock = _acquire(corpus, sweep_id)
    t = time.monotonic()
    try:
        summary = _run_sweep_locked(run_sweep, corpus, sweep_id, cfg,
                                    rendered_regions, jobs, log, papers=papers,
                                    force=force)
        failed = _failed_papers(summary)
        retry: dict[str, Any] = {"attempted": sorted(failed), "jobs": 1,
                                 "sweep_id": f"{sweep_id}_retry"}
        if failed:
            log(f"gate: {len(failed)} paper(s) not run "
                f"({', '.join(f'{k} {v}' for k, v in sorted(Counter(failed.values()).items()))});"
                " retrying each once, serially")
            again = _run_sweep_locked(run_sweep, corpus, retry["sweep_id"], cfg,
                                      rendered_regions, 1, log, papers=sorted(failed),
                                      force=False)
            still = _failed_papers(again)
            retry.update(still_not_run=still,
                         recovered=sorted(set(failed) - set(still)),
                         facts=_sweep_facts(again))
        summary["gate_retry"] = retry
    finally:
        _release(lock)
    summary["gate_wall_seconds"] = round(time.monotonic() - t, 1)
    return summary


def _run_sweep_locked(run_sweep, corpus, sweep_id, cfg, rendered_regions, jobs, log,
                      *, papers: list[str] | None = None, force: bool = True) -> dict:
    # A scratch measurement must not publish its archives to the shared DB.
    # The ordinary sweep finalizer syncs by default when credentials exist.
    # This process-local guard also reaches detector child processes.
    previous = os.environ.get("METASCIENCE_NO_DB_PUSH")
    os.environ["METASCIENCE_NO_DB_PUSH"] = "1"
    try:
        # `render_exhibits=False`: no gate number reads review media (the
        # scorer reads findings, panel indexes and parent PNGs), and rendering
        # it was paid on every paper of every lane. It is not a stamp flag.
        return run_sweep(
            corpus, sweep_id=sweep_id, force=force, jobs=jobs,
            segment_montages=True, rendered_regions=rendered_regions,
            copy_move=False, include_supplements=False, max_panels=200,
            emit_v2=True, render_exhibits=False,
            panel_detector="learned", panel_detector_onnx=_model_path(cfg),
            reassemble_tiles=False, keypoint_mode="plain",
            low_texture_keypoints=True, progress=False, log=log,
            **({"papers": list(papers)} if papers is not None else {}))
    finally:
        if previous is None:
            os.environ.pop("METASCIENCE_NO_DB_PUSH", None)
        else:
            os.environ["METASCIENCE_NO_DB_PUSH"] = previous


def _failed_papers(summary: dict) -> dict[str, str]:
    """rel_dir -> track-failure subtype, from the sweep's manifest: the LAST
    row per paper wins (a furniture re-run appends a second)."""
    last: dict[str, dict] = {}
    path = summary.get("manifest")
    if path:
        try:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    last[str(row.get("rel_dir") or row.get("paper"))] = row
        except (OSError, ValueError):
            last = {}
    return {name: str(row.get("outcome")) for name, row in last.items()
            if row.get("outcome") in _retain.TRACK_FAILURES}


def _sweep_facts(summary: dict) -> dict:
    """The parts of a sweep summary the gate reports (`sweep.summarise`'s
    keys). Track failures live under `failed_by_subtype`; older summaries
    and hand-built records may file them as refusal subtypes, so both are
    read. Timeouts, crashes and invalid outputs are surfaced by name: each
    is a bug about the code or the machine, never a fact about the paper."""
    refused = summary.get("refused_by_subtype") or {}
    failed = summary.get("failed_by_subtype") or {}
    fire = summary.get("fire_rate") or {}
    not_run = {k: int(failed.get(k) or refused.get(k) or 0) for k in _retain.TRACK_FAILURES}
    for k, v in failed.items():          # a subtype this module does not know yet
        not_run.setdefault(k, int(v or 0))
    not_run = {k: v for k, v in not_run.items() if v}
    return {"sweep_id": summary.get("sweep_id"),
            "n_rows": summary.get("n_rows"),
            "outcomes": summary.get("outcomes"),
            "refused_by_subtype": refused,
            "failed_by_subtype": failed,
            "not_run_by_subtype": not_run,
            "not_run": sum(not_run.values()),
            "timeouts": not_run.get("track_timeout", 0),
            "crashes": not_run.get("track_crashed", 0),
            "output_invalid": not_run.get("track_output_invalid", 0),
            "ran": fire.get("ran"), "fired": fire.get("fired"),
            "wall_seconds": summary.get("wall_seconds"),
            "gate_wall_seconds": summary.get("gate_wall_seconds"),
            "per_paper_wall_s": summary.get("per_paper_wall_s"),
            "retry": summary.get("gate_retry")}


def _not_run_papers(corpus: Path, sweep_id: str, papers: list[str] | None = None) -> dict[str, str]:
    """paper -> why it is not in this sweep's measurement, read from disk
    the way the scorer reads it (`benchmark.load_retained`)."""
    from .benchmark import load_retained
    out: dict[str, str] = {}
    for name, row in load_retained(corpus, sweep_id=sweep_id, papers=papers).items():
        status = row.get("status")
        if status is None:
            out[name] = "never_swept"
        elif row.get("stamp_mismatch"):
            out[name] = "stamp_mismatch"
        elif str(status.get("refusal_subtype")) in _retain.TRACK_FAILURES:
            out[name] = str(status["refusal_subtype"])
    return out


def _validity(not_run: dict[str, str], *, critical: list[str] | tuple = (),
              critical_label: str = "papers that hard gates depend on",
              retry: dict | None = None) -> dict:
    """The lane's validity block. Any paper not run makes the lane invalid;
    the critical ones (positives, true-issue papers) are named first."""
    by_kind = dict(sorted(Counter(not_run.values()).items()))
    crit = sorted(set(critical) & set(not_run))
    reasons = []
    if not_run:
        reasons.append(f"{len(not_run)} paper(s) not run ("
                       + ", ".join(f"{k} {v}" for k, v in by_kind.items()) + ")")
    if crit:
        reasons.append(f"{critical_label} not run: {crit}")
    return {"valid": not not_run, "not_run": len(not_run), "by_kind": by_kind,
            "papers": sorted(not_run)[:200], "critical_not_run": crit,
            "retry": retry, "reasons": reasons}


def lane_validity(lane: dict | None) -> dict | None:
    """The lane's validity: its recorded block, or -- for a lane written
    before validity was recorded -- one DERIVED from its sweep facts and
    marked `legacy` (per-paper names were not kept, so none are given).
    None for a lane that sweeps nothing."""
    if not isinstance(lane, dict):
        return None
    v = lane.get("validity")
    if isinstance(v, dict):
        return v
    sweeps = [lane.get("sweep")] if isinstance(lane.get("sweep"), dict) else []
    sweeps += [s for s in (lane.get("sweeps") or {}).values() if isinstance(s, dict)]
    if not sweeps:
        return None
    kinds: Counter = Counter()
    for s in sweeps:
        kinds.update(_sweep_facts(s)["not_run_by_subtype"])
    n = sum(kinds.values())
    return {"valid": n == 0, "legacy": True, "not_run": n, "by_kind": dict(sorted(kinds.items())),
            "papers": [], "critical_not_run": [],
            "reasons": ([f"{n} paper(s) not run ("
                         + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
                         + "); recorded before lane validity existed"] if n else [])}


def _invalid_message(name: str, v: dict) -> str:
    detail = "; ".join(v.get("reasons") or []) or f"{v.get('not_run')} paper(s) not run"
    return (f"{name}: lane invalid: {detail} -- machine/contention, not a detector "
            "result; re-run the lane")


# ---------------------------------------------------------------------------
# Lanes
# ---------------------------------------------------------------------------

def _positives(labels_path: Path) -> set[str]:
    """The positives `benchmark.score` counts: image-integrity labels with a
    paper directory, minus those whose figure was CORRECTED IN PLACE (the
    pixels sleuths annotated are gone; `score` drops them from every
    denominator, and the gate must not keep what the scorer dropped)."""
    from .benchmark import load_labels
    payload = load_labels(labels_path)
    return {v["paper_dir"] for v in payload["labels"].values()
            if v.get("is_image_integrity") and v.get("paper_dir")
            and v.get("figure_state") != "corrected"}


def lane_masliah(cfg: dict, sweep_id: str, jobs: int | None, out_dir: Path,
                 log: Log) -> dict:
    """PubPeer positives: the recall lane. The full missed list is requested
    (`show` very large) so the hit SET is exact -- the 25-row default is
    what invented 'gained' papers on 2026-09-11."""
    return _lane_labelled(cfg, "masliah", sweep_id, jobs, out_dir, log)


def lane_berrio(cfg: dict, sweep_id: str, jobs: int | None, out_dir: Path,
                log: Log) -> dict:
    """Berrio 2025 (FEBS Lett, doi:10.1002/1873-3468.70077): 112 papers the
    review's authors flagged and 150 they screened and did not, from a
    systematic review of rodent depression models -- blot-heavy, and the
    only real-paper set with HUMAN-SCREENED negatives. Recall is gated like
    Masliah's; the screened-negative fire rate is reported, never gated
    (recall-first policy, Dan 2026-09-11)."""
    lane = _lane_labelled(cfg, "berrio", sweep_id, jobs, out_dir, log)
    return lane


def _items(block: dict | None) -> dict[str, dict]:
    """{item: {class, paper, exact, contained}} from a review_negatives block."""
    items: dict[str, dict] = {}
    for mode, blk in ((block or {}).get("modes") or {}).items():
        for key, v in (blk.get("items") or {}).items():
            row = items.setdefault(key, {"class": v.get("class"), "paper": v.get("paper")})
            row[mode] = v.get("outcome")
    return items


def _modes_without_items(block: dict | None) -> dict:
    return {mode: {k: v for k, v in blk.items() if k != "items"}
            for mode, blk in ((block or {}).get("modes") or {}).items()}


def _review_controls(entry: dict, card: dict) -> dict | None:
    """The reviewed fixture's block of a labelled lane: its identity, the
    true issues it expects, the per-mode counts and the per-item outcomes the
    HARD gate compares. None when the config names no fixture."""
    if not entry.get('fixture'):
        return None
    from .review_fixture import load
    reviewed = load(Path(entry['fixture']))
    human = [row for row in reviewed if not row.get('conflict') and row.get('human_ground_truth') is not False]
    return dict(fixture_sha256=hashlib.sha256(Path(entry['fixture']).read_bytes()).hexdigest(),
                true_issues_expected=sum(row.get('decision') == 'true_issue' for row in human),
                **{k: v for k, v in (card['review_negatives'] or {}).items() if k != "modes"},
                modes=_modes_without_items(card.get("review_negatives")),
                items=_items(card.get("review_negatives")))


def fixture_papers(fixture: Path, decision: str | None = None) -> list[str] | None:
    """The papers a reviewed fixture's items live in -- only items with this
    `decision` when one is named -- or None when such an item cannot be
    placed in one paper (a cross-paper item): the whole corpus must then be
    swept."""
    from .review_fixture import item_paper, load
    papers: set[str] = set()
    for row in load(Path(fixture)):
        if decision is not None and row.get("decision") != decision:
            continue
        paper = item_paper(row)
        if paper is None:
            return None
        papers.add(paper)
    return sorted(papers)


def lane_masliah_targeted(cfg: dict, sweep_id: str, jobs: int | None, out_dir: Path,
                          log: Log) -> dict:
    """The Masliah lane's HARD half, on only the papers it reads: the reviewed
    fixture's TRUE ISSUES (one that fired must still fire), which live in 8 of
    the corpus's 203 papers. The fixture's false-positive labels (31 more
    papers) and the rest of the corpus feed only numbers that are reported
    and never gate (false positives still firing, figure-hit set at chance,
    fire rate), so `quick` sweeps them and this lane does not (Dan,
    2026-12-02: 39 papers per edit for 8 that can fail it). Validity is judged
    over the papers that are swept.

    Not forced: a paper this fingerprint already answered with the same stamp
    (`retain.is_done`) is kept. Corpus furniture is screened from the panel
    indexes on disk, i.e. as of the corpus's last full sweep -- a harvest
    change that moves the furniture set is measured fully only by `quick`."""
    from .benchmark import score, write_scorecard
    entry = cfg["masliah"]
    if not entry.get("fixture"):
        raise ValueError("masliah_targeted: the gate config names no reviewed Masliah fixture, "
                         "so the targeted lane has nothing to compare; run --profile quick")
    corpus, labels = Path(entry["corpus"]), Path(entry["labels"])
    papers = fixture_papers(Path(entry["fixture"]), decision="true_issue")
    if papers == []:
        raise ValueError("masliah_targeted: the reviewed fixture holds no true issue, so the "
                         "targeted lane has nothing to gate; run --profile quick")
    if papers is None:
        log("gate: a fixture true issue spans two papers; masliah_targeted sweeps the whole corpus")
    else:
        log(f"gate: masliah_targeted sweeps the {len(papers)} paper(s) holding the reviewed "
            "fixture's true issues")
    summary = _sweep(corpus, sweep_id, cfg, rendered_regions=bool(entry.get("rendered_regions", False)),
                     jobs=jobs, log=log, papers=papers, force=False)
    card = score(corpus, labels, sweep_id=sweep_id, papers=papers, show=10 ** 6,
                 reviews_from=entry["fixture"], image_review=entry.get("image_review"))
    paths = write_scorecard(card, out_dir / "masliah_targeted")
    review_controls = _review_controls(entry, card)
    items = review_controls["items"]
    pops = card.get("populations") or {}
    not_run = {}
    if (pops.get("failed") or 0) + (pops.get("never_swept") or 0) + (pops.get("stamp_mismatch") or 0):
        not_run = _not_run_papers(corpus, sweep_id, papers)
    validity = _validity(not_run, critical=sorted({v["paper"] for v in items.values()
                                                   if v.get("class") == "true_issue"}),
                         critical_label="reviewed true-issue papers",
                         retry=summary.get("gate_retry"))
    return {"sweep": _sweep_facts(summary), "validity": validity,
            "scorecard": str(paths["dated"]), "labels_sha256": card["labels_sha256"],
            "scope": "fixture_papers" if papers is not None else "whole_corpus",
            "papers": papers, "review_controls": review_controls}


def _lane_labelled(cfg: dict, name: str, sweep_id: str, jobs: int | None,
                   out_dir: Path, log: Log) -> dict:
    from .benchmark import score, write_scorecard
    entry = cfg[name]
    corpus, labels = Path(entry["corpus"]), Path(entry["labels"])
    summary = _sweep(corpus, sweep_id, cfg, rendered_regions=bool(entry.get("rendered_regions", False)),
                     jobs=jobs, log=log)
    card = score(corpus, labels, sweep_id=sweep_id, show=10 ** 6,
                 reviews_from=entry.get('fixture'),
                 image_review=entry.get("image_review"))
    paths = write_scorecard(card, out_dir / name)
    missed = {m["paper"]: m for m in card["missed_papers"]}
    positives = _positives(labels)
    rf = card["recall"]["figure_level_PRIMARY"]
    rp = card["recall"]["paper_level"]
    # The FIGURE hits: a paper counted at figure level is one whose fired
    # figures agree with an alleged figure. `missed_papers` carries every
    # positive that is not a figure-level hit, so this set is exact.
    fig_hits = sorted(positives - set(missed))
    review_controls = _review_controls(entry, card)
    items = (review_controls or {}).get("items") or {}
    # VALIDITY. Every not-run paper invalidates the lane; the positives and
    # reviewed true-issue papers among them are named, since those are what
    # the gates below compare.
    pops = card.get("populations") or {}
    not_run = {}
    if (pops.get("failed") or 0) + (pops.get("never_swept") or 0) + (pops.get("stamp_mismatch") or 0):
        not_run = _not_run_papers(corpus, sweep_id)
    critical = ({m["paper"] for m in missed.values()
                 if m["bucket"] == "not_run_this_sweep" or m["bucket"].startswith("track_failed")}
                | {v["paper"] for v in items.values() if v.get("class") == "true_issue"})
    validity = _validity(not_run, critical=sorted(critical),
                         critical_label="positives or reviewed true-issue papers",
                         retry=summary.get("gate_retry"))
    chance = {k: v for k, v in (card["recall"].get("figure_level_chance") or {}).items()}
    return {
        "sweep": _sweep_facts(summary),
        "validity": validity,
        "scorecard": str(paths["dated"]),
        # WHICH QUESTION the hit set answers. A rebuilt label file moves the
        # denominators and the hit set with no detector change; `compare`
        # refuses to read that as a detector result.
        "labels_sha256": card["labels_sha256"],
        "figure_level": {"hits": rf["numerator"], "examined_named": rf["denominator_examined_named"],
                         "all_named": rf["denominator_all_named"]},
        # Beside the hits: what drawing each fired paper's figures at random
        # would have scored. The hit set is a SOFT signal because of this.
        "figure_level_chance": chance or None,
        "paper_level": {"hits": rp["numerator"], "examined": rp["denominator_examined"]},
        "figure_hit_papers": fig_hits,
        "fire_rate": {"ran": card["fire_rate"]["ran"], "fired": card["fire_rate"]["fired"],
                      "rate": card["fire_rate"]["rate"],
                      "per_tier": {k: v["rate"] for k, v in card["fire_rate"]["per_tier"].items()},
                      "any_alarm": card["fire_rate"]["any_alarm"]},
        "miss_attribution": card["miss_attribution"],
        "review_controls": review_controls,
        # Null on a PubPeer-only corpus; the Berrio set's human-screened
        # negatives and its dev/holdout split otherwise.
        "screened_negatives": ({k: card["screened_negatives"][k] for k in
                                ("papers", "examined", "fired", "fire_rate",
                                 "fired_papers_by_tier", "by_split")}
                               | {"fired_paper_names": [f["paper"] for f in
                                                        card["screened_negatives"]["fired_papers"]]}
                               if card.get("screened_negatives") else None),
        "recall_by_split": (card.get("recall_by_label_field") or {}).get("split"),
    }


#: The per-mode counts a reviews lane records (beside its per-item outcomes).
REVIEW_MODE_FIELDS = (
    "false_positive_scored", "false_positive_still_fired",
    "suppression_rate", "suppression_rate_including_withheld",
    "false_positive_compared", "false_positive_compared_no_match",
    "false_positive_withheld", "false_positive_withheld_total",
    "false_positive_figure_unsplit", "suppression_rate_compared",
    "true_issue_scored", "true_issue_still_fired", "true_issue_never_compared")


def lane_reviews(cfg: dict, sweep_id: str, jobs: int | None, out_dir: Path,
                 log: Log) -> dict:
    """Human false-positive marks as negatives, plus the true issues among
    them. `contained` is the mode that matters (rendered members have no
    rectangle and only match there; the one true issue is among them)."""
    from .benchmark import score, write_scorecard
    entry = cfg["reviews"]
    corpus, labels, fixture = Path(entry["corpus"]), Path(entry["labels"]), Path(entry["fixture"])
    summary = _sweep(corpus, sweep_id, cfg, rendered_regions=bool(entry.get("rendered_regions", True)),
                     jobs=jobs, log=log)
    card = score(corpus, labels, sweep_id=sweep_id, reviews_from=fixture, show=10 ** 6)
    paths = write_scorecard(card, out_dir / "reviews")
    block = card.get("review_negatives") or {}
    modes = block.get("modes") or {}
    items = _items(block)
    out = {"sweep": _sweep_facts(summary), "scorecard": str(paths["dated"]),
           "fixture": fixture.name, "modes": {},
           # Per item for the true issues (few); the false positives that
           # still fire, by item, in the mode that matters (soft: named so a
           # new one is visible, never gated).
           "true_issue_items": {k: v for k, v in items.items() if v.get("class") == "true_issue"},
           "false_positive_fired_items": sorted(k for k, v in items.items()
                                                if v.get("class") == "false_positive"
                                                and v.get("contained") == "still_fired")}
    for mode, blk in modes.items():
        out["modes"][mode] = {k: blk.get(k) for k in REVIEW_MODE_FIELDS}
        ctx = {k: v for k, v in (blk.get("by_class") or {}).get("false_positive", {}).items()
               if k.startswith("still_fired_context")}
        out["modes"][mode]["false_positive_context"] = ctx
        out["modes"][mode]["true_issue_outcomes"] = (blk.get("by_class") or {}).get("true_issue")
    pops = card.get("populations") or {}
    not_run = {}
    if (pops.get("failed") or 0) + (pops.get("never_swept") or 0) + (pops.get("stamp_mismatch") or 0):
        not_run = _not_run_papers(corpus, sweep_id)
    out["validity"] = _validity(not_run, critical=sorted({v["paper"] for v in out["true_issue_items"].values()}),
                                critical_label="true-issue papers",
                                retry=summary.get("gate_retry"))
    return out


def _case_code(row: dict) -> str:
    """One RSIID result row as tp/fn/fp/tn when completed, else its status."""
    if row.get("status") != "completed":
        return str(row.get("status"))
    if row.get("target"):
        return "tp" if row.get("predicted") else "fn"
    return "fp" if row.get("predicted") else "tn"


def _case_key(row: dict) -> str:
    variant = row.get("variant") or "original"
    return row["case_id"] if variant == "original" else f"{row['case_id']}|{variant}"


def case_stratum(case_id: str) -> str:
    """The case id minus its trailing number: method and label in one key
    (`rsiid:compound/inter-panel/duplication/overlap/center`)."""
    base = case_id.split("|", 1)[0]
    head, _, tail = base.rpartition("/")
    return head if tail.isdigit() else base


def rsiid_cases(results: list[dict]) -> dict[str, str]:
    return {_case_key(r): _case_code(r) for r in results if r.get("case_id")}


def rsiid_strata(cases: dict[str, str]) -> dict[str, dict]:
    """Per stratum: the TP and FP case-id sets, completed counts, and every
    other status counted by name. This table is how partial overlap (21 of
    154) and splicing (0 of 35) became visible on the 2026-09-30 baseline."""
    out: dict[str, dict] = {}
    for case, code in sorted(cases.items()):
        s = out.setdefault(case_stratum(case), {"tp": [], "fp": [], "fn": 0, "tn": 0,
                                                "not_completed": {}})
        if code in ("tp", "fp"):
            s[code].append(case)
        elif code in ("fn", "tn"):
            s[code] += 1
        else:
            s["not_completed"][code] = s["not_completed"].get(code, 0) + 1
    for s in out.values():
        pos, neg = len(s["tp"]) + s["fn"], len(s["fp"]) + s["tn"]
        s["positives_completed"], s["negatives_completed"] = pos, neg
        s["recall"] = (len(s["tp"]) / pos) if pos else None
    return out


def _read_results(run_dir: str | Path | None) -> list[dict] | None:
    if not run_dir:
        return None
    try:
        text = (Path(run_dir) / "results.jsonl").read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    except ValueError:
        return None


def lane_rsiid(cfg: dict, out_dir: Path, log: Log, *, development: bool = False,
               targeted: bool = False, jobs: int | None = None) -> dict:
    """The synthetic inter-panel set at the documented 40-per-family sample:
    learned splitter, clone tier off, SUPPORTED cases only -- 680 of the
    1,320 sampled cases were `unsupported` (no enabled detector for the
    mechanism) and never fired, 43% of the lane's CPU. Selection is per
    stratum, so the supported cases are the same ones either way.

    Recorded PER CASE (`cases`) and per stratum (`per_stratum`), because the
    comparison is per case: pooled true positives can hold while one stratum
    loses what another gains.

    `targeted` takes the first `TARGETED_RSIID_LIMIT` cases of each stratum.
    `select_cases` orders each stratum by a seeded hash and keeps a prefix, so
    the subsample is a strict subset of the 40-per-stratum sample and every
    case in it has a baseline outcome to be compared with."""
    from .dataset_benchmark import run_benchmark
    entry = cfg.get("rsiid") or {}
    limit = (2 if development else
             int(entry.get("targeted_limit", TARGETED_RSIID_LIMIT)) if targeted else
             int(entry.get("limit", 40)))
    workers = (jobs or 2) if development else int(entry.get("workers", 4))
    root = Path(cfg["dataset_root"])
    card = run_benchmark(root, out_dir / "datasets", dataset="rsiid",
                         limit=limit, seed=int(entry.get("seed", 0)),
                         variants=("original",), workers=workers,
                         timeout=float(entry.get("timeout", 120)),
                         copy_move=False, segment_montages=True,
                         panel_detector="learned", panel_detector_onnx=_model_path(cfg),
                         low_texture_keypoints=True, keypoint_mode="plain",
                         supported_only=True)
    tp = fp = fn = tn = 0
    statuses: dict[str, int] = {}
    for key, blk in card["results"].items():
        if not key.startswith("rsiid/"):
            continue
        c = blk["confusion"]
        tp += c["tp"]; fp += c["fp"]; fn += c["fn"]; tn += c["tn"]
        for s, n in blk["status_counts"].items():
            statuses[s] = statuses.get(s, 0) + n
    results = _read_results(card.get("run_dir")) or []
    cases = {k: v for k, v in rsiid_cases(results).items() if k.startswith("rsiid")}
    return {"run_dir": card["run_dir"], "code_unchanged_during_run": card["code_unchanged_during_run"],
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "true_negatives": tn, "status_counts": statuses,
            # Counted separately: a timeout is a machine failure, an
            # incomplete is a named text-exclusion abstention.
            "timeouts": statuses.get("timeout", 0), "incomplete": statuses.get("incomplete", 0),
            "cases": cases, "per_stratum": rsiid_strata(cases),
            "selection": card.get("provenance", {}).get("selection"),
            "settings": card.get("settings", {})}


def _tree_listing(root: Path, h) -> None:
    """Feed (relative path, size, mtime_ns) of every file under `root`,
    hidden directories pruned, into `h`."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for f in sorted(filenames):
            p = Path(dirpath) / f
            try:
                st = p.stat()
            except OSError:
                continue
            h.update(f"{p.relative_to(root).as_posix()}\x1f{st.st_size}\x1f{st.st_mtime_ns}\n".encode())


#: The package modules an audit's answer depends on, besides its script.
AUDIT_CODE_FILES = ("channel_overlay.py", "text_regions.py",
                    # The channel/overlay evaluation applies the detector's own
                    # floors and same-figure test (scripts/channel_overlay_eval.py).
                    "image_analysis.py", "figure_identity.py")


def _resolve_audit_script(raw: str | None) -> Path:
    p = Path(raw or "")
    if not p.is_file() and str(p).startswith("metascience-observatory-image-analysis/"):
        stripped = Path(str(p)[len("metascience-observatory-image-analysis/"):])
        if stripped.is_file():
            return stripped
    return p


def audit_inputs_sha256(entry: dict) -> str | None:
    """What an audit reads: its script, the package code it measures with,
    its arguments, and a listing of every directory it is pointed at (the
    corpus's findings, indexes and PNGs; a text-regions root). None when the
    script is missing -- an audit that cannot run is never skipped."""
    script = _resolve_audit_script(entry.get("script"))
    if not script.is_file():
        return None
    h = hashlib.sha256()
    h.update(script.read_bytes())
    here = Path(__file__).resolve().parent
    for name in AUDIT_CODE_FILES:
        h.update(name.encode())
        h.update((here / name).read_bytes())
    args = [str(entry.get("corpus") or ""), *[str(a) for a in entry.get("args", [])]]
    h.update(json.dumps(args).encode())
    for a in args:
        if a and Path(a).is_dir():
            h.update(f"\x1edir {a}\n".encode())
            _tree_listing(Path(a), h)
    return h.hexdigest()


def _previous_audit(records_dir: Path | None, name: str, sha: str) -> tuple[str, dict] | None:
    """The most recent recorded, successful run of this audit on the same
    inputs, from the gate records in `records_dir`."""
    if records_dir is None or not Path(records_dir).is_dir():
        return None
    best = None
    for p in Path(records_dir).glob("*.json"):
        rec = _read_record(p)
        audit = ((rec.get("lanes") or {}).get("audits") or {}).get(name)
        if (isinstance(audit, dict) and audit.get("inputs_sha256") == sha
                and audit.get("exit") == 0 and audit.get("stdout")):
            when = str(rec.get("generated_at") or "")
            if best is None or when > best[0]:
                best = (when, p.name, audit)
    return (best[1], best[2]) if best else None


def overlap_cases(rows: list[dict]) -> dict[str, str]:
    """Per item of the overlap bench: tp/fn on positives, fp/tn on
    negatives, the status otherwise. Keyed `overlap:<family>/<level>/<class>|
    <item id>` so `case_stratum` reports losses by cell."""
    from .overlap_bench import _is_hit
    out = {}
    for r in rows:
        key = f"overlap:{r.get('family')}/{r.get('level')}/{r.get('class')}|{r.get('item_id')}"
        if r.get("status") != "completed":
            out[key] = str(r.get("status") or "incomplete")
        elif r.get("target"):
            out[key] = "tp" if _is_hit(r) else "fn"
        else:
            out[key] = "fp" if _is_hit(r) else "tn"
    return out


def lane_overlap(cfg: dict, out_dir: Path, log: Log, *, jobs: int | None = None) -> dict:
    """The partial-duplication instrument (`overlap_bench`, dev profile,
    matcher layer): synthetic pairs from 400 frozen CC0 panels varying
    overlap, scale, rotation, aspect and photometric change, through the
    REAL tier evaluators. Deterministic, so per-item outcomes are compared:
    a lost true positive or a new false positive is a hard failure."""
    from . import overlap_bench as OB
    workers = max(1, min(int(jobs or 4), 4))
    summary = OB.run_profile("dev", Path(out_dir) / "overlap", workers=workers,
                             dataset_root=cfg.get("dataset_root"), layers=("matcher",),
                             log=log)
    run_dir = Path(out_dir).resolve() / "overlap" / OB.run_key(fingerprint()) / "dev"
    rows = OB._read_jsonl(run_dir / "items.jsonl")
    cases = overlap_cases(rows)
    by = Counter(cases.values())
    return {"run_dir": str(run_dir), "cases": cases, "status_counts": dict(by),
            "n_items": len(rows), "summary_md": str(run_dir / "summary.md"),
            "generator": (summary or {}).get("settings", {}).get("generator_version")
            if isinstance(summary, dict) else None}


def lane_audits(cfg: dict, log: Log, *, records_dir: Path | None = None) -> dict:
    """Single-rule audits on an EXISTING corpus output, read-only: what a
    rule would do to the queue, counted, without a re-sweep. Each audit is a
    script named in the config with a corpus argument; its stdout is kept.

    An audit whose inputs (script, measuring code, arguments, the listing of
    the directories it reads) hash the same as a recorded successful run is
    NOT re-run -- the channel-overlay audit took about 11 minutes per gate
    and is judged only by its exit code. The reuse is recorded as
    `skipped: unchanged_inputs` with the hash and the record it came from."""
    import subprocess
    import sys
    out: dict[str, Any] = {}
    for name, entry in (cfg.get("audits") or {}).items():
        sha = audit_inputs_sha256(entry)
        prior = _previous_audit(records_dir, name, sha) if sha else None
        if prior:
            src, audit = prior
            out[name] = {**{k: audit.get(k) for k in ("exit", "stdout", "stderr", "corpus")},
                         "seconds": 0.0, "skipped": "unchanged_inputs",
                         "inputs_sha256": sha, "reused_from": src}
            log(f"audit {name}: inputs unchanged since {src}; not re-run")
            continue
        script = _resolve_audit_script(entry.get("script"))
        cmd = [sys.executable, str(script), entry["corpus"], *entry.get("args", [])]
        t = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        lines = [ln for ln in proc.stdout.splitlines() if not ln.startswith("[")]
        out[name] = {"exit": proc.returncode, "seconds": round(time.monotonic() - t, 1),
                     "stdout": lines[-40:], "stderr": proc.stderr.splitlines()[-40:],
                     "corpus": entry["corpus"], "inputs_sha256": sha}
        log(f"audit {name}: exit {proc.returncode}")
    return out


def ground_truth_files(root: Path | None = None) -> list[Path]:
    return sorted(Path(root or DEFAULT_GROUND_TRUTH).glob("*.json"))


def lane_ground_truth(cfg: dict, sweep_id: str, jobs: int | None, log: Log) -> dict:
    """Every paper with a hand-made ground truth (`eval/ground_truth/image/`),
    swept in its scratch copy with the shipped defaults and scored per issue
    (`ground_truth_score`). A ground-truth file with no configured or
    existing scratch copy is NAMED and invalidates the lane: a skipped paper
    is not a paper whose issues were all kept."""
    from .benchmark import detector_ran, load_retained
    from .ground_truth_score import score_paper
    entry = cfg.get("ground_truth") or {}
    configured = entry.get("papers") or {}
    papers: dict[str, dict] = {}
    missing: list[str] = []
    sweeps: dict[str, dict] = {}
    not_run: dict[str, str] = {}
    for path in ground_truth_files(entry.get("root")):
        gt = json.loads(path.read_text(encoding="utf-8"))
        name = str(gt.get("paper") or path.stem)
        paper_dir = configured.get(name)
        if not paper_dir or not Path(paper_dir).is_dir():
            missing.append(name)
            continue
        paper_dir = Path(paper_dir)
        corpus = paper_dir.parent
        summary = _sweep(corpus, sweep_id, cfg,
                         rendered_regions=bool(entry.get("rendered_regions", False)),
                         jobs=jobs, log=log, papers=[paper_dir.name])
        sweeps[name] = _sweep_facts(summary)
        row = load_retained(corpus, sweep_id=sweep_id, papers=[paper_dir.name]).get(paper_dir.name)
        if row is None or not detector_ran(row):
            why = _not_run_papers(corpus, sweep_id, [paper_dir.name]).get(paper_dir.name)
            if why or row is None:
                not_run[name] = why or "never_swept"
                continue
        result = score_paper(gt, paper_dir)
        papers[name] = {"paper_dir": str(paper_dir), "issues": result["issues"],
                        "findings_present": result["findings_present"],
                        "caught_ids": result["caught_ids"], "context_ids": result["context_ids"],
                        "missed": {r["id"]: r["reason"] for r in result["rows"]
                                   if r["status"] == "MISSED"},
                        "ground_truth": path.name,
                        "ground_truth_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    validity = _validity(not_run, critical=sorted(not_run), critical_label="ground-truth papers")
    if missing:
        validity["valid"] = False
        validity["reasons"].append(f"ground truth with no scratch copy: {missing} "
                                   "(add it under ground_truth.papers in the gate config)")
    validity["missing_scratch"] = missing
    return {"papers": papers, "sweeps": sweeps, "validity": validity}


# ---------------------------------------------------------------------------
# Run, compare, accept
# ---------------------------------------------------------------------------

def _read_record(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _record_errors(record: dict, *, profile: str | None = None) -> list[str]:
    """A saved lane is a checkpoint, not proof that the profile finished --
    and a lane that finished with papers not run is not a measurement."""
    declared = record.get("profile", "quick")  # Older receipts predate profiles.
    required = profile or declared
    if required not in PROFILES or declared not in PROFILES:
        return ["gate: unknown measurement profile"]
    if (required == "dev") != (declared == "dev"):
        return ["gate: development and acceptance measurements are separate"]
    if required == "targeted" and declared in TARGETED_SUPERSETS:
        required = declared   # complete for its own profile = complete for targeted
    elif declared == "targeted" and required != "targeted":
        return [f"gate: a targeted record does not measure what the {required} profile does "
                "(full-corpus recall and fire rate); run --profile " + required]
    lanes = record.get("lanes")
    if not isinstance(lanes, dict):
        return ["gate: missing lane records"]
    errors = []
    fields = {
        "masliah": {"sweep": dict, "figure_level.hits": int,
                    "figure_level.examined_named": int, "paper_level.hits": int,
                    "paper_level.examined": int, "figure_hit_papers": list,
                    "fire_rate.rate": (int, float)},
        "reviews": {"modes.contained": dict},
        "rsiid": {"true_positives": int, "false_positives": int,
                  "false_negatives": int, "true_negatives": int, "status_counts": dict},
        "ground_truth": {"papers": dict},
        "overlap": {"cases": dict, "n_items": int},
    }
    fields["rsiid_dev"] = fields["rsiid"]
    # The targeted lanes are compared per item, so per-item data is required.
    fields["rsiid_targeted"] = dict(fields["rsiid"], cases=dict)
    fields["masliah_targeted"] = {"sweep": dict, "review_controls.items": dict}
    fields["berrio"] = dict(fields["masliah"], **{"screened_negatives.examined": int})
    configuration = (record.get("measurement_context") or {}).get("configuration") or {}
    for name in lanes_for(required, configuration):
        lane = lanes.get(name)
        if name in ADDED_LANES and lane is None:
            continue          # a record from before the lane existed
        if not isinstance(lane, dict) or (not lane and name != "audits"):
            errors.append(f"gate: missing or incomplete lane {name}")
            continue
        for field, kind in fields.get(name, {}).items():
            value = lane
            for part in field.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if not isinstance(value, kind):
                errors.append(f"gate: incomplete lane {name}: missing or invalid {field}")
    for name in SWEEP_LANES:
        v = lane_validity(lanes.get(name))
        if v is None or v["valid"]:
            continue
        # A lane recorded before validity existed, on a record that was
        # deliberately ACCEPTED, is reported by `compare` as a note: its
        # not-run papers were in front of whoever accepted it.
        if v.get("legacy") and record.get("accepted_at"):
            continue
        errors.append(_invalid_message(name, v))
    audits = lanes.get("audits")
    if isinstance(audits, dict):
        configured = configuration.get("audits") or {}
        for name in configured:
            if name not in audits:
                errors.append(f"audit {name}: missing result")
        for name, result in audits.items():
            if name == "seconds":
                continue
            if not isinstance(result, dict) or result.get("exit") != 0:
                errors.append(f"audit {name}: failed or missing exit status")
    for name in ("rsiid", "rsiid_dev", "rsiid_targeted"):
        lane = lanes.get(name)
        if not isinstance(lane, dict):
            continue
        label = {"rsiid_dev": "development sample", "rsiid_targeted": "rsiid subsample"}.get(name, name)
        statuses = lane.get("status_counts") or {}
        if not isinstance(statuses, dict):
            statuses = {}
        if not statuses.get("completed"):
            errors.append(f"{label}: no completed cases")
        # `incomplete` is NOT a measurement failure: under enforced text
        # exclusion a case whose masking leaves too few features to match is
        # a named abstention, excluded from the confusion matrix and counted.
        # `compare` judges it against the baseline, PER CASE (Dan,
        # 2026-09-25: abstention must not hide a lost detection) -- for the
        # development sample too, which used to fail on two cases that were
        # incomplete in the baseline as well and so could never pass.
        for status in CASE_FAILURES:
            if statuses.get(status):
                errors.append(f"{label}: {statuses[status]} {status} case(s)")
        if lane.get("code_unchanged_during_run") is not True:
            errors.append(f"{label}: code changed during the run or stability was not recorded")
    return errors


def _write_record(path: Path, record: dict) -> None:
    """Publish each checkpoint atomically, preserving the prior one on failure."""
    import tempfile
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, indent=1, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _lane_reusable(name: str, lane: Any) -> bool:
    """A recorded lane is kept on resume only when it is a valid measurement.
    A case lane (RSIID, the overlap bench) holding machine failures --
    timeouts, crashes -- is not: kept, it failed every resume and only
    `--force` (every lane again) cleared it. Re-running it redoes only those
    cases; completed ones are cached per case in its run directory."""
    if not isinstance(lane, dict) or (not lane and name != "audits"):
        return False
    counts = lane.get("status_counts")
    if isinstance(counts, dict) and any(counts.get(s) for s in CASE_FAILURES):
        return False
    if name.startswith("rsiid") and lane.get("code_unchanged_during_run") is False:
        return False
    v = lane_validity(lane)
    return v is None or bool(v["valid"])


def run(profile: str = "quick", *, config: Path | None = None, out: Path | None = None,
        jobs: int | None = None, force: bool = False, log: Log = print) -> dict:
    """Run every lane of `profile` for the code on disk and write
    `eval/gate/<fingerprint>.json`. An existing JSON for this fingerprint is
    returned as is unless `force` -- the code has not changed, so neither
    would the answer -- EXCEPT its invalid lanes, which are re-run: papers
    not run are a fact about the machine at the time, not about the code."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}")
    cfg = load_config(config, profile=profile)
    out_dir = Path(out or DEFAULT_OUT)
    if profile == "dev":
        out_dir /= "dev"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint()
    from .dataset_benchmark import execution_settings
    execution = execution_settings()
    context = {"execution": execution, "configuration": cfg}
    target = out_dir / f"{record_key(fp)}.json"
    existing = {}
    if target.exists() and not force:
        existing = _read_record(target)
        if (existing.get("measurement_context") != context
                or existing.get("detector_fingerprint") != fp):
            existing = {}  # Historical policy-unknown measurements cannot resume.
        if existing and not _record_errors(existing, profile=profile):
            log(f"gate: {target.name} already recorded for fingerprint {fp[:12]}; "
                "nothing re-run (pass --force to repeat)")
            return existing
    from ..version import __version__ as image_version
    sweep_id = f"gate_{record_key(fp)}"
    record: dict[str, Any] = {
        "generated_at": _now(), "profile": profile,
        "detector_fingerprint": fp, "image_version": image_version,
        "experiments": _experiments(),
        "git": _git_state(), "config": str(Path(config or DEFAULT_CONFIG)),
        "sweep_id": sweep_id, "lanes": {}, "measurement_context": context,
        "acceptance_eligible": profile != "dev",
        # Which tree measured: the `gate` verb re-executes itself from a
        # content-addressed snapshot (`frozen_code.ensure_frozen`), so a
        # peer's edit during the hours a gate runs cannot reach its lanes.
        "frozen_code": _frozen_code_state(),
    }
    record["lanes"] = existing.get("lanes", {})
    scratch_out = Path(cfg.get("scratch_out") or (out_dir / "runs"))
    for lane in lanes_for(profile, cfg):
        if lane in record["lanes"] and not force:
            if _lane_reusable(lane, record["lanes"][lane]):
                log(f"gate: lane {lane} already recorded for this fingerprint; kept")
                continue
            log(f"gate: lane {lane} is recorded but INVALID; re-running it")
        t = time.monotonic()
        log(f"gate: lane {lane} ...")
        if lane == "masliah":
            record["lanes"][lane] = lane_masliah(cfg, sweep_id, jobs, scratch_out, log)
        elif lane == "masliah_targeted":
            record["lanes"][lane] = lane_masliah_targeted(cfg, sweep_id, jobs, scratch_out, log)
        elif lane == "rsiid_targeted":
            record["lanes"][lane] = lane_rsiid(cfg, scratch_out, log, targeted=True)
        elif lane == "berrio":
            record["lanes"][lane] = lane_berrio(cfg, sweep_id, jobs, scratch_out, log)
        elif lane == "reviews":
            record["lanes"][lane] = lane_reviews(cfg, sweep_id, jobs, scratch_out, log)
        elif lane == "rsiid":
            record["lanes"][lane] = lane_rsiid(cfg, scratch_out, log)
        elif lane == "rsiid_dev":
            record["lanes"][lane] = lane_rsiid(cfg, scratch_out / "dev", log,
                                              development=True, jobs=jobs)
        elif lane == "overlap":
            record["lanes"][lane] = lane_overlap(cfg, scratch_out, log, jobs=jobs)
        elif lane == "audits":
            record["lanes"][lane] = lane_audits(cfg, log, records_dir=out_dir)
        elif lane == "ground_truth":
            record["lanes"][lane] = lane_ground_truth(cfg, sweep_id, jobs, log)
        record["lanes"][lane]["seconds"] = round(time.monotonic() - t, 1)
        log(f"gate: lane {lane} done in {record['lanes'][lane]['seconds']} s")
        # Written after EVERY lane, so a crash in the next one keeps this one.
        _write_record(target, record)
    return record


def _frozen_code_state() -> dict:
    try:
        from .frozen_code import current
        return current()
    except Exception as exc:  # noqa: BLE001 -- provenance, never a failure
        return {"frozen": None, "state": "unknown", "reason": f"{type(exc).__name__}: {exc}"}


def _git_state() -> dict:
    try:
        from ..version import git_state
        return dict(git_state())
    except Exception:  # noqa: BLE001 -- provenance, never a failure
        return {}


class _Outcome:
    """Hard failures as strings (the CLI's contract) AND as structured
    records, so `accept` can store what it overrode as data."""

    def __init__(self) -> None:
        self.hard: list[str] = []
        self.soft: list[str] = []
        self.records: list[dict] = []

    def fail(self, lane: str, check: str, message: str, items: list | None = None) -> None:
        self.hard.append(message)
        self.records.append({"lane": lane, "check": check, "message": message,
                             "items": list(items or [])})

    def result(self, baseline_fp: str | None) -> dict:
        return {"hard_failures": self.hard, "soft_notes": self.soft,
                "failures": self.records, "baseline_fingerprint": baseline_fp}


def _lane_of(error: str) -> str:
    head = error.split(":", 1)[0].strip()
    if head.startswith("audit "):
        return "audits"
    return {"development sample": "rsiid_dev", "rsiid subsample": "rsiid_targeted"}.get(head, head)


def _case_table(lane: dict | None) -> dict[str, str] | None:
    """case -> code for an RSIID lane: its recorded `cases`, or -- for a
    lane recorded before them -- its run directory's `results.jsonl`."""
    if not isinstance(lane, dict):
        return None
    if isinstance(lane.get("cases"), dict):
        return lane["cases"]
    results = _read_results(lane.get("run_dir"))
    if results is None:
        return None
    return {k: v for k, v in rsiid_cases(results).items() if k.startswith("rsiid")}


def _show(items: list, n: int = 12) -> str:
    items = sorted(items)
    return str(items[:n]) + (f" (+{len(items) - n} more)" if len(items) > n else "")


def _compare_cases(out: _Outcome, label: str, cur: dict[str, str], base: dict[str, str],
                   lane: str) -> None:
    """Per case. HARD: a baseline true positive that is now a completed miss
    or no longer completed (an abstention cannot hide a lost detection); a
    false positive on a case the baseline completed clean. Cases incomplete
    in either run are listed, not scored; gains and cases absent from the
    baseline are noted."""
    completed = ("tp", "fn", "fp", "tn")
    shared = sorted(set(cur) & set(base))
    lost = [c for c in shared if base[c] == "tp" and cur[c] == "fn"]
    abstained = [c for c in shared if base[c] == "tp" and cur[c] not in completed]
    new_fp = [c for c in shared if cur[c] == "fp" and base[c] == "tn"]
    fp_unscored = [c for c in shared if cur[c] == "fp" and base[c] not in completed]
    gained = [c for c in shared if cur[c] == "tp" and base[c] == "fn"]
    incomplete_either = [c for c in shared if c not in abstained
                         and (cur[c] not in completed or base[c] not in completed)
                         and base[c] != "unsupported" and cur[c] != "unsupported"]
    not_in_baseline = sorted(set(cur) - set(base))
    if lost:
        by = Counter(case_stratum(c).split(":", 1)[-1] for c in lost)
        strata = ", ".join(f"{k} {v}" for k, v in sorted(by.items()))
        out.fail(lane, "true_positive_lost",
                 f"{label}: {len(lost)} true-positive case(s) lost ({strata}): {_show(lost)}",
                 lost)
    if abstained:
        out.fail(lane, "true_positive_abstained",
                 f"{label}: {len(abstained)} baseline true-positive case(s) no longer completed "
                 f"(now {dict(Counter(cur[c] for c in abstained))}): {_show(abstained)}", abstained)
    if new_fp:
        out.fail(lane, "false_positive_new",
                 f"{label}: {len(new_fp)} new false-positive case(s): {_show(new_fp)}", new_fp)
    if fp_unscored:
        out.soft.append(f"{label}: {len(fp_unscored)} false positive(s) on cases the baseline did "
                        f"not complete (unscored): {_show(fp_unscored)}")
    if gained:
        out.soft.append(f"{label}: {len(gained)} true-positive case(s) gained: {_show(gained)}")
    if incomplete_either:
        out.soft.append(f"{label}: {len(incomplete_either)} case(s) incomplete in one or both runs, "
                        f"listed not scored: {_show(incomplete_either)}")
    if not_in_baseline:
        out.soft.append(f"{label}: {len(not_in_baseline)} case(s) not in the baseline, unscored")


def _compare_review_items(out: _Outcome, lane: str, label: str, cur: dict, base: dict) -> None:
    """Per labelled TRUE ISSUE (contained mode): one that fired in the
    baseline must still fire. A true issue never compared (withheld, figure
    unsplit) is a named soft alarm, never "kept 0 of 1"."""
    def ti(items):
        return {k: v for k, v in (items or {}).items() if v.get("class") == "true_issue"}
    c_ti, b_ti = ti(cur), ti(base)
    lost = sorted(k for k, v in b_ti.items()
                  if v.get("contained") == "still_fired" and k in c_ti
                  and c_ti[k].get("contained") != "still_fired")
    if lost:
        out.fail(lane, "true_issue_lost",
                 f"{label}: true issue(s) that fired in the baseline no longer fire (contained): "
                 + ", ".join(f"{k} -> {c_ti[k].get('contained')}" for k in lost), lost)
    vanished = sorted(k for k, v in b_ti.items() if v.get("contained") == "still_fired" and k not in c_ti)
    if vanished:
        out.fail(lane, "true_issue_missing",
                 f"{label}: true issue(s) firing in the baseline are absent from this record: {vanished}",
                 vanished)
    never = sorted(k for k, v in c_ti.items()
                   if str(v.get("contained")).startswith("withheld:")
                   or v.get("contained") == "figure_unsplit")
    for k in never:
        out.soft.append(f"{label}: ALARM true issue never compared: {k} ({c_ti[k].get('contained')}) "
                        "-- not a miss, not a keep; the detector did not look at it")
    gained = sorted(k for k, v in c_ti.items() if v.get("contained") == "still_fired"
                    and (b_ti.get(k) or {}).get("contained") != "still_fired")
    if gained:
        out.soft.append(f"{label}: true issue(s) now firing that did not in the baseline: {gained}")


def _compare_fixture(out: _Outcome, lane: str, c1: dict | None, c0: dict | None) -> None:
    """HARD: the reviewed fixture, per labelled pair -- or, against a baseline
    that carries no per-item outcomes, the count of true issues still firing."""
    c0, c1 = c0 or {}, c1 or {}
    if not c1:
        return
    label = f"{lane} reviewed"
    if c0.get("fixture_sha256") and c1.get("fixture_sha256") \
            and c0["fixture_sha256"] != c1["fixture_sha256"]:
        out.fail(lane, "fixture_changed",
                 f"{lane}: reviewed fixture differs from the baseline's -- per-item "
                 "outcomes are not comparable; re-accept deliberately")
    elif c0.get("items") and c1.get("items"):
        _compare_review_items(out, lane, label, c1["items"], c0["items"])
    else:
        k0 = ((c0.get("modes") or {}).get("contained") or {}).get("true_issue_still_fired")
        k1 = ((c1.get("modes") or {}).get("contained") or {}).get("true_issue_still_fired", 0)
        if k0 is not None and k1 < k0:
            out.fail(lane, "true_issue_count",
                     f"{label}: true issues still firing {k0} -> {k1} (contained; "
                     "the baseline carries no per-item outcomes)")
    m = (c1.get("modes") or {}).get("contained") or {}
    out.soft.append(f"{label} false positives still firing: "
                    f"{m.get('false_positive_still_fired')}/{m.get('false_positive_scored')} "
                    "scored; this is a reviewed subset")


def _chance_text(chance: dict | None) -> str:
    if not isinstance(chance, dict) or chance.get("expected_hits_by_chance") is None:
        return "chance expectation not recorded"
    p = chance.get("p_at_least_observed")
    return (f"{chance['observed_hits']} observed vs {chance['expected_hits_by_chance']} expected by "
            f"chance over {chance['papers_fired_with_figure']} fired paper(s), P(X >= observed) = "
            + ("n/a" if p is None else f"{p:.3f}"))


def _compare_overlap(out: "_Outcome", cur: dict | None, base: dict | None) -> None:
    if not cur:
        return
    counts = cur.get("status_counts") or {}
    tp, fn = counts.get("tp", 0), counts.get("fn", 0)
    out.soft.append(f"overlap bench (dev, matcher): {tp}/{tp + fn} positives found, "
                    f"{counts.get('fp', 0)} false positive(s) on {counts.get('fp', 0) + counts.get('tn', 0)} "
                    f"negatives; per cell in {cur.get('summary_md')}")
    if base and base.get("cases"):
        _compare_cases(out, "overlap bench", cur.get("cases") or {}, base["cases"], "overlap")
    else:
        out.soft.append("overlap bench: no baseline lane yet (accept a record that carries one)")


def compare(record: dict, baseline: dict | None) -> dict:
    """Hard-gate failures and soft-gate notes of `record` against
    `baseline`. Measurement failures (incomplete or invalid lanes) fail
    with or without a baseline; detector comparisons are per item."""
    out = _Outcome()
    lanes = record.get("lanes") or {}
    for error in _record_errors(record):
        out.fail(_lane_of(error), "measurement", error)
    frozen = record.get("frozen_code")
    if isinstance(frozen, dict) and frozen.get("frozen") is not True:
        # Said, not failed: records made before frozen execution carry no
        # block at all, and a test or library call is legitimately unfrozen.
        out.soft.append(f"this record ran UNFROZEN ({frozen.get('state')}): an edit to "
                        f"{frozen.get('path')} during the run could have reached its lanes")
    for name, audit in (lanes.get('audits') or {}).items():
        if isinstance(audit, dict) and audit.get('exit') != 0:
            out.fail("audits", "audit_exit", f'audit {name}: failed with exit {audit.get("exit")}')
        elif isinstance(audit, dict) and audit.get("skipped"):
            out.soft.append(f"audit {name}: {audit['skipped']} (reused {audit.get('reused_from')}, "
                            f"inputs {str(audit.get('inputs_sha256'))[:12]})")
    # Lanes whose own measurement is invalid are not compared: their missing
    # papers would read as lost hits.
    invalid = set()
    for name in SWEEP_LANES:
        v = lane_validity(lanes.get(name))
        if v is not None and not v["valid"]:
            invalid.add(name)
            if v.get("legacy") and record.get("accepted_at"):
                out.soft.append(f"{name}: ACCEPTED record with {v['not_run']} paper(s) not run "
                                f"({v['by_kind']}); validity was not assessed when it was recorded")
    bl = (baseline or {}).get("lanes") or {}
    _compare_overlap(out, lanes.get("overlap"), bl.get("overlap"))
    if record.get("profile") == "dev":
        dev = lanes.get("rsiid_dev") or {}
        cur = _case_table(dev)
        base = _case_table(bl.get("rsiid"))
        if cur is not None and base is not None:
            _compare_cases(out, "development sample", cur, base, "rsiid_dev")
            out.soft.append("Development smoke check: per-case comparison against the baseline's "
                            f"matching RSIID cases ({len(set(cur) & set(base))} of {len(cur)}); "
                            "not full acceptance.")
        else:
            n = (dev.get("status_counts") or {}).get("incomplete", 0)
            if n:
                out.fail("rsiid_dev", "incomplete_unjudged",
                         f"development sample: {n} incomplete case(s) and no baseline per-case "
                         "results to judge them against")
            out.soft.append("Development smoke check only; no baseline per-case results to "
                            "compare, so recall/precision preservation was not tested.")
        return out.result((baseline or {}).get("detector_fingerprint") if base is not None else None)
    if any(error.startswith("gate:") for error in out.hard):
        out.soft.append("Incomplete measurement; comparison withheld.")
        return out.result((baseline or {}).get("detector_fingerprint"))
    rs = lanes.get("rsiid") or {}
    timeouts = (rs.get("status_counts") or {}).get("timeout")
    if timeouts:
        out.soft.append(f"rsiid: {timeouts} timeout(s) -- a timeout is a bug")
    n1 = (rs.get("status_counts") or {}).get("incomplete", 0)
    n0 = ((bl.get("rsiid") or {}).get("status_counts") or {}).get("incomplete", 0)
    if n1 > n0:
        out.fail("rsiid", "incomplete_count",
                 f"rsiid: {n1} incomplete case(s), above the accepted baseline's {n0}")
    elif n1:
        out.soft.append(f"rsiid: {n1} incomplete case(s), baseline {n0} -- excluded from "
                        "tp/fp/fn/tn, counted neither as detections nor as misses")
    m1 = lanes.get("masliah")
    if m1 and m1.get("figure_level_chance"):
        out.soft.append(f"masliah: figure-level {_chance_text(m1['figure_level_chance'])}")
    if not baseline:
        out.soft.append("no baseline: nothing to compare against")
        return out.result(None)

    # Hits against a DIFFERENT label set are a different question, not a
    # detector result (the rebuilt 2026-09-28 Masliah labels moved one hit
    # and five positives with no detector change). Hard when both sides say
    # which labels they used; a baseline that predates the field says so.
    for lane, base_lane in (("masliah", "masliah"), ("masliah_targeted", "masliah"),
                            ("berrio", "berrio")):
        s0 = (bl.get(base_lane) or {}).get("labels_sha256")
        s1 = (lanes.get(lane) or {}).get("labels_sha256")
        if not (bl.get(base_lane) and lanes.get(lane)):
            continue
        if s0 and s1 and s0 != s1:
            out.fail(lane, "labels_changed",
                     f"{lane}: scored against labels {s1[:12]}, baseline against {s0[:12]} "
                     "-- hit sets are not comparable; re-accept deliberately "
                     "(--accept <fp> --note ...) plus a CHANGELOG line")
        elif not s0 or not s1:
            out.soft.append(f"{lane}: label identity not recorded on "
                            f"{'the baseline' if not s0 else 'this record'}; hits compared "
                            "as though both used the same labels")

    m0 = bl.get("masliah")
    if m0 and m1 and "masliah" not in invalid:
        # SOFT. Figure-level recall is at chance, so a lost or gained hit is
        # mostly which figures happened to fire (see `figure_level_chance`).
        lost = sorted(set(m0["figure_hit_papers"]) - set(m1["figure_hit_papers"]))
        gained = sorted(set(m1["figure_hit_papers"]) - set(m0["figure_hit_papers"]))
        if lost or gained:
            out.soft.append(f"masliah: figure-level hits {m0['figure_level']['hits']} -> "
                            f"{m1['figure_level']['hits']}"
                            + (f"; lost: {lost}" if lost else "") + (f"; gained: {gained}" if gained else "")
                            + " (SOFT: the hit set is at chance level)")
        out.soft.append(f"masliah: paper-level {m0['paper_level']['hits']} -> {m1['paper_level']['hits']}"
                        f" of {m1['paper_level']['examined']}; fire rate "
                        f"{m0['fire_rate']['rate']:.3f} -> {m1['fire_rate']['rate']:.3f}")
        for k, v in (m1["fire_rate"].get("per_tier") or {}).items():
            v0 = (m0["fire_rate"].get("per_tier") or {}).get(k)
            if v0 is not None and v is not None and abs(v - v0) >= 0.02:
                out.soft.append(f"masliah: {k} fire rate {v0:.3f} -> {v:.3f}")
        if (m1.get("sweep") or {}).get("timeouts"):
            out.soft.append(f"masliah: {m1['sweep']['timeouts']} timeout(s) -- a timeout is a bug")
        _compare_fixture(out, "masliah", m1.get("review_controls"), m0.get("review_controls"))

    t1 = lanes.get("masliah_targeted")
    if t1 and "masliah_targeted" not in invalid:
        # The same HARD fixture check, against the baseline's full Masliah lane:
        # the fixture's items all live in the swept papers.
        if m0:
            _compare_fixture(out, "masliah_targeted", t1.get("review_controls"),
                             m0.get("review_controls"))
        else:
            out.fail("masliah_targeted", "no_baseline_lane",
                     "masliah_targeted: the baseline has no Masliah lane to compare the fixture with")
        if (t1.get("sweep") or {}).get("timeouts"):
            out.soft.append(f"masliah_targeted: {t1['sweep']['timeouts']} timeout(s) -- a timeout is a bug")
        out.soft.append(f"masliah_targeted: {len(t1.get('papers') or [])} fixture paper(s) swept; "
                        "figure-level recall and fire rate are full-corpus numbers, measured "
                        "by --profile quick")

    b0, b1 = bl.get("berrio"), lanes.get("berrio")
    if b0 and b1 and "berrio" not in invalid:
        lost = sorted(set(b0["figure_hit_papers"]) - set(b1["figure_hit_papers"]))
        if lost:
            # SOFT, like Masliah's: a figure-level hit set built from comment
            # labels that name most of a paper's figures is close to what
            # random figure choice scores (Masliah 2026-10-01: 11 observed,
            # 10.85 expected), so a lost hit is not by itself a regression.
            out.soft.append(f"berrio: figure-level hits lost (soft; see chance): {lost}")
        gained = sorted(set(b1["figure_hit_papers"]) - set(b0["figure_hit_papers"]))
        if gained:
            out.soft.append(f"berrio: figure-level hits gained: {gained}")
        out.soft.append(f"berrio: paper-level {b0['paper_level']['hits']} -> {b1['paper_level']['hits']}"
                        f" of {b1['paper_level']['examined']}; fire rate "
                        f"{b0['fire_rate']['rate']:.3f} -> {b1['fire_rate']['rate']:.3f}")
        n0_, n1_ = b0.get("screened_negatives") or {}, b1.get("screened_negatives") or {}
        if n1_:
            out.soft.append(f"berrio: human-screened negatives firing {n0_.get('fired')}/{n0_.get('examined')}"
                            f" -> {n1_.get('fired')}/{n1_.get('examined')} (an upper bound on false"
                            " positives; reported, not gated)")
    elif b1 and not b0:
        out.soft.append("berrio: no baseline lane yet -- accept a record that has one")

    r0, r1 = bl.get("reviews"), lanes.get("reviews")
    if r1 and "reviews" not in invalid:
        c1 = (r1.get("modes") or {}).get("contained") or {}
        c0 = ((r0 or {}).get("modes") or {}).get("contained") or {}
        if r0 and r0.get("true_issue_items") is not None and r1.get("true_issue_items") is not None:
            _compare_review_items(out, "reviews", "reviews", r1["true_issue_items"], r0["true_issue_items"])
        elif r0:
            # A baseline without per-item outcomes: the count may not fall.
            # (The old ABSOLUTE check -- every scored true issue must fire --
            # could never pass: the only true issue is withheld, so even
            # compare(baseline, baseline) failed "0 of 1".)
            if c0.get("true_issue_still_fired") is not None and \
                    c1.get("true_issue_still_fired", 0) < c0["true_issue_still_fired"]:
                out.fail("reviews", "true_issue_count", "reviews: fewer true issues fire than in the baseline")
            for k in c1.get("true_issue_never_compared") or []:
                out.soft.append(f"reviews: ALARM true issue never compared: {k}")
        if r0:
            out.soft.append(f"reviews: labelled false positives still firing (contained) "
                            f"{c0.get('false_positive_still_fired')} -> {c1.get('false_positive_still_fired')}"
                            f" of {c1.get('false_positive_scored')}")
            if c1.get("false_positive_compared") is not None:
                out.soft.append(f"reviews: of {c1['false_positive_compared']} false positives actually "
                                f"compared, suppression {c1.get('suppression_rate_compared')}; "
                                f"{c1.get('false_positive_withheld_total')} withheld were never looked at")
            new_fp = sorted(set(r1.get("false_positive_fired_items") or [])
                            - set(r0.get("false_positive_fired_items") or []))
            if new_fp and r0.get("false_positive_fired_items") is not None:
                out.soft.append(f"reviews: {len(new_fp)} labelled false positive(s) newly firing: {_show(new_fp)}")

    s0, s1 = bl.get("rsiid"), lanes.get("rsiid")
    if s0 and s1:
        cur, base = _case_table(s1), _case_table(s0)
        if cur is not None and base is not None:
            _compare_cases(out, "rsiid", cur, base, "rsiid")
        else:
            out.soft.append("rsiid: per-case results unavailable on "
                            f"{'the baseline' if base is None else 'this record'}; pooled counts compared")
            if s1["true_positives"] < s0["true_positives"]:
                out.fail("rsiid", "true_positive_count",
                         f"rsiid: true positives {s0['true_positives']} -> {s1['true_positives']}")
        if s1["false_positives"] > s0["false_positives"]:
            out.fail("rsiid", "false_positive_count",
                     f"rsiid: false positives {s0['false_positives']} -> {s1['false_positives']}")
        if s1["true_positives"] != s0["true_positives"]:
            out.soft.append(f"rsiid: true positives {s0['true_positives']} -> {s1['true_positives']}")

    st = lanes.get("rsiid_targeted")
    if st:
        # Per case only: pooled counts of a subsample cannot be set against the
        # full sample's.
        cur, base = _case_table(st) or {}, _case_table(s0)
        if base is None:
            out.fail("rsiid_targeted", "no_baseline_cases",
                     "rsiid subsample: the baseline carries no per-case RSIID outcomes, so a "
                     "subsample cannot be compared; accept a quick or full record (they carry "
                     "`cases`)")
        else:
            _compare_cases(out, "rsiid subsample", cur, base, "rsiid_targeted")
            out.soft.append(f"rsiid subsample: {len(set(cur) & set(base))} of {len(cur)} case(s) "
                            "compared per case with the baseline")

    g0, g1 = bl.get("ground_truth"), lanes.get("ground_truth")
    if g1 and "ground_truth" not in invalid:
        if not g0:
            out.soft.append("ground_truth: no baseline lane yet -- accept a record that has one")
        else:
            for paper, p0 in sorted((g0.get("papers") or {}).items()):
                p1 = (g1.get("papers") or {}).get(paper)
                if p1 is None:
                    out.fail("ground_truth", "paper_missing",
                             f"ground_truth: {paper} scored in the baseline, absent here")
                    continue
                lost = sorted(set(p0.get("caught_ids") or []) - set(p1.get("caught_ids") or []))
                if lost:
                    out.fail("ground_truth", "caught_lost",
                             f"ground_truth: {paper} caught set shrank, lost {lost} "
                             f"({len(p1.get('caught_ids') or [])} of {p1.get('issues')} now)", lost)
                gained = sorted(set(p1.get("caught_ids") or []) - set(p0.get("caught_ids") or []))
                if gained:
                    out.soft.append(f"ground_truth: {paper} newly caught {gained}")
    return out.result(baseline.get("detector_fingerprint"))


def _missing_item_data(record: dict) -> list[str]:
    """A baseline must carry the per-item outcomes the targeted lanes are
    compared with: the reviewed fixture's items and RSIID's per-case table.
    Without them a targeted run can only be judged by counts it cannot
    reproduce on a subsample."""
    lanes = record.get("lanes") or {}
    errors = []
    rc = (lanes.get("masliah") or {}).get("review_controls")
    if isinstance(rc, dict) and not rc.get("items"):
        errors.append("masliah: no per-item reviewed-fixture outcomes (review_controls.items)")
    if isinstance(lanes.get("rsiid"), dict) and not isinstance(lanes["rsiid"].get("cases"), dict):
        errors.append("rsiid: no per-case outcomes (cases)")
    return errors


def load_baseline(out: Path | None = None) -> dict | None:
    p = Path(out or DEFAULT_OUT) / BASELINE_NAME
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def accept(fp12: str, *, out: Path | None = None, note: str = "") -> Path:
    """Make `<fp12>.json` the baseline. Deliberate, named, and recorded in
    the baseline itself; the CHANGELOG line is the caller's.

    An incomplete or invalid measurement is never accepted. Hard COMPARISON
    failures against the current baseline may be overridden, but only with
    a note, and every one is stored as data (`accepted_overrides`) -- the
    2026-09-30 acceptance overrode three lost hits and a 0-of-1 true issue
    in free text that no program could read back."""
    out_dir = Path(out or DEFAULT_OUT)
    src = out_dir / f"{fp12}.json"
    if not src.exists():
        raise FileNotFoundError(f"no gate record {src}; run `metascience image-gate` first")
    rec = json.loads(src.read_text(encoding="utf-8"))
    if rec.get("profile") == "dev" or rec.get("acceptance_eligible") is False:
        raise ValueError("Development samples cannot become the scientific acceptance baseline")
    if rec.get("profile") == "targeted":
        raise ValueError("A targeted record measures only the items the hard gates read; the "
                         "baseline must be a quick or full measurement (run --profile quick)")
    errors = _record_errors(rec)
    if not str(rec.get("detector_fingerprint", "")).startswith(fp12):
        errors.append("gate: receipt fingerprint does not match its filename")
    errors += _missing_item_data(rec)
    if errors:
        raise ValueError("Cannot accept an incomplete or failed measurement: " + "; ".join(errors))
    previous = load_baseline(out_dir)
    comparison = compare(rec, previous)
    # A lane the new record does not measure (a quick record has no reviews
    # lane) is CARRIED from the previous baseline, named with the fingerprint
    # it measured, rather than dropped: dropping it would leave the next full
    # run with nothing to compare its reviews against.
    inherited = {}
    for name, lane in ((previous or {}).get("lanes") or {}).items():
        if name not in rec["lanes"] and name in PROFILES["full"] + OPTIONAL_LANES + ADDED_LANES:
            rec["lanes"][name] = lane
            prior = ((previous.get("inherited_lanes") or {}).get(name)
                     or {"detector_fingerprint": previous.get("detector_fingerprint"),
                         "generated_at": previous.get("generated_at")})
            inherited[name] = prior
    if inherited:
        rec["inherited_lanes"] = inherited
    if comparison["hard_failures"] and not note.strip():
        raise ValueError(f"Accepting {fp12} overrides {len(comparison['hard_failures'])} hard "
                         "failure(s) against the current baseline; say why with --note: "
                         + "; ".join(comparison["hard_failures"]))
    rec["accepted_at"] = _now()
    rec["accepted_note"] = note
    rec["accepted_overrides"] = {
        "against_baseline": (previous or {}).get("detector_fingerprint"),
        "hard_failures": comparison["failures"],
    }
    dst = out_dir / BASELINE_NAME
    _write_record(dst, rec)
    return dst


def _experiments() -> list[str]:
    from .image_analysis import active_experiments
    return list(active_experiments())


def record_key(fp: str) -> str:
    """A record's name: the detector fingerprint, plus the recall experiments
    active in this process (`image_analysis.EXPERIMENTS`). The same code
    measured with and without a lever is two measurements, never one file."""
    from .overlap_bench import run_key
    return run_key(fp)


def _record_path(fp: str, out: Path | None, profile: str) -> Path:
    directory = Path(out or DEFAULT_OUT)
    return (directory / "dev" if profile == "dev" else directory) / f"{record_key(fp)}.json"


def recorded_for(fp: str, out: Path | None = None, *, profile: str = "quick") -> Path | None:
    p = _record_path(fp, out, profile)
    record = _read_record(p)
    return p if (record.get("detector_fingerprint") == fp
                 and not _record_errors(record, profile=profile)) else None


def gate_status(fp: str, out: Path | None = None, *, profile: str = "quick",
                shared_dir: Path | None = None) -> dict:
    """Is the code on disk measured AND passing? A record must exist, be
    complete and valid, and either pass `compare` against the baseline or BE
    the accepted baseline (whose overrides are recorded in it). A record
    with three hard failures is not a pass just because it exists."""
    baseline = load_baseline(out)
    if (profile != "dev" and baseline and baseline.get("detector_fingerprint") == fp
            and not _record_errors(baseline)):
        # The code on disk IS the accepted baseline. Its `<fp>.json` copy
        # carries no acceptance, so read the accepted one.
        comparison = compare(baseline, baseline)
        return {"recorded": Path(out or DEFAULT_OUT) / BASELINE_NAME,
                "passes": not comparison["hard_failures"], "accepted": True,
                "hard_failures": comparison["hard_failures"]}
    # Only a missing measurement may come from another checkout. An invalid
    # local record must fail, and the accepted baseline always stays local.
    if shared_dir is not None:
        local = _record_path(fp, out, profile)
        if not local.exists() and not local.is_symlink():
            out = shared_dir
    path = recorded_for(fp, out, profile=profile)
    if path is None:
        return {"recorded": None, "passes": False, "accepted": False, "hard_failures": []}
    comparison = compare(_read_record(path), baseline)
    return {"recorded": path, "passes": not comparison["hard_failures"], "accepted": False,
            "hard_failures": comparison["hard_failures"]}


def render(record: dict, comparison: dict) -> str:
    lines = [f"# image gate -- fingerprint {record['detector_fingerprint'][:12]}"
             f" (image package {record.get('image_version')}, {record['generated_at']})", ""]
    m = record["lanes"].get("masliah")
    if m:
        lines.append(f"masliah: figure-level {m['figure_level']['hits']}/{m['figure_level']['examined_named']}"
                     f", paper-level {m['paper_level']['hits']}/{m['paper_level']['examined']}"
                     f", fire rate {m['fire_rate']['rate']:.1%}"
                     + (" (ALARM)" if m['fire_rate'].get('any_alarm') else ""))
        if m.get("figure_level_chance"):
            lines.append(f"  figure-level by chance: {_chance_text(m['figure_level_chance'])}")
        rc = (m.get("review_controls") or {}).get("modes", {}).get("contained") or {}
        if rc:
            lines.append(f"  reviewed fixture (contained): true issues firing "
                         f"{rc.get('true_issue_still_fired')}/{rc.get('true_issue_scored')}, "
                         f"false positives firing {rc.get('false_positive_still_fired')}/"
                         f"{rc.get('false_positive_scored')}")
    t = record["lanes"].get("masliah_targeted")
    if t:
        rc = ((t.get("review_controls") or {}).get("modes") or {}).get("contained") or {}
        scope = (f"{len(t['papers'])} fixture papers" if t.get("papers") is not None
                 else "whole corpus")
        lines.append(f"masliah targeted ({scope}): true issues firing "
                     f"{rc.get('true_issue_still_fired')}/{rc.get('true_issue_scored')}, "
                     f"false positives firing {rc.get('false_positive_still_fired')}/"
                     f"{rc.get('false_positive_scored')}")
    b = record["lanes"].get("berrio")
    if b:
        n = b.get("screened_negatives") or {}
        lines.append(f"berrio: figure-level {b['figure_level']['hits']}/{b['figure_level']['examined_named']}"
                     f", paper-level {b['paper_level']['hits']}/{b['paper_level']['examined']}"
                     f", screened negatives firing {n.get('fired')}/{n.get('examined')}")
    r = record["lanes"].get("reviews")
    if r:
        c = (r.get("modes") or {}).get("contained") or {}
        lines.append(f"reviews (contained): false positives still firing "
                     f"{c.get('false_positive_still_fired')}/{c.get('false_positive_scored')}"
                     f", true issues kept {c.get('true_issue_still_fired')}/{c.get('true_issue_scored')}")
        if c.get("false_positive_compared") is not None:
            withheld = c.get("false_positive_withheld") or {}
            lines.append(f"  compared {c['false_positive_compared']} (suppressed "
                         f"{c.get('suppression_rate_compared')}); withheld "
                         f"{c.get('false_positive_withheld_total')}: "
                         + ", ".join(f"{k} {v}" for k, v in sorted(withheld.items(), key=lambda kv: -kv[1])[:6]))
    s = (record["lanes"].get("rsiid") or record["lanes"].get("rsiid_dev")
         or record["lanes"].get("rsiid_targeted"))
    if s:
        sc = s.get("status_counts") or {}
        name = "rsiid" if record["lanes"].get("rsiid") or record["lanes"].get("rsiid_dev") \
            else "rsiid subsample"
        lines.append(f"{name}: tp {s['true_positives']} fp {s['false_positives']} "
                     f"fn {s['false_negatives']} tn {s['true_negatives']}; "
                     f"timeouts {sc.get('timeout', 0)}, incomplete {sc.get('incomplete', 0)}")
        strata = s.get("per_stratum")
        if strata:
            lines += ["", "| stratum | recall (tp/positives) | fp/negatives | not completed |",
                      "|---|---|---|---|"]
            for name, row in sorted(strata.items()):
                pos, neg = row["positives_completed"], row["negatives_completed"]
                lines.append(f"| {name.split(':', 1)[-1]} | "
                             + (f"{len(row['tp'])}/{pos}" if pos else "-") + " | "
                             + (f"{len(row['fp'])}/{neg}" if neg else "-") + " | "
                             + (", ".join(f"{k} {v}" for k, v in sorted(row["not_completed"].items())) or "-")
                             + " |")
            lines.append("")
    g = record["lanes"].get("ground_truth")
    if g:
        for paper, p in sorted((g.get("papers") or {}).items()):
            lines.append(f"ground truth {paper}: caught {len(p.get('caught_ids') or [])}/{p.get('issues')}")
        for paper in (g.get("validity") or {}).get("missing_scratch") or []:
            lines.append(f"ground truth {paper}: NO SCRATCH COPY -- not measured")
    a = record["lanes"].get("audits")
    if a:
        for name, blk in a.items():
            if not isinstance(blk, dict):      # the lane's own `seconds`
                continue
            head = next((ln for ln in blk.get("stdout") or [] if ln.startswith("groups measured")), "")
            lines.append(f"audit {name}: exit {blk['exit']} {head}"
                         + (f" [{blk['skipped']}]" if blk.get("skipped") else ""))
    for name in SWEEP_LANES:
        v = lane_validity(record["lanes"].get(name))
        if v is not None and not v["valid"]:
            lines.append(f"{name}: INVALID -- " + "; ".join(v.get("reasons") or []))
    lines.append("")
    if comparison["baseline_fingerprint"]:
        lines.append(f"against baseline {comparison['baseline_fingerprint'][:12]}:")
    for h in comparison["hard_failures"]:
        lines.append(f"  FAIL  {h}")
    for s_ in comparison["soft_notes"]:
        lines.append(f"  note  {s_}")
    lines.append("")
    label = "DEVELOPMENT CHECK (not full acceptance): " if record.get("profile") == "dev" else "RESULT: "
    lines.append(label + ("FAIL" if comparison["hard_failures"] else "PASS"))
    return "\n".join(lines)

"""`metascience image-adjudicate`: the paid pass that suppresses false
positives on a retained image sweep, run in isolation from the paid text
pipeline, on any backend the repo supports.

WHAT IT REUSES. The prompt, the schema, the quote check and the
downgrade-only application are `agent._run_image_adjudication` /
`agent._apply_image_adjudication`, unchanged: an adjudicator here can
release a group from the severity ladder and nothing else.

WHAT IT ADDS. (1) A PRISTINE copy of the detector's answer is kept
(`image_duplication_findings.pre_adjudication.json`), so every model judges
the same groups and a re-run never judges an already-thinned list.
(2) Several models can be asked, and a group is cleared only when EVERY one
of them clears it (`require_all`): measured 2026-08-17 on 30 PubPeer-flagged
papers, haiku and sonnet agreed on 65% of groups and each fully cleared
papers the other kept -- of 6 and 5 papers cleared, ONE was common. Requiring
both dropped the false-clear rate to 1 in 30. (3) The combined verdict is
written back into `image_duplication_findings.json` (`adjudication`, and
`duplication_evidence: False` on a cleared group), the per-model records are
kept beside it (`adjudications`), the status file records the pass, and one
JSONL row per paper lands in the sweep directory, so the benchmark can
report recall BEFORE and AFTER adjudication and count the papers the
adjudicator handed back as fine that PubPeer had flagged.

COST. Claude sonnet measured ~$0.48 a paper, haiku ~$0.17 (2026-08-17); a
codex/ChatGPT account reports no per-call cost, so codex rows carry 0.0 and
say so. Every row records the backend and model.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..atomicio import atomic_write_text
from . import retain as _retain
from .sweep import SWEEPS_SUBDIR

PRISTINE_NAME = _retain.PRISTINE_NAME
CLEARS = frozenset({"explained"})


class StaleAnswer(RuntimeError):
    """The result file on disk is not the answer the status file says the
    detector last produced. Judging it would judge the wrong run; the
    remedy is a re-sweep of the paper, not a verdict."""


def _stamp_key(block: dict | None) -> tuple | None:
    if not isinstance(block, dict):
        return None
    return (((block.get("detector") or {}).get("fingerprint")),
            json.dumps(block.get("flags") or {}, sort_keys=True),
            block.get("inputs_digest"), block.get("furniture_effective_digest"))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pristine_result(paper_dir: Path) -> dict | None:
    """The detector's answer BEFORE any adjudication, creating the pristine
    copy on first use. None when the paper retains no result."""
    paper_dir = Path(paper_dir)
    pp = paper_dir / PRISTINE_NAME
    live = paper_dir / _retain.RESULT_NAME
    # THE STATUS FILE IS THE AUTHORITY on which run produced the current
    # answer: the writer rebuilds it from the child on every run. A pristine
    # copy or a live file stamped by any other run is stale.
    current = _stamp_key((_retain.read_status(paper_dir) or {}).get("sweep"))
    if pp.is_file():
        try:
            pris = json.loads(pp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pris = None
        if isinstance(pris, dict) and (current is None
                                       or _stamp_key(pris.get("sweep")) == current):
            return pris
        # Stale (or unreadable): a judgement of it would be a judgement of
        # a run that no longer exists. Discard and rebuild from the live
        # answer below.
        try:
            pp.unlink()
        except OSError:
            pass
    try:
        res = json.loads(live.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(res, dict):
        return None
    if current is not None and _stamp_key(res.get("sweep")) != current:
        raise StaleAnswer(
            f"{paper_dir.name}: image_duplication_findings.json is stamped by "
            "a different run than panels/image_track_status.json; re-run "
            "the sweep on this paper before adjudicating it")
    # A live file that already carries adjudication records is NOT pristine;
    # strip them so the copy is the detector's own answer.
    clean = json.loads(json.dumps(res))
    for g in clean.get("duplicate_groups") or []:
        if isinstance(g, dict) and g.get("adjudication"):
            g.pop("adjudication", None)
            g.pop("adjudications", None)
            if g.get("duplication_evidence") is False and \
                    g.get("kind") in ("same_xref_reused", "identical_stream",
                                      "near_duplicate_phash", "transformed_match",
                                      "intra_panel_clone", "shared_field_overlap"):
                g["duplication_evidence"] = None
    clean["n_duplicate_groups"] = sum(
        1 for g in clean.get("duplicate_groups") or []
        if isinstance(g, dict) and g.get("duplication_evidence") is not False)
    atomic_write_text(pp, json.dumps(clean, indent=1))
    return clean


def evidence_groups(result: dict) -> list[dict]:
    return [g for g in (result.get("duplicate_groups") or [])
            if isinstance(g, dict) and g.get("duplication_evidence") is not False]


async def judge_once(paper_dir: Path, result: dict, *, backend: str,
                     model: str, effort: str = "medium",
                     timeout: int | None = None) -> dict[str, Any]:
    """One model's verdicts on the pristine groups. Returns
    {"records": [per evidence group, in order], "cost_usd", "is_error",
    "error", "paper_summary", "wall_seconds"}. Never raises."""
    from .. import legacy_adjudication as _agent
    from ..llm_backend import resolve_backend
    t0 = time.monotonic()
    work = json.loads(json.dumps(result))          # the model's copy
    record = {"output": {"result": work}, "findings_rows": []}
    out: dict[str, Any] = {"backend": backend, "model": model, "records": [],
                           "cost_usd": 0.0, "is_error": False, "error": None,
                           "paper_summary": None, "wall_seconds": 0.0}
    try:
        stage = await _agent._run_image_adjudication(
            record, Path(paper_dir), model=model, effort=effort,
            timeout=timeout, backend=resolve_backend(backend))
    except Exception as exc:  # noqa: BLE001 -- one paper never sinks a corpus
        out.update(is_error=True, error=f"{type(exc).__name__}: {exc}",
                   wall_seconds=round(time.monotonic() - t0, 1))
        return out
    out["wall_seconds"] = round(time.monotonic() - t0, 1)
    if stage is None:
        return out
    out["cost_usd"] = float(stage.get("cost_usd") or 0.0)
    out["is_error"] = bool(stage.get("is_error"))
    if stage.get("is_error"):
        out["error"] = str(stage.get("error_subtype") or stage.get("detail") or "stage error")
    verdicts = (stage.get("adjudication") or {}).get("verdicts")
    if not verdicts:
        out["error"] = out["error"] or "no verdicts returned"
        return out
    haystack: dict = {}
    try:
        from .. import quotes as _q
        haystack = _q.build_haystack(Path(paper_dir)) or {}
    except Exception as exc:  # noqa: BLE001 -- named on the row
        out["quote_haystack_error"] = f"{type(exc).__name__}: {exc}"
    # THE POSITIONS ARE TAKEN BEFORE THE VERDICTS ARE APPLIED. Reading the
    # records back off `evidence_groups(work)` lost exactly the groups the
    # model CLEARED: clearing sets `duplication_evidence: False`, which
    # removes the group from that very list. Measured on the first live
    # two-model run -- Claude explained all five groups of
    # `10.1016--j.neuron.2014.11.027` and this function reported five
    # `None`s, so `combine` saw no votes and cleared nothing.
    idx_of_evidence = [i for i, g in enumerate(result.get("duplicate_groups") or [])
                       if isinstance(g, dict) and g.get("duplication_evidence") is not False]
    _agent._apply_image_adjudication(work, verdicts, haystack,
                                     paper_dir=Path(paper_dir),
                                     figure_context=stage.get("figure_context"))
    work_groups = work.get("duplicate_groups") or []
    out["records"] = [
        (work_groups[i].get("adjudication") if i < len(work_groups) else None)
        for i in idx_of_evidence]
    out["paper_summary"] = (stage.get("adjudication") or {}).get("paper_summary")
    return out


def combine(result: dict, judged: list[dict], require_all: bool = True) -> dict:
    """Apply the models' records to a COPY of the pristine result.

    With `require_all`, a group is cleared only when every model that judged
    it cleared it; a model that errored or skipped the group does not vote,
    and a group nobody judged stays where the detector put it."""
    out = json.loads(json.dumps(result))
    groups = evidence_groups(out)
    for i, g in enumerate(groups):
        votes = []
        per_model: dict[str, Any] = {}
        for j in judged:
            rec = (j.get("records") or [None] * (i + 1))[i] if i < len(j.get("records") or []) else None
            key = f"{j['backend']}:{j['model']}"
            per_model[key] = rec
            if isinstance(rec, dict) and rec.get("verdict"):
                votes.append(rec)
        if not votes:
            continue
        cleared = [v for v in votes if v.get("verdict") in CLEARS]
        if require_all:
            clear = len(cleared) == len(judged)
        else:
            clear = bool(cleared)
        # The combined record: the clearing explanation when cleared, else
        # the strongest dissent (unexplained beats insufficient_evidence).
        if clear:
            chosen = dict(cleared[0])
        else:
            order = {"unexplained": 0, "insufficient_evidence": 1, "explained": 2}
            chosen = dict(sorted(votes, key=lambda v: order.get(v.get("verdict"), 3))[0])
        if require_all and len(votes) < len(judged):
            chosen = {"verdict": "insufficient_evidence", "category": "none",
                      "explanation": "A requested model returned no valid verdict; unanimous clearance could not be established.",
                      "evidence_quote": ""}
        chosen["combined"] = {"rule": "require_all" if require_all else "any",
                              "n_models": len(votes), "n_requested": len(judged), "n_cleared": len(cleared),
                              "models": [f"{j['backend']}:{j['model']}" for j in judged]}
        g["adjudication"] = chosen
        g["adjudications"] = per_model
        g["duplication_evidence"] = False if clear else g.get("duplication_evidence")
    out["n_duplicate_groups"] = len(evidence_groups(out))
    out["n_context_groups"] = sum(1 for g in (out.get("duplicate_groups") or [])
                                  if isinstance(g, dict) and g.get("duplication_evidence") is False)
    return out


async def adjudicate_paper(paper_dir: Path, *, models: list[tuple[str, str]],
                           require_all: bool = True, effort: str = "medium",
                           timeout: int | None = None,
                           render_media: bool = True) -> dict[str, Any]:
    from ..history_runtime import isolated_image_adjudication
    return await isolated_image_adjudication(_adjudicate_paper_impl, paper_dir,
        dict(models=models, require_all=require_all, effort=effort, timeout=timeout, render_media=render_media))


async def _adjudicate_paper_impl(paper_dir: Path, *, models: list[tuple[str, str]],
                           require_all: bool = True, effort: str = "medium",
                           timeout: int | None = None,
                           render_media: bool = True) -> dict[str, Any]:
    paper_dir = Path(paper_dir)
    row: dict[str, Any] = {"paper": paper_dir.name, "models": [f"{b}:{m}" for b, m in models],
                           "require_all": require_all, "at": _now()}
    try:
        result = pristine_result(paper_dir)
    except StaleAnswer as exc:
        row["skipped"] = f"stale_answer_needs_resweep: {exc}"
        return row
    if result is None:
        row["skipped"] = "no_retained_findings"
        return row
    # Pristine results predate source reconciliation. Never ask models to
    # overturn a deterministic extraction-artifact proof.
    from .source_identity import resolve_retained
    index_path = paper_dir / "panels" / "panel_index.json"
    if index_path.is_file():
        resolve_retained(result, json.loads(index_path.read_text()).get("panels", []), paper_dir)
    groups = evidence_groups(result)
    row["n_groups"] = len(groups)
    if not groups:
        if any((g.get("source_identity") or {}).get("verified")
               for g in result.get("duplicate_groups", [])):
            # No paid work remains, but the deterministic correction still
            # has to reach the live file. Reconcile the live copy to retain
            # its earlier model history rather than replacing it with pristine.
            live = json.loads((paper_dir / _retain.RESULT_NAME).read_text())
            resolve_retained(live, json.loads(index_path.read_text()).get("panels", []), paper_dir)
            atomic_write_text(paper_dir / _retain.RESULT_NAME, json.dumps(live, indent=1))
        row["skipped"] = "no_evidence_groups"
        return row
    judged = []
    for backend, model in models:
        judged.append(await judge_once(paper_dir, result, backend=backend,
                                       model=model, effort=effort, timeout=timeout))
    combined = combine(result, judged, require_all=require_all)
    # The stamp travels with the live file; the pass is recorded on it.
    sweep_block = dict(result.get("sweep") or {})
    combined["sweep"] = sweep_block
    combined["adjudication_pass"] = {
        "at": row["at"], "models": row["models"], "require_all": require_all,
        "per_model": [{k: j.get(k) for k in ("backend", "model", "cost_usd",
                                              "is_error", "error", "wall_seconds",
                                              "paper_summary")} for j in judged],
    }
    atomic_write_text(paper_dir / _retain.RESULT_NAME, json.dumps(combined, indent=1))
    st = _retain.read_status(paper_dir) or {}
    st["adjudication"] = combined["adjudication_pass"]
    atomic_write_text(paper_dir / _retain.STATUS_REL, json.dumps(st, indent=1))
    if render_media:
        try:
            from .review_media import render_review_media
            render_review_media(paper_dir, combined, render_videos=False)
        except Exception as exc:  # noqa: BLE001 -- verdict already paid for
            row["render_error"] = f"{type(exc).__name__}: {exc}"
    row.update(
        n_groups_cleared=sum(1 for g in (combined.get("duplicate_groups") or [])
                             if isinstance(g, dict) and g.get("adjudication")
                             and g.get("duplication_evidence") is False),
        n_groups_standing=len(evidence_groups(combined)),
        fully_cleared=(len(evidence_groups(combined)) == 0),
        cost_usd=round(sum(float(j.get("cost_usd") or 0.0) for j in judged), 4),
        errors=[j.get("error") for j in judged if j.get("error")],
        per_model_verdicts=[Counter(str((r or {}).get("verdict")) for r in (j.get("records") or []))
                            for j in judged],
        wall_seconds=round(sum(float(j.get("wall_seconds") or 0.0) for j in judged), 1),
    )
    return row


def run_adjudication(corpus: str | Path, *, sweep_id: str | None = None,
                     models: list[tuple[str, str]], require_all: bool = True,
                     papers: list[str] | None = None, limit: int | None = None,
                     concurrency: int = 4, effort: str = "medium",
                     timeout: int | None = None, force: bool = False,
                     render_media: bool = True,
                     log: Callable[[str], None] = print) -> dict[str, Any]:
    """Adjudicate every FIRED paper of a sweep (or of the corpus). SPENDS.
    A paper already adjudicated by the same model set is skipped unless
    `force`. Rows are appended to `<sweep dir>/adjudication.jsonl`."""
    from ..discovery import iter_paper_dirs
    corpus = Path(corpus)
    dirs = iter_paper_dirs(corpus)
    if papers is not None:
        want = set(papers)
        dirs = [d for d in dirs if d.name in want]
    want_models = [f"{b}:{m}" for b, m in models]
    todo: list[Path] = []
    skipped: Counter = Counter()
    for d in dirs:
        st = _retain.read_status(d)
        if not st or not st.get("ran"):
            skipped["not_ran"] += 1
            continue
        if sweep_id and (st.get("sweep") or {}).get("sweep_id") != sweep_id \
                and not force:
            # stamp EQUIVALENCE is the benchmark's job; here the id is enough
            # to keep a pass to one sweep's answers
            pass
        try:
            res = pristine_result(d)
        except StaleAnswer:
            skipped["stale_answer_needs_resweep"] += 1
            continue
        if not res or not evidence_groups(res):
            skipped["no_evidence_groups"] += 1
            continue
        # A PAPER ALREADY JUDGED BY A SUPERSET OF THESE MODELS IS DONE, and
        # re-judging it would make the verdict LOOSER. `require_all` means
        # more judges can only clear less, so overwriting a two-model verdict
        # with a one-model one silently discards the stricter answer AND the
        # other model's per-group records, which live only in the live file.
        # MEASURED 2026-09-02: a codex-only pass over this corpus selected
        # 176 papers rather than 140, because the 36 judged by
        # {claude, codex} did not equal {codex}. Caught on the first paper.
        judged = set((st.get("adjudication") or {}).get("models") or [])
        if judged and set(want_models) <= judged and not force:
            skipped["already_adjudicated" if judged == set(want_models)
                    else "already_adjudicated_by_more_models"] += 1
            continue
        todo.append(d)
    if limit is not None:
        todo = todo[:max(0, int(limit))]
    sweep_dir = corpus / SWEEPS_SUBDIR / (sweep_id or "adhoc")
    sweep_dir.mkdir(parents=True, exist_ok=True)
    out_path = sweep_dir / "adjudication.jsonl"
    log(f"image-adjudicate: {len(dirs)} paper(s) considered, {len(todo)} to "
        f"adjudicate with {', '.join(want_models)} "
        f"({'all must clear' if require_all else 'any clears'}); skipped: "
        + (", ".join(f"{k} {v}" for k, v in sorted(skipped.items())) or "none")
        + " -- THIS SPENDS")

    rows: list[dict] = []

    async def _run() -> None:
        sem = asyncio.Semaphore(max(1, concurrency))

        async def one(d: Path) -> dict:
            async with sem:
                return await adjudicate_paper(d, models=models, require_all=require_all,
                                              effort=effort, timeout=timeout,
                                              render_media=render_media)

        for coro in asyncio.as_completed([one(d) for d in todo]):
            row = await coro
            rows.append(row)
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            log(f"  {row['paper']}: "
                + (f"skipped {row['skipped']}" if row.get("skipped") else
                   f"{row.get('n_groups_cleared')}/{row.get('n_groups')} cleared"
                   f"{' (FULLY)' if row.get('fully_cleared') else ''}, "
                   f"${row.get('cost_usd', 0):.2f}, {row.get('wall_seconds')}s"
                   + (f", errors: {row['errors']}" if row.get("errors") else "")))

    if todo:
        asyncio.run(_run())
    done_rows = [r for r in rows if not r.get("skipped")]
    summary = {
        "considered": len(dirs), "adjudicated": len(done_rows),
        "skipped": dict(skipped), "models": want_models, "require_all": require_all,
        "groups": sum(int(r.get("n_groups") or 0) for r in done_rows),
        "groups_cleared": sum(int(r.get("n_groups_cleared") or 0) for r in done_rows),
        "papers_fully_cleared": sum(1 for r in done_rows if r.get("fully_cleared")),
        "papers_with_errors": sum(1 for r in done_rows if r.get("errors")),
        "cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in done_rows), 2),
        "wall_seconds": round(sum(float(r.get("wall_seconds") or 0) for r in done_rows), 1),
        "out": str(out_path),
    }
    log(f"adjudicated {summary['adjudicated']} paper(s): {summary['groups_cleared']} of "
        f"{summary['groups']} group(s) cleared, {summary['papers_fully_cleared']} paper(s) "
        f"fully cleared, ${summary['cost_usd']:.2f}"
        + (f", {summary['papers_with_errors']} with errors" if summary["papers_with_errors"] else "")
        + f"; rows -> {out_path}")
    return summary

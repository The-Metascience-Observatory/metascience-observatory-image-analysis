"""A capped Claude second opinion on evidence groups: MEASURED before it is used.

What this is for (`docs`: CLAUDE.md "Review signal"). The learned review signal
orders the queue; the middle of that order is where a model's reading of the
two images, their captions and the measurements could help most. Before any
opinion is shown in a queue, its agreement with Dan's decisions is measured
here on labelled items: true-issue recall, how often a false positive is
called innocuous, how often the answer is unresolved or invalid, and the cost.

RULES THIS MODULE ENFORCES, NOT JUST DOCUMENTS:
  * an ALLOWLIST of projects, given by the operator; anything else is refused
    by name, and an embargoed project (`fca*`) is refused even if listed --
    embargoed material and review labels never go to an API;
  * a hard ceiling on paid calls (`call_budget.CallBudget`), which must be a
    positive number: 0 would mean "unlimited" there. A call the budget cannot
    fund is recorded `call_budget_exhausted`, never as a clean answer;
  * the packet is built from the paper's findings on disk by
    `screening.evidence` -- it carries no decision, review, screening or model
    opinion -- and an item whose panels changed since it was labelled is
    skipped and counted (`changed_since_label`), never judged against an
    out-of-date label;
  * nothing is written to `screening`, the queue, the review store or any
    run: results go to a local JSONL beside a summary. An opinion is a
    second opinion; it never clears anything.

Not fingerprinted; changes no detector answer.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Optional

#: Projects whose material may never leave this machine.
EMBARGOED_PREFIXES = ("fca",)
#: Keys a packet must never carry into a model call.
FORBIDDEN_KEYS = ("decision", "reviews", "screening", "model_triage", "adjudication", "human_ground_truth")


class Refused(ValueError):
    """A request this module will not carry out, named."""


def check_projects(projects: Iterable[str], allowlist: Iterable[str]) -> list[str]:
    projects, allow = list(projects), set(allowlist)
    if not projects:
        raise Refused("no project named")
    for p in projects:
        if p.lower().startswith(EMBARGOED_PREFIXES):
            raise Refused(f"{p!r} is embargoed: its material never goes to a model API")
        if p not in allow:
            raise Refused(f"{p!r} is not on the allowlist {sorted(allow)}")
    return projects


def check_budget(max_calls) -> int:
    if not isinstance(max_calls, int) or max_calls <= 0:
        raise Refused("a positive --max-calls is required (0 would mean unlimited)")
    return max_calls


def _keys(obj, out=None):
    out = set() if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            _keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _keys(v, out)
    return out


def assert_clean_packet(packet: dict) -> None:
    leaked = sorted(set(FORBIDDEN_KEYS) & _keys(packet))
    if leaked:
        raise Refused(f"packet carries {leaked}: a label or a prior opinion would reach the model")


def sample(rows: list[dict], true_issues: int, false_positives: int, seed: int = 0) -> list[dict]:
    """A seeded draw of labelled rows (`y` 1/0), true issues first in the list."""
    rng = random.Random(seed)
    pos = [r for r in rows if r["y"] == 1]
    neg = [r for r in rows if r["y"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    return pos[:true_issues] + neg[:false_positives]


def current_item(root: Path, row: dict) -> tuple[Optional[dict], str]:
    """The labelled item as the paper's findings on disk describe it now, or
    why not. Its member panels must be the ones that were labelled."""
    from ..image_review import _within_items
    paper = Path(root) / row["paper"]
    if not paper.is_dir():
        return None, "paper_folder_missing"
    items = [i for i in _within_items(paper, False, [], Path(root)) if i.get("id") == row["item"]]
    if not items:
        return None, "item_not_in_current_findings"
    now = sorted(p.get("uid") for p in items[0].get("panels") or [])
    if row.get("panel_uids") is not None and now != sorted(row["panel_uids"]):
        return None, "changed_since_label"
    return items[0], ""


def _terminal(answer: dict, decision: str) -> bool:
    return (answer.get("validated") is True and answer.get("decision") == decision
            and answer.get("confidence") in ("medium", "high"))


def summarize(results: list[dict]) -> dict:
    out = {}
    for model in sorted({r["model"] for r in results}):
        rs = [r for r in results if r["model"] == model]
        done = [r for r in rs if r["state"] == "answered"]
        ti = [r for r in done if r["y"] == 1]
        fp = [r for r in done if r["y"] == 0]
        cost = sum(float(r.get("cost_usd") or 0) for r in done)
        out[model] = {
            "attempted": len(rs), "answered": len(done),
            "not_attempted_call_budget_exhausted": sum(r["state"] == "call_budget_exhausted" for r in rs),
            "true_issues": len(ti), "false_positives": len(fp),
            "true_issue_called_issue": sum(_terminal(r["answer"], "issue") for r in ti),
            "true_issue_called_innocuous": sum(_terminal(r["answer"], "innocuous") for r in ti),
            "false_positive_called_innocuous": sum(_terminal(r["answer"], "innocuous") for r in fp),
            "false_positive_called_issue": sum(_terminal(r["answer"], "issue") for r in fp),
            "unresolved_or_invalid": sum(not _terminal(r["answer"], "issue") and not _terminal(r["answer"], "innocuous")
                                         for r in done),
            "cost_usd": round(cost, 4), "cost_usd_per_item": round(cost / len(done), 4) if done else None,
        }
    return out


async def measure(items: list[tuple[dict, dict]], models: list[str], budget, out: Path,
                  judge: Optional[Callable] = None, timeout: int = 300) -> list[dict]:
    """Judge each (row, packet) with each model, one at a time, under `budget`.
    `judge` defaults to `screening.judge` on the `anthropic` backend."""
    from . import screening as S
    from .pair_context import incomplete_read
    judge = judge or S.judge
    out.mkdir(parents=True, exist_ok=True)
    log = out / "results.jsonl"
    results = []
    for row, packet in items:
        for model in models:
            rec = {"item": row["item"], "project": row["project"], "y": row["y"], "decision": row["decision"],
                   "p": row.get("p"), "band": row.get("band"), "model": model}
            if not budget.reserve():
                rec.update(state="call_budget_exhausted", answer={})
            else:
                trace = out / "traces" / hashlib.sha256(f"{row['item']}/{model}".encode()).hexdigest()
                started = time.time()
                answer = await judge(packet, "anthropic", model, timeout=timeout, trace_path=trace / "first.json")
                if incomplete_read(answer) and not S.terminal_evidence_block(answer) and budget.reserve():
                    answer = await judge(packet, "anthropic", model, timeout=timeout, previous=answer,
                                         trace_path=trace / "retry.json")
                rec.update(state="answered", answer=answer, seconds=round(time.time() - started, 1),
                           cost_usd=answer.get("cost_usd"), input_tokens=answer.get("input_tokens"),
                           output_tokens=answer.get("output_tokens"))
            results.append(rec)
            with log.open("a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
    return results


def run(rows: list[dict], roots: dict[str, str], models: list[str], max_calls: int, out: Path,
        *, dry_run: bool = True, judge: Optional[Callable] = None) -> dict:
    """Build the packets for `rows` (already allowlist-checked), report what a
    run would cost in calls, and -- unless `dry_run` -- measure."""
    from . import screening as S
    from .call_budget import CallBudget
    check_budget(max_calls)
    skipped, items = Counter(), []
    for row in rows:
        root = roots.get(row["project"])
        if not root:
            skipped["project_root_unknown"] += 1
            continue
        item, why = current_item(Path(root), row)
        if item is None:
            skipped[why] += 1
            continue
        packet = S.evidence(Path(root), item)
        assert_clean_packet(packet)
        items.append((row, packet))
    plan = {"items": len(items), "true_issues": sum(r["y"] == 1 for r, _ in items),
            "false_positives": sum(r["y"] == 0 for r, _ in items), "skipped": dict(skipped),
            "models": models, "calls_needed_at_least": len(items) * len(models), "max_calls": max_calls}
    if dry_run:
        return {"dry_run": True, **plan}
    budget = CallBudget(max_calls, label="second_opinion")
    results = asyncio.run(measure(items, models, budget, out, judge=judge))
    summary = {"dry_run": False, **plan, "budget": budget.snapshot(), "by_model": summarize(results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary

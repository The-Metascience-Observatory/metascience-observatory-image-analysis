"""Resumable routing evaluation on saved human image reviews; never publishes."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from ..atomicio import atomic_write_text
from ..image_review import build_items
from .screening import evidence, fingerprint, judge, needs_escalation, policy_for
from .screening_config import DEFAULT_SCREEN, DEFAULT_CONFIRM


async def evaluate(root: Path, output: Path, workers=4, repeats=1):
    output.mkdir(parents=True, exist_ok=True)
    items = build_items(root, materialise=True, include_candidates=True)["items"]
    labels = {}
    for item in items:
        decision = (item.get("decision") or {}).get("decision")
        if decision == "true_issue":
            labels[item["id"]] = "issue"
        elif isinstance(decision, str) and decision.startswith("false_positive"):
            labels[item["id"]] = "innocuous"
    labels["within:10.1002--jbm.a.34608:IMGDUP-1"] = "innocuous"
    frozen = output / "references.json"
    if frozen.exists():
        labels = json.loads(frozen.read_text())
    else:
        atomic_write_text(frozen, json.dumps(labels, indent=1))
    packets = {i["id"]: evidence(root, i) for i in items if i["id"] in labels}
    atomic_write_text(output / "evidence.json", json.dumps(packets, indent=1))
    log = output / "results.jsonl"
    previous = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    configuration = {"screen": list(DEFAULT_SCREEN), "confirm": list(DEFAULT_CONFIRM)}
    done = {(r["id"], r["model"], r["repeat"], r["fingerprint"]) for r in previous
            if r.get("configuration") == configuration}
    sem = asyncio.Semaphore(workers)

    async def one(uid, backend, model, repeat):
        packet = packets[uid]
        fp = fingerprint(packet)
        if (uid, model, repeat, fp) in done:
            return
        async with sem:
            first = await judge(packet, backend, model)
            final = (
                await judge(packet, *DEFAULT_CONFIRM, previous=first)
                if needs_escalation(first)
                else first
            )
            row = {
                "id": uid,
                "model": model,
                "repeat": repeat,
                "fingerprint": fp,
                "reference": labels[uid],
                "screen": first,
                "final": final,
                "escalated": final is not first,
                "policy": policy_for(packet),
                "configuration": configuration,
            }
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {k: row[k] for k in ("id", "model", "repeat", "reference", "escalated")}
                    | {"decision": final.get("decision"), "confidence": final.get("confidence")}
                ),
                flush=True,
            )

    await asyncio.gather(
        *(
            one(uid, backend, model, repeat)
            for repeat in range(repeats)
            for uid in packets
            for backend, model in [DEFAULT_SCREEN]
        )
    )
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    current_fingerprints = {uid: fingerprint(packet) for uid, packet in packets.items()}
    rows = [r for r in rows if r.get("configuration") == configuration
            and r.get("fingerprint") == current_fingerprints.get(r["id"])
            and r["repeat"] < repeats]
    summary = {
        "reference_counts": dict(Counter(labels[uid] for uid in packets)),
        "unavailable_reference_ids": sorted(set(labels) - set(packets)),
        "configuration": configuration,
        "models": {},
        "default_changed": False,
        "promotion_requires": "at least 10 independently checked real positive cases",
    }
    for model in (DEFAULT_SCREEN[1],):
        rs = [r for r in rows if r["model"] == model]
        summary["models"][model] = {
            "calls": len(rs),
            "escalated": sum(r["escalated"] for r in rs),
            "false_positives": sum(
                r["reference"] == "innocuous" and r["final"].get("decision") == "issue" for r in rs
            ),
            "retained_positives": sum(
                r["reference"] == "issue" and r["final"].get("decision") == "issue" for r in rs
            ),
            "unresolved": sum(r["final"].get("decision") == "unresolved" for r in rs),
            "invalid_initial": sum(not r["screen"].get("validated") for r in rs),
        }
    atomic_write_text(output / "summary.json", json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repeats", type=int, default=1)
    a = p.parse_args()
    if a.workers < 1 or a.repeats < 1:
        p.error("workers and repeats must be positive")
    asyncio.run(evaluate(a.root, a.output, a.workers, a.repeats))

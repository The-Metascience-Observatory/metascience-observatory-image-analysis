"""Local, read-only consumers of sealed image runs. No screening or publication."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from functools import lru_cache
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from .analysis_runs import Archive, identifier


def _file(base, relative):
    path = base / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or linked archive file: {relative}")
    return path


def _object(base, sha):
    if not re.fullmatch("[a-f0-9]{64}", sha):
        raise ValueError("Invalid archive object digest")
    return _file(base, Path("objects") / sha[:2] / sha)


def _copy(source, target, sha):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    with target.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            target.unlink()
            raise ValueError(f"Archive object failed verification: {sha}")


def _optional(base, filename):
    path = base / filename
    if not path.exists() and not path.is_symlink():
        return None
    return _file(base, filename).read_bytes()


def _pending(base):
    # The latest attempt can change before a new run reaches the sealed index.
    return {
        path.name: _file(base, path.relative_to(base)).read_bytes()
        for path in (base / "pending").glob("*.json")
    }


def _portable(archive, dest, index, retired, reviews):
    base = archive.base
    out = dest / base.name
    (out / "runs").mkdir(parents=True)
    (out / "executions").mkdir()
    selected = {}
    for rid, entry in index["runs"].items():
        if entry["component"] != "image_forensics" or rid in retired:
            continue
        filename = Path("runs") / (identifier(rid) + ".json")
        _file(base, filename)
        run = archive.run(rid)
        if (
            run["id"] != rid
            or run["component"] != "image_forensics"
            or run["sealed_digest"] != entry["sealed_digest"]
        ):
            raise ValueError(f"Index mismatch: {rid}")
        for record in run["artifacts"].values():
            sha = record["sha256"]
            source = _object(base, sha)
            _copy(source, out / source.relative_to(base), sha)
        (out / filename).write_text(json.dumps(run))
        execution = Path("executions") / (identifier(run["execution_id"]) + ".json")
        if (base / execution).exists():
            shutil.copyfile(_file(base, execution), out / execution)
        selected[rid] = entry
    if not selected:
        raise ValueError("No sealed image runs available")
    (out / "index.json").write_text(json.dumps({"runs": selected}))
    (out / "retired_runs.json").write_text(json.dumps(retired))
    with (out / "reviews.jsonl").open("w") as events:
        for line in reviews.decode().splitlines():
            if json.loads(line)["run_id"] in selected:
                events.write(line + "\n")
    # A disconnected copy is for review only. Never carry publication grants.
    (out / "publication.json").write_text(json.dumps({"items": []}))


def _text(value):
    return escape(str(value or ""))


def _coverage(base, run):
    """Only describe the status sealed with this attempt, never the live paper."""
    for artifact in run["artifacts"].values():
        if artifact.get("original_path") != "panels/image_track_status.json":
            continue
        try:
            sha = artifact["sha256"]
            raw = _object(base, sha).read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                return "Coverage record failed verification"
            st = json.loads(raw)
            if not isinstance(st, dict) or not st.get("ran"):
                return "Detection not confirmed"
            gaps = []
            if st.get("supplements_not_compared"):
                gaps.append("supplements not compared")
            if st.get("truncated_by_budget"):
                gaps.append("budget exhausted")
            for tier in st.get("tiers_not_run") or []:
                name = tier.get("tier") if isinstance(tier, dict) else tier
                gaps.append(f"{str(name).replace('_', ' ')} not run")
            return " · ".join(gaps)
        except (OSError, ValueError, TypeError):
            return "Coverage record unavailable"
    return "No archived coverage record"


def _report(archive, dest, retired):
    feed = archive.feed()
    if not feed["coverage"]["runs"]:
        raise ValueError("No image attempts in this project")
    get_run = lru_cache(maxsize=4)(archive.run)

    gaps_for = lru_cache(maxsize=1024)(lambda rid: _coverage(archive.base, get_run(rid)))

    def write_media(page, ref, *, video=False, missing=""):
        """Return True only when the report actually displays verified media."""
        if not ref:
            page.write(missing)
            return False
        prefix, rid, aid = ref.split("/")
        if prefix != "__runs" or rid in retired:
            raise ValueError("Invalid or retired media reference")
        _file(archive.base, Path("runs") / (identifier(rid) + ".json"))
        record = get_run(rid)["artifacts"][identifier(aid)]
        sha = record["sha256"]
        ext = Path(record["name"]).suffix.lower()
        if ext not in ((".mp4",) if video else (".png", ".jpg", ".jpeg", ".webp")):
            page.write(missing)
            return False
        name = f"media/{sha}{ext}"
        try:
            _copy(_object(archive.base, sha), dest / name, sha)
        except ValueError:
            page.write('<p class="gap">Media unavailable or failed verification</p>')
            return False
        if video:
            page.write(f'<video controls preload="none" src="{name}"></video>')
        else:
            page.write(
                f'<a href="{name}"><img loading="lazy" src="{name}" alt="Archived evidence"></a>'
            )
        return True

    with (dest / "index.html").open("w", encoding="utf-8") as page:
        page.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; media-src 'self'; style-src 'unsafe-inline'">
<title>Image review</title><style>
body{max-width:960px;margin:2rem auto;padding:0 1rem;background:#f4f6f8;color:#193449;
font:1rem/1.55 system-ui;overflow-wrap:anywhere}
article,aside{background:white;padding:1.4rem;margin:1rem 0;border-radius:.6rem}
h1,h2{line-height:1.2;margin:.45rem 0}h1{font-size:2.25rem}
aside{background:#193449;color:white;padding:.9rem 1.4rem}
details{padding:.6rem 1rem;background:#fff;border-radius:.6rem}
details p{font-size:.9rem}summary{font-weight:600} small{color:#465e6d}.gap{color:#923b00}
img,video{max-width:100%;height:auto;border-radius:.3rem}summary{cursor:pointer}article{border-left:4px solid #107469}
</style><body><h1>Image review</h1>
<p>Latest recorded attempts. Matches require human review. Missing evidence or zero
candidates cannot establish that a paper is free of duplication.</p>""")
        states = feed["coverage"]["states"]
        page.write(
            "<aside>Run status · "
            + " · ".join(f"{n} {_text(k)}" for k, n in sorted(states.items()) if n)
        )
        count = len(feed["items"])
        page.write(f" · {count} {'item' if count == 1 else 'items'}</aside>")
        if feed["notes"]:
            page.write(
                f"<details open><summary>Coverage and run notes ({len(feed['notes'])})</summary>"
            )
            for note in feed["notes"]:
                page.write(f"<p>{_text(note)}</p>")
            page.write("</details>")
        if feed["empty_reason"]:
            page.write(f"<p>{_text(feed['empty_reason'])}</p>")
        for item in feed["items"]:
            head = item.get("paper") or {}
            title = head.get("title") or head.get("doi") or head.get("dir") or "Cross-paper match"
            kind = "Context" if item.get("cleared") else "Candidate"
            screen = item.get("screening") or {}
            opinion = screen.get("decision") or screen.get("status") or "not recorded"
            decision = (item.get("decision") or {}).get("decision") or "not recorded"
            page.write(
                f"<article><small>{kind} · {_text(item.get('detector_kind')).replace('_', ' ')}</small>"
                f"<h2>{_text(title)}</h2><p>{_text(item.get('sentence'))}</p>"
                f"<p>Saved AI response: {_text(opinion)} · Review: {_text(decision)}</p>"
                f"<small>Run {_text(item['run_id'])} · {_text(item['run_status'])} · "
                f"{_text(item['id'])}</small>"
            )
            gaps = gaps_for(item["run_id"])
            if item.get("coverage_status") == "incomplete":
                gaps = "Incomplete coverage. " + gaps
            if gaps:
                page.write(f'<p class="gap">{_text(gaps)}</p>')
            panels = item.get("panels") or []
            exhibit = write_media(
                page,
                item.get("exhibit"),
                missing="" if panels else '<p class="gap">Exhibit unavailable</p>',
            )
            write_media(page, item.get("video"), video=True)
            for panel in panels:
                label = " · ".join(
                    _text(panel.get(k))
                    for k in ("paper_dir", "figure_label", "uid")
                    if panel.get(k)
                )
                page.write(f"<p>{label}</p>")
                if not exhibit:
                    write_media(
                        page, panel.get("image"), missing='<p class="gap">Panel unavailable</p>'
                    )
            page.write("</article>")
        page.write("</body></html>")


def export_review(root: Path, destination: Path, *, portable=False):
    """Publish a new directory only after verifying the source snapshot."""
    archive = Archive(root)
    base = archive.base
    destination = destination.absolute()
    if (
        destination.exists()
        or destination.is_symlink()
        or destination.resolve().is_relative_to(base)
    ):
        raise ValueError("Choose a new output directory outside .analysis_runs")
    index = _file(base, "index.json").read_bytes()
    pending = _pending(base)
    if portable and pending:
        raise ValueError("Finish pending runs before portable export")
    snapshots = {n: _optional(base, n) for n in ("retired_runs.json", "reviews.jsonl")}
    if snapshots["retired_runs.json"] == b"":
        raise ValueError("Empty retirement ledger")
    retired = json.loads(snapshots["retired_runs.json"] or b"{}")
    data = json.loads(index)
    if not isinstance(retired, dict):
        raise ValueError("Invalid retirement ledger")
    for rid, entry in data["runs"].items():
        if entry["component"] == "image_forensics" and rid not in retired:
            _file(base, Path("runs") / (identifier(rid) + ".json"))
            if entry["id"] != rid:
                raise ValueError("Invalid run index")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir()
        if portable:
            _portable(archive, stage, data, retired, snapshots["reviews.jsonl"] or b"")
        else:
            if set(retired).intersection(data["runs"]):
                raise ValueError("Index still references retired runs")
            _report(archive, stage, retired)
        if (
            _pending(base) != pending
            or _file(base, "index.json").read_bytes() != index
            or any(_optional(base, n) != raw for n, raw in snapshots.items())
        ):
            raise ValueError("Archive changed during export. Retry with a stable project.")
        stage.rename(destination)

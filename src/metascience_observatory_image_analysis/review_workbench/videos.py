"""Persistent local video jobs. Shared scientific records and archives stay immutable."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from metascience_observatory_image_analysis.image_forensics import on_demand_video, review_media

from .common import encode

LEASE_SECONDS = 30
JOB_TIMEOUT_SECONDS = 600


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def snapshot(item):
    return {
        "id": item["id"],
        "run_id": item["run_id"],
        "detector_kind": item.get("detector_kind"),
        "measurements": item.get("measurements") or {},
        "paper": {
            k: item.get("paper", {}).get(k)
            for k in (
                "dir",
                "title",
                "doi",
                "journal",
                "journal_normalized",
                "year",
                "authors",
                "authors_list",
                "volume",
                "issue",
                "pages",
            )
        },
        "panels": [
            {
                k: p.get(k)
                for k in ("uid", "image", "paper_dir", "placements", "figure_label", "subfigure", "crop_box", "document", "parent_image")
            }
            for p in item.get("panels", [])
        ],
    }


class VideoAvailability:
    """Read-only scoped availability, shared by queue and detail consumers."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.root = catalog.path.parent / "generated-media" / "videos"
        from metascience_observatory_image_analysis.image_forensics import video_context, display_pixels
        animator = Path(review_media.__file__).parents[1] / "animate_panel_match.py"
        self.renderer = digest(
            [
                on_demand_video.file_sha(p)
                for p in (Path(on_demand_video.__file__), Path(review_media.__file__), animator, Path(video_context.__file__), Path(display_pixels.__file__))
            ]
        )

    def scope(self, project, item):
        return encode([self.catalog.state("db_identity"), project, item["run_id"], item["id"]])

    def rows(self, query, args=()):
        with self.catalog.lock:
            cursor = self.catalog.db.execute(query, args)
            columns = [c[0] for c in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def _file(self, row, thumbnail=False):
        sha = row.get("thumbnail_sha" if thumbnail else "video_sha") or ""
        extension = "png" if thumbnail else "mp4"
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Generated video has no valid content hash")
        path = self.root / "objects" / f"{sha}.{extension}"
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Generated video is outside local storage")
        if self.catalog.file_for(sha) != str(path):
            self.catalog.register_file(path, sha, self.root)
        return path

    def view(self, project, item, *, rows=None):
        allowed, reason = on_demand_video.supported(item)
        scope = self.scope(project, item)
        signature = digest(snapshot(item))
        if rows is None:
            rows = self.rows(
                "select * from local_video_jobs where scope=? and signature=? order by updated desc",
                (scope, signature),
            )
        else:
            rows = [row for row in rows if row["scope"] == scope and row["signature"] == signature]
        # Earlier complete-inventory videos were encoded from analysis luminance.
        # Keep ordinary previous videos on failure, but never reuse those renders.
        if str(item.get("run_id", "")).startswith("complete_cross_"):
            rows = [r for r in rows if json.loads(r.get("payload") or "{}").get("source_color_version") == 1]
        current = next((r for r in rows if r["renderer"] == self.renderer), None)
        video = None
        thumbnail = None
        invalid = None
        for row in rows:
            if row["status"] != "ready":
                continue
            try:
                self._file(row)
                video = f"__videos/{row['id']}/{row['video_sha']}.mp4"
                if row.get("thumbnail_sha"):
                    try:
                        self._file(row, thumbnail=True)
                        thumbnail = f"__videos/{row['id']}/{row['thumbnail_sha']}.png"
                    except (ValueError, OSError) as exc:
                        if row is current:
                            invalid = "Title-card thumbnail: " + str(exc)
                break
            except (ValueError, OSError) as exc:
                if row is current:
                    invalid = str(exc)
        status = current["status"] if current else "idle"
        error = (current or {}).get("error")
        if status == "running" and (current.get("lease") or 0) < time.time():
            status, error = (
                "failed",
                "Video generation was interrupted. Retry to generate it again.",
            )
        if invalid:
            status, error = "failed", "Saved video is unavailable or changed: " + invalid
        result = {
            "status": status,
            "job_id": (current or {}).get("id"),
            "can_generate": allowed,
            "reason": reason,
            "error": error,
            "video": video,
            "thumbnail": thumbnail,
            "local": bool(video),
        }
        # Media can disappear without a finding revision or a job DB write.
        # Include the resolved state, not only the job's updated timestamp.
        result["revision"] = digest([result, (current or {}).get("updated")])
        return result

class Videos(VideoAvailability):
    def __init__(self, service):
        self.service = service
        super().__init__(service.catalog)
        self.owner = uuid.uuid4().hex
        self.thread = None
        self.start_lock = threading.Lock()
        self.wake = threading.Event()
        with self.catalog.lock, self.catalog.db:
            self.catalog.db.executescript("""
create table if not exists local_video_jobs(
 id text primary key, scope text not null, signature text not null,
 renderer text not null, payload text not null, status text not null,
 error text, owner text, lease real, created real not null, updated real not null,
 video_sha text);
create index if not exists local_video_scope on local_video_jobs(scope,signature,updated);
create index if not exists local_video_queue on local_video_jobs(status,created);
""")
            columns = {r[1] for r in self.catalog.db.execute("pragma table_info(local_video_jobs)")}
            if "thumbnail_sha" not in columns:
                self.catalog.db.execute("alter table local_video_jobs add column thumbnail_sha text")

    def submit(self, project, item):
        allowed, reason = on_demand_video.supported(item)
        if not allowed:
            raise ValueError(reason)
        frozen = snapshot(item)
        sources = []
        for panel in frozen["panels"]:
            resolved = self.service.artifact(
                {"project": project, "dir": panel["paper_dir"], "f": panel["image"]}
            )
            path = Path(resolved["path"])
            sha = on_demand_video.file_sha(path)
            if resolved.get("sha256") and sha != resolved["sha256"]:
                raise ValueError("Panel content does not match its archived hash")
            sources.append({"path": str(path), "sha256": sha})
        scope = self.scope(project, item)
        signature = digest(frozen)
        job_id = digest([scope, signature, self.renderer, [s["sha256"] for s in sources]])
        payload = {"item": frozen, "sources": sources, "source_color_version": 1}
        existing = self.rows("select * from local_video_jobs where id=?", (job_id,))
        reusable = False
        if existing and existing[0]["status"] == "ready":
            try:
                self._file(existing[0])
                if existing[0].get("thumbnail_sha"):
                    self._file(existing[0], thumbnail=True)
                reusable = True
            except (OSError, ValueError):
                pass
        now = time.time()
        with self.catalog.lock, self.catalog.db:
            self.catalog.db.execute(
                """insert into local_video_jobs
                (id,scope,signature,renderer,payload,status,created,updated)
                values(?,?,?,?,?,'queued',?,?) on conflict(id) do nothing""",
                (job_id, scope, signature, self.renderer, encode(payload), now, now),
            )
            if not reusable:
                self.catalog.db.execute(
                    """update local_video_jobs set status='queued',error=null,
                    owner=null,lease=null,payload=?,updated=? where id=? and
                    (status in ('failed','ready') or (status='running' and lease<?))""",
                    (encode(payload), now, job_id, now),
                )
        self.start()
        self.wake.set()
        return self.view(project, item)

    def start(self):
        with self.start_lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, daemon=True, name="video-render")
                self.thread.start()

    def claim(self):
        now = time.time()
        # A read first: the worker polls every 2 s in BOTH services, and took a
        # `begin immediate` write lock each time with nothing to do.
        if not self.catalog.reader.execute(
                "select 1 from local_video_jobs where status='queued' or (status='running' and lease<?) limit 1",
                (now,)).fetchone():
            return None
        with self.catalog.lock:
            db = self.catalog.db
            db.execute("begin immediate")
            try:
                db.execute(
                    "update local_video_jobs set status='failed',error=?,owner=null "
                    "where status='running' and lease<?",
                    ("Video generation was interrupted. Retry to generate it again.", now),
                )
                candidates = db.execute(
                    "select id,scope from local_video_jobs where status='queued' order by created"
                ).fetchall()
                identity = self.catalog.state("db_identity")
                selected = next(
                    (rid for rid, scope in candidates if json.loads(scope)[0] == identity), None
                )
                if selected:
                    db.execute(
                        "update local_video_jobs set status='running',owner=?,lease=?,"
                        "updated=?,error=null where id=?",
                        (self.owner, now + LEASE_SECONDS, now, selected),
                    )
                db.commit()
            except BaseException:
                db.rollback()
                raise
        return (
            self.rows("select * from local_video_jobs where id=?", (selected,))[0]
            if selected
            else None
        )

    def heartbeat(self, job_id):
        with self.catalog.lock, self.catalog.db:
            return (
                self.catalog.db.execute(
                    "update local_video_jobs set lease=? "
                    "where id=? and owner=? and status='running'",
                    (time.time() + LEASE_SECONDS, job_id, self.owner),
                ).rowcount
                == 1
            )

    def finish(self, row, status, *, error=None, sha=None, thumbnail_sha=None):
        with self.catalog.lock, self.catalog.db:
            self.catalog.db.execute(
                """update local_video_jobs set status=?,error=?,video_sha=coalesce(?,video_sha),
                thumbnail_sha=coalesce(?,thumbnail_sha),
                lease=null,owner=null,updated=? where id=? and owner=? and status='running' """,
                (status, error, sha, thumbnail_sha, time.time(), row["id"], self.owner),
            )

    @staticmethod
    def kill(proc):
        if proc.poll() is None:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.wait(timeout=5)

    def execute(self, row):
        proc = None
        try:
            identity, project, run, item_id = json.loads(row["scope"])
            if identity != self.catalog.state("db_identity"):
                raise ValueError("Selected database changed")
            current = self.service.handle("item", {"project": project, "run": run, "item": item_id})
            if digest(snapshot(current)) != row["signature"]:
                raise ValueError("Finding evidence changed before generation; retry")
            payload = json.loads(row["payload"])
            from metascience_observatory_image_analysis.image_forensics import video_context
            payload["context"] = video_context.prepare(self.service, project, current)
            self.root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="render-", dir=self.root) as tmp:
                attempt = Path(tmp)
                for i, source in enumerate(payload["sources"]):
                    target = attempt / f"panel-{i}.png"
                    shutil.copyfile(source["path"], target)
                    if on_demand_video.file_sha(target) != source["sha256"]:
                        raise ValueError("Saved panel changed before rendering")
                    source["path"] = str(target)
                request = attempt / "request.json"
                request.write_text(encode(payload))
                output = attempt / "video.mp4"
                with (attempt / "render.log").open("w+") as log:
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "metascience_observatory_image_analysis.image_forensics.on_demand_video",
                            str(request),
                            str(output),
                        ],
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                        env={**os.environ, "METASCIENCE_VIDEO_PARENT_PID": str(os.getpid())},
                    )
                    deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
                    beat = 0.0
                    while proc.poll() is None:
                        if self.service.stop.wait(0.25):
                            raise RuntimeError(
                                "Video generation was interrupted. Retry to generate it again."
                            )
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "Video generation exceeded ten minutes; "
                                "retry or inspect source images."
                            )
                        if time.monotonic() >= beat:
                            if not self.heartbeat(row["id"]):
                                raise RuntimeError("Video job ownership changed")
                            beat = time.monotonic() + 5
                    if proc.returncode:
                        log.seek(0)
                        raise RuntimeError("Video renderer failed: " + log.read()[-1500:])
                # The renderer already validates size, frame count and endpoints.
                sha = on_demand_video.file_sha(output)
                if identity != self.catalog.state("db_identity"):
                    raise ValueError("Selected database changed")
                current = self.service.handle(
                    "item", {"project": project, "run": run, "item": item_id}
                )
                if digest(snapshot(current)) != row["signature"] or not self.heartbeat(row["id"]):
                    raise ValueError("Finding or job ownership changed during generation")
                destination = self.root / "objects" / f"{sha}.mp4"
                destination.parent.mkdir(exist_ok=True)
                output.replace(destination)
                self.catalog.register_file(destination, sha, self.root)
                thumbnail = output.with_suffix(".png")
                thumbnail_sha = on_demand_video.file_sha(thumbnail)
                thumbnail_destination = self.root / "objects" / f"{thumbnail_sha}.png"
                thumbnail.replace(thumbnail_destination)
                self.catalog.register_file(thumbnail_destination, thumbnail_sha, self.root)
                self.finish(row, "ready", sha=sha, thumbnail_sha=thumbnail_sha)
        except Exception as exc:
            self.finish(row, "failed", error=str(exc))
        finally:
            if proc is not None:
                self.kill(proc)

    def run(self):
        while not self.service.stop.is_set():
            try:
                row = self.claim()
                if row:
                    self.execute(row)
                    continue
            except Exception as exc:
                print(f"video worker: {exc}", file=sys.stderr)
            self.wake.wait(2)
            self.wake.clear()

    def close(self):
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=10)

    def artifact(self, project, directory, ref):
        parts = ref.split("/")
        if len(parts) != 3 or parts[0] != "__videos":
            raise ValueError("Invalid local video reference")
        rows = self.rows(
            "select * from local_video_jobs where id=? and status='ready'", (parts[1],)
        )
        if not rows:
            raise FileNotFoundError("Generated video is unavailable")
        row = rows[0]
        identity, owner_project, run, item_id = json.loads(row["scope"])
        if identity != self.catalog.state("db_identity") or project != owner_project:
            raise ValueError("Generated video belongs to another database or project")
        current = self.service.handle("item", {"project": project, "run": run, "item": item_id})
        if current["paper"]["dir"] != directory or digest(snapshot(current)) != row["signature"]:
            raise ValueError("Generated video does not belong to this finding evidence")
        thumbnail = parts[2].endswith(".png")
        sha = row.get("thumbnail_sha" if thumbnail else "video_sha")
        extension = "png" if thumbnail else "mp4"
        if parts[2] != f"{sha}.{extension}":
            raise ValueError("Generated video hash does not match its reference")
        path = self._file(row, thumbnail=thumbnail)
        return {
            "path": str(path),
            "record": {"name": f"{current['source_id']}-thumbnail.png" if thumbnail else f"{current['source_id']}-video.mp4"},
            "availability": "verified",
            "sha256": sha,
        }

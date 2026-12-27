"""A local mirror of NCBI's PMC Open Access bucket, `s3://pmc-oa-opendata/`.

One mirror serves every detector on this machine: the image track reads its
figure JPGs and JATS XML, and rngdetect reads its spreadsheets and the PDFs it
selects. Agreed with the rngdetect session on 2026-11-07. The layout is
documented for other tools in the README this module writes at the mirror root.

Layout under the configured mirror root:

    PMC12/PMC1234/PMC12345678.1/<object names exactly as in the bucket>
    PMC12/PMC1234/PMC12345678.1/PMC12345678.1.metadata.json
    PMC12/PMC1234/_manifest.tsv           key, size, md5, fetched_at, phase
    _inventory/<date>/articles.tsv        article id, metadata ETag
    _runs/<run id>/summary.json, failures.tsv

The two shard levels are the first two and the first four digits of the
PMCID. No directory holds more than about 11k entries.

Phases run in order, each over the whole selection before the next starts:
`metadata`, `figures` (jpg/jpeg/png/gif/webp), `xml`, `sheets`
(xlsx/xls/csv/tsv up to a size cap), `pdfs`, and `tiffs` (opt-in).

Guarantees:
- **Atomic writes.** A file appears at its final path only after it was
  fully written and its md5 matched the one the bucket publishes. A file
  that exists is therefore complete, and a restart checks the filesystem,
  not the network.
- **Named failures.** Every failure is counted and listed by reason
  (`http_404`, `md5_mismatch`, `timeout`, ...). Expected minus fetched minus
  present is never reported as "absent".
- **Space floor.** Before each file, free space is checked. Every phase stops
  below `floor`. `pdfs` and `tiffs` stop below `floor + reserve`, where the
  reserve is held back for image-analysis derived data. A stop is the named
  state `stopped:space_floor`, never an error and never `complete`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import random
import re
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional
from urllib.parse import urlparse, parse_qs

BUCKET = "pmc-oa-opendata"
BUCKET_URL = f"https://{BUCKET}.s3.amazonaws.com"
INVENTORY_HIVE = "inventory-reports/pmc-oa-opendata/metadata/hive/"

PHASES = ("metadata", "figures", "xml", "sheets", "pdfs", "tiffs")
DEFAULT_PHASES = ("metadata", "figures", "xml", "sheets", "pdfs")
# WebP is the ONLY rendition for some publishers (Wiley, Springer, MDPI): 2.1%
# of articles in the 2026-11-07 10k pilot, 1,249 figures, no JPG beside them.
FIGURE_EXT = frozenset({"jpg", "jpeg", "png", "gif", "webp"})
SHEET_EXT = frozenset({"xlsx", "xls", "csv", "tsv"})
TIFF_EXT = frozenset({"tif", "tiff"})
#: Phases that must also leave the image-analysis reserve untouched.
RESERVE_GUARDED = frozenset({"pdfs", "tiffs"})

TB = 10 ** 12
DEFAULT_FLOOR = int(2.2 * TB)
DEFAULT_RESERVE = int(3.0 * TB)
DEFAULT_SHEET_MAX = 50 * 10 ** 6
CHUNK = 1 << 20

_ARTICLE = re.compile(r"PMC(\d+)\.(\d+)")
_PMCID = re.compile(r"PMC(\d+)(?:\.(\d+))?")


# --------------------------------------------------------------------- layout

def parse_article_id(article_id: str) -> tuple[int, int]:
    """'PMC12345678.2' -> (12345678, 2). Raises ValueError otherwise."""
    m = _ARTICLE.fullmatch(article_id)
    if not m:
        raise ValueError(f"not a versioned PMC article id: {article_id!r}")
    return int(m.group(1)), int(m.group(2))


def shard_dir(root: Path, article_id: str) -> Path:
    """The second-level shard holding `article_id`'s folder."""
    parse_article_id(article_id)
    digits = article_id[3:].split(".")[0]
    return Path(root) / f"PMC{digits[:2]}" / f"PMC{digits[:4]}"


def article_dir(root: Path, article_id: str) -> Path:
    return shard_dir(root, article_id) / article_id


def metadata_path(root: Path, article_id: str) -> Path:
    return article_dir(root, article_id) / f"{article_id}.metadata.json"


def parse_s3_url(url: str) -> tuple[str, Optional[str]]:
    """'s3://pmc-oa-opendata/PMC1.1/a.jpg?md5=ab' -> ('PMC1.1/a.jpg', 'ab')."""
    parsed = urlparse(url)
    if parsed.scheme != "s3" or parsed.netloc != BUCKET:
        raise ValueError(f"not an object of {BUCKET}: {url!r}")
    md5 = parse_qs(parsed.query).get("md5", [None])[0]
    return parsed.path.lstrip("/"), (md5.lower() if md5 else None)


def object_url(key: str) -> str:
    return f"{BUCKET_URL}/{key}"


def _ext(key: str) -> str:
    name = key.rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def targets_for(phase: str, metadata: dict) -> list[tuple[str, Optional[str]]]:
    """(key, md5) of the objects `phase` fetches for one article."""
    if phase == "xml":
        urls = [metadata.get("xml_url")]
    elif phase == "pdfs":
        urls = [metadata.get("pdf_url")]
    else:
        wanted = {"figures": FIGURE_EXT, "sheets": SHEET_EXT, "tiffs": TIFF_EXT}[phase]
        urls = [u for u in metadata.get("media_urls") or [] if _ext(parse_s3_url(u)[0]) in wanted]
    return [parse_s3_url(u) for u in urls if u]


# ----------------------------------------------------------------------- http

class HttpClient:
    """Anonymous HTTPS GETs against the bucket, one `requests` session per thread."""

    def __init__(self, timeout: float = 60.0):
        import requests
        self._requests = requests
        self.timeout = timeout
        self._local = threading.local()

    def get(self, url: str):
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._requests.Session()
            session.headers["User-Agent"] = "metascience-observatory-pmc-oa-mirror/1"
            self._local.session = session
        return session.get(url, stream=True, timeout=self.timeout)


@dataclass
class Fetched:
    outcome: str            # fetched | present | failed | skipped
    size: int = 0
    md5: Optional[str] = None
    reason: Optional[str] = None


_RETRYABLE = {429, 500, 502, 503, 504}


def fetch_object(client, key: str, dest: Path, md5: Optional[str] = None, *,
                 md5_from_etag: bool = False,
                 max_bytes: Optional[int] = None, retries: int = 4,
                 sleep: Callable[[float], None] = time.sleep) -> Fetched:
    """Fetch one object to `dest` atomically, verifying `md5` when it is known.

    An existing `dest` is `present`: only verified writes ever reach that
    path. An object larger than `max_bytes` is `skipped` with reason
    `over_size_cap`, which is a choice, not a failure.

    With `md5_from_etag` and no `md5`, the response's own ETag is the expected
    md5 when it is a single-part one (32 hex digits). Metadata objects are
    rewritten in place, so a day-old inventory ETag can be stale for a file
    that is perfectly intact (35 of 10,000 in the 2026-11-07 pilot).
    """
    if len(dest.name.encode()) > NAME_MAX:
        return Fetched("failed", reason="name_too_long")
    if _exists(dest):
        return Fetched("present", dest.stat().st_size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    reason = "no_attempt"
    for attempt in range(retries + 1):
        if attempt:
            sleep(min(60.0, 2.0 ** attempt))
        tmp = _temp_path(dest)
        try:
            resp = client.get(object_url(key))
        except Exception as exc:  # network errors: timeouts, resets
            reason = "timeout" if "imeout" in type(exc).__name__ else f"error_{type(exc).__name__}"
            continue
        try:
            status = resp.status_code
            if status != 200:
                reason = f"http_{status}"
                if status in _RETRYABLE:
                    continue
                return Fetched("failed", reason=reason)
            expected = md5
            if expected is None and md5_from_etag:
                tag = (resp.headers.get("ETag") or "").strip('"').lower()
                expected = tag if re.fullmatch(r"[0-9a-f]{32}", tag) else None
            length = resp.headers.get("Content-Length")
            if max_bytes is not None and length is not None and int(length) > max_bytes:
                return Fetched("skipped", int(length), reason="over_size_cap")
            digest, size = hashlib.md5(), 0
            try:
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(CHUNK):
                        if not chunk:
                            continue
                        size += len(chunk)
                        if max_bytes is not None and size > max_bytes:
                            raise _OverCap()
                        digest.update(chunk)
                        fh.write(chunk)
            except _OverCap:
                tmp.unlink(missing_ok=True)
                return Fetched("skipped", size, reason="over_size_cap")
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                reason = "timeout" if "imeout" in type(exc).__name__ else f"error_{type(exc).__name__}"
                continue
            got = digest.hexdigest()
            if expected and got != expected:
                tmp.unlink(missing_ok=True)
                reason = "md5_mismatch"
                continue
            os.replace(tmp, dest)
            return Fetched("fetched", size, got)
        finally:
            close = getattr(resp, "close", None)
            if close:
                close()
    return Fetched("failed", reason=reason)


NAME_MAX = 255  # bytes per path component (XFS, ext4)


def _exists(path: Path) -> bool:
    """`Path.exists`, False for a name too long to exist on this filesystem."""
    return len(path.name.encode()) <= NAME_MAX and path.exists()


def _md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _temp_path(dest: Path) -> Path:
    """A short hidden sibling for an in-flight write.

    Built from a hash of the name, never the name itself: S3 names reach 246
    bytes (PMC11195640.319, 2026-11-08), and `.<name>.part-<pid>-<tid>` then
    exceeded NAME_MAX and stopped the bulk run.
    """
    tag = hashlib.sha1(dest.name.encode()).hexdigest()[:16]
    return dest.with_name(f".part-{tag}-{os.getpid()}-{threading.get_ident()}")


class _OverCap(Exception):
    pass


# ------------------------------------------------------------------ inventory

def _list_prefixes(client, prefix: str) -> list[str]:
    out, token = [], None
    while True:
        url = f"{BUCKET_URL}/?list-type=2&delimiter=/&prefix={prefix}"
        if token:
            from urllib.parse import quote
            url += f"&continuation-token={quote(token)}"
        resp = client.get(url)
        if resp.status_code != 200:
            raise RuntimeError(f"bucket listing failed: http_{resp.status_code} for {prefix}")
        text = resp.text if hasattr(resp, "text") else resp.content.decode()
        out += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", text)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not m:
            return out
        token = m.group(1)


def latest_inventory_date(client) -> str:
    dates = [p.rstrip("/").rsplit("dt=", 1)[-1] for p in _list_prefixes(client, INVENTORY_HIVE)
             if "dt=" in p]
    if not dates:
        raise RuntimeError("the bucket lists no inventory dates")
    return max(dates)


def build_inventory(client, root: Path, date: Optional[str] = None,
                    log: Callable[[str], None] = print) -> Path:
    """Download one day's inventory and write `_inventory/<date>/articles.tsv`.

    One row per article VERSION the bucket holds (`PMCx.N`, metadata ETag).
    Already-built inventories are reused.
    """
    date = date or latest_inventory_date(client)
    out_dir = Path(root) / "_inventory" / date
    articles = out_dir / "articles.tsv"
    if articles.exists():
        return articles
    out_dir.mkdir(parents=True, exist_ok=True)
    symlink_key = f"{INVENTORY_HIVE}dt={date}/symlink.txt"
    resp = client.get(object_url(symlink_key))
    if resp.status_code != 200:
        raise RuntimeError(f"inventory {date}: symlink.txt http_{resp.status_code}")
    keys = [line.strip().replace(f"s3://{BUCKET}/", "")
            for line in resp.content.decode().splitlines() if line.strip()]
    rows = 0
    tmp = articles.with_suffix(".tsv.part")
    with open(tmp, "w") as fh:
        for key in keys:
            local = out_dir / key.rsplit("/", 1)[-1]
            got = fetch_object(client, key, local)
            if got.outcome not in ("fetched", "present"):
                raise RuntimeError(f"inventory part {key}: {got.reason}")
            with gzip.open(local, "rt", newline="") as part:
                for rec in csv.reader(part):
                    if len(rec) < 4 or not rec[1].startswith("metadata/"):
                        continue
                    article = rec[1][len("metadata/"):].removesuffix(".json")
                    if _ARTICLE.fullmatch(article):
                        etag = rec[3].strip('"')     # csv already unquotes; be safe
                        fh.write(f"{article}\t{etag}\n")
                        rows += 1
    os.replace(tmp, articles)
    log(f"inventory {date}: {rows:,} article versions from {len(keys)} parts")
    return articles


def read_articles(path: Path, all_versions: bool = False) -> dict[str, tuple[str, str]]:
    """{PMCID: (article id, etag)}, the LATEST version per PMCID unless
    `all_versions`, in which case keys are article ids."""
    best: dict[str, tuple[int, str, str]] = {}
    with open(path) as fh:
        for line in fh:
            article, etag = line.rstrip("\n").split("\t")
            number, version = parse_article_id(article)
            key = article if all_versions else f"PMC{number}"
            if key not in best or version > best[key][0]:
                best[key] = (version, article, etag)
    return {k: (v[1], v[2]) for k, v in best.items()}


def select(articles: dict[str, tuple[str, str]], *, pmcids: Optional[Iterable[str]] = None,
           sample: Optional[int] = None, seed: int = 0) -> tuple[list[tuple[str, str]], list[str]]:
    """The (article id, etag) list to mirror, and the requested ids the bucket lacks."""
    missing: list[str] = []
    if pmcids is not None:
        chosen = []
        by_article = {a: (a, e) for a, e in articles.values()}
        for raw in pmcids:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            m = _PMCID.fullmatch(raw)
            if not m:
                missing.append(raw)
                continue
            hit = by_article.get(raw) if m.group(2) else articles.get(f"PMC{int(m.group(1))}")
            (chosen.append(hit) if hit else missing.append(raw))
    else:
        chosen = sorted(articles.values())
    if sample is not None and sample < len(chosen):
        chosen = random.Random(seed).sample(chosen, sample)
    return sorted(set(chosen)), missing


# ------------------------------------------------------------------------ run

class _SpaceFloor(Exception):
    pass


@dataclass
class PhaseStats:
    phase: str
    articles: int = 0
    files_expected: int = 0
    fetched: int = 0
    present: int = 0
    bytes_fetched: int = 0
    failed: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    metadata_fetched: int = 0
    #: Metadata whose bytes differ from the inventory's ETag: rewritten by
    #: NCBI after the inventory was taken. Verified against the live ETag.
    metadata_changed_since_inventory: int = 0
    metadata_refreshed: int = 0
    state: str = "not_run"
    seconds: float = 0.0

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["failed"], d["skipped"] = dict(self.failed), dict(self.skipped)
        d["n_failed"], d["n_skipped"] = sum(self.failed.values()), sum(self.skipped.values())
        return d


class Mirror:
    def __init__(self, root: Path, client, *, workers: int = 32, floor: int = DEFAULT_FLOOR,
                 reserve: int = DEFAULT_RESERVE, sheet_max: int = DEFAULT_SHEET_MAX,
                 statvfs: Callable = os.statvfs, sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = print):
        self.root, self.client = Path(root), client
        self.workers, self.floor, self.reserve, self.sheet_max = workers, floor, reserve, sheet_max
        self._statvfs, self._sleep, self.log = statvfs, sleep, log
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        self.run_dir = self.root / "_runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._shard_locks: dict[Path, threading.Lock] = {}
        self._stop = threading.Event()
        self._failures = open(self.run_dir / "failures.tsv", "a")

    # -- bookkeeping
    def free_bytes(self) -> int:
        st = self._statvfs(self.root)
        return st.f_bavail * st.f_frsize

    def floor_for(self, phase: str) -> int:
        return self.floor + (self.reserve if phase in RESERVE_GUARDED else 0)

    def _record(self, article_id: str, phase: str, key: str, got: Fetched) -> None:
        shard = shard_dir(self.root, article_id)
        with self._lock:
            lock = self._shard_locks.setdefault(shard, threading.Lock())
        if got.outcome == "fetched":
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with lock, open(shard / "_manifest.tsv", "a") as fh:
                fh.write(f"{key}\t{got.size}\t{got.md5}\t{stamp}\t{phase}\n")
        elif got.outcome in ("failed", "skipped"):
            with self._lock:
                self._failures.write(f"{phase}\t{key}\t{got.outcome}\t{got.reason}\n")

    def _count(self, stats: PhaseStats, got: Fetched) -> None:
        with self._lock:
            if got.outcome == "fetched":
                stats.fetched += 1
                stats.bytes_fetched += got.size
            elif got.outcome == "present":
                stats.present += 1
            elif got.outcome == "skipped":
                stats.skipped[got.reason] += 1
            else:
                stats.failed[got.reason] += 1

    # -- per article
    def _metadata(self, article_id: str, etag: str, stats: PhaseStats,
                  count: bool) -> Optional[dict]:
        path = metadata_path(self.root, article_id)
        listed = etag.lower() if etag and "-" not in etag else None
        if listed and _exists(path) and _md5_file(path) != listed:
            # NCBI rewrote the article since our copy: every md5 in the old
            # JSON may be stale (194,015 XML md5 mismatches, 2026-11-14..17).
            path.unlink(missing_ok=True)
            with self._lock:
                stats.metadata_refreshed += 1
        got = fetch_object(self.client, f"metadata/{article_id}.json", path, md5_from_etag=True,
                           sleep=self._sleep)
        if got.outcome == "fetched" and listed and got.md5 != listed:
            with self._lock:
                stats.metadata_changed_since_inventory += 1
        self._record(article_id, "metadata", f"metadata/{article_id}.json", got)
        if count:
            with self._lock:
                stats.files_expected += 1
            self._count(stats, got)
        elif got.outcome == "fetched":
            with self._lock:
                stats.metadata_fetched += 1
        if got.outcome not in ("fetched", "present"):
            if not count:
                with self._lock:
                    stats.failed[f"metadata_{got.reason}"] += 1
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            with self._lock:
                stats.failed["metadata_unreadable"] += 1
            return None

    def _article(self, phase: str, article_id: str, etag: str, stats: PhaseStats) -> None:
        if self._stop.is_set():
            return
        with self._lock:
            stats.articles += 1
        if phase == "metadata":
            if self.free_bytes() < self.floor_for(phase):
                raise _SpaceFloor()
            self._metadata(article_id, etag, stats, count=True)
            return
        meta = self._metadata(article_id, etag, stats, count=False)
        if meta is None:
            return
        for key, md5 in targets_for(phase, meta):
            if self._stop.is_set():
                return
            with self._lock:
                stats.files_expected += 1
            dest = shard_dir(self.root, article_id) / key
            if not _exists(dest) and self.free_bytes() < self.floor_for(phase):
                raise _SpaceFloor()
            got = fetch_object(self.client, key, dest, md5, sleep=self._sleep,
                               max_bytes=self.sheet_max if phase == "sheets" else None)
            self._record(article_id, phase, key, got)
            self._count(stats, got)

    # -- phase
    def run_phase(self, phase: str, articles: list[tuple[str, str]]) -> PhaseStats:
        stats = PhaseStats(phase)
        start = time.monotonic()
        if self.free_bytes() < self.floor_for(phase):
            stats.state = "stopped:space_floor"
            self.log(f"{phase}: not started, free space is below "
                     f"{self.floor_for(phase) / TB:.1f} TB")
            return stats
        done, interrupted, floor_hit = 0, False, False
        pending: set = set()

        try:
            with ThreadPoolExecutor(self.workers) as pool:
                it = iter(articles)
                while True:
                    while len(pending) < self.workers * 4 and not self._stop.is_set():
                        nxt = next(it, None)
                        if nxt is None:
                            break
                        pending.add(pool.submit(self._article, phase, nxt[0], nxt[1], stats))
                    if not pending:
                        break
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        try:
                            fut.result()
                        except _SpaceFloor:
                            floor_hit = True
                            self._stop.set()
                        done += 1
                    if done and done % 10000 < len(finished):
                        self.log(f"{phase}: {done:,}/{len(articles):,} articles, "
                                 f"{stats.fetched:,} fetched, {stats.present:,} present, "
                                 f"{sum(stats.failed.values()):,} failed, "
                                 f"{self.free_bytes() / TB:.2f} TB free")
        except KeyboardInterrupt:
            interrupted = True
            self._stop.set()
        stats.seconds = round(time.monotonic() - start, 1)
        if floor_hit:
            stats.state = "stopped:space_floor"
        elif interrupted:
            stats.state = "stopped:interrupted"
        elif stats.failed:
            stats.state = "incomplete"
        else:
            stats.state = "complete"
        return stats

    def close(self) -> None:
        self._failures.close()


def write_readme(root: Path) -> None:
    text = README.replace("{root}", str(root))
    path = Path(root) / "README.md"
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".md.part")
        tmp.write_text(text)
        os.replace(tmp, path)


def run_mirror(root: Path, phases: Iterable[str] = DEFAULT_PHASES, *, client=None,
               pmcids: Optional[Iterable[str]] = None, sample: Optional[int] = None,
               seed: int = 0, all_versions: bool = False, inventory_date: Optional[str] = None,
               refresh_inventory: bool = False,
               workers: int = 32, floor: int = DEFAULT_FLOOR, reserve: int = DEFAULT_RESERVE,
               sheet_max: int = DEFAULT_SHEET_MAX, statvfs: Callable = os.statvfs,
               sleep: Callable[[float], None] = time.sleep,
               log: Callable[[str], None] = print) -> dict:
    """Mirror the selected articles phase by phase. Returns the run summary,
    also written to `_runs/<run id>/summary.json`."""
    phases = list(phases)
    unknown = [p for p in phases if p not in PHASES]
    if unknown:
        raise ValueError(f"unknown phases {unknown}; choose from {PHASES}")
    phases = [p for p in PHASES if p in phases]          # always in canonical order
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_readme(root)
    client = client or HttpClient()
    built = sorted((root / "_inventory").glob("*/articles.tsv"))
    if inventory_date is None and built and not refresh_inventory:
        inventory = built[-1]          # a restart selects the same articles as the first run
        log(f"inventory {inventory.parent.name} (local; --refresh-inventory for a newer one)")
    else:
        inventory = build_inventory(client, root, inventory_date, log=log)
    articles, missing = select(read_articles(inventory, all_versions), pmcids=pmcids,
                               sample=sample, seed=seed)
    log(f"selected {len(articles):,} articles"
        + (f"; {len(missing):,} requested ids are not in the bucket" if missing else ""))
    mirror = Mirror(root, client, workers=workers, floor=floor, reserve=reserve,
                    sheet_max=sheet_max, statvfs=statvfs, sleep=sleep, log=log)
    if missing:
        (mirror.run_dir / "not_in_bucket.txt").write_text("\n".join(missing) + "\n")
    (mirror.run_dir / "selection.tsv").write_text("".join(f"{a}\t{e}\n" for a, e in articles))
    results: list[PhaseStats] = []
    stopped: Optional[str] = None
    try:
        for phase in phases:
            if stopped:
                stats = PhaseStats(phase, state=f"not_run:{stopped}")
            else:
                log(f"{phase}: starting over {len(articles):,} articles")
                stats = mirror.run_phase(phase, articles)
                if stats.state.startswith("stopped:"):
                    stopped = stats.state.split(":", 1)[1]
            results.append(stats)
            log(f"{phase}: {stats.state}; {stats.fetched:,} fetched "
                f"({stats.bytes_fetched / 1e9:.2f} GB), {stats.present:,} present, "
                f"{sum(stats.failed.values()):,} failed, {sum(stats.skipped.values()):,} skipped "
                f"of {stats.files_expected:,} expected files")
    finally:
        mirror.close()
    summary = {
        "schema": "pmc_oa_mirror.run/1",
        "run_id": mirror.run_id,
        "root": str(root),
        "inventory": inventory.parent.name,
        "phases_requested": phases,
        "selection": {"articles": len(articles), "pmcids_file": pmcids is not None,
                      "sample": sample, "seed": seed, "all_versions": all_versions,
                      "not_in_bucket": len(missing)},
        "floor_bytes": floor, "reserve_bytes": reserve, "sheet_max_bytes": sheet_max,
        "free_bytes_at_end": mirror.free_bytes(),
        "phases": [s.as_dict() for s in results],
    }
    tmp = mirror.run_dir / "summary.json.part"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp, mirror.run_dir / "summary.json")
    return summary


README = """# PMC Open Access mirror

A local copy of NCBI's public bucket `s3://pmc-oa-opendata/`, written by
`metascience-observatory-image-analysis pmc-oa-mirror`
(`image_forensics/pmc_oa_mirror.py`). It is shared by every detector on this
machine. Read from it; do not write into it by hand.

## Layout

    {root}/PMC12/PMC1234/PMC12345678.1/<object names exactly as in the bucket>
    {root}/PMC12/PMC1234/PMC12345678.1/PMC12345678.1.metadata.json
    {root}/PMC12/PMC1234/_manifest.tsv
    {root}/_inventory/<date>/articles.tsv
    {root}/_runs/<run id>/summary.json, failures.tsv, selection.tsv

- The shard levels are the first two and the first four digits of the PMCID.
  So `PMC12345678.1` lives under `PMC12/PMC1234/`, and `PMC100320.1` under
  `PMC10/PMC1003/`.
- `.N` is the article version in the bucket. By default only the latest version
  of each PMCID is mirrored.
- `<id>.metadata.json` is the bucket's `metadata/<id>.json`: licence, PMID, DOI,
  retraction flag, and the md5 of every object.

## Guarantees

- A file at its final path is complete and md5-verified. Writes go to a hidden
  `.part-*` file and are renamed only after the md5 matched. Ignore
  `.part` files.
- `_manifest.tsv` (key, size, md5, fetched_at, phase) lists every object
  fetched into that shard.
- A file that is absent was not fetched, which is not the same as "the article
  has none". Read the article's metadata JSON for what exists, and the run's
  `failures.tsv` for why something is missing (`http_404`, `md5_mismatch`,
  `timeout`, `over_size_cap`, ...).

## Phases and stop states

Phases, in order: `metadata`, `figures` (jpg/jpeg/png/gif/webp), `xml`, `sheets`
(xlsx/xls/csv/tsv up to 50 MB by default), `pdfs`, and `tiffs` (opt-in).
`pdfs` is usually run for a chosen PMCID list, not the whole corpus.

Each phase ends in one of these states, recorded in `summary.json`:

- `complete`: every expected file was fetched or already present.
- `incomplete`: some files failed; they are listed by reason.
- `stopped:space_floor`: free space fell below the floor. That is 2.2 TB for
  every phase, and 2.2 TB plus a 3.0 TB image-analysis reserve for `pdfs` and
  `tiffs`. Later phases are then `not_run:space_floor`.
- `stopped:interrupted`: Ctrl-C or a kill. Re-running resumes, because
  existing files are skipped without network access.
"""



__all__ = ["run_mirror", "fetch_object", "shard_dir", "article_dir", "metadata_path",
           "targets_for", "parse_s3_url", "build_inventory", "read_articles", "select",
           "HttpClient", "Mirror", "PHASES", "DEFAULT_PHASES"]

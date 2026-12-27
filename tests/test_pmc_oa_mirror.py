"""The shared PMC OA mirror, against an in-memory fake of the bucket (no network)."""
import csv
import gzip
import hashlib
import io
import json
import shutil
from types import SimpleNamespace

import pytest

from metascience_observatory_image_analysis.image_forensics import pmc_oa_mirror as m

TB = m.TB


class Resp:
    def __init__(self, status, body=b"", headers=None):
        self.status_code, self.content = status, body
        self.text = body.decode("utf-8", "replace")
        self.headers = {"Content-Length": str(len(body)),
                        "ETag": f'"{hashlib.md5(body).hexdigest()}"', **(headers or {})}

    def iter_content(self, n):
        for i in range(0, len(self.content), n):
            yield self.content[i:i + n]


class FakeBucket:
    """Keys -> bytes. `faults` maps a key to a list of statuses served first."""

    def __init__(self):
        self.objects, self.faults, self.calls = {}, {}, []

    def put(self, key, body):
        self.objects[key] = body
        return hashlib.md5(body).hexdigest()

    def get(self, url):
        self.calls.append(url)
        if "?list-type=2" in url:
            return Resp(200, b"<ListBucketResult><CommonPrefixes><Prefix>"
                             + m.INVENTORY_HIVE.encode() + b"dt=2026-11-01-01-00/</Prefix>"
                             b"</CommonPrefixes><CommonPrefixes><Prefix>"
                             + m.INVENTORY_HIVE.encode() + b"dt=2026-11-05-01-00/</Prefix>"
                             b"</CommonPrefixes></ListBucketResult>")
        key = url.split(".amazonaws.com/", 1)[1]
        queue = self.faults.get(key)
        if queue:
            return Resp(queue.pop(0))
        if key not in self.objects:
            return Resp(404)
        return Resp(200, self.objects[key])


def _article(bucket, article_id, *, figures=("g001.jpg",), sheets=(), tiffs=(), pdf=b"%PDF"):
    media = []
    for name in (*figures, *sheets, *tiffs):
        key = f"{article_id}/{name}"
        md5 = bucket.put(key, f"bytes of {key}".encode())
        media.append(f"s3://{m.BUCKET}/{key}?md5={md5}")
    xml_key, pdf_key = f"{article_id}/{article_id}.xml", f"{article_id}/{article_id}.pdf"
    meta = {"pmcid": article_id.split(".")[0], "media_urls": media,
            "xml_url": f"s3://{m.BUCKET}/{xml_key}?md5={bucket.put(xml_key, b'<article/>')}",
            "pdf_url": f"s3://{m.BUCKET}/{pdf_key}?md5={bucket.put(pdf_key, pdf)}"}
    return bucket.put(f"metadata/{article_id}.json", json.dumps(meta).encode())


def _inventory(bucket, rows):
    buf = io.BytesIO()
    with gzip.open(buf, "wt", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        for article_id, etag in rows:
            w.writerow([m.BUCKET, f"metadata/{article_id}.json", "2026-06-27T00:00:00Z", etag])
    part = "inventory-reports/pmc-oa-opendata/metadata/data/part1.csv.gz"
    bucket.put(part, buf.getvalue())
    bucket.put(f"{m.INVENTORY_HIVE}dt=2026-11-05-01-00/symlink.txt",
               f"s3://{m.BUCKET}/{part}\n".encode())


def _disk(free_tb):
    state = {"free": int(free_tb * TB)}
    return state, lambda _p: SimpleNamespace(f_bavail=state["free"], f_frsize=1)


@pytest.fixture
def bucket():
    b = FakeBucket()
    rows = [("PMC100320.1", _article(b, "PMC100320.1")),
            ("PMC12345678.1", _article(b, "PMC12345678.1", figures=())),
            ("PMC12345678.2", _article(b, "PMC12345678.2",
                                       figures=("g1.jpg", "g2.PNG", "g3.webp"), sheets=("s1.xlsx",),
                                       tiffs=("s2.tif",)))]
    _inventory(b, rows)
    return b


def _run(tmp_path, bucket, free_tb=20, **kw):
    _, statvfs = _disk(free_tb)
    return m.run_mirror(tmp_path / "pmc_oa", client=bucket, statvfs=statvfs,
                        sleep=lambda s: None, log=lambda s: None, workers=2, **kw)


def _phase(summary, name):
    return next(p for p in summary["phases"] if p["phase"] == name)


def test_shard_layout():
    assert str(m.shard_dir("/r", "PMC12345678.1")) == "/r/PMC12/PMC1234"
    assert str(m.shard_dir("/r", "PMC100320.1")) == "/r/PMC10/PMC1003"
    with pytest.raises(ValueError):
        m.shard_dir("/r", "PMC123")          # versionless ids are not article ids


def test_mirrors_latest_version_with_verified_files_and_manifest(tmp_path, bucket):
    s = _run(tmp_path, bucket, phases=["metadata", "figures", "xml"])
    root = tmp_path / "pmc_oa"
    assert s["selection"]["articles"] == 2                      # latest version only
    art = root / "PMC12/PMC1234/PMC12345678.2"
    assert (art / "g1.jpg").read_bytes() == b"bytes of PMC12345678.2/g1.jpg"
    assert (art / "g2.PNG").exists() and not (art / "s1.xlsx").exists()
    assert (art / "g3.webp").exists()                          # WebP-only publishers
    assert not (root / "PMC12/PMC1234/PMC12345678.1").exists()
    assert (art / "PMC12345678.2.metadata.json").exists()
    figs = _phase(s, "figures")
    assert (figs["files_expected"], figs["fetched"], figs["state"]) == (4, 4, "complete")
    manifest = (root / "PMC12/PMC1234/_manifest.tsv").read_text().splitlines()
    assert any(line.startswith("PMC12345678.2/g1.jpg\t") for line in manifest)
    assert (root / "README.md").exists()
    assert not list(root.rglob(".part-*"))


def test_restart_reads_disk_not_network(tmp_path, bucket):
    _run(tmp_path, bucket, phases=["metadata", "figures"])
    n = len(bucket.calls)
    s = _run(tmp_path, bucket, phases=["metadata", "figures"])
    assert _phase(s, "figures")["present"] == 4 and _phase(s, "figures")["fetched"] == 0
    assert len(bucket.calls) == n            # inventory and every object already on disk


def test_md5_mismatch_is_a_named_failure_and_leaves_nothing(tmp_path, bucket):
    bucket.objects["PMC100320.1/g001.jpg"] = b"corrupted"
    s = _run(tmp_path, bucket, phases=["metadata", "figures"])
    figs = _phase(s, "figures")
    assert figs["failed"] == {"md5_mismatch": 1} and figs["state"] == "incomplete"
    assert not (tmp_path / "pmc_oa/PMC10/PMC1003/PMC100320.1/g001.jpg").exists()
    run_dir = next((tmp_path / "pmc_oa/_runs").iterdir())
    assert "PMC100320.1/g001.jpg\tfailed\tmd5_mismatch" in (run_dir / "failures.tsv").read_text()


def test_metadata_rewritten_after_the_inventory_is_verified_live_and_counted(tmp_path, bucket):
    meta_key = "metadata/PMC100320.1.json"
    meta = json.loads(bucket.objects[meta_key])
    meta["is_retracted"] = True                       # NCBI rewrote it after the inventory
    bucket.objects[meta_key] = json.dumps(meta).encode()
    s = _run(tmp_path, bucket, phases=["metadata", "figures"])
    md = _phase(s, "metadata")
    assert md["state"] == "complete" and md["metadata_changed_since_inventory"] == 1
    assert _phase(s, "figures")["fetched"] == 4


def test_metadata_corrupted_in_transit_still_fails(tmp_path, bucket):
    class Corrupting(FakeBucket):
        def get(self, url):
            r = bucket.get(url)
            if url.endswith("metadata/PMC100320.1.json"):
                r.content = r.content[:-1] + b"X"   # body no longer matches its ETag
            return r
    s = m.run_mirror(tmp_path / "pmc_oa", client=Corrupting(), statvfs=_disk(20)[1],
                     sleep=lambda s: None, log=lambda s: None, workers=2, phases=["metadata"])
    assert _phase(s, "metadata")["failed"] == {"md5_mismatch": 1}


def test_transient_errors_retry_and_404_does_not(tmp_path, bucket):
    bucket.faults["PMC100320.1/g001.jpg"] = [503, 500]
    del bucket.objects["PMC12345678.2/g2.PNG"]
    s = _run(tmp_path, bucket, phases=["metadata", "figures"])
    figs = _phase(s, "figures")
    assert figs["fetched"] == 3 and figs["failed"] == {"http_404": 1}
    assert sum("g2.PNG" in c for c in bucket.calls) == 1


def test_pdfs_stop_at_floor_plus_reserve_as_a_named_state(tmp_path, bucket):
    s = _run(tmp_path, bucket, free_tb=4.0, phases=["metadata", "figures", "pdfs", "tiffs"])
    assert _phase(s, "figures")["state"] == "complete"              # above the 2.2 TB floor
    assert _phase(s, "pdfs")["state"] == "stopped:space_floor"      # below 2.2 + 3.0
    assert _phase(s, "tiffs")["state"] == "not_run:space_floor"
    assert not list((tmp_path / "pmc_oa").rglob("*.pdf"))


def test_every_phase_stops_below_the_floor(tmp_path, bucket):
    s = _run(tmp_path, bucket, free_tb=1.0, phases=["metadata"])
    assert _phase(s, "metadata")["state"] == "stopped:space_floor"


def test_pdfs_for_a_chosen_pmcid_list_fetch_metadata_on_the_way(tmp_path, bucket):
    s = _run(tmp_path, bucket, phases=["pdfs"], pmcids=["PMC12345678", "PMC999", "junk"])
    pdfs = _phase(s, "pdfs")
    assert s["selection"] == {**s["selection"], "articles": 1, "not_in_bucket": 2}
    assert pdfs["fetched"] == 1 and pdfs["metadata_fetched"] == 1
    assert (tmp_path / "pmc_oa/PMC12/PMC1234/PMC12345678.2/PMC12345678.2.pdf").exists()


def test_sheet_size_cap_is_a_skip_not_a_failure(tmp_path, bucket):
    s = _run(tmp_path, bucket, phases=["metadata", "sheets"], sheet_max=5)
    sheets = _phase(s, "sheets")
    assert sheets["skipped"] == {"over_size_cap": 1} and sheets["state"] == "complete"


def test_unknown_phase_refused(tmp_path, bucket):
    with pytest.raises(ValueError):
        _run(tmp_path, bucket, phases=["figures", "everything"])


def test_long_names_fit_and_overlong_names_are_a_named_failure(tmp_path, bucket):
    long_name, too_long = "x" * 246 + ".jpg", "y" * 252 + ".jpg"
    _article(bucket, "PMC100320.1", figures=(long_name, too_long))
    s = _run(tmp_path, bucket, phases=["metadata", "figures"])
    figs = _phase(s, "figures")
    assert (tmp_path / "pmc_oa/PMC10/PMC1003/PMC100320.1" / long_name).exists()
    assert figs["failed"] == {"name_too_long": 1}


def test_a_rewritten_article_refreshes_its_metadata_on_the_next_inventory(tmp_path, bucket):
    _run(tmp_path, bucket, phases=["metadata", "xml"])
    xml_key = "PMC100320.1/PMC100320.1.xml"
    (tmp_path / "pmc_oa/PMC10/PMC1003/PMC100320.1/PMC100320.1.xml").unlink()
    bucket.put(xml_key, b"<article>rewritten</article>")       # NCBI reprocessed it
    meta = json.loads(bucket.objects["metadata/PMC100320.1.json"])
    meta["xml_url"] = f"s3://{m.BUCKET}/{xml_key}?md5={hashlib.md5(b'<article>rewritten</article>').hexdigest()}"
    rows = [("PMC100320.1", bucket.put("metadata/PMC100320.1.json", json.dumps(meta).encode())),
            ("PMC12345678.2", hashlib.md5(bucket.objects["metadata/PMC12345678.2.json"]).hexdigest())]
    _inventory(bucket, rows)
    for d in (tmp_path / "pmc_oa/_inventory").iterdir():         # force the newer listing
        shutil.rmtree(d)
    s = _run(tmp_path, bucket, phases=["xml"])
    xml = _phase(s, "xml")
    assert xml["metadata_refreshed"] == 1 and xml["state"] == "complete"
    assert (tmp_path / "pmc_oa/PMC10/PMC1003/PMC100320.1/PMC100320.1.xml").read_bytes() \
        == b"<article>rewritten</article>"

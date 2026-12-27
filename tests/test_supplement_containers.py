"""Supplement containers beyond .docx/.epub (Phase 6, 2026-09-14).

`.pptx` and `.xlsx` are zips like `.docx` (`ppt/media/`, `xl/media/`); a
`.zip` is opened ONE level (its images and the Office containers inside
it), and a `.doc` is readable only through a LibreOffice conversion whose
absence is refused BY NAME. Four refusal states stay four facts: an LFS
pointer is MISSING, a bad zip is UNREAD, a nested archive is NOT OPENED,
and a `.doc` without `soffice` is UNREADABLE HERE.
"""
import hashlib
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

fitz = pytest.importorskip("fitz")

from metascience_observatory_image_analysis.image_forensics import panels as P  # noqa: E402


def _texture(seed: int, h: int = 128, w: int = 128, block: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(h // block, w // block), dtype=np.uint8)
    return np.kron(small, np.ones((block, block), dtype=np.uint8))


def _png(arr: np.ndarray) -> bytes:
    h, w = arr.shape
    return fitz.Pixmap(fitz.csGRAY, w, h, arr.tobytes(), 0).tobytes("png")


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture
def paper(tmp_path):
    d = tmp_path / "paper"
    d.mkdir()
    return d


class TestOfficeContainers:
    @pytest.mark.parametrize("suffix,folder", [(".pptx", "ppt/media"), (".xlsx", "xl/media")])
    def test_pptx_and_xlsx_media_arrive_like_docx(self, paper, tmp_path, suffix, folder):
        media = _png(_texture(3))
        (paper / f"supp{suffix}").write_bytes(_zip_bytes({
            "[Content_Types].xml": b"<Types/>", f"{folder}/image1.png": media}))
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["success"] is True and res["n_panels"] == 1
        pan = res["panels"][0]
        assert pan["acquisition"] == P.SUPPLEMENT_MEDIA
        assert pan["panel_id"] == f"media:supp{suffix}/image1.png"
        assert pan["content_sha256"] == hashlib.sha256(media).hexdigest()
        assert pan["skip_reason"] is None and pan["phash"]

    def test_the_file_list_admits_every_container_suffix(self, paper):
        for name in ("a.docx", "b.pptx", "c.xlsx", "d.epub", "e.zip", "f.doc",
                     "g.png", "ignored.txt", "ignored.xls"):
            (paper / name).write_bytes(b"x")
        found = sorted(p.name for p in P._supplement_files(paper))
        assert found == ["a.docx", "b.pptx", "c.xlsx", "d.epub", "e.zip", "f.doc", "g.png"]


class TestZipArchives:
    def test_one_level_zip_reads_images_and_office_members_only(self, paper, tmp_path):
        loose, inner = _png(_texture(4)), _png(_texture(5))
        docx = _zip_bytes({"word/document.xml": b"<w:document/>",
                           "word/media/image1.png": inner})
        deeper = _zip_bytes({"deep.png": _png(_texture(6))})
        (paper / "supp.zip").write_bytes(_zip_bytes({
            "figs/fig1.png": loose, "figs/inner.docx": docx,
            "nested.zip": deeper, "legacy.doc": b"\xd0\xcf\x11\xe0junk"}))
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["success"] is True
        ids = sorted(p["panel_id"] for p in res["panels"])
        # The zip's own name is part of every id; a member keeps its path.
        assert ids == ["media:supp.zip/figs/fig1.png",
                       "media:supp.zip/figs/inner.docx/image1.png"]
        shas = {p["panel_id"]: p["content_sha256"] for p in res["panels"]}
        assert shas["media:supp.zip/figs/fig1.png"] == hashlib.sha256(loose).hexdigest()
        assert shas["media:supp.zip/figs/inner.docx/image1.png"] == hashlib.sha256(inner).hexdigest()
        # The archive and the .doc inside the zip are NOT opened, by name.
        assert res["n_skipped"]["nested_container_skipped"] == 2
        assert any(w.startswith("supp.zip/nested.zip:") and "not opened" in w
                   for w in res["warnings"])
        assert any(w.startswith("supp.zip/legacy.doc:") for w in res["warnings"])
        assert all((tmp_path / "out" / f).suffix == ".png"
                   for f in (Path(p["image_path"]).name for p in res["panels"]))

    def test_a_bad_office_member_inside_a_zip_is_unread(self, paper, tmp_path):
        (paper / "supp.zip").write_bytes(_zip_bytes({"broken.docx": b"not a zip"}))
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["n_panels"] == 0
        assert res["n_skipped"]["unreadable_container"] == 1
        assert any(w.startswith("supp.zip/broken.docx:") for w in res["warnings"])

    def test_the_media_budget_counts_zip_members(self, paper, tmp_path):
        (paper / "supp.zip").write_bytes(_zip_bytes({
            f"f{i}.png": _png(_texture(10 + i)) for i in range(3)}))
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out", max_files=2)
        assert res["n_panels"] == 2 and res["truncated"] is True

    def test_an_lfs_pointer_where_a_container_should_be_is_missing(self, paper, tmp_path):
        (paper / "supp.zip").write_bytes(
            b"version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["n_skipped"]["lfs_stub"] == 1
        assert res["n_skipped"]["unreadable_container"] == 0
        assert any("MISSING" in w for w in res["warnings"])


class TestLegacyDoc:
    def test_without_soffice_a_doc_is_refused_by_name(self, paper, tmp_path, monkeypatch):
        (paper / "supp1.doc").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
        monkeypatch.setattr(shutil, "which", lambda name: None)
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["success"] is True and res["n_panels"] == 0
        assert res["n_skipped"]["unreadable_container"] == 1
        assert ("supp1.doc: .doc needs LibreOffice (soffice) to read; "
                "not harvested") in res["warnings"]
        assert not (paper / ".extraction_cache").exists()

    def test_a_failed_conversion_is_named_not_silent(self, paper, tmp_path, monkeypatch):
        (paper / "supp1.doc").write_bytes(b"\xd0\xcf\x11\xe0junk")
        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/soffice")

        def fake_run(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: source file could not be loaded")
        monkeypatch.setattr(subprocess, "run", fake_run)
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["n_panels"] == 0
        assert res["n_skipped"]["unreadable_container"] == 1
        assert any(w.startswith("supp1.doc: LibreOffice conversion produced no docx")
                   and "source file could not be loaded" in w for w in res["warnings"])
        # The staged copy never survives, so nothing is left to re-ingest.
        assert not list((paper / ".extraction_cache" / "doc2docx").glob("*.doc"))

    @pytest.mark.skipif(not shutil.which("soffice"), reason="LibreOffice not on this machine")
    def test_with_soffice_the_doc_is_converted_once_and_harvested(self, paper, tmp_path, monkeypatch):
        """A real round trip: python-docx writes a picture, soffice makes the
        .doc, the harvest converts it back (into a dot-directory the
        allowlist never scans) and reads the media. Measured 2026-09-14: a
        PNG survives the .doc round trip byte-identical."""
        docx = pytest.importorskip("docx")
        from docx.shared import Inches
        media = _png(_texture(8))
        (tmp_path / "pic.png").write_bytes(media)
        d = docx.Document()
        d.add_picture(str(tmp_path / "pic.png"), width=Inches(2))
        d.save(tmp_path / "src.docx")
        proc = subprocess.run(["soffice", "--headless", "--norestore",
                               f"-env:UserInstallation=file://{tmp_path / 'profile'}",
                               "--convert-to", "doc", "--outdir", str(paper),
                               str(tmp_path / "src.docx")],
                              capture_output=True, text=True, timeout=180)
        if not (paper / "src.doc").is_file():
            pytest.skip(f"soffice could not author the fixture: {proc.stderr[:200]}")
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["n_skipped"]["unreadable_container"] == 0
        assert res["n_panels"] == 1
        pan = res["panels"][0]
        assert pan["panel_id"] == "media:src.doc/image1.png"
        assert pan["content_sha256"] == hashlib.sha256(media).hexdigest()
        assert any(w.startswith("src.doc: read through a LibreOffice conversion")
                   for w in res["warnings"])
        sha = hashlib.sha256((paper / "src.doc").read_bytes()).hexdigest()
        cached = paper / ".extraction_cache" / "doc2docx" / f"{sha}.docx"
        assert cached.is_file()
        assert not (paper / f"{sha}.docx").exists(), "never at the top level"
        # Second harvest: served from the cache, soffice is not called, and
        # the conversion is not re-ingested as a second supplement.
        def no_run(*a, **k):
            raise AssertionError("soffice must not run for a cached conversion")
        monkeypatch.setattr(subprocess, "run", no_run)
        again = P.harvest_supplement_media(paper, out_dir=tmp_path / "out2")
        assert again["n_panels"] == 1
        assert again["panels"][0]["content_sha256"] == pan["content_sha256"]

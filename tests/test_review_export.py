import json

import pytest
from PIL import Image
from typer.testing import CliRunner

from metascience_observatory_image_analysis.analysis_runs import Archive
from metascience_observatory_image_analysis.cli import app
from metascience_observatory_image_analysis.review_export import export_review


@pytest.fixture
def project(tmp_path):
    a = Archive(tmp_path / "source")
    eid = a.execution("example")["id"]
    run = a.start(eid, "image_forensics", "paper", run_id="r1")
    paper = a.root / "paper"
    paper.mkdir()
    Image.new("RGB", (32, 32), "red").save(paper / "panel.png")
    item = dict(
        id="within:paper:IMGDUP-1",
        kind="within",
        detector_kind="exact",
        paper={"dir": "paper", "title": "Test <script>alert(1)</script>"},
        papers=[{"dir": "paper"}],
        sentence="Same image in supplement",
        panels=[dict(uid="supplement.pdf:xref2", paper_dir="paper", image="panel.png")],
    )
    items, artifacts = a.freeze_items(run, [item], sources={"paper": paper})
    a.seal(run, items, artifacts=artifacts)
    a.finish_execution(eid, "completed")
    a.decide("r1", item["id"], "true_issue", "Unit test")
    return a


def test_report(project, tmp_path):
    dest = tmp_path / "report"
    result = CliRunner().invoke(app, ["review-export", str(project.root), str(dest)])
    assert result.exit_code == 0, result.output
    html = (dest / "index.html").read_text()
    assert "true_issue" in html and "supplement.pdf" in html and "<script>" not in html
    assert (
        next((dest / "media").glob("*.png")).read_bytes()
        == (project.root / "paper/panel.png").read_bytes()
    )
    with pytest.raises(ValueError):
        export_review(project.root, dest)


def test_roundtrip(project, tmp_path):
    dest = tmp_path / "remote"
    expected = project.run("r1")
    events = project.reviews()
    (project.base / "publication.json").write_text('{"items":[{"old":true}]}')
    export_review(project.root, dest, portable=True)
    project.root.rename(tmp_path / "offline")
    copy = Archive(dest)
    assert copy.run("r1") == expected and copy.reviews() == events
    assert not json.loads((copy.base / "publication.json").read_text())["items"]
    export_review(dest, tmp_path / "report")
    assert list((tmp_path / "report/media").glob("*.png"))
    from forensic_metascience_ai_toolkit.workbench.image_review_host import load

    importer = load("local_image_import")
    catalog = importer._assembled("ImageCatalog")(tmp_path / "test.db")
    try:
        for n in (1, 0):
            result = importer.reconcile(catalog, "remote", dest)
            assert not result["errors"], result
            assert result["imported"] == n
    finally:
        catalog.close()


def test_missing_media(project, tmp_path):
    next((project.base / "objects").glob("*/*")).unlink()
    with pytest.raises(ValueError):
        export_review(project.root, tmp_path / "remote", portable=True)
    assert not (tmp_path / "remote").exists()
    export_review(project.root, tmp_path / "report")
    assert "Media unavailable" in (tmp_path / "report/index.html").read_text()


def test_retired(project, tmp_path):
    (project.base / "retired_runs.json").write_text('{"r1":{}}')
    for portable in (True, False):
        with pytest.raises(ValueError):
            export_review(project.root, tmp_path / "out", portable=portable)
    assert not (tmp_path / "out").exists()


def test_damaged_exhibit_keeps_verified_panel_visible(project, tmp_path):
    paper = project.root / "paper"
    Image.new("RGB", (32, 32), "blue").save(paper / "exhibit.png")
    eid = project.execution("example")["id"]
    run = project.start(eid, "image_forensics", "paper", run_id="r2")
    item = dict(project.run("r1")["items"][0], exhibit="exhibit.png")
    items, artifacts = project.freeze_items(run, [item], sources={"paper": paper})
    project.seal(run, items, artifacts=artifacts)
    project.finish_execution(eid, "completed")
    exhibit_id = items[0]["exhibit"].split("/")[-1]
    path, _ = project.artifact("r2", exhibit_id)
    path.write_bytes(b"damaged")
    dest = tmp_path / "report"
    export_review(project.root, dest)
    html = (dest / "index.html").read_text()
    assert "Media unavailable" in html
    assert "<img " in html
    assert [p.read_bytes() for p in (dest / "media").iterdir()] == [
        (paper / "panel.png").read_bytes()
    ]


def test_export_refuses_new_empty_retirement_ledger(project, tmp_path, monkeypatch):
    feed = Archive.feed

    def changed(self):
        result = feed(self)
        (self.base / "retired_runs.json").touch()
        return result

    monkeypatch.setattr(Archive, "feed", changed)
    dest = tmp_path / "report"
    with pytest.raises(ValueError, match="Archive changed"):
        export_review(project.root, dest)
    assert not dest.exists()


@pytest.mark.parametrize("portable", [False, True])
def test_new_attempt_during_export_aborts_snapshot(project, tmp_path, monkeypatch, portable):
    from metascience_observatory_image_analysis import review_export

    copy = review_export._copy

    def start_during_copy(*args):
        copy(*args)
        eid = project.execution("example")["id"]
        project.start(eid, "image_forensics", "paper", run_id="r2")

    monkeypatch.setattr(review_export, "_copy", start_during_copy)
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="Archive changed"):
        export_review(project.root, dest, portable=portable)
    assert not dest.exists()

"""`reuse-scan-export`: a corpus scan's confirmed pairs become sealed cross-paper runs.

The fixture is a tiny mirror (JATS XML + graphics per article) and a scan
folder in the shape `scripts/reuse_scan_*.py` write. One pair is planted to be
exported; a byte-identical pair, a scanned-archive pair and a panel confirmed
against three papers must each be counted by reason and never exported.
"""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest

from metascience_observatory_image_analysis.analysis_runs import Archive, digest
from metascience_observatory_image_analysis.image_forensics import reuse_scan_export as RSE
from metascience_observatory_image_analysis.image_forensics import review_fixture as RF
from metascience_observatory_image_analysis.image_forensics.pmc_oa_mirror import article_dir

SRC = str(Path(__file__).resolve().parents[1] / "src")
A, B, C, D, E, F, G, H, K = (f"PMC10000{n:02d}.1" for n in range(1, 10))
#: article -> (figure file, (width, height)); A's figure is over corpus_prep's
#: 2000 px, so its scan box is in the REDUCED frame.
FIGURES = {A: ("a-g001.jpg", (2400, 1200)), B: ("b-g001.jpg", (400, 300)), C: ("c-g001.jpg", (400, 300)),
           D: ("scan75-0001.jpg", (400, 300)), E: ("scan75-0002.jpg", (400, 300)), F: ("f-g001.jpg", (400, 300)),
           G: ("g-g001.jpg", (400, 300)), H: ("h-g001.jpg", (400, 300)), K: ("k-g001.jpg", (400, 300))}
BOX = [10, 20, 110, 170]            # r0, c0, r1, c1 in the frame the scan decoded
ORDER = [A, B, C, D, E, F, G, H, K]  # panel index n belongs to ORDER[n]
KINDS = ["commentary", "correction", "editorial", "news", "preprint", "protocol"]


def _xml(article, journal, surnames, cites=None):
    file_name = FIGURES[article][0]
    authors = "".join(f'<contrib contrib-type="author"><name><surname>{s}</surname>'
                      f"<given-names>X</given-names></name></contrib>" for s in surnames)
    ref = (f'<ref-list><ref id="r1"><element-citation><article-title>Something cited</article-title>'
           f'<pub-id pub-id-type="doi">{cites}</pub-id></element-citation></ref></ref-list>') if cites else ""
    return (f'<article xmlns:xlink="http://www.w3.org/1999/xlink" article-type="research-article"><front>'
            f"<journal-meta><journal-title-group><journal-title>{journal}</journal-title></journal-title-group>"
            f'</journal-meta><article-meta><article-id pub-id-type="doi">10.1/{article.lower()}</article-id>'
            f"<title-group><article-title>A study recorded as {article} for the export test</article-title>"
            f"</title-group><contrib-group>{authors}</contrib-group><pub-date><year>2020</year></pub-date>"
            f"</article-meta></front><body><p>Text.</p>"
            f'<fig id="f1"><label>Figure 1</label><caption><p>Caption of {article}.</p></caption>'
            f'<graphic xlink:href="{file_name}"/></fig>'
            f'<fig id="f2"><label>Figure 2</label><caption><p>Second.</p></caption>'
            f'<graphic xlink:href="extra-noext"/></fig></body><back>{ref}</back></article>')


@pytest.fixture
def scan(tmp_path):
    mirror, out = tmp_path / "mirror", tmp_path / "scan"
    (out / "crops").mkdir(parents=True)
    rng = np.random.default_rng(7)
    for n, article in enumerate(ORDER):
        folder = article_dir(mirror, article)
        folder.mkdir(parents=True)
        name, (w, h) = FIGURES[article]
        pixels = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(folder / name), pixels)
        cv2.imwrite(str(folder / "extra-noext.png"), pixels[:40, :40])   # an href with no extension
        (folder / f"{article}.xml").write_text(_xml(
            article, "Journal One" if article in (A, B) else f"Journal {n}",
            ["Smith", "Jones"] if article == A else ["Smith", "Lee"] if article == B else ["Other"],
            cites=f"10.1/{B.lower()}" if article == A else None))
        cv2.imwrite(str(out / "crops" / f"{n}.png"), rng.integers(0, 255, (100, 150, 3), dtype=np.uint8))
    count = len(ORDER)
    np.savez(out / "panels.npz", panel_fig=np.arange(count, dtype=np.int32),
             panel_box=np.tile(np.asarray(BOX, np.int32), (count, 1)),
             panel_cls=np.asarray([2, 2, 2, -1, -1, 0, 0, 0, 0], np.int8))
    (out / "figures.json").write_text(json.dumps(
        {"chunks": [], "fig_md5": [], "fig_key": [f"{a}/{FIGURES[a][0]}" for a in ORDER]}))
    tier4 = {"tier": 4, "kind": "transformed_match", "evidence": True, "n_inliers": 90, "inlier_ratio": 0.8,
             "scale": 1.0, "rotation_deg": 0.0, "flip": False, "grain_residual_r": 0.9, "matched_frac": 0.4,
             "matched_frac_a": 0.4, "inlier_box_a": [10.0, 5.0, 110.0, 65.0], "inlier_box_b": [30.0, 20.0, 130.0, 80.0],
             "translation_frac": 0.2}
    tier3 = {"tier": 3, "kind": "near_duplicate_phash", "evidence": True, "max_hamming": 0}

    def row(n, a, b, outcome="hit_tier4"):
        groups = {"tier3": [tier3] if outcome == "hit_tier3" else [],
                  "tier4": [tier4] if outcome == "hit_tier4" else [], "tier6": []}
        return {"row": n, "a": a, "b": b, "stratum": "sscd:top", "outcome": outcome, "independent": groups,
                "phash_hamming": 12, "entropy_bits": [5.0, 6.0], "shape_a": [100, 150], "shape_b": [100, 150]}

    confirm = [row(1, 0, 1), row(2, 0, 2, "hit_tier3"), row(3, 3, 4), row(4, 5, 6), row(5, 5, 7), row(6, 5, 8),
               row(7, 1, 2, "miss")]
    (out / "confirm.jsonl").write_text("".join(json.dumps(r) + "\n" for r in confirm))

    def label(r, **true):
        flags = {"byte_identical_file": False, "identical_panel_pixels": False,
                 "scanned_archive_same_journal": False, "related_article_link": False,
                 "overlapping_authors": False, "title_jaccard": 0.1, "primary": "no_known_link"}
        flags.update(true)
        flags["primary"] = next((k for k, v in true.items() if v is True), "no_known_link")
        sides = {s: ORDER[r[s]] for s in ("a", "b")}
        return {"row": r["row"], "a": r["a"], "b": r["b"], "outcome": r["outcome"], "flags": flags,
                **{f"key_{s}": f"{sides[s]}/{FIGURES[sides[s]][0]}" for s in sides},
                **{f"article_{s}": {"title": f"T {sides[s]}", "journal": "J", "year": "2019", "doi": ""} for s in sides},
                **{f"caption_{s}": {"container": "fig", "label": "Fig. 9", "caption": "fallback"} for s in sides}}

    labels = [label(confirm[0], overlapping_authors=True), label(confirm[1], byte_identical_file=True),
              label(confirm[2], scanned_archive_same_journal=True), label(confirm[3]), label(confirm[4]),
              label(confirm[5])]
    (out / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))
    calls = [{"pair_id": "pair1", "row": 1, "model": m, "prompt_version": "reuse-scan-triage-v1", "parse": "ok",
              "attempt_number": n, "response": {"big": "x" * 50},
              "cross_paper_triage": {"category": c, "confidence": "medium", "reason": f"because {m}"}}
             for n, (m, c) in enumerate([("model-a", "cannot_tell"), ("model-b", "legitimate_repeat"),
                                         ("model-a", "possible_improper_reuse")])]
    (out / "triage_calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "confirm_meta.json").write_text(json.dumps({"matcher": "test", "detector_fingerprint": "abc"}))
    return {"scan": out, "mirror": mirror, "root": tmp_path / "review" / "pmc_reuse_v1"}


def _export(scan, **options):
    return RSE.export_reuse_scan(scan["scan"], scan["mirror"], options.pop("root", scan["root"]), **options)


def test_exports_the_planted_pair_and_counts_every_filter(scan):
    report = _export(scan)
    assert report["pairs_read"] == 7 and report["pairs_confirmed"] == 6
    assert report["exported"] == report["items"] == 1 and report["papers"] == 2 and report["runs"] == 1
    assert report["filtered"] == {
        "not_confirmed": 1, "pixels_unavailable": 0, "matcher_error": 0, "matcher_refused": 0,
        "same_article": 0, "byte_identical_file": 1, "identical_panel_pixels": 0,
        "scanned_archive_same_journal": 1, "panel_matched_to_many_papers": 3, "unlabelled": 0,
        "blot_fuzzy_match": 0, **{f"article_kind:{kind}": 0 for kind in KINDS}}
    assert report["pairs_not_checked"] == 0
    # Kinds were read for the two articles no other filter had withheld, and for no others.
    assert report["article_kinds"] == {
        "version": "v2", "excluded_kinds": KINDS, "pairs_filtered": 0, "articles_classified": 2,
        "articles_by_kind": {"research": 2}, "excluded_articles_by_basis": {}, "articles_without_xml": 0}
    # Every row read lands in exactly one place.
    assert report["exported"] + report["filtered_total"] == report["pairs_read"]
    assert report["bytes_copied_now"] > 0 and report["bytes_in_paper_folders"] > 0
    assert json.loads((scan["root"] / RSE.REPORT_NAME).read_text())["run_ids"] == report["run_ids"]
    # Only the exported pair's papers were copied; the filtered ones never.
    assert sorted(p.name for p in scan["root"].iterdir() if p.is_dir() and p.name.startswith("PMC")) == [A, B]
    assert not (scan["root"] / A / f"{A}.xml").is_symlink() and (scan["root"] / A / "extra-noext.png").is_file()
    assert report["graphics"]["href_without_extension"] == 2 and report["graphics"]["graphics_missing_in_mirror"] == 0

    archive = Archive(scan["root"])
    run = archive.run(report["run_ids"][0])
    assert run["id"].startswith("ar_") and run["status"] == "completed" and run["paper"] is None
    assert digest({k: v for k, v in run.items() if k != "sealed_digest"}) == run["sealed_digest"]
    assert run["selection_family"] == "cross:reuse_scan" and run["scope_key"] == "cross:reuse_scan:0"
    assert run["coverage"]["filtered"]["byte_identical_file"] == 1
    (item,) = run["items"]
    assert item["kind"] == "cross" and item["detector_kind"] == "cross_paper_image_reuse"
    assert item["id"].startswith(f"cross:{A}:{B}:") and item["id"] == report["example_item_ids"][0]
    assert [h["dir"] for h in item["papers"]] == [A, B] and item["paper"]["dir"] == A
    assert item["paper"]["title"].startswith("A study recorded as") and item["paper"]["year"] == "2020"
    assert item["paper"]["journal"] == "Journal One" and "Smith" in item["paper"]["authors"]
    assert item["rank"]["score"] >= 1 and item["coverage_status"] == "complete"
    names = {}
    for panel, article in zip(item["panels"], (A, B)):
        assert panel["paper_dir"] == article and panel["figure_label"] == "Figure 1"
        assert panel["caption"] == f"Caption of {article}."
        assert panel["document"] == {"id": FIGURES[article][0], "role": "pmc_render", "path": FIGURES[article][0]}
        assert panel["uid"] == f"{article}:pmc:{FIGURES[article][0]}-seg0"
        for field, role in (("image", "panel"), ("parent_image", "parent_figure")):
            _, rid, aid = panel[field].split("/")
            path, record = archive.artifact(rid, aid)
            assert record["role"] == role and record["paper"] == article
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == record["sha256"]
            names[(article, field)] = record["name"]
    assert names[(A, "parent_image")] == "a-g001.jpg" and names[(B, "image")] == "p1.png"
    # The reduced-frame scan box is stored in the full-size figure's frame.
    assert item["panels"][0]["crop_box"] == [12, 24, 132, 204]
    assert item["panels"][0]["analysis_frame"]["crop_box"] == BOX and item["panels"][0]["analysis_frame"]["reduced"]
    assert item["panels"][1]["crop_box"] == BOX and not item["panels"][1]["analysis_frame"]["reduced"]
    ms = item["measurements"]
    assert ms["inlier_box_a"] == [10.0, 5.0, 110.0, 65.0] and ms["panel_px_a"] == [150, 100]
    assert ms["rotation_deg"] == 0.0 and ms["flip"] is False and ms["matched_frac"] == 0.4 and "affine" not in ms
    assert ms["box_orientation"] == "ambiguous_as_recorded"
    # Both XML sources are archived with the run, each scoped to its paper.
    xml = {a["paper"]: a for a in run["artifacts"].values() if a["name"].endswith(".xml")}
    assert set(xml) == {A, B} and all(a["role"] == "source" for a in xml.values())
    context = item["cross_context"]
    assert context["shared_surnames"] == ["Smith"] and context["same_journal"] is True
    assert context["years"] == ["2020", "2020"] and context["article_types"] == ["research-article"] * 2
    assert context["cites_other"] is True and context["cites_other_detail"] == {"a_cites_b": True, "b_cites_a": None}
    assert context["labels"] == ["overlapping_authors"] and context["byte_identical"] is False
    assert item["model_triage"] == [
        {"model": "model-a", "category": "possible_improper_reuse", "confidence": "medium",
         "reason": "because model-a", "prompt_version": "reuse-scan-triage-v1"},
        {"model": "model-b", "category": "legitimate_repeat", "confidence": "medium",
         "reason": "because model-b", "prompt_version": "reuse-scan-triage-v1"}]
    assert item["panel_types_recorded"]["types"] == {p["uid"]: "Microscopy" for p in item["panels"]}


def test_rerun_is_idempotent_and_completes_a_partial_export(scan):
    first = _export(scan)
    index = json.loads((scan["root"] / ".analysis_runs/index.json").read_text())
    sealed = (scan["root"] / ".analysis_runs/runs" / f"{first['run_ids'][0]}.json").read_bytes()
    second = _export(scan)
    assert second["run_ids"] == first["run_ids"] and second["runs_sealed_now"] == 0
    assert second["files_copied_now"] == 0 and second["bytes_copied_now"] == 0
    assert json.loads((scan["root"] / ".analysis_runs/index.json").read_text()) == index
    assert (scan["root"] / ".analysis_runs/runs" / f"{first['run_ids'][0]}.json").read_bytes() == sealed
    # A partial earlier export: a paper file gone and the run never sealed.
    (scan["root"] / ".analysis_runs/runs" / f"{first['run_ids'][0]}.json").unlink()
    (scan["root"] / B / "b-g001.jpg").unlink()
    Archive(scan["root"]).rebuild_index()
    third = _export(scan)
    assert third["run_ids"] == first["run_ids"] and third["runs_sealed_now"] == 1 and third["files_copied_now"] == 1
    assert Archive(scan["root"]).run(third["run_ids"][0])["items"][0]["id"] == first["example_item_ids"][0]


def test_dry_run_writes_nothing(scan):
    report = _export(scan, dry_run=True)
    assert report["exported"] == 1 and report["runs"] == 1 and report["filtered"]["byte_identical_file"] == 1
    assert not scan["root"].exists()


def test_include_pair_overrides_a_filter_and_says_so(scan):
    report = _export(scan, include_pairs=[(C, A), (A, "PMC999.1")], batch_size=1)
    assert report["exported"] == 2 and report["runs"] == 2 and report["filtered"]["byte_identical_file"] == 0
    assert report["include_pair_overrides"] == [{"row": 2, "pair": [A, C], "filter_overridden": "byte_identical_file"}]
    assert report["include_pairs_not_found"] == [[A, "PMC999.1"]]
    items = [Archive(scan["root"]).run(rid)["items"][0] for rid in report["run_ids"]]
    forced = next(i for i in items if i["filter_override"])
    assert forced["filter_override"] == "byte_identical_file" and forced["cross_context"]["byte_identical"] is True
    # A pHash hit has no localisation: whole-panel boxes, geometry unmeasured.
    ms = forced["measurements"]
    assert ms["tier"] == 3 and ms["inlier_box_a"] == [0, 0, 150, 100] == ms["inlier_box_b"]
    assert ms["rotation_deg"] is None and ms["flip"] is None and "whole_panel" in ms["region_basis"]
    assert forced["model_triage"] == []
    # --limit keeps the forced pair and says what it left out.
    limited = _export(scan, include_pairs=[(A, C)], limit=1, dry_run=True)
    assert limited["exported"] == 1 and limited["limited_out"] == 1


def _retype(scan, article, article_type=None, heading=None):
    """Rewrite one fixture article's XML as another kind of article."""
    path = article_dir(scan["mirror"], article) / f"{article}.xml"
    text = path.read_text()
    if article_type:
        text = text.replace('article-type="research-article"', f'article-type="{article_type}"')
    if heading:
        text = text.replace("<article-meta>", '<article-meta><article-categories><subj-group subj-group-type='
                            f'"heading"><subject>{heading}</subject></subj-group></article-categories>', 1)
    path.write_text(text)


@pytest.mark.parametrize("article, change, reason, basis", [
    (B, {"article_type": "news"}, "article_kind:news", "article-type:news"),
    (A, {"heading": "Protocol"}, "article_kind:protocol", "subject:Protocol"),     # tagged research-article
    (B, {"article_type": "correction"}, "article_kind:correction", "article-type:correction")])
def test_a_pair_with_an_excluded_article_kind_is_counted_and_never_exported(scan, article, change, reason, basis):
    """Known positive: the planted pair is exported until one of its papers is
    a news item, a protocol or a correction notice."""
    _retype(scan, article, **change)
    report = _export(scan)
    assert report["exported"] == report["items"] == 0 and report["runs"] == 0
    assert report["filtered"][reason] == 1
    assert sum(v for k, v in report["filtered"].items() if k.startswith("article_kind:")) == 1
    assert report["exported"] + report["filtered_total"] == report["pairs_read"]
    kinds = report["article_kinds"]
    assert kinds["pairs_filtered"] == 1 and kinds["excluded_articles_by_basis"] == {basis: 1}
    assert kinds["articles_by_kind"] == {reason.split(":")[1]: 1, "research": 1}
    # Counts only: neither article is named anywhere in the report, and nothing of them was copied.
    assert A not in json.dumps(report) and B not in json.dumps(report)
    assert not [p for p in scan["root"].iterdir() if p.name.startswith("PMC")]
    # The rule off: the pair is exported as before, and no kind is read.
    off = _export(scan, root=scan["root"].parent / "off", article_kinds=False, dry_run=True)
    assert off["exported"] == 1 and reason not in off["filtered"] and off["article_kinds"]["version"] is None
    # An explicit --include-pair still overrides it, on the record.
    forced = _export(scan, root=scan["root"].parent / "forced", include_pairs=[(A, B)], dry_run=True)
    assert forced["exported"] == 1 and forced["include_pair_overrides"] == [
        {"row": 1, "pair": [A, B], "filter_overridden": reason}]


def test_an_article_without_xml_is_never_excluded_by_kind(scan):
    (article_dir(scan["mirror"], B) / f"{B}.xml").unlink()
    report = _export(scan, dry_run=True)
    assert report["exported"] == 1 and report["article_kinds"]["articles_without_xml"] == 1
    assert report["article_kinds"]["pairs_filtered"] == 0


def test_related_article_is_matched_by_identifier_or_by_journal_volume_and_page(tmp_path):
    """REAL front matter (trimmed): the J Cell Biol "In This Issue" item
    PMC2733761.1 names its article PMC2733752.1 by `vol`/`page`/`journal-id`
    and by PMCID; the Nat Commun erratum PMC5645595.1 names PMC5645609.1."""
    fronts = json.loads((Path(__file__).parent / "fixtures" / "corpus_article_kind_fronts.json").read_text())

    def info(name, text=None):
        path = tmp_path / f"{name}.xml"
        path.write_text(text or fronts[name])
        return RSE.read_article(path)

    news, article = info("PMC2733761.1"), info("PMC2733752.1")
    assert article["place"] == {"journals": {"j cell biol", "jcellbiol", "the journal of cell biology"},
                                "volume": "186", "pages": {"555"}}
    assert RSE.related_article_link(news, article, "PMC2733761.1", "PMC2733752.1") is True
    assert RSE.related_article_link(article, news, "PMC2733752.1", "PMC2733761.1") is True       # either order
    # By PLACE alone: the same element with no identifier.
    by_place = fronts["PMC2733761.1"].replace('xlink:href="PMC2733752"', "").replace('ext-link-type="pmc"', "")
    assert "PMC2733752" not in by_place and 'vol="186" page="555"' in by_place
    placed = info("placed", by_place)
    assert [(r["journal"], r["volume"], r["page"], r["href"]) for r in placed["related"]] == [
        ("j cell biol", "186", "555", "")]
    assert RSE.related_article_link(placed, article, "PMC2733761.1", "PMC2733752.1") is True
    # ...and all three of journal, volume and page must agree.
    for right, wrong in (('vol="186"', 'vol="187"'), ('page="555"', 'page="556"'),
                         ('journal-id="J Cell Biol"', 'journal-id="J Cell Sci"')):
        assert right in by_place
        other = info("wrong", by_place.replace(right, wrong))
        assert RSE.related_article_link(other, article, "PMC2733761.1", "PMC2733752.1") is False, wrong
    erratum, corrected = info("PMC5645595.1"), info("PMC5645609.1")
    assert RSE.related_article_link(erratum, corrected, "PMC5645595.1", "PMC5645609.1") is True
    # Unrelated articles are not linked, and nothing is said when neither XML was read.
    assert RSE.related_article_link(news, corrected, "PMC2733761.1", "PMC5645609.1") is False
    assert RSE.related_article_link({"xml": False}, {"xml": False}, "PMC1.1", "PMC2.1") is None
    # The item's context shows the link even when the scan's label missed it.
    context = RSE.cross_context(placed, article, "PMC2733761.1", "PMC2733752.1",
                                {"flags": {"related_article_link": False}})
    assert context["related_article_link"] is True and context["article_types"] == ["news", "research-article"]
    assert RSE.cross_context(news, corrected, "PMC2733761.1", "PMC5645609.1", {"flags": {}})[
        "related_article_link"] is False


def test_box_orientation_reads_the_reversed_match():
    group = {"inlier_box_a": [16.8, 49.1, 153.4, 188.8], "inlier_box_b": [11.0, 38.8, 112.9, 139.9],
             "matched_frac": 0.515, "matched_frac_a": 0.516}
    # Measured on the scan (row 482965): the `_a` box only fits the scan's panel b.
    assert RSE.box_orientation(group, [155, 129], [209, 177]) == "swapped"
    assert RSE.box_orientation(group, [209, 177], [155, 129]) == "as_recorded"


def test_item_papers_handles_cross_keys_and_keeps_item_paper():
    cross = {"issue_key": f"cross:{A}:{B}:0123abcd"}
    assert RF.item_paper(cross) is None and RF.item_papers(cross) == [A, B]
    assert RF.item_papers({**cross, "papers": [B, A]}) == [B, A]
    within = {"issue_key": "within:10.1--x:IMGDUP-3", "paper": None}
    assert RF.item_paper(within) == "10.1--x" and RF.item_papers(within) == ["10.1--x"]
    assert RF.item_paper({"issue_key": "cross:10.1--x:IMGDUP-3"}) is None
    assert RF.item_papers({"issue_key": "nonsense"}) == []


def test_ingest_shows_a_cross_item_and_a_decision_exports_both_papers(scan, tmp_path):
    """The whole path in a fresh interpreter (the host binding is process-wide):
    sealed runs -> `ingest_root` into a TEMPORARY store -> a decision -> the
    review export. The XML and figures resolve as the web app's source reader
    resolves them."""
    pytest.importorskip("forensic_metascience_ai_toolkit")
    report = _export(scan)
    code = textwrap.dedent('''
        import json, sys
        from pathlib import Path
        from forensic_metascience_ai_toolkit.workbench import image_review_host
        image_review_host.configure_service()
        from forensic_metascience_ai_toolkit.extraction.jats import find_xml
        from forensic_metascience_ai_toolkit.extraction.xml_figures import xml_figures
        from metascience_observatory_image_analysis.review_workbench.local_images import ImageCatalog
        from metascience_observatory_image_analysis.review_workbench.local_image_import import ingest_root
        from metascience_observatory_image_analysis.image_forensics import review_fixture as RF
        root, db, run, item = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
        c = ImageCatalog(db)
        first = ingest_root(c, "pmc_reuse_v1", root)
        again = ingest_root(c, "pmc_reuse_v1", root)
        queue = c.reader.execute("select item,kind,detector_kind,image_type,owner,summary from image_queue "
                                 "where project='pmc_reuse_v1'").fetchall()
        with c.lock, c.db:
            c.event("pmc_reuse_v1", dict(event_id="e1", run_id=run, item=item, decision="true_issue",
                                         reviewer="tester", at="2026-11-22T00:00:00", note="", extra={}))
        c.close()
        built = RF.build_local(root, db, "pmc_reuse_v1")
        out = root.parent / "fixture.jsonl"
        exported = RF.export(root, out, corpus="pmc_reuse_v1", local_database=db, log=lambda m: None)
        figures = {}
        for paper in json.loads(queue[0][5])["papers"]:
            folder = root / paper["dir"]
            figures[paper["dir"]] = xml_figures(find_xml(folder), paper_dir=folder)
        print(json.dumps(dict(first=first["imported"], errors=first["errors"], again=again["imported"],
                              queue=[list(q[:5]) for q in queue], rows=built["rows"],
                              unjoinable=built["unjoinable"], exported=exported, figures=figures,
                              fixture=[json.loads(line) for line in out.read_text().splitlines()])))
    ''')
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH", "")])),
           "METASCIENCE_IMAGE_REVIEW_DB": str(tmp_path / "scratch-image-review.sqlite3"),
           "METASCIENCE_WORKBENCH_DB": str(tmp_path / "scratch-workbench.sqlite3")}
    item_id = report["example_item_ids"][0]
    p = subprocess.run([sys.executable, "-c", code, str(scan["root"]), str(tmp_path / "images.sqlite3"),
                        report["run_ids"][0], item_id], capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["first"] == 1 and out["errors"] == [] and out["again"] == 0
    # In the queue as a cross-paper item, typed from the scan's own classes.
    assert out["queue"] == [[item_id, "cross", "cross_paper_image_reuse", "Microscopy", A]]
    assert not out["unjoinable"]
    (row,) = out["rows"]
    assert row["papers"] == [A, B] and row["paper"] == A and row["kind"] == "cross_paper_image_reuse"
    assert row["decision"] == "true_issue" and row["members_resolved"] is True
    assert row["parent_keys"] == [f"{A}:pmc:a-g001.jpg", f"{B}:pmc:b-g001.jpg"]
    assert out["exported"]["joined"] == 1 and out["exported"]["papers"] == 2
    assert out["fixture"][0]["papers"] == [A, B]
    # The web app's figure reader finds each article's figure beside its XML.
    for article in (A, B):
        graphic = out["figures"][article][0]["graphics"][0]
        assert graphic["relpath"] == FIGURES[article][0] and graphic["status"] == "available"
        assert out["figures"][article][0]["label"] == "Figure 1"


def test_cli_verb_reports_a_dry_run(scan):
    from typer.testing import CliRunner
    from metascience_observatory_image_analysis import cli
    result = CliRunner().invoke(cli.app, [
        "reuse-scan-export", str(scan["scan"]), "--mirror", str(scan["mirror"]),
        "--review-root", str(scan["root"]), "--dry-run", "--include-pair", f"{A},{C}"])
    assert result.exit_code == 0, result.output
    assert '"exported": 2' in result.output and not scan["root"].exists()
    bad = CliRunner().invoke(cli.app, ["reuse-scan-export", str(scan["scan"]), "--dry-run", "--include-pair", A])
    assert bad.exit_code != 0


def _other_confirmer(scan, tmp_path, **group_changes):
    """Rows of another confirmer over the same scan table: its own rows, labels and crops."""
    other = tmp_path / "other"
    (other / "crops").mkdir(parents=True)
    rng = np.random.default_rng(11)
    for n in (0, 1):
        cv2.imwrite(str(other / "crops" / f"{n}.png"), rng.integers(0, 255, (80, 120, 3), dtype=np.uint8))
    group = {"tier": 4, "kind": "transformed_match", "evidence": True, "engine": "loma_r", "source_side": "a",
             "n_inliers": 41, "n_inliers_raw": 55, "n_inliers_text": 47, "inlier_ratio": 0.9, "scale": 1.1,
             "rotation_deg": 3.0, "flip": True, "matched_frac": 0.3, "matched_frac_a": 0.35,
             "inlier_box_a": [5.0, 6.0, 60.0, 50.0], "inlier_box_b": [20.0, 10.0, 80.0, 60.0],
             "translation_frac": 0.2, "affine": [[1.1, -0.05, 12.0], [0.05, 1.1, 3.0]],
             "gates": {"text": True, "edge_px": 5.0}}
    group.update(group_changes)
    rows = [{"row": 9001, "a": 0, "b": 1, "stratum": "blot", "outcome": "hit_tier4",
             "independent": {"tier3": [], "tier4": [group], "tier6": []}, "shape_a": [80, 120], "shape_b": [80, 120]}]
    (other / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    flags = {"byte_identical_file": False, "identical_panel_pixels": False, "scanned_archive_same_journal": False,
             "related_article_link": False, "primary": "no_known_link"}
    (other / "labels.jsonl").write_text(json.dumps({"row": 9001, "a": 0, "b": 1, "flags": flags}) + "\n")
    return {"rows_file": other / "rows.jsonl", "labels_file": other / "labels.jsonl", "crops_dir": other / "crops",
            "selection_family": "cross:reuse_scan_loma", "matcher": "LoMa-R", "project": "pmc_reuse_loma_v1",
            "root": tmp_path / "review" / "pmc_reuse_loma_v1"}


def test_rows_of_another_confirmer_seal_their_affine_family_and_no_model_triage(scan, tmp_path):
    options = _other_confirmer(scan, tmp_path)
    root = options["root"]
    report = _export(scan, **options)
    assert report["exported"] == 1 and report["affine_recorded"] == 1 and report["model_triaged"] == 0
    assert report["selection_family"] == "cross:reuse_scan_loma" and report["rows_file"].endswith("rows.jsonl")
    run = Archive(root).run(report["run_ids"][0])
    assert run["selection_family"] == "cross:reuse_scan_loma" and run["scope_key"] == "cross:reuse_scan_loma:0"
    assert digest({k: v for k, v in run.items() if k != "sealed_digest"}) == run["sealed_digest"]
    (item,) = run["items"]
    stats = item["measurements"]
    assert stats["engine"] == "loma_r" and stats["affine_recorded"] is True
    assert stats["affine"] == [[1.1, -0.05, 12.0], [0.05, 1.1, 3.0]] and stats["flip"] is True
    assert stats["box_orientation"] == "as_recorded" and stats["n_inliers"] == 41 and stats["n_inliers_raw"] == 55
    assert stats["inlier_box_b"] == [20.0, 10.0, 80.0, 60.0] and stats["panel_px_a"] == [120, 80]
    # The scan's own triage has a call for ITS row 1; none of it may attach to these rows.
    assert item["model_triage"] == [] and item["panels"][0]["scan_panel"] == 0
    # The crop sealed is the other confirmer's, not the scan's.
    assert (root / A / "reuse_scan_panels" / "p0.png").read_bytes() == (options["crops_dir"] / "0.png").read_bytes()
    assert run["provenance"].get("scan_matcher") == "LoMa-R" or "LoMa-R" in json.dumps(run)
    # The project Dan already has is untouched by this export.
    assert not scan["root"].exists()


@pytest.mark.parametrize("change", [{"source_side": None}, {"affine": [[1.0, 0.0], [0.0, 1.0]]},
                                    {"affine": [[1.0, 0.0, float("nan")], [0.0, 1.0, 0.0]]}])
def test_an_affine_without_a_named_source_or_a_usable_matrix_is_not_sealed(scan, tmp_path, change):
    options = _other_confirmer(scan, tmp_path, **change)
    report = _export(scan, **options)
    assert report["exported"] == 1 and report["affine_recorded"] == 0
    (item,) = Archive(options["root"]).run(report["run_ids"][0])["items"]
    assert item["measurements"]["affine_recorded"] is False and "affine" not in item["measurements"]


def _rows(scan, keep, **change):
    path = scan["scan"] / "confirm.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps({**r, **change.get(str(r["row"]), {})}) + "\n" for r in rows if r["row"] in keep))


def test_a_fuzzy_pair_with_a_blot_panel_is_counted_and_never_exported(scan):
    # Row 4 pairs panels 5 and 6, both typed Blots; rows 5 and 6 (which made panel 5
    # furniture) are removed, so no other filter withholds it.
    _rows(scan, {1, 2, 3, 4, 7})
    report = _export(scan, dry_run=True)
    assert report["filtered"]["blot_fuzzy_match"] == 1 and report["filtered"]["panel_matched_to_many_papers"] == 0
    assert report["exported"] == 1 and report["exported"] + report["filtered_total"] == report["pairs_read"]
    # Counts only: the report does not name the pair.
    assert F not in json.dumps(report) and G not in json.dumps(report)


def test_a_mixed_blot_pair_is_treated_as_blot(scan):
    table = dict(np.load(scan["scan"] / "panels.npz"))
    table["panel_cls"] = np.asarray([2, 0, 2, -1, -1, 0, 0, 0, 0], np.int8)     # B becomes Blots: A x B is mixed
    np.savez(scan["scan"] / "panels.npz", **table)
    report = _export(scan, dry_run=True)
    assert report["exported"] == 0 and report["filtered"]["blot_fuzzy_match"] == 1


@pytest.mark.parametrize("route", ["exact_pixels", "near_exact"])
def test_a_row_of_the_exact_route_passes_the_blot_filter(scan, route):
    _rows(scan, {1, 2, 3, 4, 7}, **{"4": {"exact_route": route}})
    report = _export(scan, dry_run=True)
    assert report["filtered"]["blot_fuzzy_match"] == 0 and report["exported"] == 2


def test_rows_the_confirmer_never_measured_are_named_and_never_read_as_a_miss(scan):
    """Unreadable crops, a matcher crash and a refusal are UNCHECKED pairs,
    not `not_confirmed`; a retried row counts once, as its last outcome."""
    path = scan["scan"] / "confirm.jsonl"
    extra = [{"row": 8, "a": 1, "b": 3, "outcome": "pixels_unavailable"},
             {"row": 9, "a": 1, "b": 4, "outcome": "matcher_error:ValueError"},
             {"row": 10, "a": 2, "b": 3, "outcome": "refused:low_texture"},
             {"row": 11, "a": 2, "b": 4, "outcome": "pixels_unavailable"},
             {"row": 11, "a": 2, "b": 4, "outcome": "miss"}]          # the retry supersedes it
    with open(path, "a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in extra))
    report = _export(scan)
    assert report["pairs_read"] == 11 and report["pairs_confirmed"] == 6 and report["pairs_not_checked"] == 3
    assert {k: report["filtered"][k] for k in ("not_confirmed", "pixels_unavailable", "matcher_error",
                                               "matcher_refused")} == {
        "not_confirmed": 2, "pixels_unavailable": 1, "matcher_error": 1, "matcher_refused": 1}
    assert report["exported"] + report["filtered_total"] == report["pairs_read"]
    run = json.loads((scan["root"] / ".analysis_runs/runs" / f"{report['run_ids'][0]}.json").read_text())
    assert run["coverage"]["scan_pairs_not_checked"] == 3


class _Table:
    """A scan table of four panels: two versions of one PMCID and two others."""
    keys = ["PMC1000001.1/a.jpg", "PMC1000001.2/a.jpg", "PMC1000002.1/b.jpg", "PMC1000003.1/c.jpg"]

    def article(self, p):
        return self.keys[p].split("/", 1)[0]

    def paper(self, p):
        return self.article(p).split(".", 1)[0]

    def panel_type(self, p):
        return "Microscopy"


def test_two_versions_of_one_pmcid_are_one_paper():
    flags = {"byte_identical_file": False, "identical_panel_pixels": False,
             "scanned_archive_same_journal": False}
    rows = [{"row": 1, "a": 0, "b": 1, "outcome": "hit_tier4", "exact_route": "x"},
            {"row": 2, "a": 0, "b": 2, "outcome": "hit_tier4"},
            {"row": 3, "a": 1, "b": 3, "outcome": "hit_tier4"}]
    labels = {r["row"]: {"flags": flags} for r in rows}
    keep, counts, _ = RSE.classify(rows, labels, _Table())
    assert counts["same_article"] == 1 and [r["row"] for r in keep] == [2, 3]
    # v1 and v2 of PMC1000001 matched to PMC1000002 and PMC1000003 is TWO other papers, not three.
    assert counts["panel_matched_to_many_papers"] == 0


def test_a_same_size_file_with_other_bytes_is_copied_again(tmp_path):
    source, destination = tmp_path / "source.xml", tmp_path / "out" / "copy.xml"
    source.write_bytes(b"version one")
    assert RSE._copy(source, destination) == len(b"version one")
    assert RSE._copy(source, destination) == 0                       # same bytes: nothing to do
    source.write_bytes(b"version two")                                # rewritten in place, same length
    assert RSE._copy(source, destination) == len(b"version two")
    assert destination.read_bytes() == b"version two"

"""The image review item feed: one item per judgement, captions and PDF
targets attached, decisions persisted where the benchmark reads them."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from metascience_observatory_image_analysis import image_review as IR
from metascience_observatory_image_analysis.review_io import image_issue_decisions


def _paper(root: Path, name: str, groups: list[dict], captions: dict | None = None,
           cross: list[dict] | None = None) -> Path:
    d = root / name
    (d / "panels" / "review").mkdir(parents=True)
    (d / "figures").mkdir()
    (d / "image_duplication_findings.json").write_text(json.dumps({
        "success": True, "duplicate_groups": groups, "n_duplicate_groups": len(groups)}))
    (d / "figures" / "figures.json").write_text(json.dumps({
        "success": True, "figures": [{"label": k, "caption": v, "page": 3}
                                     for k, v in (captions or {}).items()]}))
    (d / "panels" / "review" / "review_manifest.json").write_text(json.dumps({
        "groups": [{"group_index": i + 1, "kind": g["kind"], "panels": g["panels"],
                    "exhibit_png": f"panels/review/group{i + 1:02d}_x.png"}
                   for i, g in enumerate(groups)]}))
    if cross is not None:
        (d / "panels" / "review" / "cross_paper_matches.json").write_text(
            json.dumps({"matches": cross}))
    # Explicit source roles: an absent index does not establish main vs SI.
    uids = {u for g in groups for u in g.get("panels", [])}
    uids.update(m.get("this_side", {}).get("panel_uid", "") for m in cross or [])
    (d / "panels/panel_index.json").write_text(json.dumps({"panels": [
        {"uid": u, "doc": u.split(":")[0], "doc_role": "main"} for u in uids if u]}))
    (d / "metadata.json").write_text(json.dumps({"title": f"Paper {name}", "doi": name.replace("--", "/", 1)}))
    return d


def _group(kind="transformed_match", uids=("p.pdf:xref1", "p.pdf:xref2"), **stats):
    st = {"n_inliers": 120, "matched_frac": 0.4, "rotation_deg": 90.0, "flip": True,
          "grain_residual_r": 0.7, **stats}
    return {"kind": kind, "duplication_evidence": True, "panels": list(uids),
            "figure_labels": ["Figure 1", "Figure 6"], "spans_figures": True,
            "placements": {uids[0]: [{"page": 2, "bbox": [50, 100, 250, 300], "figure_label": "Figure 1"}],
                           uids[1]: [{"page": 9, "bbox": [60, 110, 260, 310], "figure_label": "Figure 6"}]},
            "match_stats": st, "sentence": "A panel of Figure 1 recurs in Figure 6.",
            "adjudication": {"verdict": "unexplained", "category": "none",
                             "explanation": "captioned as different tumours"}}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    a = _paper(root, "10.1--a", [_group()],
               captions={"Figure 1": "Tumours at baseline.", "Figure 6": "Tumours after treatment."})
    b = _paper(root, "10.1--b", [], captions={"Figure 3": "EGFP after 24 h."},
               cross=[{"kind": "cross_paper_image_reuse", "reuse_evidence": True,
                       "direction": {"later": "10.1--b"},
                       "this_side": {"paper_dir": str(root / "10.1--b"), "paper_key": "10.1--b",
                                     "panel_uid": "b.pdf:xref5", "image_relpath": "panels/xref5.png",
                                     "pages": [5], "figure_labels": ["Figure 3"]},
                       "other_side": {"paper_dir": str(root / "10.1--a"), "paper_key": "10.1--a",
                                      "panel_uid": "p.pdf:xref1", "image_relpath": "panels/xref1.png",
                                      "pages": [2], "figure_labels": ["Figure 1"]},
                       "measurements": {"n_inliers": 31, "rotation_deg": 3.8, "scale": 0.37,
                                        "matched_frac": 0.5}}])
    return root, a, b


class TestBuildItems:
    @pytest.mark.parametrize('coverage, expected', [
        ({'n_skipped': {'unreadable_container': 1}}, 'incomplete'),
        ({'n_skipped': {'inline_image': 2}}, 'incomplete'),
        ({'n_skipped': {'lfs_stub': 1}}, 'incomplete'),
        ({'documents': [{'error': 'PDF unreadable'}]}, 'incomplete'),
        ({'clone_coverage': [{'searched': True, 'complete': False}]}, 'incomplete'),
        ({'tiers_not_run': ['copy_move disabled']}, 'incomplete'),
        ({'n_skipped': {'tiny': 2}}, 'unknown'),
        ({}, 'unknown'),
    ])
    def test_queue_coverage_includes_extraction_gaps(self, project, coverage, expected):
        root, paper, _ = project
        findings = json.loads((paper/'image_duplication_findings.json').read_text())
        findings.update(coverage)
        item = IR._within_items(paper, False, [], root=root, findings=findings)[0]
        assert item['coverage_status'] == expected

    def test_video_revision_reaches_the_feed(self, project):
        root, a, _ = project
        path = a / "panels/review/review_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["groups"][0].update(video_mp4="panels/review/match.mp4",
            video_render={"revision": 2, "citation_sha": "citation-hash"})
        path.write_text(json.dumps(manifest))
        within = next(i for i in IR.build_items(root, materialise=False, include_candidates=True)["items"] if i["kind"] == "within")
        assert within["video_revision"] == "2-citation-hash"

    def test_one_item_per_judgement_with_captions_and_targets(self, project):
        root, a, b = project
        out = IR.build_items(root, materialise=False, include_candidates=True)
        assert out["counts"] == {"items": 2, "within": 1, "cross": 1, "cleared": 0,
                                 "unexplained": 1, "decided": 0, "papers": 2}
        within = next(i for i in out["items"] if i["kind"] == "within")
        assert within["id"] == "within:10.1--a:IMGDUP-1"
        assert within["rank"]["score"] == 6 and within["adjudication"]["verdict"] == "unexplained"
        # Captions verbatim, keyed by figure, for BOTH panels.
        assert within["panels"][0]["caption"] == "Tumours at baseline."
        assert within["panels"][1]["caption"] == "Tumours after treatment."
        # One pdf_bbox target per placement, boxed, the shape PdfPane jumps to.
        t = within["targets"]
        assert [x["page"] for x in t] == [2, 9]
        assert t[0]["kind"] == "pdf_bbox" and t[0]["confidence"] == "bbox"
        assert t[0]["boxes"][0]["x1"] == 250 and t[0]["boxes"][0]["tid"] == t[0]["id"]
        assert within["exhibit"] == "panels/review/group01_x.png"

    def test_cross_items_are_deduped_and_carry_both_captions(self, project):
        root, a, b = project
        out = IR.build_items(root, materialise=False, include_candidates=True)
        cross = next(i for i in out["items"] if i["kind"] == "cross")
        assert cross["id"].startswith("cross:10.1--a:10.1--b:")
        assert {p["paper_dir"] for p in cross["panels"]} == {"10.1--a", "10.1--b"}
        assert cross["panels"][0]["caption"] == "EGFP after 24 h."
        assert cross["panels"][1]["caption"] == "Tumours at baseline."
        assert cross["rank"]["score"] >= 3
        # A PMC-style side with pages but no bbox gets a page-only target.
        assert all(t["confidence"] == "page" for t in cross["targets"])

    def test_ranking_puts_the_stronger_item_first(self, project):
        root, a, b = project
        out = IR.build_items(root, materialise=False, include_candidates=True)
        assert out["items"][0]["kind"] == "within"      # score 6 beats 3


class TestDecisions:
    def test_within_decision_lands_where_the_benchmark_reads(self, project):
        root, a, b = project
        IR.write_decision(root, "within:10.1--a:IMGDUP-1", "true_issue", "dan", "two conditions")
        assert image_issue_decisions(a) == {"IMGDUP-1": "true_issue"}
        stored = json.loads((a / "review.json").read_text())["issues"]["image:IMGDUP-1"]
        assert stored["reviewer"] == "dan" and stored["note"] == "two conditions" and stored["at"]
        out = IR.build_items(root, materialise=False, include_candidates=True)
        w = next(i for i in out["items"] if i["kind"] == "within")
        assert w["decision"]["decision"] == "true_issue" and out["counts"]["decided"] == 1

    def test_cross_decision_lands_in_both_papers_and_the_ledger(self, project):
        root, a, b = project
        out = IR.build_items(root, materialise=False, include_candidates=True)
        cross = next(i for i in out["items"] if i["kind"] == "cross")
        IR.write_decision(root, cross["id"], "unsure", "dan")
        h = cross["id"].rsplit(":", 1)[1]
        for d in (a, b):
            rv = json.loads((d / "review.json").read_text())
            assert rv["issues"][f"image:XPAPER-{h}"]["decision"] == "unsure"
        ledger = (root / IR.LEDGER).read_text().splitlines()
        assert json.loads(ledger[-1])["item"] == cross["id"]
        again = IR.build_items(root, materialise=False, include_candidates=True)
        c2 = next(i for i in again["items"] if i["kind"] == "cross")
        assert c2["decision"]["decision"] == "unsure"

    def test_bad_decisions_and_missing_reviewers_are_refused(self, project):
        root, a, b = project
        with pytest.raises(ValueError):
            IR.write_decision(root, "within:10.1--a:IMGDUP-1", "meh", "dan")
        with pytest.raises(ValueError):
            IR.write_decision(root, "within:10.1--a:IMGDUP-1", "unsure", "  ")
        with pytest.raises(ValueError):
            IR.write_decision(root, "nonsense", "unsure", "dan")


def test_page_only_placement_gets_its_box_from_the_pdf_by_xref(tmp_path):
    """The cross-paper index knows the page but not the box; PyMuPDF recovers
    it from the xref in the panel uid, in the same top-left points the
    within-paper placements use, and the target becomes a bbox target that
    says where the box came from."""
    fitz = pytest.importorskip("fitz")
    from PIL import Image
    import io
    paper = tmp_path / "10.1--x"
    paper.mkdir()
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (200, 30, 30)).save(buf, format="PNG")
    doc = fitz.open()
    page = doc.new_page(width=500, height=700)
    page.insert_image(fitz.Rect(120, 300, 320, 450), stream=buf.getvalue())
    doc.save(paper / "10.1--x.pdf")
    xref = doc[0].get_images(full=True)[0][0]
    doc.close()
    from metascience_observatory_image_analysis.image_review import fill_bboxes_from_pdf, _targets
    panel = {"uid": f"10.1--x:xref{xref}", "paper_dir": "10.1--x",
             "placements": [{"page": 1, "bbox": None, "figure_label": "Figure 3"}]}
    item = {"id": "cross:10.1--x:10.2--y:abc", "panels": [panel],
            "papers": [{"dir": "10.1--x", "path": str(paper), "pdf": "10.1--x.pdf"}]}
    item["targets"] = _targets(item["id"], item["panels"])
    assert item["targets"][0]["confidence"] == "page"
    notes: list = []
    assert fill_bboxes_from_pdf([item], notes) == 1
    bb = panel["placements"][0]["bbox"]
    assert [round(v) for v in bb] == [120, 300, 320, 450]
    assert panel["placements"][0]["bbox_source"] == "pymupdf_xref"
    assert item["targets"][0]["confidence"] == "bbox"
    assert item["targets"][0]["boxes"][0]["y0"] == pytest.approx(300)
    # a uid with no xref, or a paper with no PDF, is left alone -- no guess
    other = {"id": "within:10.1--x:IMGDUP-1",
             "panels": [{"uid": "10.1--x:pmc-fig2", "paper_dir": "10.1--x",
                         "placements": [{"page": 2, "bbox": None}]}],
             "papers": [{"dir": "10.1--x", "path": str(paper), "pdf": None}]}
    other["targets"] = _targets(other["id"], other["panels"])
    assert fill_bboxes_from_pdf([other], notes) == 0
    assert other["targets"][0]["confidence"] == "page"


class TestTheManifestJoin:
    def test_exhibits_join_on_findings_index_when_present(self, tmp_path):
        """A cleared first group used to be handed the real finding's exhibit."""
        root = tmp_path / "proj"; root.mkdir()
        cleared = _group(); cleared["duplication_evidence"] = False
        real = _group(uids=("p.pdf:xref3", "p.pdf:xref4"))
        d = _paper(root, "10.1--c", [cleared, real])
        (d / "panels" / "review" / "review_manifest.json").write_text(json.dumps({
            "groups": [{"group_index": 1, "findings_index": 2, "kind": "transformed_match",
                        "panels": real["panels"], "exhibit_png": "panels/review/group01_x.png",
                        "exhibit_gate": "failed",
                        "measurements": {"n_inliers": 120,
                                         "control": {"overlap_r": 0.9, "control_r": 0.88, "lift": 0.02,
                                                     "agree_frac": 0.7, "agree_share": 0.6,
                                                     "lift_in_blob": 0.02, "note": "", "code_sha": "x"}}}]}))
        out = IR.build_items(root, materialise=False, include_candidates=True)
        items = {i["source_id"]: i for i in out["items"] if i["paper"]["dir"] == "10.1--c"}
        assert items["IMGDUP-2"]["exhibit"] == "panels/review/group01_x.png"
        assert items["IMGDUP-1"]["exhibit"] is None
        # the manifest's control reaches the item and the rank
        assert items["IMGDUP-2"]["measurements"]["control"]["lift"] == 0.02
        assert items["IMGDUP-2"]["rank"]["lookalike"] is True
        assert items["IMGDUP-2"]["exhibit_gate"] == "failed"

    def test_an_old_manifest_without_findings_index_still_joins(self, project):
        root, a, b = project
        within = next(i for i in IR.build_items(root, materialise=False, include_candidates=True)["items"] if i["kind"] == "within")
        assert within["exhibit"] == "panels/review/group01_x.png"
        assert within["rank"]["lookalike"] is False and within["exhibit_gate"] is None


class TestTheFeedCacheNoticesARebuild:
    def test_a_newer_manifest_invalidates_the_cache(self, project):
        root, a, b = project
        IR.write_cache(root, materialise=False)
        assert IR.read_cache(root) is not None
        man = a / "panels" / "review" / "review_manifest.json"
        import os, time
        t = time.time() + 5
        os.utime(man, (t, t))
        assert IR.read_cache(root) is None

    def test_a_cache_with_no_stamp_is_refused_once(self, project):
        root, a, b = project
        IR.write_cache(root, materialise=False)
        p = root / IR.CACHE
        obj = json.loads(p.read_text()); obj.pop("manifest_stamp", None)
        p.write_text(json.dumps(obj))
        assert IR.read_cache(root) is None


def test_placements_of_passes_box_occurrence_kind_and_subfigure_through():
    """The manifest now carries them (`review_media._placements`); the item
    builder must hand them to `enrich_panel`, whose sidecar lookup joins on
    `occurrence_id` and the parent box."""
    rec = {"page": 3, "figure_label": "Figure 2", "bbox": [1, 2, 3, 4], "occurrence_id": "occ-9",
           "bbox_kind": "stream_exact", "subfigure": {"status": "observed", "raw": "B", "normalized": "B"}}
    out = IR._placements_of({"panels": ["p.pdf:xref1"], "placements": {"p.pdf:xref1": [rec]}}, "p.pdf:xref1")
    assert out == [{**rec, "bbox": [1.0, 2.0, 3.0, 4.0]}]
    # Tier-one LIST placements pass the same keys through.
    out = IR._placements_of({"panels": ["p.pdf:xref1"], "placements": [{**rec, "panel_id": "xref1"}]}, "p.pdf:xref1")
    assert out[0]["occurrence_id"] == "occ-9" and out[0]["subfigure"]["normalized"] == "B"

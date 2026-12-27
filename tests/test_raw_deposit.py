"""Figure panel x authors' raw supplement image: the label reading.

Annotation only (Dan, 2026-12-03): nothing here may clear a pair. The
synthetic figure mirrors fphar.2022.870699 Figure 3A: a group header over a
drawn rule ("Sham" / "AB"), sub-headers ("Veh" / "LQ") and a vertical row
label ("Perivascular").
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from metascience_observatory_image_analysis.image_forensics import raw_deposit as rd
from metascience_observatory_image_analysis.review_workbench import supplement_source

VOCAB = frozenset({"sham", "ab", "veh", "lq", "perivascular", "interstitial"})


def test_name_tokens_drop_numbers_stopwords_and_letters():
    assert rd.name_tokens("Sham+LQ perivascular.jpg") == ["sham", "lq", "perivascular"]
    assert rd.name_tokens("KO-AB+Veh 40X.jpg") == ["ko", "ab", "veh", "40x"]
    assert rd.name_tokens("Figure 4.C Bax.jpg") == ["bax"]


# Word boxes as `(word, box, span)`; four 100x100 panels at columns 100/220
# and 340/460, rows 100 and 220. "Sham" spans columns 1-2 through its rule,
# "AB" columns 3-4 (y 35-50); sub-headers sit at y 70-85, the same gap
# relative to the panel as on fphar Figure 3 (46 px on 233 px panels).
_WORDS = [
    ("sham", (150, 35, 190, 50), (100, 35, 320, 50)),
    ("ab", (390, 35, 410, 50), (340, 35, 560, 50)),
    ("veh", (140, 70, 170, 85), (140, 70, 170, 85)),
    ("lq", (260, 70, 280, 85), (260, 70, 280, 85)),
    ("veh", (380, 70, 410, 85), (380, 70, 410, 85)),
    ("lq", (500, 70, 520, 85), (500, 70, 520, 85)),
    ("perivascular", (40, 100, 55, 200), (40, 100, 55, 200)),
    ("interstitial", (40, 220, 55, 320), (40, 220, 55, 320)),
]


def test_panel_labels_take_column_headers_through_the_rule_and_the_row_label():
    # Row 2, column 4 (AB / LQ / Interstitial): the header band is reached
    # through the row-1 panel above it, the row label through three panels.
    labels = rd.panel_labels(_WORDS, VOCAB, (220, 460, 320, 560))
    assert labels == {"inside": [], "above": ["ab", "lq"], "left": ["interstitial"]}
    labels = rd.panel_labels(_WORDS, VOCAB, (100, 220, 200, 320))
    assert labels == {"inside": [], "above": ["lq", "sham"], "left": ["perivascular"]}


def test_bar_span_widens_a_group_header_only_through_the_rule_below_it():
    dark = np.zeros((120, 600), bool)
    dark[40:44, 100:320] = True                 # the rule under "Sham"
    sham = (150.0, 20.0, 190.0, 35.0)
    assert rd._bar_span(dark, sham) == (100.0, 20.0, 320.0, 35.0)
    # A sub-header BELOW the rule must not inherit it.
    veh = (140.0, 50.0, 170.0, 65.0)
    assert rd._bar_span(dark, veh) == veh
    # A thick dark block is picture content, not a rule.
    blob = np.zeros((120, 600), bool)
    blob[40:80, 100:320] = True
    assert rd._bar_span(blob, sham) == sham


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    pytest.skip("no TrueType font to draw the synthetic figure")


def _figure(path: Path):
    """Sham | AB over Veh Drug | Veh Drug, rows Perivascular / Interstitial."""
    font = _font(26)
    im = Image.new("RGB", (760, 560), "white")
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(0)
    cols = [100, 260, 420, 580]
    for r0 in (110, 330):
        for c0 in cols:
            tex = rng.integers(170, 230, (200, 150, 3), dtype=np.uint8)
            tex[..., 2] = 60                    # yellowish tissue, light
            im.paste(Image.fromarray(tex), (c0, r0))
    d.text((150, 8), "Sham", fill="black", font=font)
    d.text((475, 8), "AB", fill="black", font=font)
    d.rectangle((100, 44, 410, 48), fill="black")
    d.rectangle((420, 44, 730, 48), fill="black")
    # "Drug", not fphar's "LQ": Tesseract misses "LQ" in DejaVu Bold.
    for c0, word in zip(cols, ("Veh", "Drug", "Veh", "Drug")):
        d.text((c0 + 50, 66), word, fill="black", font=font)
    for r0, word in ((110, "Perivascular"), (330, "Interstitial")):
        lab = Image.new("RGB", (200, 40), "white")
        ImageDraw.Draw(lab).text((5, 4), word, fill="black", font=font)
        im.paste(lab.rotate(90, expand=True), (40, r0))
    im.save(path)
    return {(row, col): (r0, c0, r0 + 200, c0 + 150)
            for row, r0 in enumerate((110, 330)) for col, c0 in enumerate(cols)}


needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None or rd.ocr_engine() is None,
                                     reason="tesseract is not installed")


@needs_tesseract
def test_check_labels_agrees_differs_and_names_same_label_files(tmp_path):
    boxes = _figure(tmp_path / "fig.png")
    names = ["Sham+Drug perivascular.jpg", "AB+Veh interstitial.jpg",
             "KO Sham+Drug perivascular.jpg", "Sham+Veh perivascular.jpg"]
    vocab = rd.deposit_vocabulary({n: {"original_name": n} for n in names})
    ok = rd.check_labels("Sham+Drug perivascular.jpg", tmp_path / "fig.png", boxes[(0, 1)], vocab, names)
    assert ok["status"] == "agree", ok
    assert ok["panel_tokens"] == ["sham", "drug", "perivascular"]
    # "KO" is never printed, so the KO file reads the same: named, not hidden.
    assert ok["same_label_files"] == ["KO Sham+Drug perivascular.jpg"]
    assert "cannot say which" in ok["sentence"]
    # The raw file says Sham/Veh, the panel sits under Sham/Drug: a contradiction.
    bad = rd.check_labels("Sham+Veh perivascular.jpg", tmp_path / "fig.png", boxes[(0, 1)], vocab, names)
    assert bad["status"] == "labels_differ", bad
    assert "check that the raw image belongs" in bad["sentence"]
    ab = rd.check_labels("AB+Veh interstitial.jpg", tmp_path / "fig.png", boxes[(1, 2)], vocab, names)
    assert ab["status"] == "agree", ab


def test_check_labels_without_ocr_confirms_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(rd, "ocr_engine", lambda: None)
    out = rd.check_labels("Sham+LQ.jpg", tmp_path / "missing.png", (0, 0, 10, 10), VOCAB)
    assert out["status"] == "ocr_unavailable"
    assert "could not be read" in out["sentence"]


def _paper(tmp_path: Path, words):
    paper = tmp_path / "10.1--x"
    (paper / "panels").mkdir(parents=True)
    Image.new("L", (600, 400), 255).save(paper / "panels" / "xref9.png")
    files = [{"filename": "10.1--x_supplementary_info_7_Sham_LQ.jpg", "original_name": "Sham+LQ.jpg",
              "extracted_from": "10.1--x_supplementary_info_1_DataSheet1.zip",
              "provider": "europepmc_supplements"},
             {"filename": "10.1--x_supplementary_info_8_AB_Veh.jpg", "original_name": "AB+Veh.jpg",
              "extracted_from": "10.1--x_supplementary_info_1_DataSheet1.zip",
              "provider": "europepmc_supplements"}]
    (paper / "10.1--x_supplementary_info.json").write_text(json.dumps({"files": files}))
    index = [{"uid": "10.1--x.pdf:xref9", "panel_id": "xref9", "image_relpath": "panels/xref9.png",
              "width": 600, "height": 400},
             {"uid": "10.1--x.pdf:xref9-seg2", "panel_id": "xref9-seg2", "parent_panel_id": "xref9",
              "crop_box": [100, 220, 200, 320], "image_relpath": ""}]
    (paper / "panels" / "panel_index.json").write_text(json.dumps(index))
    return paper


def test_scan_writes_the_sidecar_and_the_viewer_reads_it(tmp_path, monkeypatch):
    paper = _paper(tmp_path, _WORDS)
    monkeypatch.setattr(rd, "ocr_engine", lambda: "tesseract test")
    monkeypatch.setattr(rd, "figure_words", lambda path: _WORDS)
    raw = "supplement:media:10.1--x_supplementary_info_7_Sham_LQ.jpg"
    fig = "10.1--x.pdf:xref9-seg2"
    result = {"history_run_id": "ar_1",
              "duplicate_groups": [{"kind": "transformed_match", "duplication_evidence": True,
                                    "panels": [fig, raw]}]}
    summary = rd.scan(paper, result)
    assert summary["by_status"] == {"agree": 1}
    side = json.loads((paper / rd.SIDECAR).read_text())
    entry = side["pairs"][rd.pair_key(raw, fig)]
    assert entry["extracted_from"] == "DataSheet1.zip"
    assert entry["crop_box"] == [100, 220, 200, 320]
    # The group itself is untouched: annotation only.
    assert result["duplicate_groups"][0]["duplication_evidence"] is True
    assert result["duplicate_groups"][0]["kind"] == "transformed_match"

    item = {"panels": [{"uid": fig, "paper_dir": paper.name, "crop_box": [100, 220, 200, 320]},
                       {"uid": raw, "paper_dir": paper.name, "crop_box": None}]}
    supplement_source.annotate(item, [str(tmp_path)])
    assert item["panels"][1]["source_file"]["original_name"] == "Sham+LQ.jpg"
    assert item["panels"][1]["source_file"]["extracted_from"] == "DataSheet1.zip"
    assert "source_file" not in item["panels"][0]
    assert item["raw_label_check"]["status"] == "agree"

    # Another crop of the same uid (a re-split) is not this reading.
    other = {"panels": [{"uid": fig, "paper_dir": paper.name, "crop_box": [0, 0, 50, 50]},
                        {"uid": raw, "paper_dir": paper.name}]}
    supplement_source.annotate(other, [str(tmp_path)])
    assert "raw_label_check" not in other


def test_scan_without_a_supplement_manifest_writes_nothing(tmp_path):
    paper = tmp_path / "p"
    paper.mkdir()
    assert rd.scan(paper, {"duplicate_groups": []})["status"] == "no_supplement_manifest"
    assert not (paper / rd.SIDECAR).exists()

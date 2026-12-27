from pathlib import Path
import runpy
from metascience_observatory_image_analysis.image_forensics.reuse_paths import ReusePaths
import os
import pytest


def test_inventory_counts_hardlinks_and_flags_missing_results(tmp_path):
    inventory = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/evaluation_inventory.py")
    )["inventory"]
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "baseline.json").write_text('{"run":"baseline-id"}')
    datasets = tmp_path / "datasets"
    for name in ("baseline-id", "other-id", "missing-id"):
        run = datasets / name
        run.mkdir(parents=True)
        (run / "run.json").write_text('{"dataset":"example"}')
        if name != "missing-id":
            (run / "results.jsonl").write_text(
                '{"status":"completed","case_id":"sample","predicted":true}\n'
            )
    pdf = datasets / "baseline-id/input.pdf"
    pdf.write_bytes(b"synthetic")
    (datasets / "other-id/input.pdf").hardlink_to(pdf)
    data = inventory(datasets, gate)
    rows = {r["run"]: r for r in data["runs"]}
    assert rows["baseline-id"]["references"] == ["baseline.json"]
    assert rows["other-id"]["disposition"] == "review"
    assert rows["other-id"]["same_case_status_and_prediction"] == ["baseline-id"]
    assert rows["missing-id"]["incomplete_inventory"] and data["errors"]
    assert (
        sum(r["allocated_bytes"]["case_pdf"] for r in rows.values()) == pdf.stat().st_blocks * 512
    )
    assert pdf.read_bytes() == b"synthetic"


def test_reuse_paths_are_local_and_configurable(monkeypatch, tmp_path):
    monkeypatch.setenv("METASCIENCE_REUSE_ROOT", str(tmp_path))
    monkeypatch.delenv("METASCIENCE_REUSE_MIRROR", raising=False)
    monkeypatch.setenv(
        "METASCIENCE_REUSE_SHARDS", os.pathsep.join(str(tmp_path / n) for n in ("a", "b"))
    )
    paths = ReusePaths.configured()
    assert paths.shards == (tmp_path / "a", tmp_path / "b")
    assert paths.mirror == tmp_path / "mirror"
    monkeypatch.setenv("METASCIENCE_REUSE_SHARDS", os.pathsep)
    with pytest.raises(ValueError):
        _ = paths.shards


@pytest.mark.parametrize("score,expected", [(0.95, 1), (0.01, 0)])
def test_local_reuse_pilot_with_empty_routes(tmp_path, monkeypatch, score, expected):
    import json
    import subprocess
    import sys
    import numpy as np

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.setenv("METASCIENCE_REUSE_ROOT", str(tmp_path))
    monkeypatch.delenv("METASCIENCE_REUSE_SHARDS", raising=False)
    shards = tmp_path / "prep/shards"
    shards.mkdir(parents=True)
    figures = [dict(key=f"PMC{i}.1/f.jpg", status="ok", article_kind="research") for i in (1, 2)]
    (shards / "chunk.json").write_text(json.dumps(dict(figures=figures, class_names=[])))
    np.savez(
        shards / "chunk.npz",
        panel_fig=[0, 1],
        panel_cls=[3, 3],
        panel_conf=[1.0, 1.0],
        panel_box=[[0, 0, 80, 80]] * 2,
        panel_keypoints=[2, 2],
        panel_nonphoto=[0.0, 0.0],
        panel_sha256=[[0] * 32, [1] * 32],
        desc_start=[0, 2, 4],
        copy_descriptor=np.eye(2),
        specialist_blots_panel=[],
        specialist_microscopy_panel=[],
    )
    subprocess.run([sys.executable, str(scripts / "reuse_scan_collect.py")], check=True)
    out = tmp_path / "reuse_scan_v1"
    assert json.loads((out / "collect.json").read_text())["papers"] == 2
    # Fixed neighbour scores exercise nomination without a GPU or model downloads.
    np.savez(out / "nn_sscd.npz", query=[0, 1], idx=[[1], [0]], sim=[[score], [score]])
    empty = np.empty((0, 1), dtype=int)
    np.savez(out / "nn_microscopy.npz", query=np.array([], dtype=int), idx=empty, sim=empty)
    np.savez(
        out / "kp_pairs.npz",
        panels=[0, 1],
        **{
            f"{mode}_{col}": np.array([], dtype=int)
            for mode in ("normal", "mirrored")
            for col in ("a", "b", "score")
        },
    )
    subprocess.run([sys.executable, str(scripts / "reuse_scan_confirm.py"), "nominate"], check=True)
    result = json.loads((out / "nominations.json").read_text())
    assert result["union_pairs"] == result["selection"]["selected_pairs"] == expected


def test_storage_path_overrides_do_not_create_directories(tmp_path, monkeypatch):
    from metascience_observatory_image_analysis.image_forensics import local_paths

    monkeypatch.setenv("METASCIENCE_IMAGE_DATA_ROOT", str(tmp_path / "store"))
    monkeypatch.setenv("METASCIENCE_IMAGE_DATASETS", str(tmp_path / "inputs"))
    monkeypatch.setenv("METASCIENCE_IMAGE_RUNS", str(tmp_path / "results"))
    assert local_paths.data_root() == tmp_path / "store"
    assert local_paths.datasets_root() == tmp_path / "inputs"
    assert local_paths.runs_root() == tmp_path / "results"
    assert not (tmp_path / "store").exists()


def test_inventory_compares_each_variant_and_protects_partial_runs(tmp_path):
    import json

    inventory = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/evaluation_inventory.py")
    )["inventory"]
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "baseline.json").write_text('{"run":"retained"}')
    datasets = tmp_path / "datasets"
    meta = dict(
        dataset="example", selection={"selected_case_ids": ["a"]}, variants=["original", "jpeg"]
    )
    for name, variants in [
        ("retained", ["original", "jpeg"]),
        ("repeat", ["jpeg", "original"]),
        ("partial", ["original"]),
        ("duplicate", ["original", "original"]),
    ]:
        run = datasets / name
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps(meta))
        (run / "results.jsonl").write_text(
            "".join(
                json.dumps(
                    dict(case_id="a", variant=v, predicted=v == "original", status="completed")
                )
                + "\n"
                for v in variants
            )
        )
    rows = {r["run"]: r for r in inventory(datasets, gate)["runs"]}
    assert rows["repeat"]["same_case_status_and_prediction"] == ["retained"]
    for name in ("partial", "duplicate"):
        assert rows[name]["disposition"] == "protect"
        assert rows[name]["incomplete_inventory"]

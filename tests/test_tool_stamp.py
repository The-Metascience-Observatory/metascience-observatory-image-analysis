"""`tool-stamp/1` (forensic-metascience-ai-toolkit/docs/tool_stamp.md): every Observatory tool
says which code produced a result in the same shape, with a full commit and a code hash."""
import re

from metascience_observatory_image_analysis.version import tool_stamp, fresh_tool_stamp, package_sha256, __version__


def test_shape():
    s = tool_stamp()
    assert list(s) == ["schema", "tool", "version", "git_commit", "git_dirty", "code_sha256"]
    assert s["schema"] == "tool-stamp/1"
    assert s["tool"] == "metascience-observatory-image-analysis"
    assert s["version"] == __version__
    assert s["git_commit"] is None or re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", s["git_commit"])
    assert s["git_dirty"] in (True, False, "unknown")
    assert re.fullmatch(r"[0-9a-f]{64}", s["code_sha256"])


def test_cached_and_copied():
    a = tool_stamp()
    a["version"] = "changed"
    assert tool_stamp()["version"] != "changed"


def test_code_hash_algorithm(tmp_path):
    import hashlib
    (tmp_path / "b").mkdir()
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "b" / "c.py").write_bytes(b"y = 2\n")
    (tmp_path / "b" / "__pycache__").mkdir()
    (tmp_path / "b" / "__pycache__" / "c.py").write_bytes(b"ignored")
    (tmp_path / "notes.md").write_bytes(b"ignored")
    want = hashlib.sha256(b"a.py\0x = 1\nb/c.py\0y = 2\n").hexdigest()
    assert package_sha256(tmp_path) == want


def test_outside_a_checkout(monkeypatch):
    import metascience_observatory_image_analysis.version as m
    monkeypatch.setattr(m, "_stamp_git", lambda *a: None)
    s = fresh_tool_stamp()
    assert s["git_commit"] is None and s["git_dirty"] == "unknown"

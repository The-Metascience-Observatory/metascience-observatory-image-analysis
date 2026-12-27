"""Stage 0 of the corpus-wide re-use search: byte-identical files across papers."""
import gzip
import hashlib
import json

from metascience_observatory_image_analysis.image_forensics import corpus_identity as ci


def _md5(text):
    return hashlib.md5(text.encode()).hexdigest()


def _manifest(root, shard, rows, tail=""):
    folder = root / shard[:5] / shard
    folder.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{k}\t{s}\t{m}\t2026-11-08T00:00:00+00:00\t{p}\n" for k, s, m, p in rows)
    (folder / "_manifest.tsv").write_text(body + tail)


def _groups(out):
    with gzip.open(out / "shared_files.tsv.gz", "rt") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return {r["md5"]: r for r in (dict(zip(head, line.rstrip("\n").split("\t"))) for line in fh)}


def test_a_file_in_two_papers_is_found_and_versions_of_one_paper_are_not(tmp_path):
    root, out = tmp_path / "mirror", tmp_path / "out"
    reused, logo, own, old = _md5("reused"), _md5("logo"), _md5("own"), _md5("old")
    _manifest(root, "PMC1000", [
        ("PMC10001.1/fig1.jpg", 500, reused, "figures"),
        ("PMC10001.1/logo.gif", 90, logo, "figures"),
        ("PMC10001.1/a.jpg", 300, own, "figures"),      # the same picture twice in ONE paper
        ("PMC10001.2/a.jpg", 300, own, "figures"),      # ...and in its second version
        ("PMC10001.1/b.jpg", 300, old, "figures"),      # re-fetched below: the last row wins
        ("PMC10001.1/b.jpg", 310, _md5("new"), "figures"),
        ("PMC10001.1/PMC10001.1.xml", 900, reused, "xml"),   # not a figure
    ], tail="PMC10001.1/cut.jpg\t12")                         # a writer mid-append
    _manifest(root, "PMC2000", [
        ("PMC20002.1/x/g3.JPG", 500, reused, "figures"),
        ("PMC20002.1/logo.gif", 90, logo, "figures"),
        ("PMC20003.1/b.jpg", 300, old, "figures"),      # matched only the REPLACED file
        ("PMC20003.1/logo.gif", 90, logo, "figures"),
    ])

    summary = ci.find_shared(root, out)

    groups = _groups(out)
    assert set(groups) == {reused, logo}
    assert groups[reused]["class"] == "exact_pair" and groups[reused]["n_papers"] == "2"
    assert set(groups[reused]["keys"].split("|")) == {"PMC10001.1/fig1.jpg", "PMC20002.1/x/g3.JPG"}
    assert groups[logo]["class"] == "shared_mark" and groups[logo]["n_papers"] == "3"
    assert summary["figure_files"] == 9 and summary["malformed_lines"] == 1
    assert summary["papers_with_figures"] == 3
    assert summary["exact_pair"] == {"groups": 1, "files": 2}
    assert summary["shared_mark"]["groups"] == 1 and summary["shared_mark"]["files"] == 3
    assert summary["same_paper_only"] == {"groups": 1, "files": 2}
    assert json.loads((out / "summary.json").read_text()) == summary
    assert not (out / "keys.txt").exists()


def test_an_empty_mirror_reports_zero_files_not_a_clean_corpus(tmp_path):
    summary = ci.find_shared(tmp_path / "mirror", tmp_path / "out")
    assert summary["figure_files"] == 0 and summary["manifests"] == 0
    assert _groups(tmp_path / "out") == {}

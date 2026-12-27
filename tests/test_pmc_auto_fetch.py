"""The sweep fetches PMC figures for XML-only papers that were never fetched.

Selection only, with a stubbed fetch: no network. A manifest of any kind
(refusal included) is never re-fetched by the sweep, because rewriting it
would change the paper's input digest and re-run it on every sweep.
"""
import inspect
import json
from pathlib import Path

from metascience_observatory_image_analysis.image_forensics import pmc_figures, sweep


def _paper(root: Path, name: str, *, pdf=False, xml=False, manifest=None) -> Path:
    d = root / name
    d.mkdir()
    if pdf:
        (d / f"{name}.pdf").write_bytes(b"%PDF")
    if xml:
        (d / f"{name}.xml").write_text("<article/>")
    if manifest is not None:
        (d / pmc_figures.SUBDIR).mkdir()
        (d / pmc_figures.SUBDIR / pmc_figures.MANIFEST_NAME).write_text(json.dumps(manifest))
    return d


def test_needs_auto_fetch_selects_only_never_fetched_xml_only(tmp_path):
    assert pmc_figures.needs_auto_fetch(_paper(tmp_path, "xml_only", xml=True))
    assert not pmc_figures.needs_auto_fetch(_paper(tmp_path, "has_pdf", pdf=True, xml=True))
    assert not pmc_figures.needs_auto_fetch(_paper(tmp_path, "nothing"))
    assert not pmc_figures.needs_auto_fetch(_paper(
        tmp_path, "refused", xml=True,
        manifest={"n_ok": 0, "refusal": {"kind": "page_unreachable:503"}}))
    assert not pmc_figures.needs_auto_fetch(_paper(
        tmp_path, "fetched", xml=True, manifest={"n_ok": 3, "refusal": None}))


def test_auto_fetch_counts_outcomes_and_survives_errors(tmp_path, monkeypatch):
    dirs = [_paper(tmp_path, n, xml=True) for n in ("a", "b", "c")]
    dirs.append(_paper(tmp_path, "pdf", pdf=True, xml=True))
    called = []

    def fake_fetch(d, **_kw):
        called.append(d.name)
        if d.name == "a":
            return {"n_ok": 2, "n_failed": 0, "refusal": None}
        if d.name == "b":
            return {"n_ok": 0, "n_failed": 0, "refusal": {"kind": "jats_no_figures"}}
        raise OSError("disk")

    monkeypatch.setattr(pmc_figures, "fetch_figures", fake_fetch)
    out = pmc_figures.auto_fetch_missing(dirs, log=lambda s: None)
    assert called == ["a", "b", "c"]
    assert out == {"attempted": 3, "outcomes": {
        "fetched": 1, "refused:jats_no_figures": 1, "error:OSError": 1}}


def test_network_is_opt_in_for_run_sweep_and_default_for_the_verb():
    assert inspect.signature(sweep.run_sweep).parameters["fetch_pmc_figures"].default is False
    from metascience_observatory_image_analysis import cli
    opt = inspect.signature(cli.image_sweep_cmd).parameters["fetch_pmc_figures"].default
    assert opt.default is True

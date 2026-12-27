"""PMID -> PMCID resolution for the PMC figure fetch, and the per-author
restriction on the cross-paper sweep.

MEASURED on `image_discovery_2026-09`: the fetcher's provenance carried a
PMCID only when its resolution chain happened to pass through Europe PMC, so
`fetch_figures` refused `no_pmcid` for papers that ARE in PMC. Every paper
in that corpus has a PMID, so the NCBI converter closes the gap. The four
outcomes are different facts: `resolved`, `not_in_pmc` (NCBI answered: no
PMC version -- about the paper), `no_pmid`, and `refused` (we could not
ask -- about the network). A refused paper stays UNRESOLVED; it is never
written as "not in PMC".
"""
from __future__ import annotations

import json
from pathlib import Path


from metascience_observatory_image_analysis.image_forensics import pmc_figures as PF
from metascience_observatory_image_analysis.image_forensics.image_corpus import restrict_papers


def _paper(root: Path, name: str, pmid: str | None, pmcid: str | None = None) -> Path:
    d = root / name
    d.mkdir()
    ids: dict = {"doi": name.replace("--", "/", 1)}
    if pmid:
        ids["pmid"] = pmid
    if pmcid:
        ids["pmcid"] = pmcid
    (d / f"{name}.provenance.json").write_text(json.dumps({"identifiers_resolved": ids}))
    (d / "metadata.json").write_text(json.dumps({"title": name}))
    return d


def _idconv(records_by_pmid: dict[str, str | None], status: int = 200):
    calls: list[str] = []

    def get(url: str):
        calls.append(url)
        if status != 200:
            return status, b"", "text/html"
        ids = url.split("ids=", 1)[1].split("&", 1)[0].split(",")
        recs = []
        for pm in ids:
            if pm in records_by_pmid:
                rec = {"pmid": pm}
                if records_by_pmid[pm]:
                    rec["pmcid"] = records_by_pmid[pm]
                recs.append(rec)
        return 200, json.dumps({"records": recs}).encode(), "application/json"
    return get, calls


class TestResolvePmcids:
    def test_contact_is_opt_in_and_encoded(self, tmp_path, monkeypatch):
        monkeypatch.delenv("NCBI_EMAIL", raising=False)
        get, calls = _idconv({})
        paper = _paper(tmp_path, "10.1--sample", "123")
        PF.resolve_pmcids([paper], get=get)
        assert "email=" not in calls[0]
        assert "mailto:" not in PF.USER_AGENT
        monkeypatch.setenv("NCBI_EMAIL", "audit+lab@example.invalid")
        PF.resolve_pmcids([paper], get=get)
        assert calls[1].endswith("&email=audit%2Blab%40example.invalid")


    def test_four_outcomes_are_four_facts(self, tmp_path):
        a = _paper(tmp_path, "10.1--a", "111")            # in PMC
        b = _paper(tmp_path, "10.1--b", "222")            # NCBI: not in PMC
        c = _paper(tmp_path, "10.1--c", None)             # no PMID at all
        d = _paper(tmp_path, "10.1--d", "444", "PMC444")  # already has one
        e = _paper(tmp_path, "10.1--e", "555")            # NCBI never echoes it
        get, calls = _idconv({"111": "PMC111", "222": None})
        counts = PF.resolve_pmcids([a, b, c, d, e], get=get, sleep=lambda s: None,
                                   log=lambda s: None)
        assert counts == {"already": 1, "no_pmid": 1, "resolved": 1,
                          "not_in_pmc": 1, "refused": 1}
        assert len(calls) == 1 and "ids=111,222,555" in calls[0]
        # The resolved paper is now readable through the existing reader.
        assert PF.pmcid_of(a) == "PMC111"
        meta = json.loads((a / "metadata.json").read_text())
        assert meta["title"] == "10.1--a"                 # merged, not clobbered
        assert meta["pmcid_source"] == "ncbi_idconv"
        # Nothing was written for the others.
        assert PF.pmcid_of(b) is None and PF.pmcid_of(e) is None

    def test_a_refused_batch_resolves_nothing_and_writes_nothing(self, tmp_path):
        a = _paper(tmp_path, "10.1--a", "111")
        get, _ = _idconv({"111": "PMC111"}, status=503)
        counts = PF.resolve_pmcids([a], get=get, sleep=lambda s: None, log=lambda s: None)
        assert counts["refused"] == 1 and counts["resolved"] == 0
        assert PF.pmcid_of(a) is None

    def test_batches_are_capped_at_200_and_spaced(self, tmp_path):
        papers = [_paper(tmp_path, f"10.1--p{i}", str(1000 + i)) for i in range(205)]
        get, calls = _idconv({str(1000 + i): f"PMC{i}" for i in range(205)})
        slept: list[float] = []
        counts = PF.resolve_pmcids(papers, get=get, sleep=slept.append,
                                   delay_s=1.5, log=lambda s: None)
        assert len(calls) == 2 and counts["resolved"] == 205
        assert slept == [1.5]

    def test_run_fetch_resolves_before_refusing(self, tmp_path):
        """With `resolve`, a no-PDF paper carrying only a PMID is looked up
        first, so `no_pmcid` is NCBI's answer and not the fetcher's gap."""
        _paper(tmp_path, "10.1--a", "111")
        seen: list[str] = []

        def get(url: str):
            seen.append(url)
            if "idconv" in url:
                return 200, json.dumps({"records": [{"pmid": "111", "pmcid": "PMC111"}]}).encode(), "application/json"
            return 404, b"", "text/html"           # the article page: not our concern here
        out = PF.run_fetch(tmp_path, resolve=True, get=get, sleep=lambda s: None,
                           log=lambda s: None)
        assert out["pmcid_resolution"]["resolved"] == 1
        assert any("idconv" in u for u in seen)
        assert out["rows"][0]["pmcid"] == "PMC111"       # the fetch used it
        assert out["rows"][0]["outcome"] != "refused:no_pmcid"


class TestRestrictPapers:
    def test_names_select_and_missing_are_reported(self, tmp_path):
        ps = [tmp_path / n for n in ("10.1--a", "10.1--b", "10.1--c")]
        kept, missing = restrict_papers(ps, {"10.1--a", "10.1--c", "10.1--zzz"})
        assert [p.name for p in kept] == ["10.1--a", "10.1--c"]
        assert missing == {"10.1--zzz"}

    def test_none_means_no_restriction(self, tmp_path):
        ps = [tmp_path / "10.1--a"]
        assert restrict_papers(ps, None) == (ps, set())

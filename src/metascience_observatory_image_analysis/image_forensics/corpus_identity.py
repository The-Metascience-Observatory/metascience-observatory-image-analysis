"""Byte-identical figure files shared between papers of the PMC OA mirror.

Stage 0 of the corpus-wide re-use search: no pixel is read. `pmc_oa_mirror`
appends every fetched object to `<root>/PMCxx/PMCxxxx/_manifest.tsv` with its
verified md5, so one pass over those manifests answers "which files do two or
more papers hold byte for byte".

A file held by exactly two papers is an `exact_pair`: a candidate, not a
finding (an erratum, a reprint and a shared logo all look like this). A file
held by `MARK_MIN_PAPERS` or more is a `shared_mark`, the PDF-less counterpart
of `image_corpus.screen_corpus_furniture`: later stages withhold it. Versions
of one PMCID are one paper. Whether two papers are RELATED (same authors, a
correction) is not known here and is not claimed.

Acquisition-side bookkeeping: not fingerprinted, no stamp flag.

    python -m metascience_observatory_image_analysis.image_forensics.corpus_identity ROOT OUT
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from array import array
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from .pmc_oa_mirror import FIGURE_EXT

MARK_MIN_PAPERS = 3   # as image_corpus.FURNITURE_MIN_PAPERS
KEYS_LISTED = 20      # members written per group; the counts are always complete

_KEY = re.compile(r"PMC(\d+)\.\d+/(?:[^\t]*/)?[^\t/]+")
_MD5 = re.compile(r"[0-9a-f]{32}")


def manifests(root: Path) -> Iterator[Path]:
    """Every shard manifest under `root`, in a stable order."""
    for top in sorted(Path(root).glob("PMC*")):
        if top.is_dir():
            yield from sorted(top.glob("PMC*/_manifest.tsv"))


def manifest_rows(path: Path, phase: str = "figures") -> tuple[dict, int]:
    """({key: (md5, size)}, malformed lines) for one manifest.

    The manifest is append-only, so a re-fetched key appears twice: the last
    row is the file on disk. A line cut short by a writer still appending is
    counted, never guessed at.
    """
    rows: dict[str, tuple[str, int]] = {}
    bad = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 5:
                bad += 1
                continue
            key, size, md5, _, row_phase = parts
            if row_phase != phase:
                continue
            ext = key.rsplit(".", 1)[-1].lower()
            if (ext not in FIGURE_EXT or not _MD5.fullmatch(md5) or not size.isdigit()
                    or not _KEY.fullmatch(key)):
                bad += 1
                continue
            rows[key] = (md5, int(size))
    return rows, bad


def find_shared(root: Path, out_dir: Path, *, progress=None) -> dict:
    """Write `shared_files.tsv.gz` and `summary.json`; return the summary."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digests = bytearray()
    papers, sizes, offsets = array("I"), array("Q"), array("Q")
    by_ext: Counter = Counter()
    n_manifests = malformed = 0
    keys_path = out_dir / "keys.txt"
    with open(keys_path, "wb") as keys:
        for path in manifests(root):
            rows, bad = manifest_rows(path)
            n_manifests += 1
            malformed += bad
            for key, (md5, size) in rows.items():
                digests += bytes.fromhex(md5)
                papers.append(int(_KEY.fullmatch(key).group(1)))
                sizes.append(size)
                offsets.append(keys.tell())
                keys.write(key.encode() + b"\n")
                by_ext[key.rsplit(".", 1)[-1].lower()] += 1
            if progress and n_manifests % 500 == 0:
                progress(f"{n_manifests:,} manifests, {len(papers):,} figure files")

    n = len(papers)
    summary = {
        "root": str(root), "manifests": n_manifests, "malformed_lines": malformed,
        "figure_files": n, "figure_files_by_ext": dict(sorted(by_ext.items())),
        "papers_with_figures": 0, "distinct_md5": 0,
        "exact_pair": {"groups": 0, "files": 0},
        "shared_mark": {"groups": 0, "files": 0, "min_papers": MARK_MIN_PAPERS},
        "same_paper_only": {"groups": 0, "files": 0},
        "note": "byte identity only; relatedness of the papers is not assessed",
    }
    out_path = out_dir / "shared_files.tsv.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as out:
        out.write("md5\tsize\tn_papers\tn_files\tclass\tkeys\n")
        if n:
            pair = np.frombuffer(bytes(digests), dtype=">u8").reshape(n, 2)
            paper = np.frombuffer(papers, dtype=np.uint32)
            order = np.lexsort((paper, pair[:, 1], pair[:, 0]))
            hi, lo, pp = pair[order, 0], pair[order, 1], paper[order]
            new_md5 = np.ones(n, bool)
            new_md5[1:] = (hi[1:] != hi[:-1]) | (lo[1:] != lo[:-1])
            new_paper = new_md5.copy()
            new_paper[1:] |= pp[1:] != pp[:-1]
            starts = np.flatnonzero(new_md5)
            n_files = np.diff(np.append(starts, n))
            n_papers = np.add.reduceat(new_paper.astype(np.int64), starts)
            summary["papers_with_figures"] = int(len(np.unique(paper)))
            summary["distinct_md5"] = int(len(starts))
            same = (n_files > 1) & (n_papers == 1)
            summary["same_paper_only"] = {"groups": int(same.sum()),
                                          "files": int(n_files[same].sum())}
            with open(keys_path, "rb") as keys:
                for g in np.flatnonzero(n_papers >= 2):
                    rows = order[starts[g]:starts[g] + n_files[g]]
                    kind = "shared_mark" if n_papers[g] >= MARK_MIN_PAPERS else "exact_pair"
                    summary[kind]["groups"] += 1
                    summary[kind]["files"] += int(n_files[g])
                    names = []
                    for row in rows[:KEYS_LISTED]:
                        keys.seek(offsets[row])
                        names.append(keys.readline().rstrip(b"\n").decode())
                    out.write(f"{bytes(digests[16 * rows[0]:16 * rows[0] + 16]).hex()}\t"
                              f"{sizes[rows[0]]}\t{int(n_papers[g])}\t{int(n_files[g])}\t"
                              f"{kind}\t{'|'.join(names)}\n")
    keys_path.unlink()
    summary["output"] = str(out_path)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="the PMC OA mirror root")
    parser.add_argument("out", type=Path, help="folder for shared_files.tsv.gz and summary.json")
    args = parser.parse_args(argv)
    summary = find_shared(args.root, args.out,
                          progress=lambda m: print(m, file=sys.stderr, flush=True))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

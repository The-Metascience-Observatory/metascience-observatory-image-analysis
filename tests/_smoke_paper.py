"""Where the real-PDF smoke paper is, and why a test cannot run when it is not.

The paper lives in the HOST repository's `test_pdfs/` -- two levels above this
package's `tests/` -- not under the package. Both smoke suites used to resolve
`test_pdfs` against the PACKAGE directory, where it never exists, so they
skipped on every machine while reading as guarded corpus tests (LESSONS §4: a
guard that cannot fail). The extracted standalone package carries no
`test_pdfs/` at all; there the tests skip with a reason that names every path
looked at. A Git LFS pointer (~130 bytes of text) is not the paper either.
"""
from __future__ import annotations

from pathlib import Path

SMOKE_REL = Path("test_pdfs/cerebrolysin_papers/10.1007--s004010051012/10.1007--s004010051012.pdf")
CANDIDATES = [base / SMOKE_REL for base in Path(__file__).resolve().parents[1:3]]


def _usable(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(5) == b"%PDF-"
    except OSError:
        return False


SMOKE_PDF = next((p for p in CANDIDATES if _usable(p)), CANDIDATES[-1])
SMOKE_PRESENT = _usable(SMOKE_PDF)
SMOKE_SKIP_REASON = (
    "real-PDF smoke paper unavailable: looked for " + ", ".join(str(p) for p in CANDIDATES)
    + " (absent, unreadable, or an LFS pointer; the extracted standalone package "
    "carries no test_pdfs/)")

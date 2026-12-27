"""Resolve the image paths an adjudicator SAYS it opened against the disk.

`images_read` is the model's own transcription of the exhibit paths it
viewed, and the guard that demotes a clear "adjudicated unseen" used to
test only that the list was non-empty. A model-written string is not a
fact about the disk: measured 2026-09-02 over 1,190 entries from a
codex/Luna pass, 29 named files that do not exist -- a space inserted
into a directory name, a path component dropped -- every one of them the
basename of a real exhibit. So an entry counts when it exists as given,
relative to the paper directory, or by BASENAME under the directories an
exhibit can live in. An entry that matches nothing is recorded as
unresolved, and a clear resting on nothing that exists is demoted.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Where an exhibit or a panel can live, relative to a paper directory.
EXHIBIT_DIRS = ("panels/review", "panels", "panels/pmc", "panels/figmap", "figures",
                "pmc_figures", "publisher_figures", "figmap", ".")


def _basename_index(roots: list[Path]) -> dict[str, str]:
    index: dict[str, str] = {}
    for root in roots:
        for rel in EXHIBIT_DIRS:
            d = root / rel
            if not d.is_dir():
                continue
            try:
                with os.scandir(d) as it:
                    for entry in it:
                        if entry.is_file():
                            index.setdefault(entry.name, entry.path)
            except OSError:
                continue
    return index


def resolve_images_read(paths, roots) -> tuple[list[str], list[str]]:
    """Return (verified, unresolved): real paths for the entries that exist,
    and the entries that matched nothing. ``roots`` are the paper directories
    the exhibits belong to (two for a cross-paper match)."""
    roots = [Path(r) for r in (roots or []) if r]
    verified: list[str] = []
    unresolved: list[str] = []
    index: dict[str, str] | None = None
    for raw in paths or []:
        p = str(raw or "").strip()
        if not p:
            continue
        if os.path.isfile(p):
            verified.append(p)
            continue
        hit = None
        for root in roots:
            cand = root / p
            if cand.is_file():
                hit = str(cand)
                break
        if hit is None and roots:
            if index is None:
                index = _basename_index(roots)
            hit = index.get(os.path.basename(p))
        if hit:
            verified.append(hit)
        else:
            unresolved.append(p)
    return verified, unresolved


def exhibit_for_group(paper_dir: Path, group: dict) -> Path | None:
    """Resolve by recorded panel identities, never by a filtered list position.

    A subset adjudication's Group 1 may be retained IMGDUP-9. A numbered
    filename alone cannot establish that an exhibit shows this pair.
    Ambiguous or legacy manifests without panel identities return no exhibit;
    the prompt still provides the actual panel image paths.
    """
    import json
    paper_dir = Path(paper_dir)
    path = paper_dir / 'panels/review/review_manifest.json'
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    matches = [entry for entry in manifest.get('groups', [])
               if entry.get('panels') == group.get('panels')
               and entry.get('kind') == group.get('kind')]
    if len(matches) != 1 or not matches[0].get('exhibit_png'):
        return None
    image = paper_dir / matches[0]['exhibit_png']
    return image if image.is_file() else None

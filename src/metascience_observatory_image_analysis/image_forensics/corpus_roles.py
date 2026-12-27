"""What each image file of a PMC article IS, read from the article's own XML.

PMC serves several kinds of image beside figures: tables a publisher supplied
as pictures (`<table-wrap>`), equations (`<disp-formula>`, `<inline-formula>`),
chemical structures, and whole scanned pages of older journals
(`xlink:title="scanned-page"`). The corpus re-use search wants photographs.
The panel splitter finds nothing in a table or a text page, so it returns the
whole image as one UNTYPED panel, and their text then matches other text:
on the 2026-11-21 pilot untyped panels were 22% of queries and both sides of
73% of the pairs the keypoint search nominated.

The JATS says which is which without looking at a pixel. A role is the nearest
enclosing container of the `<graphic>` that names the file. Files the XML does
not name are `unlisted`; an article whose XML is absent or unreadable gives
`no_xml` for every file. Neither is ever read as "not a figure".

Acquisition-side bookkeeping: not fingerprinted, no stamp flag.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

XLINK = "{http://www.w3.org/1999/xlink}"
#: container tag -> role, nearest ancestor first.
CONTAINERS = {
    "fig": "figure", "fig-group": "figure",
    "table-wrap": "table", "table-wrap-group": "table", "table": "table",
    "disp-formula": "formula", "inline-formula": "formula", "disp-formula-group": "formula",
    "chem-struct-wrap": "chem_structure", "chem-struct": "chem_structure",
    "supplementary-material": "supplementary", "boxed-text": "boxed_text",
}
#: Roles the corpus lane does not search, each counted by name.
NOT_SEARCHED = frozenset({"table", "formula", "scanned_page"})
NO_XML = "no_xml"
UNLISTED = "unlisted"


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def parse(xml: bytes):
    """The root element of one article's XML. Raises ValueError when the XML
    cannot be parsed at all. Parsed once per article: `roles_of_root` and
    `corpus_article_kinds.kind_of_root` both read this tree."""
    from lxml import etree
    try:
        root = etree.fromstring(xml, etree.XMLParser(recover=True, resolve_entities=False,
                                                     huge_tree=True, no_network=True))
    except etree.XMLSyntaxError as exc:
        raise ValueError(f"unparseable article XML: {exc}") from exc
    if root is None:
        raise ValueError("unparseable article XML: empty document")
    return root


def graphic_roles(xml: bytes) -> dict[str, str]:
    """{file stem (lower case, no extension): role} for one article's XML.

    Raises ValueError when the XML cannot be parsed at all. A file named
    under two containers keeps the first, in document order.
    """
    return roles_of_root(parse(xml))


def roles_of_root(root) -> dict[str, str]:
    """`graphic_roles` of an already parsed article."""
    roles: dict[str, str] = {}
    for node in root.iter():
        if _local(node.tag) not in ("graphic", "inline-graphic", "media"):
            continue
        href = node.get(XLINK + "href")
        if not href:
            continue
        role = None
        if (node.get(XLINK + "title") or "").strip().lower() == "scanned-page":
            role = "scanned_page"
        parent = node.getparent()
        while role is None and parent is not None:
            role = CONTAINERS.get(_local(parent.tag))
            parent = parent.getparent()
        name = href.rsplit("/", 1)[-1].lower()
        stem = name.rsplit(".", 1)[0] if "." in name else name
        roles.setdefault(stem, role or "other")
        roles.setdefault(name, role or "other")       # a stem that itself contains dots
    return roles


def role_of(roles: Optional[dict[str, str]], key: str) -> str:
    """The role of mirror object `key` ('PMC1.1/dir/fig1.jpg') given its
    article's `graphic_roles` (None: the XML was absent or unreadable)."""
    if roles is None:
        return NO_XML
    name = key.rsplit("/", 1)[-1].lower()
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return roles.get(name) or roles.get(stem) or UNLISTED


def article_roles(article_dir: Path, article_id: str) -> Optional[dict[str, str]]:
    """`graphic_roles` of the article's XML on disk, or None."""
    path = Path(article_dir) / f"{article_id}.xml"
    try:
        return graphic_roles(path.read_bytes())
    except (OSError, ValueError):
        return None

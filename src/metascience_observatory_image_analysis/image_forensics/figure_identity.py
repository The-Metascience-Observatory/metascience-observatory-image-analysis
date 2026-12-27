"""Document-scoped figure identity for detector classification.

Labels identify figures only inside their source document. Alternate renditions
need the separate source_identity registration proof; matching labels alone
never establish equivalence across documents. Missing attribution stays unknown.
"""
from __future__ import annotations


def labels(record: dict) -> set[str]:
    return {p['figure_label'] for p in record.get('placements', ())
            if p.get('figure_label')}


def figure_keys(document: str, record: dict) -> set[tuple[str, str]]:
    return {(document, label) for label in labels(record)} if document else set()


def parent_key(document: str, record: dict) -> tuple[str, str] | None:
    parent = record.get('parent_panel_id')
    return (document, parent) if document and parent else None


def same_parent(document_a: str, a: dict, document_b: str, b: dict) -> bool:
    parent = parent_key(document_a, a)
    return parent is not None and parent == parent_key(document_b, b)


def same_figure(document_a: str, a: dict, document_b: str, b: dict) -> bool:
    if same_parent(document_a, a, document_b, b):
        return True
    ka, kb = figure_keys(document_a, a), figure_keys(document_b, b)
    return len(ka) == 1 and ka == kb

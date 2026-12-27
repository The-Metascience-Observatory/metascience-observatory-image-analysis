"""Shared implementation extracted for independent image analysis."""
from __future__ import annotations


import json


from functools import lru_cache


from pathlib import Path


PROMPTS_DIR = Path(__file__).resolve().parent


SCHEMA_DIR = PROMPTS_DIR / "schema"


@lru_cache(maxsize=None)
def _read(name: str) -> str:
    return (PROMPTS_DIR / name).read_text()


def image_adjudication_system_prompt() -> str:
    """System prompt for the image-finding adjudicator.

    Deliberately WITHOUT the rulebook and the CLI map: this pass calls no
    forensic tool and issues no severity, so the severity vocabulary would be
    an invitation to reach for verdicts it must not reach for. It gets its own
    catalogue of innocuous explanations and the downgrade-only rule, and
    nothing else.
    """
    return _read("image_adjudication.md")


def image_adjudication_schema_path() -> Path:
    return SCHEMA_DIR / "image_adjudication.schema.json"


@lru_cache(maxsize=None)
def image_adjudication_schema() -> dict:
    return json.loads(image_adjudication_schema_path().read_text())


def cross_paper_adjudication_system_prompt() -> str:
    """System prompt for the CROSS-paper image adjudicator.

    A sibling of `image_adjudication_system_prompt`, deliberately not an
    extension of it. The two ask different questions of different evidence:
    that one sees one paper's panels and asks whether the paper explains
    showing a picture twice; this one sees TWO papers, two texts and two
    bibliographic records, and asks what the two documents are to each other.
    Their category enums barely overlap -- `preprint_or_postprint` is
    meaningless within one paper and `overview_and_detail` is meaningless
    across two -- and merging them would hand each pass verdicts it cannot
    justify.

    Carries no rulebook and no CLI map, for the same reason as its sibling:
    this pass issues no severity, so the severity vocabulary would only be an
    invitation to reach for one.
    """
    return _read("cross_paper_adjudication.md")


def cross_paper_adjudication_schema_path() -> Path:
    return SCHEMA_DIR / "cross_paper_adjudication.schema.json"


@lru_cache(maxsize=None)
def cross_paper_adjudication_schema() -> dict:
    return json.loads(cross_paper_adjudication_schema_path().read_text())

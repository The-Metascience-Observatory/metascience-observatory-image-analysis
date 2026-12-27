"""A hard ceiling on paid model calls for one screening run.

Why a ceiling exists at all: `image-screen` costs one model call per candidate
plus up to two more when the answer escalates, and a corpus can hold tens of
thousands of candidates.  `--limit` slices the candidate list, which is a
convenience, not a spend guard: it is opt-in, it is expressed in items rather
than calls, and it cannot stop a run that is already going.

What the unit is: one `screening.judge` invocation.  `review_packet` makes
between one and `MAX_CALLS_PER_ITEM` of them per candidate -- the initial
screen, an escalation when the first answer is unvalidated, unresolved or
low-confidence, and one bounded retry when the escalation reads incompletely.
Counting items would therefore under-count spend by up to 3x.

The property that matters most is NOT the ceiling. It is that hitting the
ceiling must never look like a clean result:

- a candidate whose escalation cannot be funded keeps ``needs_escalation`` true,
  so it is neither published nor treated as current on a later run.  The
  alternative -- accepting an unvalidated or low-confidence first answer because
  there was no budget for a second -- would convert a spending limit into a
  scientific conclusion;
- a candidate never attempted is recorded as ``call_budget_exhausted``, which is
  a fact about our budget, not about the paper;
- the run summary carries ``stopped_on_call_budget``, so a truncated screen
  cannot be read as a complete one.  The same requirement the analysis pipeline
  already imposes on itself: "a budget-truncated run must announce itself".
"""

from __future__ import annotations

import os

#: Worst-case paid calls for one candidate: screen, escalation, bounded retry.
MAX_CALLS_PER_ITEM = 3

#: Default ceiling for a single `image-screen` run.  Deliberately a DEFAULT and
#: not an opt-in flag: the failure this guards against is an unattended run over
#: a corpus nobody counted.  Override with --max-model-calls or the environment.
DEFAULT_MAX_MODEL_CALLS = 1000

ENV_VAR = "METASCIENCE_IMAGE_MAX_MODEL_CALLS"


def default_max_calls() -> int:
    """The ceiling, from the environment or the built-in default.

    ``0`` and negative values mean *no ceiling* and must be set deliberately;
    an unparseable value falls back to the default rather than to no limit,
    because a typo must not silently remove the guard.
    """
    raw = os.environ.get(ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_MAX_MODEL_CALLS
    try:
        return int(raw)
    except ValueError:
        print(f"    WARNING {ENV_VAR}={raw!r} is not an integer; "
              f"using the default ceiling of {DEFAULT_MAX_MODEL_CALLS}", flush=True)
        return DEFAULT_MAX_MODEL_CALLS


class CallBudget:
    """Counts paid model calls and refuses once the ceiling is reached.

    Single-threaded by design: the screening run is an asyncio loop, so
    ``reserve`` needs no lock -- it is not preemptible between the check and the
    increment.  Do not share an instance across threads or processes.
    """

    def __init__(self, max_calls: int | None = None, *, label: str = "") -> None:
        self.max_calls = default_max_calls() if max_calls is None else int(max_calls)
        self.label = label
        self.spent = 0
        self.refused = 0

    @property
    def unlimited(self) -> bool:
        return self.max_calls <= 0

    @property
    def remaining(self) -> int | None:
        return None if self.unlimited else max(0, self.max_calls - self.spent)

    @property
    def exhausted(self) -> bool:
        return not self.unlimited and self.spent >= self.max_calls

    def can_afford(self, n: int = 1) -> bool:
        return self.unlimited or (self.spent + n) <= self.max_calls

    def reserve(self, n: int = 1) -> bool:
        """Claim ``n`` calls.  False means the ceiling would be exceeded."""
        if self.unlimited:
            self.spent += n
            return True
        if self.spent + n > self.max_calls:
            self.refused += n
            return False
        self.spent += n
        return True

    def snapshot(self) -> dict:
        return {
            "label": self.label,
            "max_model_calls": None if self.unlimited else self.max_calls,
            "calls_spent": self.spent,
            "calls_refused": self.refused,
            "remaining": self.remaining,
            "exhausted": self.exhausted,
            "unit": "one screening.judge invocation (initial screen, escalation, "
                    "or bounded retry)",
        }

    def __repr__(self) -> str:  # pragma: no cover - diagnostics
        cap = "unlimited" if self.unlimited else str(self.max_calls)
        return f"CallBudget(spent={self.spent}/{cap}, refused={self.refused})"


def budget_blocked_attempt(backend: str, model: str, *, stage: str) -> dict:
    """The record written in place of a call the ceiling refused.

    Shaped so ``screening.needs_escalation`` stays true and
    ``screening.preferred_attempt`` never selects it: ``validated`` is false, so
    a valid earlier reading still stands as the decision while the candidate
    remains flagged as needing a second opinion it did not get.
    """
    return {
        "validated": False,
        "decision": "unresolved",
        "confidence": "low",
        "call_budget_exhausted": True,
        "budget_blocked_stage": stage,
        "backend": backend,
        "model": model,
        "note": (
            "Not asked: the run's model-call ceiling was reached. This is a fact "
            "about our spending limit, not about the image. The candidate remains "
            "unresolved and will be screened again when budget is available."
        ),
    }

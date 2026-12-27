"""Default image-review routing, shared by CLI, pipeline, and evaluation.

Kept separate from detector constants: model routing does not change detection.
"""

DEFAULT_SCREEN = ("codex", "gpt-5.6-luna")
DEFAULT_CONFIRM = ("grok", "grok-4.6")
DEFAULT_SCREEN_SELECTOR = ":".join(DEFAULT_SCREEN)
DEFAULT_CONFIRM_SELECTOR = ":".join(DEFAULT_CONFIRM)

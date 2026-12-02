"""Versioned prompt text, one module per prompt.

Each module exposes a single ``PROMPT`` string constant. Nodes import it with an
alias (e.g. ``from app.prompts.pipeline.route import PROMPT as _SYSTEM_TEMPLATE``)
so Ctrl/Cmd+click on the name jumps straight to the prompt text.
"""
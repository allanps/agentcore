"""agentcore: a tiny template for reliable agents.

Pattern: deterministic core, LLM at the edges. The hard guarantees (state
machine, routing, SLA, guardrails) live in code; the model is called only at
named, typed edges and never trusted until the core validates its output.
"""

from __future__ import annotations

from .agent import triage
from .core import (
    MAX_REPLY_CHARS,
    TransitionError,
    apply_categorization,
    attach_reply,
    can_transition,
    close,
    coerce_category,
    coerce_priority,
    redact_pii,
    route,
    transition,
)
from .domain import Category, Decision, Priority, State, Ticket
from .llm import (
    DEFAULT_MODEL,
    MODEL_HAIKU,
    MODEL_OPUS,
    MODEL_SONNET,
    AnthropicLLMClient,
    FakeLLMClient,
    LLMClient,
)

__version__ = "0.1.0"

__all__ = [
    "triage",
    "Ticket",
    "Decision",
    "State",
    "Category",
    "Priority",
    "LLMClient",
    "FakeLLMClient",
    "AnthropicLLMClient",
    "DEFAULT_MODEL",
    "MODEL_OPUS",
    "MODEL_SONNET",
    "MODEL_HAIKU",
    "can_transition",
    "transition",
    "apply_categorization",
    "route",
    "attach_reply",
    "close",
    "coerce_category",
    "coerce_priority",
    "redact_pii",
    "TransitionError",
    "MAX_REPLY_CHARS",
    "__version__",
]

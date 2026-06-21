"""Deterministic core.

This module owns every hard guarantee:

- The state machine: which transitions are legal, in what order.
- Routing rules: which category and tier map to which queue.
- SLA rules: how priority and tier map to a response deadline.
- Guardrails: PII redaction, mandatory human review, reply-length caps.

None of these depend on what the LLM returns. The LLM is consulted only at the
three edges in ``edges.py``. Each edge returns a typed value; the core
validates that value against the enums and rules below before it touches any
decision that matters. A model that returns garbage, an unknown category, or an
out-of-range priority cannot move the ticket to an illegal state, send it to a
non-existent queue, or skip a required human review.

The functions here are pure: ``(Decision, ...) -> Decision``. That is what
makes the rules unit-testable independent of the model.
"""

from __future__ import annotations

import re

from .domain import Category, Decision, Priority, State, Ticket

# Legal transitions. The core is the only thing that consults this table.
_TRANSITIONS: dict[State, frozenset[State]] = {
    State.NEW: frozenset({State.CATEGORIZED}),
    State.CATEGORIZED: frozenset({State.ROUTED}),
    State.ROUTED: frozenset({State.DRAFTED}),
    State.DRAFTED: frozenset({State.CLOSED}),
    State.CLOSED: frozenset(),
}

# Routing: category -> queue. Security always overrides tier-based routing.
_QUEUE_BY_CATEGORY: dict[Category, str] = {
    Category.BILLING: "billing",
    Category.BUG: "engineering",
    Category.HOW_TO: "support",
    Category.ACCOUNT: "support",
    Category.SECURITY: "security",
    Category.FEEDBACK: "product",
    Category.OTHER: "support",
}

# Enterprise customers get a dedicated queue for everything except security.
_ENTERPRISE_QUEUE = "enterprise"

# SLA target in minutes, keyed by (priority, tier). The core computes the
# effective priority first, then looks up the deadline here.
_SLA_MINUTES: dict[tuple[Priority, str], int] = {
    (Priority.URGENT, "enterprise"): 15,
    (Priority.URGENT, "pro"): 30,
    (Priority.URGENT, "free"): 60,
    (Priority.HIGH, "enterprise"): 60,
    (Priority.HIGH, "pro"): 120,
    (Priority.HIGH, "free"): 240,
    (Priority.NORMAL, "enterprise"): 240,
    (Priority.NORMAL, "pro"): 480,
    (Priority.NORMAL, "free"): 1440,
    (Priority.LOW, "enterprise"): 480,
    (Priority.LOW, "pro"): 1440,
    (Priority.LOW, "free"): 2880,
}

# Categories that always require a human in the loop, regardless of the model.
_HUMAN_REQUIRED_CATEGORIES: frozenset[Category] = frozenset(
    {Category.SECURITY, Category.ACCOUNT}
)

# Hard cap on the length of any auto-generated reply that leaves the system.
MAX_REPLY_CHARS = 1200

# PII patterns scrubbed before any reply is stored or sent.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("[REDACTED_EMAIL]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    # 13-16 digit card-like runs, allowing spaces or dashes between groups.
    ("[REDACTED_CARD]", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)


class TransitionError(RuntimeError):
    """Raised when code attempts an illegal state transition."""


def can_transition(src: State, dst: State) -> bool:
    """Return True only if ``src -> dst`` is in the transition table."""
    return dst in _TRANSITIONS.get(src, frozenset())


def transition(decision: Decision, dst: State) -> Decision:
    """Move the decision to ``dst`` or raise.

    This is the single chokepoint for state changes. There is no other way to
    set ``Decision.state``, so an illegal jump is impossible without going
    through here, where it raises ``TransitionError``.
    """
    if not can_transition(decision.state, dst):
        raise TransitionError(
            f"illegal transition {decision.state.value} -> {dst.value}"
        )
    return Decision(
        state=dst,
        category=decision.category,
        priority=decision.priority,
        queue=decision.queue,
        sla_minutes=decision.sla_minutes,
        requires_human=decision.requires_human,
        reply=decision.reply,
        redacted=decision.redacted,
        notes=decision.notes,
    )


def coerce_category(raw: object) -> Category:
    """Map an arbitrary model output to a valid Category.

    Accepts a Category, or a string matching a member value/name (case- and
    whitespace-insensitive). Anything else becomes ``OTHER``. This is why an
    unknown or malformed category from the LLM can never reach routing.
    """
    if isinstance(raw, Category):
        return raw
    if isinstance(raw, str):
        key = raw.strip().lower().replace("-", "_").replace(" ", "_")
        for member in Category:
            if key == member.value or key == member.name.lower():
                return member
    return Category.OTHER


def coerce_priority(raw: object) -> Priority:
    """Map an arbitrary model output to a valid Priority.

    Accepts a Priority or a matching string; everything else defaults to
    ``NORMAL``. The model cannot invent a priority that bypasses the SLA table.
    """
    if isinstance(raw, Priority):
        return raw
    if isinstance(raw, str):
        key = raw.strip().lower()
        for member in Priority:
            if key == member.value or key == member.name.lower():
                return member
    return Priority.NORMAL


def normalize_tier(tier: str) -> str:
    """Clamp a customer tier to a known value, defaulting to ``free``."""
    t = (tier or "").strip().lower()
    return t if t in {"free", "pro", "enterprise"} else "free"


def apply_categorization(
    decision: Decision, ticket: Ticket, raw_category: object
) -> Decision:
    """Validate the model's category and advance NEW -> CATEGORIZED.

    The raw model output is coerced to a valid enum value here. The state only
    advances through ``transition``.
    """
    category = coerce_category(raw_category)
    advanced = transition(decision, State.CATEGORIZED)
    return Decision(
        state=advanced.state,
        category=category,
        priority=advanced.priority,
        queue=advanced.queue,
        sla_minutes=advanced.sla_minutes,
        requires_human=advanced.requires_human,
        reply=advanced.reply,
        redacted=advanced.redacted,
        notes=advanced.notes,
    ).with_note(f"category={category.value}")


def route(decision: Decision, ticket: Ticket, raw_priority: object) -> Decision:
    """Compute queue, priority, SLA, and human-review flag; advance to ROUTED.

    All of this is pure code over validated enums. The only model-derived input
    is ``raw_priority``, which is coerced and then can be *escalated* by rules
    but never used to weaken a guarantee.
    """
    if decision.category is None:
        raise TransitionError("cannot route before categorization")

    tier = normalize_tier(ticket.customer_tier)
    category = decision.category
    priority = coerce_priority(raw_priority)

    # Rule: security tickets are always at least HIGH and go to the security
    # queue, no matter what the model said about priority or category routing.
    if category is Category.SECURITY:
        priority = _max_priority(priority, Priority.HIGH)
        queue = _QUEUE_BY_CATEGORY[Category.SECURITY]
    else:
        # Enterprise tickets get the enterprise queue; everyone else routes by
        # category.
        queue = (
            _ENTERPRISE_QUEUE
            if tier == "enterprise"
            else _QUEUE_BY_CATEGORY[category]
        )

    sla = _SLA_MINUTES[(priority, tier)]
    requires_human = category in _HUMAN_REQUIRED_CATEGORIES

    advanced = transition(decision, State.ROUTED)
    return Decision(
        state=advanced.state,
        category=category,
        priority=priority,
        queue=queue,
        sla_minutes=sla,
        requires_human=requires_human,
        reply=advanced.reply,
        redacted=advanced.redacted,
        notes=advanced.notes,
    ).with_note(
        f"queue={queue} priority={priority.value} sla={sla}m "
        f"human={'yes' if requires_human else 'no'}"
    )


def attach_reply(decision: Decision, raw_reply: object) -> Decision:
    """Validate and guardrail the model's draft reply; advance to DRAFTED.

    The reply is forced to a string, redacted for PII, and truncated to
    ``MAX_REPLY_CHARS``. None of these guardrails depend on the model behaving.
    """
    if decision.state is not State.ROUTED:
        raise TransitionError("cannot attach a reply before routing")

    text = raw_reply if isinstance(raw_reply, str) else str(raw_reply or "")
    redacted_text, redacted = redact_pii(text)
    capped = redacted_text[:MAX_REPLY_CHARS]

    advanced = transition(decision, State.DRAFTED)
    return Decision(
        state=advanced.state,
        category=advanced.category,
        priority=advanced.priority,
        queue=advanced.queue,
        sla_minutes=advanced.sla_minutes,
        requires_human=advanced.requires_human,
        reply=capped,
        redacted=redacted,
        notes=advanced.notes,
    ).with_note(
        f"reply_len={len(capped)} redacted={'yes' if redacted else 'no'}"
    )


def close(decision: Decision) -> Decision:
    """Advance DRAFTED -> CLOSED."""
    return transition(decision, State.CLOSED).with_note("closed")


def redact_pii(text: str) -> tuple[str, bool]:
    """Scrub emails, card numbers, and SSNs. Return (clean_text, any_found)."""
    found = False
    for replacement, pattern in _PII_PATTERNS:
        text, n = pattern.subn(replacement, text)
        found = found or n > 0
    return text, found


def _max_priority(a: Priority, b: Priority) -> Priority:
    order = [Priority.LOW, Priority.NORMAL, Priority.HIGH, Priority.URGENT]
    return a if order.index(a) >= order.index(b) else b

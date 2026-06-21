"""Domain types for the support-ticket triage agent.

These are plain, immutable value objects. They carry no logic that depends on
the LLM. Business rules that operate on them live in ``core.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum


class State(str, Enum):
    """States in the triage state machine.

    NEW -> CATEGORIZED -> ROUTED -> DRAFTED -> CLOSED. Transitions are linear
    and enforced in code; the LLM cannot move a ticket between states.
    """

    NEW = "new"
    CATEGORIZED = "categorized"
    ROUTED = "routed"
    DRAFTED = "drafted"
    CLOSED = "closed"


class Category(str, Enum):
    """The fixed set of triage categories.

    The model proposes a category at the ``classify_intent`` edge, but the core
    only accepts a value that is a member of this enum. Anything else falls back
    to ``OTHER``.
    """

    BILLING = "billing"
    BUG = "bug"
    HOW_TO = "how_to"
    ACCOUNT = "account"
    SECURITY = "security"
    FEEDBACK = "feedback"
    OTHER = "other"


class Priority(str, Enum):
    """Priority levels, ordered low to urgent."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


@dataclass(frozen=True)
class Ticket:
    """An inbound support ticket."""

    id: str
    subject: str
    body: str
    customer_tier: str = "free"  # free | pro | enterprise
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


@dataclass(frozen=True)
class Decision:
    """The accumulated, validated result of running the core over a ticket.

    Every field here is set by deterministic code. Edge outputs are used only as
    inputs to that code, never copied through verbatim for anything that affects
    routing or SLA.
    """

    state: State = State.NEW
    category: Category | None = None
    priority: Priority | None = None
    queue: str | None = None
    sla_minutes: int | None = None
    requires_human: bool = False
    reply: str | None = None
    redacted: bool = False
    notes: tuple[str, ...] = ()

    def with_note(self, note: str) -> Decision:
        return replace(self, notes=(*self.notes, note))

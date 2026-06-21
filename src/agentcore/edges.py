"""LLM edges.

These are the only three places the agent calls a model. Each edge is a
function-calling-style seam: it builds a prompt and a JSON schema, calls the
``LLMClient``, and returns the raw value from the model. It does **not** decide
anything. The deterministic core (``core.py``) takes these raw values, coerces
them to valid enums, and applies the rules.

Keeping the edges this thin is the whole point: the model can return whatever it
wants here and the system stays correct, because no edge output is trusted
until the core has validated it.
"""

from __future__ import annotations

from typing import Any

from .domain import Category, Priority, Ticket
from .llm import LLMClient

_CATEGORY_VALUES = [c.value for c in Category]
_PRIORITY_VALUES = [p.value for p in Priority]

_CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"category": {"type": "string"}},
    "required": ["category"],
    "additionalProperties": False,
}

_PRIORITIZE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"priority": {"type": "string"}},
    "required": ["priority"],
    "additionalProperties": False,
}

_DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"reply": {"type": "string"}},
    "required": ["reply"],
    "additionalProperties": False,
}


def classify_intent(client: LLMClient, ticket: Ticket) -> object:
    """Edge: ask the model for a category. Returns the raw value, unvalidated."""
    system = (
        "You triage support tickets. Choose the single best category. "
        f"Valid categories: {', '.join(_CATEGORY_VALUES)}. "
        "Respond with JSON {\"category\": <one value>}."
    )
    user = f"Subject: {ticket.subject}\n\nBody:\n{ticket.body}"
    result = client.complete(system=system, user=user, schema=_CLASSIFY_SCHEMA)
    return result.get("category")


def assess_priority(client: LLMClient, ticket: Ticket, category: Category) -> object:
    """Edge: ask the model for a priority. Returns the raw value, unvalidated."""
    system = (
        "You assign a priority to a support ticket. "
        f"Valid priorities: {', '.join(_PRIORITY_VALUES)}. "
        "Respond with JSON {\"priority\": <one value>}."
    )
    user = (
        f"Category: {category.value}\n"
        f"Subject: {ticket.subject}\n\nBody:\n{ticket.body}"
    )
    result = client.complete(system=system, user=user, schema=_PRIORITIZE_SCHEMA)
    return result.get("priority")


def draft_reply(client: LLMClient, ticket: Ticket, category: Category) -> object:
    """Edge: ask the model for a draft reply. Returns the raw value, unvalidated."""
    system = (
        "You draft a concise, friendly first reply to a support ticket. "
        "Do not promise refunds or make security claims. "
        "Respond with JSON {\"reply\": <text>}."
    )
    user = (
        f"Category: {category.value}\n"
        f"Subject: {ticket.subject}\n\nBody:\n{ticket.body}"
    )
    result = client.complete(system=system, user=user, schema=_DRAFT_SCHEMA)
    return result.get("reply")

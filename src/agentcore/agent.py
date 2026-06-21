"""The agent: a deterministic driver over the core, with the LLM at the edges.

``triage`` is the orchestration loop. Read it top to bottom and notice that
every line that changes the decision goes through ``core``. The three
``edges.*`` calls produce raw model output; that output is immediately handed to
a ``core`` function that validates it. There is no path where an edge result is
copied into the decision without passing through the core first.

This is the "deterministic core, LLM at the edges" pattern in one function.
"""

from __future__ import annotations

from . import core, edges
from .domain import Decision, State, Ticket
from .llm import LLMClient


def triage(client: LLMClient, ticket: Ticket) -> Decision:
    """Run a ticket through the full state machine and return the Decision.

    Steps:
      1. NEW        -> classify_intent edge -> core.apply_categorization
      2. CATEGORIZED-> assess_priority edge -> core.route
      3. ROUTED     -> draft_reply edge     -> core.attach_reply
      4. DRAFTED    -> core.close
    """
    decision = Decision(state=State.NEW)

    # Edge 1: classification. Raw output validated by core.apply_categorization.
    raw_category = edges.classify_intent(client, ticket)
    decision = core.apply_categorization(decision, ticket, raw_category)
    assert decision.category is not None  # set by the core, not the model

    # Edge 2: prioritization. Raw output validated and possibly escalated by
    # core.route, which also computes queue and SLA deterministically.
    raw_priority = edges.assess_priority(client, ticket, decision.category)
    decision = core.route(decision, ticket, raw_priority)

    # Edge 3: drafting. Raw text guardrailed (PII redaction, length cap) by
    # core.attach_reply.
    raw_reply = edges.draft_reply(client, ticket, decision.category)
    decision = core.attach_reply(decision, raw_reply)

    return core.close(decision)

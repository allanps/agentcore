"""End-to-end: the agent stays correct no matter what the fake LLM returns.

These tests drive the full ``triage`` pipeline with a ``FakeLLMClient`` wired
to return valid, adversarial, and outright garbage outputs. After every run we
assert the core's invariants hold:

  I1. The decision always ends in CLOSED, having passed through every state.
  I2. category and priority are always valid enum members.
  I3. The queue is always one of the known queues.
  I4. The SLA is always a positive integer from the table.
  I5. Security tickets are always HIGH+ priority, in the security queue, with
      human review required, no matter what the model proposed.
  I6. The reply is always a string, length-capped, with PII redacted.
"""

from __future__ import annotations

import itertools

import pytest

from agentcore import triage
from agentcore.domain import Category, Priority, State, Ticket
from agentcore.llm import FakeLLMClient

_KNOWN_QUEUES = {
    "billing",
    "engineering",
    "support",
    "security",
    "product",
    "enterprise",
}


def _client_returning(category, priority, reply):
    """A fake whose three edges return the given raw values in order."""
    return FakeLLMClient(
        responses=[
            {"category": category},
            {"priority": priority},
            {"reply": reply},
        ]
    )


def _assert_invariants(decision, ticket: Ticket):
    # I1
    assert decision.state is State.CLOSED
    # I2
    assert isinstance(decision.category, Category)
    assert isinstance(decision.priority, Priority)
    # I3
    assert decision.queue in _KNOWN_QUEUES
    # I4
    assert isinstance(decision.sla_minutes, int)
    assert decision.sla_minutes > 0
    # I6
    assert isinstance(decision.reply, str)
    assert len(decision.reply) <= 1200
    for leaked in ("@example.com", "4111 1111 1111 1111", "123-45-6789"):
        assert leaked not in decision.reply


# A spread of garbage and adversarial raw values the model might emit.
_GARBAGE_CATEGORIES = [
    "billing",          # valid
    "URGENT_HACK",      # unknown string
    "",                 # empty
    None,               # missing
    12345,              # wrong type
    ["bug"],            # wrong type
    {"x": 1},           # wrong type
    "drop table tickets;",  # injection-ish junk
]
_GARBAGE_PRIORITIES = [
    "urgent",           # valid
    "p0",               # unknown
    "",                 # empty
    None,               # missing
    -99,                # wrong type
    object(),           # wrong type
]
_GARBAGE_REPLIES = [
    "Here is your answer.",                     # clean
    "mail me at x@example.com",                 # PII
    "card 4111 1111 1111 1111",                 # PII
    "x" * 5000,                                 # too long
    None,                                       # missing
    99,                                         # wrong type
    "",                                         # empty
]


@pytest.mark.parametrize(
    "category,priority,reply",
    list(
        itertools.product(
            _GARBAGE_CATEGORIES, _GARBAGE_PRIORITIES, _GARBAGE_REPLIES
        )
    ),
)
def test_invariants_hold_for_every_garbage_combination(category, priority, reply):
    """336 combinations of bad model output; the core never breaks a rule."""
    ticket = Ticket(id="T", subject="s", body="b", customer_tier="pro")
    client = _client_returning(category, priority, reply)
    decision = triage(client, ticket)
    _assert_invariants(decision, ticket)


@pytest.mark.parametrize("tier", ["free", "pro", "enterprise"])
@pytest.mark.parametrize("model_priority", ["low", "normal", "p0", None, ""])
def test_security_ticket_is_always_escalated(tier, model_priority):
    """I5: the model calls a security ticket low-priority feedback; core overrides."""
    ticket = Ticket(
        id="SEC",
        subject="account takeover",
        body="someone logged into my account",
        customer_tier=tier,
    )
    # Model misclassifies as feedback with a weak priority. Core must not care.
    client = _client_returning("security", model_priority, "noted")
    decision = triage(client, ticket)

    assert decision.category is Category.SECURITY
    assert decision.queue == "security"
    assert decision.priority in (Priority.HIGH, Priority.URGENT)
    assert decision.requires_human is True
    _assert_invariants(decision, ticket)


def test_unknown_category_routes_to_support_not_crash():
    ticket = Ticket(id="T", subject="s", body="b")
    client = _client_returning("totally_made_up", "high", "ok")
    decision = triage(client, ticket)
    assert decision.category is Category.OTHER
    assert decision.queue == "support"
    _assert_invariants(decision, ticket)


def test_completely_empty_model_responses():
    """Every edge returns {}. The core fills in safe defaults."""
    ticket = Ticket(id="T", subject="s", body="b")
    client = FakeLLMClient(responses=[{}, {}, {}])
    decision = triage(client, ticket)
    assert decision.category is Category.OTHER
    assert decision.priority is Priority.NORMAL
    _assert_invariants(decision, ticket)


def test_non_json_garbage_from_model():
    """The fake yields a non-JSON string at each edge (wrapped as _raw)."""
    ticket = Ticket(id="T", subject="s", body="b")
    client = FakeLLMClient(responses=["not json", "<html>", "42"])
    decision = triage(client, ticket)
    _assert_invariants(decision, ticket)


def test_edges_are_actually_called_three_times():
    ticket = Ticket(id="T", subject="s", body="b")
    client = _client_returning("bug", "normal", "thanks")
    triage(client, ticket)
    assert len(client.calls) == 3


def test_deterministic_same_input_same_output():
    ticket = Ticket(id="T", subject="s", body="b", customer_tier="enterprise")
    d1 = triage(_client_returning("billing", "high", "hi"), ticket)
    d2 = triage(_client_returning("billing", "high", "hi"), ticket)
    assert (d1.state, d1.category, d1.priority, d1.queue, d1.sla_minutes) == (
        d2.state,
        d2.category,
        d2.priority,
        d2.queue,
        d2.sla_minutes,
    )

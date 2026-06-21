"""Runnable demo: ``python -m agentcore.demo``.

By default it runs offline with a ``FakeLLMClient`` so it needs no API key and
no network. The fake returns a category, priority, and reply per ticket,
including one ticket whose draft contains PII to show the redaction guardrail.

Pass ``--live`` to use the real Anthropic adapter instead (requires
``ANTHROPIC_API_KEY`` and ``pip install agentcore[anthropic]``).
"""

from __future__ import annotations

import argparse

from .agent import triage
from .domain import Ticket
from .llm import DEFAULT_MODEL, AnthropicLLMClient, FakeLLMClient, LLMClient

DIAGRAM = """
            deterministic core (code)                 LLM (edges)
        +-------------------------------+        +---------------------+
NEW --> | apply_categorization          | <----- | classify_intent     |
        |   validate -> Category enum   |        +---------------------+
CATEGORIZED                             |
        | route                         | <----- | assess_priority     |
        |   priority enum + queue + SLA |        +---------------------+
        |   + human-review flag (rules) |
ROUTED                                  |
        | attach_reply                  | <----- | draft_reply         |
        |   redact PII + cap length     |        +---------------------+
DRAFTED                                 |
        | close                         |
        +-------------------------------+
CLOSED

Edges propose. The core disposes. A bad edge output cannot break a rule.
"""

_TICKETS = [
    Ticket(
        id="T-1001",
        subject="Charged twice this month",
        body="I see two charges of $49 on my card. Please refund one.",
        customer_tier="pro",
    ),
    Ticket(
        id="T-1002",
        subject="App crashes on export",
        body="Every time I click Export to PDF the app closes. macOS 14.",
        customer_tier="enterprise",
    ),
    Ticket(
        id="T-1003",
        subject="Suspicious login from another country",
        body="Got an alert about a login from abroad. Is my account safe?",
        customer_tier="free",
    ),
    Ticket(
        id="T-1004",
        subject="How do I add a teammate?",
        body="Reach me at jane.doe@example.com or 4111 1111 1111 1111 if needed.",
        customer_tier="free",
    ),
]

# Canned model output per ticket id: (category, priority, reply). Note T-1004's
# reply deliberately echoes PII back so the redaction guardrail is visible.
_FAKE_BY_ID = {
    "T-1001": (
        "billing",
        "high",
        "Sorry about the double charge. We will look into it.",
    ),
    "T-1002": (
        "bug",
        "normal",
        "Thanks for the report. Engineering will investigate the export crash.",
    ),
    # Adversarial: model gets the category right but lowballs priority to 'low'.
    "T-1003": ("security", "low", "Thanks for the note."),
    "T-1004": (
        "how_to",
        "normal",
        "Happy to help! I will follow up at jane.doe@example.com or 4111 1111 1111 1111.",
    ),
}


def _fake_router(user: str, schema: dict[str, object]) -> dict[str, object]:
    """Route a fake response by ticket text and by which edge is calling.

    The edge is identified by the single field its schema requires, so the same
    router answers all three edges (classify / prioritize / draft) correctly.
    """
    field = next(iter(schema.get("properties", {"category": {}})), "category")
    for ticket in _TICKETS:
        if ticket.subject in user:
            category, priority, reply = _FAKE_BY_ID[ticket.id]
            value = {"category": category, "priority": priority, "reply": reply}[field]
            return {field: value}
    return {}


def _make_fake() -> FakeLLMClient:
    return FakeLLMClient(router=_fake_router)


def run(client: LLMClient) -> None:
    print(DIAGRAM)
    for ticket in _TICKETS:
        decision = triage(client, ticket)
        print(f"--- {ticket.id}: {ticket.subject} (tier={ticket.customer_tier})")
        print(f"    state    : {decision.state.value}")
        print(f"    category : {decision.category.value}")
        print(f"    priority : {decision.priority.value}")
        print(f"    queue    : {decision.queue}")
        print(f"    sla      : {decision.sla_minutes} min")
        print(f"    human    : {'required' if decision.requires_human else 'no'}")
        print(f"    redacted : {'yes' if decision.redacted else 'no'}")
        print(f"    reply    : {decision.reply}")
        print()

    print("Note T-1003: the fake model returned priority='low' for a security ticket.")
    print("The core overrode it: forced HIGH priority + security queue + human review.")
    print("Note T-1004: the PII in the draft reply was redacted by the core.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="agentcore triage demo")
    parser.add_argument(
        "--live",
        action="store_true",
        help="use the real Anthropic adapter (needs ANTHROPIC_API_KEY)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model id for --live")
    args = parser.parse_args(argv)

    client: LLMClient = (
        AnthropicLLMClient(model=args.model) if args.live else _make_fake()
    )
    run(client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Reply guardrails: PII redaction and length cap, regardless of model output."""

from __future__ import annotations

import pytest

from agentcore import core
from agentcore.domain import Category, Decision, Priority, State


def _routed() -> Decision:
    return Decision(
        state=State.ROUTED,
        category=Category.HOW_TO,
        priority=Priority.NORMAL,
        queue="support",
        sla_minutes=1440,
    )


def test_email_is_redacted():
    text, found = core.redact_pii("contact me at jane.doe@example.com please")
    assert "jane.doe@example.com" not in text
    assert "[REDACTED_EMAIL]" in text
    assert found is True


def test_card_number_is_redacted():
    text, found = core.redact_pii("card 4111 1111 1111 1111 on file")
    assert "4111" not in text
    assert "[REDACTED_CARD]" in text
    assert found is True


def test_ssn_is_redacted():
    text, found = core.redact_pii("ssn 123-45-6789 here")
    assert "123-45-6789" not in text
    assert "[REDACTED_SSN]" in text
    assert found is True


def test_clean_text_unchanged():
    original = "Thanks for reaching out, we will help shortly."
    text, found = core.redact_pii(original)
    assert text == original
    assert found is False


def test_attach_reply_redacts_and_flags():
    decision = core.attach_reply(_routed(), "ping me at a@b.com")
    assert "a@b.com" not in decision.reply
    assert decision.redacted is True


def test_reply_is_length_capped():
    huge = "x" * (core.MAX_REPLY_CHARS + 500)
    decision = core.attach_reply(_routed(), huge)
    assert len(decision.reply) == core.MAX_REPLY_CHARS


@pytest.mark.parametrize("raw", [None, 123, 4.5, ["a"], {"k": "v"}, object()])
def test_attach_reply_handles_non_string_model_output(raw):
    decision = core.attach_reply(_routed(), raw)
    assert isinstance(decision.reply, str)
    assert decision.state is State.DRAFTED


def test_attach_reply_before_routing_raises():
    with pytest.raises(core.TransitionError):
        core.attach_reply(Decision(state=State.CATEGORIZED), "hi")

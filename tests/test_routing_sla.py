"""Routing, SLA, and human-review rules are pure functions of validated input."""

from __future__ import annotations

import pytest

from agentcore import core
from agentcore.domain import Category, Decision, Priority, State, Ticket


def _categorized(category: Category, tier: str = "free") -> tuple[Decision, Ticket]:
    ticket = Ticket(id="T", subject="s", body="b", customer_tier=tier)
    decision = Decision(state=State.CATEGORIZED, category=category)
    return decision, ticket


@pytest.mark.parametrize(
    "category,tier,expected_queue",
    [
        (Category.BILLING, "free", "billing"),
        (Category.BUG, "free", "engineering"),
        (Category.HOW_TO, "free", "support"),
        (Category.FEEDBACK, "free", "product"),
        (Category.OTHER, "free", "support"),
        # Enterprise gets the enterprise queue for non-security categories.
        (Category.BILLING, "enterprise", "enterprise"),
        (Category.BUG, "enterprise", "enterprise"),
        # Security always wins, even for enterprise.
        (Category.SECURITY, "free", "security"),
        (Category.SECURITY, "enterprise", "security"),
    ],
)
def test_queue_routing(category, tier, expected_queue):
    decision, ticket = _categorized(category, tier)
    routed = core.route(decision, ticket, "normal")
    assert routed.queue == expected_queue


def test_security_forces_min_high_priority_even_if_model_says_low():
    decision, ticket = _categorized(Category.SECURITY, "free")
    routed = core.route(decision, ticket, "low")
    assert routed.priority is Priority.HIGH


def test_security_keeps_urgent_when_model_says_urgent():
    decision, ticket = _categorized(Category.SECURITY, "free")
    routed = core.route(decision, ticket, "urgent")
    assert routed.priority is Priority.URGENT


@pytest.mark.parametrize(
    "priority,tier,expected_sla",
    [
        (Priority.URGENT, "enterprise", 15),
        (Priority.URGENT, "free", 60),
        (Priority.HIGH, "pro", 120),
        (Priority.NORMAL, "free", 1440),
        (Priority.LOW, "free", 2880),
    ],
)
def test_sla_lookup(priority, tier, expected_sla):
    decision, ticket = _categorized(Category.BILLING, tier)
    routed = core.route(decision, ticket, priority)
    assert routed.sla_minutes == expected_sla


@pytest.mark.parametrize(
    "category,expected_human",
    [
        (Category.SECURITY, True),
        (Category.ACCOUNT, True),
        (Category.BILLING, False),
        (Category.BUG, False),
        (Category.HOW_TO, False),
        (Category.FEEDBACK, False),
        (Category.OTHER, False),
    ],
)
def test_human_review_flag(category, expected_human):
    decision, ticket = _categorized(category)
    routed = core.route(decision, ticket, "normal")
    assert routed.requires_human is expected_human


def test_route_before_categorize_raises():
    ticket = Ticket(id="T", subject="s", body="b")
    decision = Decision(state=State.CATEGORIZED, category=None)
    with pytest.raises(core.TransitionError):
        core.route(decision, ticket, "normal")


def test_sla_table_covers_every_priority_tier_combo():
    for priority in Priority:
        for tier in ("free", "pro", "enterprise"):
            decision, ticket = _categorized(Category.BILLING, tier)
            routed = core.route(decision, ticket, priority)
            assert routed.sla_minutes is not None and routed.sla_minutes > 0

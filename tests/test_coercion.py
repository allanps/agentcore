"""Edge outputs are coerced to valid enums before the core uses them.

These tests feed the coercion functions every shape a misbehaving model could
return: valid values, aliases, wrong case, unknown strings, wrong types, and
None. The result is always a valid enum member.
"""

from __future__ import annotations

import pytest

from agentcore import core
from agentcore.domain import Category, Priority


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("billing", Category.BILLING),
        ("BILLING", Category.BILLING),
        ("  Billing ", Category.BILLING),
        ("how-to", Category.HOW_TO),
        ("how to", Category.HOW_TO),
        ("HOW_TO", Category.HOW_TO),
        (Category.SECURITY, Category.SECURITY),
    ],
)
def test_coerce_category_accepts_valid_and_aliases(raw, expected):
    assert core.coerce_category(raw) is expected


@pytest.mark.parametrize(
    "raw",
    [
        "not_a_category",
        "",
        "   ",
        None,
        42,
        3.14,
        ["billing"],
        {"category": "billing"},
        object(),
    ],
)
def test_coerce_category_unknown_falls_back_to_other(raw):
    assert core.coerce_category(raw) is Category.OTHER


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("urgent", Priority.URGENT),
        ("URGENT", Priority.URGENT),
        ("  high ", Priority.HIGH),
        (Priority.LOW, Priority.LOW),
    ],
)
def test_coerce_priority_accepts_valid(raw, expected):
    assert core.coerce_priority(raw) is expected


@pytest.mark.parametrize(
    "raw",
    ["critical", "p0", "", None, -1, [], {}, object()],
)
def test_coerce_priority_unknown_falls_back_to_normal(raw):
    assert core.coerce_priority(raw) is Priority.NORMAL


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("free", "free"),
        ("PRO", "pro"),
        (" Enterprise ", "enterprise"),
        ("platinum", "free"),
        ("", "free"),
        (None, "free"),
    ],
)
def test_normalize_tier(raw, expected):
    assert core.normalize_tier(raw) == expected

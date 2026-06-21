"""The state machine is enforced in code, not by the model."""

from __future__ import annotations

import itertools

import pytest

from agentcore import core
from agentcore.domain import Decision, State


def test_legal_path_advances_one_step_at_a_time():
    d = Decision(state=State.NEW)
    d = core.transition(d, State.CATEGORIZED)
    assert d.state is State.CATEGORIZED
    d = core.transition(d, State.ROUTED)
    assert d.state is State.ROUTED
    d = core.transition(d, State.DRAFTED)
    assert d.state is State.DRAFTED
    d = core.transition(d, State.CLOSED)
    assert d.state is State.CLOSED


@pytest.mark.parametrize(
    "src,dst",
    [
        (State.NEW, State.ROUTED),
        (State.NEW, State.DRAFTED),
        (State.NEW, State.CLOSED),
        (State.NEW, State.NEW),
        (State.CATEGORIZED, State.DRAFTED),
        (State.CATEGORIZED, State.CLOSED),
        (State.ROUTED, State.NEW),
        (State.ROUTED, State.CLOSED),
        (State.DRAFTED, State.ROUTED),
        (State.CLOSED, State.NEW),
        (State.CLOSED, State.DRAFTED),
    ],
)
def test_illegal_transitions_raise(src, dst):
    with pytest.raises(core.TransitionError):
        core.transition(Decision(state=src), dst)


def test_can_transition_matches_table():
    legal = {
        (State.NEW, State.CATEGORIZED),
        (State.CATEGORIZED, State.ROUTED),
        (State.ROUTED, State.DRAFTED),
        (State.DRAFTED, State.CLOSED),
    }
    for src, dst in itertools.product(State, State):
        assert core.can_transition(src, dst) == ((src, dst) in legal)


def test_closed_is_terminal():
    for dst in State:
        assert not core.can_transition(State.CLOSED, dst)

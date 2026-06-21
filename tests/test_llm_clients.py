"""The package imports with no SDK and no API key; the Anthropic import is lazy."""

from __future__ import annotations

import importlib

import agentcore
from agentcore.llm import AnthropicLLMClient, FakeLLMClient, LLMClient


def test_package_imports_without_anthropic_or_key():
    # Reimport to confirm import works regardless of environment.
    importlib.reload(agentcore)
    assert agentcore.__version__


def test_fake_client_satisfies_protocol():
    assert isinstance(FakeLLMClient(), LLMClient)


def test_anthropic_client_constructs_without_key_or_sdk():
    # Construction must not import the SDK or require a key.
    client = AnthropicLLMClient()
    assert client.model == "claude-sonnet-4-6"
    assert isinstance(client, LLMClient)


def test_fake_client_records_calls_and_consumes_in_order():
    client = FakeLLMClient(responses=[{"a": 1}, {"b": 2}])
    schema = {"type": "object"}
    first = client.complete(system="s", user="u1", schema=schema)
    second = client.complete(system="s", user="u2", schema=schema)
    assert first == {"a": 1}
    assert second == {"b": 2}
    assert [c["user"] for c in client.calls] == ["u1", "u2"]


def test_fake_client_router_mode():
    client = FakeLLMClient(router=lambda user, schema: {"echo": user})
    assert client.complete(system="", user="hi", schema={}) == {"echo": "hi"}


def test_fake_client_json_string_is_parsed():
    client = FakeLLMClient(responses=['{"category": "billing"}'])
    assert client.complete(system="", user="", schema={}) == {"category": "billing"}


def test_fake_client_non_json_string_wrapped_as_raw():
    client = FakeLLMClient(responses=["not json at all"])
    assert client.complete(system="", user="", schema={}) == {"_raw": "not json at all"}

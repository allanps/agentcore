"""LLM seam.

The agent calls the model only at named, typed edges. Every edge goes through
``LLMClient.complete``, which takes a prompt and a JSON schema and returns a
parsed dict. The deterministic core never touches the model directly: it asks
an edge for a typed value, then validates and clamps that value itself.

Two implementations ship here:

- ``FakeLLMClient`` returns canned responses for tests and offline demos. It is
  deterministic and needs no network or API key.
- ``AnthropicLLMClient`` is the real default. The ``anthropic`` import is lazy
  so this module imports without the SDK installed and without a key.

The contract is intentionally thin. The model returns a dict; the core decides
what is valid. Garbage in from the model cannot violate a rule, because the
core re-checks everything (see ``core.py``).
"""

from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable

# Latest Claude model ids. Default to Sonnet for cost; callers can override.
MODEL_OPUS = "claude-opus-4-8"
MODEL_SONNET = "claude-sonnet-4-6"
MODEL_HAIKU = "claude-haiku-4-5-20251001"
DEFAULT_MODEL = MODEL_SONNET


@runtime_checkable
class LLMClient(Protocol):
    """A single typed edge to a language model.

    ``complete`` takes a system prompt, a user message, and a JSON schema that
    describes the expected output shape. It returns a parsed ``dict``. The
    implementation is responsible only for producing a dict; correctness and
    safety are enforced by the caller in the deterministic core.
    """

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        ...


class FakeLLMClient:
    """Deterministic client for tests and offline demos.

    Construct it with a list of responses (consumed in order) or a routing
    function that maps the user message to a response dict. This lets tests
    feed adversarial or malformed model outputs and assert the core stays
    within its rules regardless.

    Router signature: ``router(user, schema) -> response``. The schema lets a
    router tell the edges apart (each edge declares a distinct output field).
    """

    def __init__(
        self,
        responses: list[Any] | None = None,
        *,
        router: Any = None,
        default: Any = None,
    ) -> None:
        self._responses = list(responses or [])
        self._router = router
        self._default = default
        self._calls: list[dict[str, Any]] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        """Record of every edge invocation, for test assertions."""
        return self._calls

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        self._calls.append({"system": system, "user": user, "schema": schema})

        if self._router is not None:
            value = self._router(user, schema)
        elif self._responses:
            value = self._responses.pop(0)
        else:
            value = self._default

        return _coerce_to_dict(value)


def _coerce_to_dict(value: Any) -> dict[str, Any]:
    """Normalize a fake response into a dict.

    Tests pass dicts, JSON strings, or even non-JSON garbage to simulate a
    misbehaving model. Anything that is not a dict becomes
    ``{"_raw": <value>}`` so the core's validation path is exercised rather
    than crashing here.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return {"_raw": value}
        if isinstance(parsed, dict):
            return parsed
        return {"_raw": parsed}
    return {"_raw": value}


class AnthropicLLMClient:
    """Real client backed by the Anthropic Messages API.

    The ``anthropic`` SDK is imported lazily inside ``complete`` so importing
    this module never requires the SDK or an API key. The model is asked to
    return JSON matching ``schema`` via structured outputs; the result is
    parsed to a dict and handed back to the core, which validates it.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            import anthropic  # lazy: only needed when actually calling the API

            self._client = (
                anthropic.Anthropic(api_key=self._api_key)
                if self._api_key
                else anthropic.Anthropic()
            )
        return self._client

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        client = self._ensure_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=max_tokens or self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": schema,
                }
            },
        )
        text = next(
            (b.text for b in response.content if getattr(b, "type", None) == "text"),
            "",
        )
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return {"_raw": text}
        if isinstance(parsed, dict):
            return parsed
        return {"_raw": parsed}

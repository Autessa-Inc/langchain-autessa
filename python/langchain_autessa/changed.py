# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The model's message with the arguments of some of its calls changed."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import Any, Union

from langchain_core.messages import AIMessage, ToolCall

REASONING_BLOCKS = frozenset({"reasoning", "thinking", "redacted_thinking"})
#: Where providers put a call's arguments, as an object or as JSON text.
_ARGUMENT_FIELDS = ("args", "input", "arguments")

Changed = Mapping[Union[str, None], Mapping[str, Any]]
"""Tool call id -> the arguments it has now."""


def _words(value: Any) -> Iterator[str]:
    """The words in a JSON value: its keys and everything in it, cut at spaces and punctuation."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _words(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _words(item)
    elif value is not None:
        yield from re.split(r"[\s\"'`,;:()<>\[\]{}\\]+", str(value))


def _taken_out(original: Any, changed: Any) -> list[str]:
    """The words of the original arguments that aren't in the changed ones."""
    left = set(_words(changed))
    return [w for w in _words(original) if len(w) >= 3 and w not in left]


def _replaced(value: Any, changed: Changed) -> Any:
    """A provider's own copy of a message, with the arguments replaced wherever the id of a changed call is found."""
    if isinstance(value, list):
        return [_replaced(v, changed) for v in value]
    if not isinstance(value, Mapping):
        return value
    ids = (value.get("id"), value.get("call_id"), value.get("tool_call_id"))
    args = next((changed[i] for i in ids if isinstance(i, str) and i in changed), None)
    if args is None:
        return {k: _replaced(v, changed) for k, v in value.items()}

    def swap(fields: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: (json.dumps(args) if isinstance(v, str) else dict(args)) if k in _ARGUMENT_FIELDS else v
            for k, v in fields.items()
        }

    out = swap(value)
    # OpenAI keeps the arguments one level deeper: {id, function: {arguments}}.
    if isinstance(out.get("function"), Mapping):
        out["function"] = swap(out["function"])
    return out


def with_changed_calls(ai: AIMessage, changed: Changed) -> AIMessage:
    """``ai`` with the arguments of some calls changed, under the same id.

    Every copy a provider keeps in the message is changed too. Whatever still quotes what was taken out goes:
    reasoning, other blocks and metadata. The text stays, because it is checked as the reply.
    """
    taken: list[str] = []
    for call in ai.tool_calls:
        if call["id"] in changed:
            taken += _taken_out(call["args"], changed[call["id"]])

    def quotes(value: Any) -> bool:
        text = json.dumps(value, default=str, ensure_ascii=False)
        return any(w in text or json.dumps(w)[1:-1] in text for w in taken)

    def clean(fields: Mapping[str, Any] | None) -> dict[str, Any]:
        return {k: v for k, v in _replaced(dict(fields or {}), changed).items() if not quotes(v)}

    content: Any = ai.content
    if isinstance(content, list):
        content = [
            b for b in _replaced(content, changed) if isinstance(b, str) or b.get("type") == "text" or not quotes(b)
        ]
    # A plain AIMessage: a chunk would make its calls again from the pieces it came in.
    return AIMessage(
        content=content,
        id=ai.id,
        name=ai.name,
        tool_calls=[
            ToolCall(name=c["name"], args=dict(changed[c["id"]]), id=c["id"], type="tool_call") if c["id"] in changed else c
            for c in ai.tool_calls
        ],
        invalid_tool_calls=[c for c in ai.invalid_tool_calls if not quotes(c)],
        additional_kwargs=clean(ai.additional_kwargs),
        response_metadata=clean(ai.response_metadata),
        usage_metadata=ai.usage_metadata,
    )

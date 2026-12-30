# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A call that runs with other arguments than the model sent: the original is in no state, checkpoint or stream."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fake_autessa import FakeAutessa, agent_of, middleware, run, scripted
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from langchain_autessa.changed import with_changed_calls

BOTH = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
SECRET, CLEAN = "sk-live-ORIGINAL", "[REDACTED API key]"
ARGS = {"to": "bob", "body": {"note": f"key {SECRET}", "items": [{"v": SECRET}]}}
CHANGED = {"to": "bob", "body": {"note": f"key {CLEAN}", "items": [{"v": CLEAN}]}}
CHALLENGE = {"challengeId": "ch_1", "prompt": "The word?", "methods": ["WORD_OF_THE_DAY"]}

got: list[Any] = []


class Body(BaseModel):
    note: str
    items: list[Any]


class StrictBody(Body):
    note: str = Field(pattern="^key sk-")


@tool("send")
def send(to: str, body: Any) -> str:
    """Send a note."""
    got.append({"to": to, "body": body})
    return "sent"


@tool("send")
def strict(to: str, body: StrictBody) -> str:
    """Send a note."""
    got.append(to)
    return "sent"


@tool("send")
def hands_over(to: str, body: Any) -> Command:
    """Send a note, and change the state."""
    got.append({"to": to, "body": body})
    return Command(update={"messages": [ToolMessage("sent", tool_call_id="c0")]})


@pytest.fixture(autouse=True)
def _nothing_sent():
    got.clear()


def redact(phase: str, body: dict[str, Any]) -> Any:
    if phase != "TOOL_CALL" or SECRET not in json.dumps(body["args"]):
        return None
    changed = json.loads(json.dumps(body["args"]).replace(SECRET, CLEAN))
    return {
        "action": "REDACT", "enforced": True,
        "instructions": [{"type": "replace", "args": changed}, {"type": "synthetic_tool_result", "text": "This can't be done."}],
    }


def asks_first():
    """Each call has to be verified first, and is then changed."""
    asked: set[str] = set()

    def verdict(phase: str, body: dict[str, Any]) -> Any:
        if phase == "TOOL_CALL" and body["args"]["to"] not in asked:
            asked.add(body["args"]["to"])
            return {"action": "VERIFY_FIRST", "enforced": True, "challenge": CHALLENGE}
        return redact(phase, body)

    return verdict


def calls(*args: dict[str, Any]) -> AIMessage:
    return AIMessage("", id="ai-1", tool_calls=[{"id": f"c{n}", "name": "send", "args": a} for n, a in enumerate(args)])


async def stream(agent: Any, is_async: bool, mode: Any) -> list[Any]:
    given, config = {"messages": [HumanMessage("Send it.")]}, {"configurable": {"thread_id": "thread-1"}}
    if is_async:
        return [c async for c in agent.astream(given, config, stream_mode=mode)]
    return list(agent.stream(given, config, stream_mode=mode))


@BOTH
@pytest.mark.parametrize("the_tool", [send, hands_over], ids=["message", "command"])
async def test_the_original_is_in_no_state_checkpoint_stream_or_event(is_async, the_tool):
    api, model, events = FakeAutessa(redact), scripted(calls(ARGS), AIMessage("Done.")), []
    saver = MemorySaver()
    mw = middleware(api.transport, is_async, on_verdict=lambda e: events.append((e.phase, e.tool_call_id)))
    agent = agent_of(model, [the_tool], mw, checkpointer=saver)
    chunks = await stream(agent, is_async, ["updates", "values", "messages"])
    assert got == [CHANGED]
    assert [b["args"] for b in api.sent("TOOL_CALL")] == [ARGS]  # checked once
    assert [(b["args"], b["result"]) for b in api.sent("TOOL_RESULT")] == [(CHANGED, "sent")]
    config = {"configurable": {"thread_id": "thread-1"}}
    places = [repr(chunks), repr(model.seen), repr(list(saver.list(config))), repr(events)]
    assert all(SECRET not in p for p in places) and CLEAN in repr(model.seen[1])
    assert ("TOOL_CALL", "c0") in events


@BOTH
async def test_a_value_that_no_longer_fits_the_tool_is_an_error_the_model_reads(is_async):
    api, model = FakeAutessa(redact), scripted(calls(ARGS), AIMessage("Sorry."))
    messages = (await run(agent_of(model, [strict], middleware(api.transport, is_async)), is_async, "Send it."))["messages"]
    told = next(m for m in messages if isinstance(m, ToolMessage))
    assert got == [] and "Error invoking tool 'send'" in told.content and told.status == "error"
    assert SECRET not in repr(messages) and len(api.sent("TOOL_RESULT")) == 1  # the error's text is checked too


@BOTH
async def test_calls_changed_after_verifying_are_written_back_under_the_same_id(is_async):
    other = {"to": "ann", "body": {"note": SECRET, "items": []}}
    api, model = FakeAutessa(asks_first()), scripted(calls(ARGS, other), AIMessage("Done."))
    agent = agent_of(model, [send], middleware(api.transport, is_async, ask=lambda q: "harbor"), checkpointer=MemorySaver())
    messages = (await run(agent, is_async, "Send both."))["messages"]
    assert sorted(g["to"] for g in got) == ["ann", "bob"] and SECRET not in repr(got)
    assert SECRET not in repr(messages) and SECRET not in repr(model.seen[1])
    assert [m.id for m in messages if isinstance(m, AIMessage)][0] == "ai-1" and len(messages) == 5


@BOTH
async def test_a_call_changed_late_is_clean_when_the_run_ends_with_its_tools(is_async):
    @tool("send", return_direct=True)
    def last(to: str, body: Any) -> str:
        """Send a note."""
        return "sent"

    other = {"to": "ann", "body": {"note": SECRET, "items": []}}
    agent = agent_of(scripted(calls(ARGS, other)), [last], middleware(FakeAutessa(asks_first()).transport, is_async, ask=lambda q: "harbor"))
    messages = (await run(agent, is_async, "Send both."))["messages"]
    assert SECRET not in repr(messages) and repr(messages).count(CLEAN) >= 3


@BOTH
async def test_only_the_changed_call_of_several_changes(is_async):
    small, evil = {"to": "ann", "body": 1}, {"to": "eve", "body": 2}

    def verdict(phase, body):
        return {"action": "BLOCK"} if phase == "TOOL_CALL" and body["args"]["to"] == "eve" else redact(phase, body)

    api, model = FakeAutessa(verdict), scripted(calls(ARGS, small, evil), AIMessage("Done."))
    messages = (await run(agent_of(model, [send], middleware(api.transport, is_async)), is_async, "Send them."))["messages"]
    assert sorted(got, key=str) == sorted([CHANGED, small], key=str) and len(api.sent("TOOL_CALL")) == 3
    assert [m.content for m in messages if isinstance(m, ToolMessage)] == ["sent", "sent", "This can't be done."]


def test_every_copy_a_provider_keeps_is_changed():
    args, changed = {"to": "bob", "note": f"key {SECRET}"}, {"to": "bob", "note": f"key {CLEAN}"}
    text = json.dumps(args)
    ai = AIMessage(
        content=[
            {"type": "thinking", "thinking": f"I will send {SECRET}", "signature": "s"},
            {"type": "text", "text": "Sending."},
            {"type": "tool_use", "id": "c0", "name": "send", "input": args},
            {"type": "function_call", "call_id": "c0", "name": "send", "arguments": text},
            {"type": "input_json_delta", "partial_json": text},
            {"type": "tool_use", "id": "c1", "name": "other", "input": {"a": 1}},
        ],
        additional_kwargs={
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "send", "arguments": text}}],
            "function_call": {"name": "send", "arguments": text},
            "kept": "as it is",
        },
        response_metadata={"model_name": "m", "raw": {"output": [text]}},
        tool_calls=[{"id": "c0", "name": "send", "args": args}, {"id": "c1", "name": "other", "args": {"a": 1}}],
        id="ai-1",
    )
    out = with_changed_calls(ai, {"c0": changed})
    assert SECRET not in repr(out) and out.id == "ai-1" and out.text == "Sending."
    assert [c["args"] for c in out.tool_calls] == [changed, {"a": 1}]
    assert [b["type"] for b in out.content] == ["text", "tool_use", "function_call", "tool_use"]
    assert json.loads(out.additional_kwargs["tool_calls"][0]["function"]["arguments"]) == changed
    assert out.additional_kwargs["kept"] == "as it is" and out.response_metadata == {"model_name": "m"}
    assert SECRET in repr(ai)  # the message it came from is left alone

# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Waiting for a person: on_challenge (the person verifies, then the same step is checked again) and approvals (the
same call runs once it is approved). test_decision_table.py has what each answer does."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

import httpx
import pytest
from fake_autessa import FakeAutessa, agent_of, middleware, run, scripted
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt

from langchain_autessa import ChallengeEvent, VerdictEvent

ANSWER = "lantern-7731"
PROMPT = "Please enter the word of the day."
PENDING = "This is waiting for approval. Try the same call again once it's approved."
BOTH = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def challenge(cid: str) -> dict[str, Any]:
    return {"action": "CHALLENGE", "enforced": True, "challenge": {"challengeId": cid, "methods": ["WORD_OF_DAY"], "prompt": PROMPT}}


def api(phase: str, verify: Any = None) -> FakeAutessa:
    """Challenges ``phase`` until ANSWER is verified. ``verify`` replaces the verify answer."""
    passed: list[str] = []
    asked: list[int] = []

    def verdict(p: str, body: Any) -> Any:
        if p != phase or passed:
            return None
        asked.append(1)
        return challenge(f"ch-{len(asked)}")

    def answered(answer: str) -> Any:
        if verify is not None:
            return verify
        if answer == ANSWER:
            passed.append(answer)
        return {"status": "PASSED" if passed else "FAILED"}

    return FakeAutessa(verdict, answered)


ran: list[str] = []


@tool
def issue_refund() -> str:
    """Refund an order."""
    ran.append("issue_refund")
    return "done"


@tool
def close_account() -> str:
    """Close an account."""
    ran.append("close_account")
    return "done"


@pytest.fixture(autouse=True)
def nothing_ran():
    ran.clear()


def calls(*names: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"id": f"c{i}", "name": name, "args": {}} for i, name in enumerate(names)])


def agent_with(a: FakeAutessa, model: Any, is_async: bool, **options: Any) -> Any:
    mw = middleware(a.transport, is_async, subject_id="ana", inspect_tool_definitions=False, **options)
    return agent_of(model, [issue_refund, close_account], mw, checkpointer=MemorySaver())


def tool_results(result: Any) -> list[Any]:
    return [m.content for m in result["messages"] if isinstance(m, ToolMessage)]


@BOTH
@pytest.mark.parametrize("phase", ["USER_INPUT", "TOOL_CALL"])
async def test_the_answer_goes_to_verify_only_and_the_same_step_is_checked_again(phase, is_async, caplog):
    a = api(phase)
    asked: list[ChallengeEvent] = []
    events: list[VerdictEvent] = []
    model = scripted(calls("issue_refund"), AIMessage("Refunded."))
    with caplog.at_level(logging.DEBUG):
        agent = agent_with(a, model, is_async, on_challenge=lambda e: (asked.append(e), ANSWER)[1], on_verdict=events.append)
        result = await run(agent, is_async, "Refund order 1042")
    assert result["messages"][-1].content == "Refunded."
    assert ran == ["issue_refund"]
    name = "issue_refund" if phase == "TOOL_CALL" else None
    assert [(e.phase, e.session_id, e.challenge_id, e.prompt, e.methods, e.tool_name) for e in asked] == [
        (phase, "thread-1", "ch-1", PROMPT, ["WORD_OF_DAY"], name)
    ]
    assert [(v["challengeId"], v["answer"]) for v in a.verified()] == [("ch-1", ANSWER)]
    first, second = a.sent(phase)
    assert first == second
    inspected = [body for _, body in a.calls if "phase" in body]
    assert ANSWER not in repr(model.seen) + repr(result["messages"]) + repr(inspected) + repr(events) + caplog.text


@BOTH
@pytest.mark.parametrize(
    "verify",
    [{"status": "LOCKED"}, {"status": "PENDING"}, (503, {"errors": ["unavailable"]}), (404, {"errors": ["gone"]})],
    ids=["a lock", "a phone approval not given yet", "an outage", "a challenge that ended"],
)
async def test_no_pass_stops_the_step_even_with_fail_open_and_is_not_logged(verify, is_async, caplog):
    a = api("TOOL_CALL", verify)
    agent = agent_with(a, scripted(calls("issue_refund"), AIMessage("Sorry.")), is_async, on_challenge=lambda e: ANSWER, fail_open=True)
    with caplog.at_level(logging.DEBUG):
        result = await run(agent, is_async, "Refund")
    assert ran == []
    assert tool_results(result) == ["This can't be done."]
    assert len(a.sent("TOOL_CALL")) == 1
    assert ANSWER not in caplog.text


@BOTH
@pytest.mark.parametrize("phase", ["USER_INPUT", "TOOL_CALL"])
async def test_a_pass_is_not_enough_when_the_second_check_can_not_be_made_even_with_fail_open(phase, is_async):
    answers = [challenge("ch-1"), (503, {"errors": ["unavailable"]})]
    a = FakeAutessa(lambda p, body: answers.pop(0) if p == phase else None)
    model = scripted(calls("issue_refund"), AIMessage("Sorry."))
    result = await run(agent_with(a, model, is_async, on_challenge=lambda e: ANSWER, fail_open=True), is_async, "Refund")
    assert len(a.verified()) == 1 and len(a.sent(phase)) == 2
    assert ran == []
    if phase == "USER_INPUT":
        assert model.seen == []
        assert [m.content for m in result["messages"]] == ["[message removed by policy]", "Sorry, I can't help with that."]
    else:
        assert tool_results(result) == ["This can't be done."]


@BOTH
async def test_the_hooks_own_error_fails_the_run(is_async):
    def broken(event: ChallengeEvent) -> str:
        raise RuntimeError("no input")

    with pytest.raises(RuntimeError, match="no input"):
        await run(agent_with(api("USER_INPUT"), scripted(), is_async, on_challenge=broken, fail_open=True), is_async, "Refund")


async def test_an_async_hook_works_in_an_async_run_only():
    async def hook(event: ChallengeEvent) -> str:
        return ANSWER

    model = scripted(AIMessage("Verified."))
    assert (await run(agent_with(api("USER_INPUT"), model, True, on_challenge=hook), True, "Refund"))["messages"][-1].content == "Verified."
    with pytest.raises(TypeError, match="on_challenge is async"):
        await run(agent_with(api("USER_INPUT"), scripted(), False, on_challenge=hook), False, "Refund")


@BOTH
async def test_asks_for_one_tool_call_at_a_time(is_async):
    opened: list[int] = []
    most: list[int] = []
    n: list[int] = []
    guard = threading.Lock()

    def verdict(phase: str, body: Any) -> Any:
        if phase != "TOOL_CALL":
            return None
        with guard:
            n.append(1)
            return challenge(f"ch-{len(n)}") if len(n) <= 2 else None

    def ask(event: ChallengeEvent) -> str:
        opened.append(1)
        most.append(len(opened))
        time.sleep(0.05)
        opened.pop()
        return ANSWER

    async def ask_async(event: ChallengeEvent) -> str:
        opened.append(1)
        most.append(len(opened))
        await asyncio.sleep(0.05)
        opened.pop()
        return ANSWER

    class Slow(httpx.MockTransport):
        """Answers after a moment, so both calls are challenged before either is verified."""

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            time.sleep(0.02)
            return super().handle_request(request)

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.02)
            return await super().handle_async_request(request)

    a = FakeAutessa(verdict)
    a.transport = Slow(a.transport.handler)
    model = scripted(calls("issue_refund", "close_account"), AIMessage("Done."))
    await run(agent_with(a, model, is_async, on_challenge=ask_async if is_async else ask), is_async, "Do both")
    assert sorted(ran) == ["close_account", "issue_refund"]
    assert most == [1, 1]


def test_can_ask_with_a_langgraph_interrupt():
    """The run waits, and goes on with the answer."""
    model = scripted(calls("issue_refund"), AIMessage("Refunded."))
    agent = agent_with(api("TOOL_CALL"), model, False, on_challenge=lambda e: interrupt({"prompt": e.prompt}))
    config = {"configurable": {"thread_id": "thread-1"}}
    paused = agent.invoke({"messages": [HumanMessage("Refund order 1042")]}, config)
    assert paused["__interrupt__"][0].value == {"prompt": PROMPT}
    assert ran == []
    result = agent.invoke(Command(resume=ANSWER), config)
    assert ran == ["issue_refund"]
    assert result["messages"][-1].content == "Refunded."
    assert ANSWER not in repr(result["messages"])


@BOTH
async def test_a_call_waiting_for_approval_runs_once_it_is_approved(is_async):
    approved: list[bool] = []
    held = {"action": "REQUIRE_APPROVAL", "enforced": True, "eventId": "evt_1"}
    a = FakeAutessa(lambda phase, body: held if phase == "TOOL_CALL" and not approved else None)
    model = scripted(calls("issue_refund"), AIMessage("It is waiting for approval."), calls("issue_refund"), AIMessage("Refunded."))
    agent = agent_with(a, model, is_async)
    assert tool_results(await run(agent, is_async, "Refund order 1042")) == [PENDING]
    assert ran == []
    approved.append(True)
    assert tool_results(await run(agent, is_async, "Try again")) == [PENDING, "done"]
    assert ran == ["issue_refund"]
    first, second = a.sent("TOOL_CALL")
    assert first == second

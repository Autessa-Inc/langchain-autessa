# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A tool call or a result that waits for the person to verify."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
import pytest
from fake_autessa import FakeAutessa, agent_of, middleware, run, scripted
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt

from autessa.firewall import UNCHECKED_CALL, VerifyAnswer
from autessa.firewall import _verification as sdk

ANSWER = "lantern-7731"
PROMPT = "Please enter the word of the day."
TELL_THEM = "This needs the person to verify who they are first. Tell them. Once they have verified, try the same call again."
BOTH = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def held(n: int = 1) -> dict[str, Any]:
    challenge = {"challengeId": f"ch-{n}", "methods": ["WORD_OF_THE_DAY"], "prompt": PROMPT, "attemptsLeft": 3}
    hold = {"type": "hold", "kind": "VERIFY", "id": f"ch-{n}", "otherwise": [{"type": "synthetic_tool_result", "text": TELL_THEM}]}
    return {"action": "VERIFY_FIRST", "enforced": True, "challenge": challenge, "instructions": [hold]}


def api(phase: str = "TOOL_CALL", statuses: Any = None) -> FakeAutessa:
    """``phase`` waits until ANSWER was given. ``statuses``: the answers to verify instead."""
    passed: list[str] = []
    asked: list[int] = []

    def verdict(p: str, body: Any) -> Any:
        if p != phase or passed:
            return None
        asked.append(1)
        return held(len(asked))

    def answered(answer: str) -> Any:
        if statuses:
            return statuses.pop(0)
        if answer == ANSWER:
            passed.append(answer)
            return {"status": "PASSED"}
        return {"status": "FAILED", "attemptsLeft": 2}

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


def told(result: Any) -> list[Any]:
    return [m.content for m in result["messages"] if isinstance(m, ToolMessage)]


@BOTH
async def test_the_answer_goes_to_verify_only_and_the_same_call_is_checked_again(is_async, caplog):
    a, asked, events, verdicts = api(), [], [], []
    model = scripted(calls("issue_refund"), AIMessage("Refunded."))
    answers = ["wrong one", ANSWER]
    with caplog.at_level(logging.DEBUG):
        agent = agent_with(
            a, model, is_async, ask=lambda q: (asked.append(q), answers.pop(0))[1], on_verification=events.append, on_verdict=verdicts.append
        )
        result = await run(agent, is_async, "Refund order 1042")
    assert result["messages"][-1].content == "Refunded." and ran == ["issue_refund"]
    assert [(q.challenge_id, q.prompt, q.tool_name, q.attempts_left, q.again) for q in asked] == [
        ("ch-1", PROMPT, "issue_refund", 3, None), ("ch-1", PROMPT, "issue_refund", 2, "WRONG_ANSWER"),
    ]
    assert [(v["challengeId"], v["answer"]) for v in a.verified()] == [("ch-1", "wrong one"), ("ch-1", ANSWER)]
    first, second = a.sent("TOOL_CALL")
    assert first == second
    (event,) = events
    assert (event.phase, event.session_id, event.tool_name, event.tool_call_id) == ("TOOL_RESULT", "thread-1", "issue_refund", "c0")
    assert (event.verification, event.cant_verify, event.challenge) == ("PASSED", None, None)
    assert [v.phase for v in verdicts] == ["USER_INPUT", "TOOL_CALL", "TOOL_CALL", "TOOL_RESULT", "FINAL_RESPONSE"]
    inspected = [body for _, body in a.calls if "phase" in body]
    for answer in (ANSWER, "wrong one"):
        assert answer not in repr(model.seen) + repr(result["messages"]) + repr(inspected) + repr(events) + repr(verdicts) + caplog.text


@BOTH
@pytest.mark.parametrize("answer", [None, "Never mind.", " "], ids=["none", "words", "blank"])
async def test_never_mind_sends_nothing(answer, is_async):
    a, events = api(), []
    result = await run(agent_with(a, scripted(calls("issue_refund"), AIMessage("Alright.")), is_async, ask=lambda q: answer, on_verification=events.append), is_async, "Refund")
    assert ran == [] and a.verified() == [] and events[0].verification == "DECLINED"
    (text,) = told(result)
    assert "they chose not to" in text  # so the model doesn't ask again at once


@BOTH
async def test_a_question_nobody_answers_ends(is_async, monkeypatch):
    monkeypatch.setattr(sdk, "MIN_WAIT", 0.05)
    monkeypatch.setattr(sdk, "MAX_WAIT", 0.05)

    async def forever(question):
        await asyncio.sleep(30)

    a, events = api(), []
    ask = forever if is_async else (lambda q: (q.signal.wait(5), None)[1])
    result = await run(agent_with(a, scripted(calls("issue_refund"), AIMessage("Alright.")), is_async, ask=ask, on_verification=events.append), is_async, "Refund")
    assert ran == [] and told(result) == [TELL_THEM] and events[0].verification == "EXPIRED"


@BOTH
async def test_a_lockout_says_until_when(is_async):
    until = "2030-01-01T00:00:00Z"
    why = {"code": "LOCKED_OUT", "message": "Paused.", "until": until}
    answers = [held(), {"action": "BLOCK", "enforced": True, "reasons": ["AUTH_LOCKED"], "cantVerify": why}]
    a = FakeAutessa(lambda p, body: answers.pop(0) if p == "TOOL_CALL" else None, lambda answer: {"status": "LOCKED", "until": until})
    events: list[Any] = []
    result = await run(agent_with(a, scripted(calls("issue_refund"), AIMessage("Sorry.")), is_async, ask=lambda q: "x", on_verification=events.append), is_async, "Refund")
    assert ran == [] and told(result) == ["This can't be done."]
    assert (events[0].verification, events[0].cant_verify.code, events[0].until) == ("LOCKED_OUT", "LOCKED_OUT", until)


@BOTH
@pytest.mark.parametrize("second", [{"action": "BLOCK"}, (503, {"errors": ["unavailable"]})], ids=["block", "outage"])
async def test_a_pass_alone_never_runs_the_tool_even_with_fail_open(second, is_async):
    answers = [held(), second]
    a = FakeAutessa(lambda p, body: answers.pop(0) if p == "TOOL_CALL" else None)
    agent = agent_with(a, scripted(calls("issue_refund"), AIMessage("Sorry.")), is_async, ask=lambda q: ANSWER, fail_open=True)
    result = await run(agent, is_async, "Refund")
    assert ran == [] and len(a.verified()) == 1 and len(a.sent("TOOL_CALL")) == 2
    assert told(result) == [UNCHECKED_CALL if isinstance(second, tuple) else "This can't be done."]


@BOTH
async def test_an_app_that_breaks_while_it_asks_stops_the_call(is_async, caplog):
    def broken(question):
        raise RuntimeError(f"no input for {ANSWER}")

    result = await run(agent_with(api(), scripted(calls("issue_refund"), AIMessage("Sorry.")), is_async, ask=broken, fail_open=True), is_async, "Refund")
    assert ran == [] and told(result) == [UNCHECKED_CALL]
    ours = [r.getMessage() for r in caplog.records if r.name == "langchain_autessa"]
    assert any("STEP_STILL_HELD" in line for line in ours) and ANSWER not in "".join(ours)


async def test_an_async_ask_works_in_an_async_run_only():
    async def ask(question):
        return VerifyAnswer(ANSWER, spoken=False)

    await run(agent_with(api(), scripted(calls("issue_refund"), AIMessage("Done.")), True, ask=ask), True, "Refund")
    assert ran == ["issue_refund"]
    with pytest.raises(TypeError, match="ask is async"):
        await run(agent_with(api(), scripted(calls("issue_refund"), AIMessage("Done.")), False, ask=ask), False, "Refund")


@BOTH
async def test_two_calls_side_by_side_ask_once(is_async):
    class Slow(httpx.MockTransport):
        """Answers after a moment, so both calls wait before either is verified."""

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            time.sleep(0.02)
            return super().handle_request(request)

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.02)
            return await super().handle_async_request(request)

    a, asked = api(), []
    a.transport = Slow(a.transport.handler)
    model = scripted(calls("issue_refund", "close_account"), AIMessage("Done."))
    await run(agent_with(a, model, is_async, ask=lambda q: (asked.append(q), ANSWER)[1]), is_async, "Do both")
    assert sorted(ran) == ["close_account", "issue_refund"] and len(asked) == 1


@BOTH
async def test_without_ask_the_app_gets_the_question_and_the_same_call_runs_after_the_answer(is_async):
    a, events = api(), []
    model = scripted(calls("issue_refund"), AIMessage("Please verify."), calls("issue_refund"), AIMessage("Refunded."))
    agent = agent_with(a, model, is_async, on_verification=events.append)
    assert told(await run(agent, is_async, "Refund order 1042")) == [TELL_THEM] and ran == []
    (event,) = events
    assert (event.verification, event.challenge.challenge_id, event.challenge.prompt) == (None, "ch-1", PROMPT)
    client = middleware(a.transport, is_async)
    given = client.async_firewall.handle_challenge("ch-1", ANSWER) if is_async else client.firewall.handle_challenge("ch-1", ANSWER)
    assert (await given if is_async else given).passed
    assert told(await run(agent, is_async, "I have verified.")) == [TELL_THEM, "done"] and ran == ["issue_refund"]


@BOTH
@pytest.mark.parametrize("phase", ["TOOL_CALL", "TOOL_RESULT"])
async def test_a_langgraph_interrupt_pauses_the_run_and_the_tool_runs_once(phase, is_async):
    a = api(phase)
    model = scripted(calls("issue_refund"), AIMessage("Refunded."))
    mw = middleware(a.transport, is_async, subject_id="ana", ask=lambda q: interrupt({"id": q.challenge_id, "prompt": q.prompt}))
    agent = agent_of(model, [issue_refund], mw, checkpointer=MemorySaver())
    paused = await run(agent, is_async, "Refund order 1042")
    question = paused["__interrupt__"][0].value
    assert question["prompt"] == PROMPT and ran == ([] if phase == "TOOL_CALL" else ["issue_refund"])
    client = mw.async_firewall if is_async else mw.firewall
    given = client.handle_challenge(question["id"], ANSWER)
    assert (await given if is_async else given).passed
    result = await run(agent, is_async, Command(resume=True))
    assert ran == ["issue_refund"] and told(result) == ["done"] and result["messages"][-1].content == "Refunded."


@BOTH
async def test_a_result_waits_and_the_same_call_gets_it_without_running_again(is_async):
    a, events = api("TOOL_RESULT"), []
    model = scripted(calls("issue_refund"), AIMessage("Please verify."), calls("issue_refund"), AIMessage("Here it is."))
    mw = middleware(a.transport, is_async, subject_id="ana", on_verification=events.append)
    agent = agent_of(model, [issue_refund], mw, checkpointer=MemorySaver())
    first = await run(agent, is_async, "Refund order 1042")
    assert told(first) == [TELL_THEM] and events[0].phase == "TOOL_RESULT" and events[0].challenge.challenge_id == "ch-1"
    client = mw.async_firewall if is_async else mw.firewall
    given = client.handle_challenge("ch-1", ANSWER)
    await given if is_async else given
    second = await run(agent, is_async, "I have verified.")
    assert ran == ["issue_refund"] and told(second)[1] == "done"
    assert [m.tool_call_id for m in second["messages"] if isinstance(m, ToolMessage)] == ["c0", "c0"]


@BOTH
async def test_the_check_of_a_call_counts_only_for_the_arguments_and_the_time_it_was_made_for(is_async, monkeypatch):
    monkeypatch.setattr("langchain_autessa.middleware._EARLY_SECONDS", -1.0)
    a = FakeAutessa(lambda p, body: None)
    await run(agent_with(a, scripted(calls("issue_refund"), AIMessage("Done.")), is_async), is_async, "Refund")
    assert len(a.sent("TOOL_CALL")) == 2 and ran == ["issue_refund"]


@BOTH
@pytest.mark.parametrize("off", ["tool_calls", "tool_results"])
async def test_one_check_can_be_off_while_the_other_asks(off, is_async):
    a, events, verdicts = api("TOOL_RESULT" if off == "tool_calls" else "TOOL_CALL"), [], []
    model = scripted(calls("issue_refund"), AIMessage("Refunded."))
    agent = agent_with(a, model, is_async, ask=lambda q: ANSWER, checks={off: False}, on_verification=events.append, on_verdict=verdicts.append)
    result = await run(agent, is_async, "Refund")
    left = "TOOL_RESULT" if off == "tool_calls" else "TOOL_CALL"
    assert ran == ["issue_refund"] and told(result) == ["done"] and len(a.sent(left)) == 2
    assert [v.phase for v in verdicts if v.tool_name] == [left, left] and events[0].verification == "PASSED"


@BOTH
@pytest.mark.parametrize("fail_open", [False, True])
async def test_an_outage_when_the_model_asks_for_the_call_is_asked_about_once(fail_open, is_async):
    a = FakeAutessa(lambda p, body: (503, {"errors": ["unavailable"]}) if p == "TOOL_CALL" else None)
    result = await run(agent_with(a, scripted(calls("issue_refund"), AIMessage("Ok.")), is_async, fail_open=fail_open), is_async, "Refund")
    assert ran == (["issue_refund"] if fail_open else []) and len(a.sent("TOOL_CALL")) == 1
    assert told(result) == ["done" if fail_open else UNCHECKED_CALL] and len(a.sent("TOOL_RESULT")) == int(fail_open)


def test_nobody_is_asked_about_a_message():
    a = api("USER_INPUT")
    result = agent_with(a, scripted(), False, ask=lambda q: ANSWER).invoke(
        {"messages": [HumanMessage("Hi there")]}, {"configurable": {"thread_id": "thread-1"}}
    )
    assert a.verified() == [] and [m.content for m in result["messages"]] == ["[message removed by policy]", "Sorry, I can't help with that."]

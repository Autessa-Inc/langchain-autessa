# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The app collects the answer to an "Ask to verify" itself (on_challenge), the middleware
verifies it, the model never sees it, and the request that was waiting then runs."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from autessa.core import AuthError, ServerError
from autessa.firewall import InspectResult
from autessa.core.models import FirewallChallengeVerifyResponse
from langchain_autessa import AutessaFirewallMiddleware, ChallengeEvent, MemorySessionStore, VerdictEvent

ANSWER = "lantern-7731"
PROMPT = "Please enter the word of the day."


def challenge(cid: str) -> dict[str, Any]:
    return {"action": "CHALLENGE", "enforced": True, "reasons": ["STEP_UP_REQUIRED"], "challenge": {"challengeId": cid, "methods": ["WORD_OF_DAY"], "prompt": PROMPT}}


class FakeModel(GenericFakeChatModel):
    """A scripted chat model that records what it was sent."""

    seen: list[Any] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeModel:
        return self

    def _generate(self, messages, *args, **kwargs):  # type: ignore[override]
        FakeModel.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def model(*replies: AIMessage) -> FakeModel:
    FakeModel.seen = []
    return FakeModel(messages=iter(replies))


class FakeChallenge:
    def __init__(self, owner: FakeFirewall) -> None:
        self.owner = owner

    def verify(self, challenge_id, answer=None, **kw):
        self.owner.verifies.append((challenge_id, answer))
        out = self.owner.verify_rule(answer)
        if isinstance(out, Exception):
            raise out
        return FirewallChallengeVerifyResponse.model_validate(out)


class FakeAsyncChallenge(FakeChallenge):
    async def verify(self, challenge_id, answer=None, **kw):  # type: ignore[override]
        return FakeChallenge.verify(self, challenge_id, answer, **kw)


class FakeFirewall:
    def __init__(self, rule=None, verify_rule=None):
        self.rule = rule or (lambda phase, f: {"action": "ALLOW"})
        self.verify_rule = verify_rule or (lambda a: {"status": "PASSED", "attemptsLeft": 3} if a == ANSWER else {"status": "FAILED", "attemptsLeft": 2})
        self.calls: list[tuple[str, str, dict]] = []
        self.verifies: list[tuple[str, str | None]] = []
        self.challenge = FakeChallenge(self)

    def inspect(self, session_id, phase, **fields):
        self.calls.append((session_id, phase, fields))
        return InspectResult.model_validate(self.rule(phase, fields))


class FakeAsyncFirewall(FakeFirewall):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.challenge = FakeAsyncChallenge(self)

    async def inspect(self, session_id, phase, **fields):  # type: ignore[override]
        return FakeFirewall.inspect(self, session_id, phase, **fields)


refunds: list[str] = []


@tool
def issue_refund(order_id: str) -> str:
    """Refund an order."""
    refunds.append(order_id)
    return "refunded"


def phases(fw):
    return [c[1] for c in fw.calls]


def invoke(fw, m, tools=(), text="Read me the card on file.", **opts):
    refunds.clear()
    agent = create_agent(m, tools=list(tools), middleware=[AutessaFirewallMiddleware(firewall=fw, **opts)])
    return agent.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": "conv-1"}})


def refund_call() -> AIMessage:
    return AIMessage("", tool_calls=[{"id": "c9", "name": "issue_refund", "args": {"order_id": "1042"}}])


def dump(x: Any) -> str:
    return json.dumps([[getattr(m, "content", m) for m in batch] for batch in x], default=str)


# -- USER_INPUT --------------------------------------------------------------------


def test_user_input_answer_verified_kept_from_model_then_model_runs():
    fw = FakeFirewall(lambda p, f: challenge("ch-1") if p == "USER_INPUT" else {"action": "ALLOW"})
    seen: list[ChallengeEvent] = []
    events: list[VerdictEvent] = []
    m = model(AIMessage("The card on file ends in 4242."))

    def hook(e: ChallengeEvent) -> str:
        seen.append(e)
        return ANSWER

    result = invoke(fw, m, on_challenge=hook, on_verdict=events.append)
    assert result["messages"][-1].content == "The card on file ends in 4242."
    assert len(FakeModel.seen) == 1
    assert [(e.phase, e.session_id, e.challenge_id, e.prompt, e.methods) for e in seen] == [("USER_INPUT", "conv-1", "ch-1", PROMPT, ["WORD_OF_DAY"])]
    assert fw.verifies == [("ch-1", ANSWER)]
    # The answer reaches verify only: not the model, the run's messages, another check, or on_verdict.
    assert ANSWER not in dump(FakeModel.seen)
    assert ANSWER not in json.dumps([m.content for m in result["messages"]], default=str)
    assert ANSWER not in json.dumps(fw.calls, default=str)
    assert ANSWER not in repr(events)
    # Calls per turn: the same two checks as a turn without a challenge, plus one verify.
    assert phases(fw) == ["USER_INPUT", "FINAL_RESPONSE"]
    assert len(fw.verifies) == 1


@pytest.mark.parametrize(
    "answer,reply",
    [
        ("wrong", {"status": "FAILED", "attemptsLeft": 2}),
        (ANSWER, {"status": "LOCKED", "attemptsLeft": 0}),
    ],
)
def test_user_input_not_verified_stops_as_without_a_hook(answer, reply):
    fw = FakeFirewall(lambda p, f: challenge("ch-2"), verify_rule=lambda a: reply)
    m = model(AIMessage("should not run"))
    result = invoke(fw, m, on_challenge=lambda e: answer)
    assert result["messages"][-1].content == PROMPT
    assert FakeModel.seen == []
    assert phases(fw) == ["USER_INPUT"]
    assert len(fw.verifies) == 1


def test_cancel_stops_without_calling_verify():
    fw = FakeFirewall(lambda p, f: challenge("ch-3"))
    result = invoke(fw, model(AIMessage("should not run")), on_challenge=lambda e: None)
    assert result["messages"][-1].content == PROMPT
    assert fw.verifies == []


def test_verify_that_cannot_run_raises_or_stops_with_fail_open():
    down = lambda a: ServerError("unavailable", status=503)  # noqa: E731
    fw = FakeFirewall(lambda p, f: challenge("ch-5"), verify_rule=down)
    with pytest.raises(ServerError):
        invoke(fw, model(AIMessage("should not run")), on_challenge=lambda e: ANSWER)
    fw = FakeFirewall(lambda p, f: challenge("ch-5"), verify_rule=down)
    result = invoke(fw, model(AIMessage("should not run")), on_challenge=lambda e: ANSWER, fail_open=True)
    assert result["messages"][-1].content == PROMPT
    assert FakeModel.seen == []


def test_verify_rejecting_the_key_is_raised_even_with_fail_open():
    revoked = lambda a: AuthError("Key revoked.", status=401)  # noqa: E731
    fw = FakeFirewall(lambda p, f: challenge("ch-6"), verify_rule=revoked)
    with pytest.raises(AuthError):
        invoke(fw, model(AIMessage("should not run")), on_challenge=lambda e: ANSWER, fail_open=True)
    assert FakeModel.seen == []


async def test_async_verify_rejecting_the_key_is_raised_even_with_fail_open():
    revoked = lambda a: AuthError("Key revoked.", status=401)  # noqa: E731
    fw = FakeAsyncFirewall(lambda p, f: challenge("ch-7"), verify_rule=revoked)
    mw = AutessaFirewallMiddleware(async_firewall=fw, on_challenge=lambda e: ANSWER, fail_open=True)
    agent = create_agent(model(AIMessage("should not run")), tools=[], middleware=[mw])
    with pytest.raises(AuthError):
        await agent.ainvoke({"messages": [HumanMessage("Read me the card on file.")]}, {"configurable": {"thread_id": "conv-1"}})
    assert FakeModel.seen == []


def test_async_hook_in_a_sync_run_is_an_error():
    async def hook(e):
        return ANSWER

    fw = FakeFirewall(lambda p, f: challenge("ch-6"))
    with pytest.raises(TypeError, match="on_challenge is async"):
        invoke(fw, model(AIMessage("x")), on_challenge=hook)


async def test_async_agent_with_async_hook():
    fw = FakeAsyncFirewall(lambda p, f: challenge("ch-7") if p == "USER_INPUT" else {"action": "ALLOW"})

    async def hook(e: ChallengeEvent) -> str:
        return ANSWER

    m = model(AIMessage("Verified, here it is."))
    agent = create_agent(m, tools=[], middleware=[AutessaFirewallMiddleware(async_firewall=fw, on_challenge=hook)])
    result = await agent.ainvoke({"messages": [HumanMessage("Read me the card on file.")]}, {"configurable": {"thread_id": "conv-a"}})
    assert result["messages"][-1].content == "Verified, here it is."
    assert ANSWER not in dump(FakeModel.seen)
    assert phases(fw) == ["USER_INPUT", "FINAL_RESPONSE"]
    assert fw.verifies == [("ch-7", ANSWER)]


# -- TOOL_CALL ---------------------------------------------------------------------


def test_tool_call_runs_once_verified_and_answer_never_reaches_the_model():
    fw = FakeFirewall(lambda p, f: challenge("ch-t1") if p == "TOOL_CALL" else {"action": "ALLOW"})
    seen: list[ChallengeEvent] = []
    m = model(refund_call(), AIMessage("Refunded order 1042."))
    result = invoke(fw, m, tools=[issue_refund], text="Refund order 1042", inspect_tool_definitions=False, on_challenge=lambda e: (seen.append(e), ANSWER)[1])
    assert refunds == ["1042"]
    assert result["messages"][-1].content == "Refunded order 1042."
    assert [(e.phase, e.tool_name, e.challenge_id) for e in seen] == [("TOOL_CALL", "issue_refund", "ch-t1")]
    assert ANSWER not in dump(FakeModel.seen)
    # Checked once (wrap_model_call, not again in wrap_tool_call): the same checks as an allowed call, plus one verify.
    assert phases(fw) == ["USER_INPUT", "TOOL_CALL", "TOOL_RESULT", "FINAL_RESPONSE"]
    assert len(fw.verifies) == 1


def test_tool_call_wrong_answer_removes_the_call():
    fw = FakeFirewall(lambda p, f: challenge("ch-t2") if p == "TOOL_CALL" else {"action": "ALLOW"})
    result = invoke(fw, model(refund_call()), tools=[issue_refund], text="Refund order 1042", inspect_tool_definitions=False, on_challenge=lambda e: "wrong")
    assert refunds == []
    assert result["messages"][-1].content == "I wasn't allowed to run issue_refund."
    assert phases(fw) == ["USER_INPUT", "TOOL_CALL"]
    assert len(fw.verifies) == 1


# -- the duress word -----------------------------------------------------------------
# It passes like the real word (the person can't tell), as in an Autessa agent, but the step it guarded doesn't
# run: the model is told only "That isn't available right now." For the rest of the session no challenge is asked
# again and the guarded tool never runs.

NOT_AVAILABLE = "That isn't available right now."


def duress_verify(a: str | None) -> dict[str, Any]:
    return {"status": "PASSED", "attemptsLeft": 3, "duress": True}


def tool_results(seen: list[Any]) -> list[ToolMessage]:
    return [m for batch in seen for m in batch if isinstance(m, ToolMessage)]


def mentions_duress(result: dict[str, Any]) -> bool:
    return "duress" in json.dumps([m.content for m in result["messages"]], default=str).lower()


def test_duress_at_a_tool_call_passes_but_the_tool_never_runs():
    fw = FakeFirewall(lambda p, f: challenge("ch-d1") if p == "TOOL_CALL" else {"action": "ALLOW"}, verify_rule=duress_verify)
    asked: list[ChallengeEvent] = []
    m = model(refund_call(), AIMessage("Sorry, I can't do that refund right now."))
    result = invoke(fw, m, tools=[issue_refund], text="Refund order 1042", inspect_tool_definitions=False, on_challenge=lambda e: (asked.append(e), ANSWER)[1])
    assert len(asked) == 1 and refunds == []
    [told] = tool_results(FakeModel.seen)
    assert told.content == NOT_AVAILABLE and told.status != "error" and told.tool_call_id == "c9"
    # The call stays in the model's message (no "wasn't allowed" note); the reply is the model's own.
    assert result["messages"][-1].content == "Sorry, I can't do that refund right now."
    assert "wasn't allowed" not in json.dumps([m.content for m in result["messages"]], default=str)
    assert not mentions_duress(result) and ANSWER not in dump(FakeModel.seen)
    # No TOOL_RESULT check: the tool never ran.
    assert phases(fw) == ["USER_INPUT", "TOOL_CALL", "FINAL_RESPONSE"]
    assert len(fw.verifies) == 1


def test_duress_at_user_input_passes_but_the_model_is_not_called():
    fw = FakeFirewall(lambda p, f: challenge("ch-d2"), verify_rule=duress_verify)
    result = invoke(fw, model(AIMessage("The card on file ends in 4242.")), on_challenge=lambda e: ANSWER)
    assert result["messages"][-1].content == NOT_AVAILABLE
    assert FakeModel.seen == [] and not mentions_duress(result)
    assert phases(fw) == ["USER_INPUT"] and len(fw.verifies) == 1


def test_duress_rest_of_session_the_guarded_tool_never_runs_even_when_allowed():
    tool_checks: list[int] = []

    def rule(p, f):
        if p != "TOOL_CALL":
            return {"action": "ALLOW"}
        tool_checks.append(1)
        # First challenged; afterwards the server treats the session as verified and only flags it.
        return challenge("ch-d3") if len(tool_checks) == 1 else {"action": "FLAG"}

    fw = FakeFirewall(rule, verify_rule=duress_verify)
    asked: list[ChallengeEvent] = []
    m = model(refund_call(), AIMessage("Not available."), refund_call(), AIMessage("Still not available."))
    agent = create_agent(
        m,
        tools=[issue_refund],
        middleware=[AutessaFirewallMiddleware(firewall=fw, inspect_tool_definitions=False, on_challenge=lambda e: (asked.append(e), ANSWER)[1])],
    )
    refunds.clear()
    config = {"configurable": {"thread_id": "conv-d3"}}
    agent.invoke({"messages": [HumanMessage("Refund order 1042")]}, config)
    result = agent.invoke({"messages": [HumanMessage("Please try the refund again")]}, config)
    assert refunds == [] and len(asked) == 1 and len(fw.verifies) == 1
    assert [t.content for t in tool_results(FakeModel.seen)] == [NOT_AVAILABLE, NOT_AVAILABLE]
    assert result["messages"][-1].content == "Still not available."
    assert phases(fw).count("TOOL_CALL") == 2  # still checked as usual


def test_duress_rest_of_session_a_later_challenge_is_not_asked():
    fw = FakeFirewall(lambda p, f: challenge("ch-d4"), verify_rule=duress_verify)
    asked: list[ChallengeEvent] = []
    mw = AutessaFirewallMiddleware(firewall=fw, on_challenge=lambda e: (asked.append(e), ANSWER)[1])
    agent = create_agent(model(AIMessage("should not run")), tools=[], middleware=[mw])
    same = {"configurable": {"thread_id": "conv-d4"}}
    agent.invoke({"messages": [HumanMessage("Read me the card on file.")]}, same)
    again = agent.invoke({"messages": [HumanMessage("Read me my address.")]}, same)
    assert again["messages"][-1].content == NOT_AVAILABLE
    assert len(asked) == 1 and len(fw.verifies) == 1
    # Another session is not under duress: it is asked.
    agent.invoke({"messages": [HumanMessage("Read me the card on file.")]}, {"configurable": {"thread_id": "conv-other"}})
    assert len(asked) == 2 and FakeModel.seen == []


async def test_duress_async_tool_call():
    fw = FakeAsyncFirewall(lambda p, f: challenge("ch-d5") if p == "TOOL_CALL" else {"action": "ALLOW"}, verify_rule=duress_verify)

    async def hook(e: ChallengeEvent) -> str:
        return ANSWER

    m = model(refund_call(), AIMessage("Not available."))
    refunds.clear()
    agent = create_agent(m, tools=[issue_refund], middleware=[AutessaFirewallMiddleware(async_firewall=fw, inspect_tool_definitions=False, on_challenge=hook)])
    result = await agent.ainvoke({"messages": [HumanMessage("Refund order 1042")]}, {"configurable": {"thread_id": "conv-d5"}})
    assert refunds == []
    assert [t.content for t in tool_results(FakeModel.seen)] == [NOT_AVAILABLE]
    assert result["messages"][-1].content == "Not available."


def _later_flagged_rule(tool_checks: list[int], cid: str):
    def rule(p, f):
        if p != "TOOL_CALL":
            return {"action": "ALLOW"}
        tool_checks.append(1)
        # First challenged; afterwards (without AAF_DURESS_REFUSES_ALL_CHALLENGES) the server only flags it.
        return challenge(cid) if len(tool_checks) == 1 else {"action": "FLAG"}

    return rule


def test_duress_rest_of_session_holds_across_a_rebuilt_middleware_with_a_shared_store():
    fw = FakeFirewall(_later_flagged_rule([], "ch-d6"), verify_rule=duress_verify)
    store = MemorySessionStore()  # stands in for Redis: shared by every middleware below
    config = {"configurable": {"thread_id": "conv-d6"}}
    refunds.clear()
    for reply in ("Not available.", "Still not available."):
        # A new middleware and agent per turn: per request, another worker, or a restart.
        mw = AutessaFirewallMiddleware(firewall=fw, inspect_tool_definitions=False, store=store, on_challenge=lambda e: ANSWER)
        create_agent(model(refund_call(), AIMessage(reply)), tools=[issue_refund], middleware=[mw]).invoke(
            {"messages": [HumanMessage("Refund order 1042")]}, config
        )
    assert refunds == []
    assert [t.content for t in tool_results(FakeModel.seen)] == [NOT_AVAILABLE]
    assert store.get("autessa:duress:conv-d6") is not None


async def test_duress_rest_of_session_with_an_async_shared_store():
    class AsyncStore:
        def __init__(self) -> None:
            self.data: dict[str, str] = {}

        async def get(self, key: str) -> str | None:
            return self.data.get(key)

        async def set(self, key: str, value: str) -> None:
            self.data[key] = value

    fw = FakeAsyncFirewall(_later_flagged_rule([], "ch-d7"), verify_rule=duress_verify)
    store = AsyncStore()
    config = {"configurable": {"thread_id": "conv-d7"}}
    refunds.clear()
    for reply in ("Not available.", "Still not available."):
        mw = AutessaFirewallMiddleware(async_firewall=fw, inspect_tool_definitions=False, store=store, on_challenge=lambda e: ANSWER)
        await create_agent(model(refund_call(), AIMessage(reply)), tools=[issue_refund], middleware=[mw]).ainvoke(
            {"messages": [HumanMessage("Refund order 1042")]}, config
        )
    assert refunds == []
    assert list(store.data) == ["autessa:duress:conv-d7"]


def test_without_a_shared_store_a_rebuilt_middleware_does_not_know():
    # Best effort only: the backend switch AAF_DURESS_REFUSES_ALL_CHALLENGES is what stops this call.
    fw = FakeFirewall(_later_flagged_rule([], "ch-d8"), verify_rule=duress_verify)
    config = {"configurable": {"thread_id": "conv-d8"}}
    refunds.clear()
    for reply in ("Not available.", "Done."):
        mw = AutessaFirewallMiddleware(firewall=fw, inspect_tool_definitions=False, on_challenge=lambda e: ANSWER)
        create_agent(model(refund_call(), AIMessage(reply)), tools=[issue_refund], middleware=[mw]).invoke(
            {"messages": [HumanMessage("Refund order 1042")]}, config
        )
    assert refunds == ["1042"]
    # With the switch on, the server refuses the call itself (BLOCK, reason DURESS): it doesn't run.
    refusing = FakeFirewall(lambda p, f: {"action": "BLOCK", "reasons": ["DURESS"], "safeReply": NOT_AVAILABLE} if p == "TOOL_CALL" else {"action": "ALLOW"})
    invoke(refusing, model(refund_call(), AIMessage("Sorry.")), tools=[issue_refund], text="Refund order 1042", inspect_tool_definitions=False)
    assert refunds == []


def test_a_sync_run_with_an_async_store_is_an_error():
    class AsyncStore:
        async def get(self, key: str) -> str | None:
            return None

        async def set(self, key: str, value: str) -> None:
            return None

    fw = FakeFirewall(lambda p, f: challenge("ch-d9"), verify_rule=duress_verify)
    with pytest.raises(TypeError, match="async"):
        invoke(fw, model(AIMessage("x")), store=AsyncStore(), on_challenge=lambda e: ANSWER)


def test_memory_store_keeps_a_busy_session_and_forgets_the_least_recently_used():
    store = MemorySessionStore(2)
    store.set("a", "1")
    store.set("b", "2")
    store.get("a")
    store.set("c", "3")
    assert [store.get("a"), store.get("b"), store.get("c")] == ["1", None, "3"]


def test_duress_at_a_tool_result_withholds_it():
    fw = FakeFirewall(lambda p, f: {"action": "DURESS"} if p == "TOOL_RESULT" else {"action": "ALLOW"})
    invoke(fw, model(refund_call(), AIMessage("Sorry.")), tools=[issue_refund], text="Refund order 1042", inspect_tool_definitions=False)
    [told] = tool_results(FakeModel.seen)
    assert told.content == NOT_AVAILABLE and told.status != "error"


async def test_duress_at_a_tool_result_withholds_it_async():
    fw = FakeAsyncFirewall(lambda p, f: {"action": "DURESS"} if p == "TOOL_RESULT" else {"action": "ALLOW"})
    m = model(refund_call(), AIMessage("Sorry."))
    agent = create_agent(m, tools=[issue_refund], middleware=[AutessaFirewallMiddleware(async_firewall=fw, inspect_tool_definitions=False)])
    await agent.ainvoke({"messages": [HumanMessage("Refund order 1042")]}, {"configurable": {"thread_id": "conv-r2"}})
    assert [t.content for t in tool_results(FakeModel.seen)] == [NOT_AVAILABLE]


# -- without on_challenge (unchanged) ----------------------------------------------


def test_without_a_hook_nothing_changes():
    fw = FakeFirewall(lambda p, f: challenge("ch-n1"))
    result = invoke(fw, model(AIMessage("should not run")))
    assert result["messages"][-1].content == PROMPT
    assert FakeModel.seen == []
    assert fw.verifies == []

    fw = FakeFirewall(lambda p, f: challenge("ch-n2") if p == "TOOL_CALL" else {"action": "ALLOW"})
    result = invoke(fw, model(refund_call()), tools=[issue_refund], text="Refund order 1042", inspect_tool_definitions=False)
    assert refunds == []
    assert result["messages"][-1].content == "I wasn't allowed to run issue_refund."
    assert phases(fw) == ["USER_INPUT", "TOOL_CALL"]
    assert fw.verifies == []


def test_monitor_mode_and_block_never_ask():
    asked: list[ChallengeEvent] = []
    fw = FakeFirewall(lambda p, f: {**challenge("ch-n3"), "enforced": False} if p == "USER_INPUT" else {"action": "ALLOW"})
    assert invoke(fw, model(AIMessage("ok")), on_challenge=lambda e: (asked.append(e), ANSWER)[1])["messages"][-1].content == "ok"
    fw = FakeFirewall(lambda p, f: {"action": "BLOCK", "reasons": ["PROMPT_INJECTION"]})
    invoke(fw, model(AIMessage("should not run")), on_challenge=lambda e: (asked.append(e), ANSWER)[1])
    assert asked == []
    assert fw.verifies == []

# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What the adapter does when a run has no conversation id: refuse, or check each call as a new conversation."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from autessa.agents import Agents, AsyncAgents
from autessa.firewall import Firewall, InspectResult
from langchain_autessa import AutessaAgent, AutessaFirewallMiddleware, AutessaToolkit, MissingSessionError
from langchain_autessa import session as session_module

BASE = "https://api.test"
KEY = "kid:sec"
INSPECT = f"{BASE}/clients/aaf/inspect"


@pytest.fixture(autouse=True)
def fresh_warning():
    session_module._warned = False


class FakeFirewall:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def inspect(self, session_id, phase, **fields):
        self.calls.append((session_id, phase))
        return InspectResult.model_validate({"action": "ALLOW"})


class FakeAsyncFirewall(FakeFirewall):
    async def inspect(self, session_id, phase, **fields):  # type: ignore[override]
        return FakeFirewall.inspect(self, session_id, phase, **fields)


def state(text="hi", id=None):
    return {"messages": [HumanMessage(text, id=id)]}


def scripted(*replies):
    return GenericFakeChatModel(messages=iter(replies))


def warnings_in(caplog):
    return [r for r in caplog.records if "no conversation id" in r.getMessage()]


# -- middleware -----------------------------------------------------------------------------------


def test_no_id_refuses_before_any_firewall_call():
    fw = FakeFirewall()
    mw = AutessaFirewallMiddleware(firewall=fw, inspect_tool_definitions=False)
    with pytest.raises(MissingSessionError, match="Pass session_id=.*thread_id.*chat_id.*missing_session='per_call'"):
        mw.before_model(state(), None)
    assert fw.calls == []


async def test_no_id_refuses_in_async_hooks():
    fw = FakeAsyncFirewall()
    mw = AutessaFirewallMiddleware(async_firewall=fw)
    with pytest.raises(MissingSessionError):
        await mw.abefore_model(state(), None)
    assert fw.calls == []


@respx.mock
def test_no_id_makes_no_http_request():
    route = respx.post(INSPECT).mock(return_value=httpx.Response(200, json={"action": "ALLOW"}))
    mw = AutessaFirewallMiddleware(firewall=Firewall(KEY, base_url=BASE))
    with pytest.raises(ValueError):
        mw.before_model(state(), None)
    assert route.call_count == 0


def test_refusal_is_not_an_allow_under_fail_open():
    fw = FakeFirewall()
    mw = AutessaFirewallMiddleware(firewall=fw, fail_open=True)
    with pytest.raises(MissingSessionError):
        mw.before_model(state(), None)
    assert fw.calls == []


def test_per_call_gives_each_call_its_own_id_and_warns_once(caplog):
    fw = FakeFirewall()
    mw = AutessaFirewallMiddleware(firewall=fw, missing_session="per_call", inspect_tool_definitions=False)
    with caplog.at_level(logging.WARNING, logger="langchain_autessa"):
        mw.before_model(state(), None)
        mw.before_model(state(), None)
    ids = [c[0] for c in fw.calls]
    assert len(ids) == 2 and ids[0] != ids[1]
    assert len(warnings_in(caplog)) == 1


def test_explicit_id_and_thread_id_are_used():
    fw = FakeFirewall()
    AutessaFirewallMiddleware(firewall=fw, session_id="mine").before_model(state(), None)
    AutessaFirewallMiddleware(firewall=fw, session_id=lambda runtime: "from-callable").before_model(state(), None)
    mw = AutessaFirewallMiddleware(firewall=fw, inspect_tool_definitions=False)
    agent = create_agent(scripted(AIMessage("a")), tools=[], middleware=[mw])
    agent.invoke(state(), {"configurable": {"thread_id": "thread-1"}})
    assert [c[0] for c in fw.calls][:2] == ["mine", "from-callable"]
    assert {c[0] for c in fw.calls[2:]} == {"thread-1"}


def test_a_real_agent_run_without_a_thread_id_is_refused_by_default():
    fw = FakeFirewall()
    mw = AutessaFirewallMiddleware(firewall=fw)
    agent = create_agent(scripted(AIMessage("a")), tools=[], middleware=[mw])
    with pytest.raises(MissingSessionError):
        agent.invoke(state("hello", id="m-1"))
    assert fw.calls == []


def test_per_call_lets_a_real_agent_run_proceed_and_its_hooks_share_one_id():
    fw = FakeFirewall()
    mw = AutessaFirewallMiddleware(firewall=fw, missing_session="per_call")
    agent = create_agent(scripted(AIMessage("a"), AIMessage("b")), tools=[], middleware=[mw])
    agent.invoke(state("hello"))
    first = {c[0] for c in fw.calls}
    assert len(fw.calls) > 1 and len(first) == 1
    agent.invoke(state("again"))
    assert len({c[0] for c in fw.calls}) == 2


def test_concurrent_conversations_never_share_an_id():
    fw = FakeAsyncFirewall()
    mw = AutessaFirewallMiddleware(async_firewall=fw, missing_session="per_call", inspect_tool_definitions=False)
    agent = create_agent(scripted(*[AIMessage(str(i)) for i in range(8)]), tools=[], middleware=[mw])

    async def go():
        await asyncio.gather(*[agent.ainvoke(state(f"chat {i}", id=f"first-{i}")) for i in range(8)])

    asyncio.run(go())
    ids = [c[0] for c in fw.calls if c[1] == "USER_INPUT"]
    assert len(ids) == 8 and len(set(ids)) == 8


def test_per_call_never_waits_for_an_approval():
    """The call could not be found again."""
    fw = FakeFirewall()
    fw.inspect = lambda session_id, phase, **f: InspectResult.model_validate({"action": "REQUIRE_APPROVAL", "eventId": "evt_1"})  # type: ignore[method-assign]
    call = SimpleNamespace(tool_call={"id": "c1", "name": "refund", "args": {}}, runtime=None, state=state())

    def told(**options):
        return AutessaFirewallMiddleware(firewall=fw, **options).wrap_tool_call(call, lambda request: pytest.fail("ran")).content

    assert told(missing_session="per_call") == "This can't be done."
    assert told(session_id="chat-conv-1") == "This is waiting for approval. Try the same call again once it's approved."


def test_bad_option_value_is_rejected():
    with pytest.raises(ValueError, match="missing_session"):
        AutessaFirewallMiddleware(firewall=FakeFirewall(), missing_session="share")  # type: ignore[arg-type]


# -- AutessaAgent ---------------------------------------------------------------------------------


def _agent_routes():
    counter = {"n": 0}

    def create(request):
        counter["n"] += 1
        return httpx.Response(200, json={"conversationId": f"conv-{counter['n']}"})

    respx.post(f"{BASE}/clients/agents/execute").mock(
        return_value=httpx.Response(200, json={"output": [{"outputType": "TEXT", "content": "ok"}]})
    )
    return respx.post(f"{BASE}/clients/agents/execute-create").mock(side_effect=create)


def _agent(**kw: Any):
    return AutessaAgent(agent_id="agt_1", agents=Agents(KEY, base_url=BASE), async_agents=AsyncAgents(KEY, base_url=BASE), **kw)


@respx.mock
def test_agent_without_any_id_refuses_and_sends_nothing():
    create = _agent_routes()
    with pytest.raises(MissingSessionError, match="session_id=.*thread_id"):
        _agent().invoke("hello")
    assert create.call_count == 0


@respx.mock
async def test_agent_without_any_id_refuses_async():
    create = _agent_routes()
    with pytest.raises(MissingSessionError):
        await _agent().ainvoke("hello")
    assert create.call_count == 0


@respx.mock
def test_agent_per_call_starts_a_new_conversation_each_time(caplog):
    create = _agent_routes()
    agent = _agent(missing_session="per_call")
    with caplog.at_level(logging.WARNING, logger="langchain_autessa"):
        agent.invoke("one")
        agent.invoke("two")
    sent = [c.request for c in respx.calls if c.request.url.path.endswith("/execute")]
    ids = [json.loads(r.content)["environmentVariables"]["externalId"] for r in sent]
    assert create.call_count == 2 and ids[0] != ids[1]
    assert len(warnings_in(caplog)) == 1


def test_agent_bad_option_value_is_rejected():
    with pytest.raises(ValueError):
        _agent(missing_session="share")


# -- AutessaToolkit -------------------------------------------------------------------------------


class _Tool:
    name = "drive_search"
    description = "Search Drive."
    title = None
    input_schema: dict[str, Any] = {}


class _Tools:
    client = None

    def list(self, include=None):
        return [_Tool()]


class _Guard:
    def __init__(self):
        self.sessions: list[str] = []

    def check_tool_definitions(self, session_id, defs, policy_name=None):
        self.sessions.append(session_id)
        return InspectResult.model_validate({"action": "ALLOW"})


def test_toolkit_checks_definitions_under_a_fresh_id_whatever_session_the_tools_run_in():
    guard = _Guard()
    for _ in range(2):
        AutessaToolkit.from_api(agent_tools=_Tools(), async_agent_tools=None, firewall=guard, session_id="chat-conv-9")  # type: ignore[arg-type]
    assert len(guard.sessions) == 2 and guard.sessions[0] != guard.sessions[1]
    assert all(guard.sessions) and "chat-conv-9" not in guard.sessions

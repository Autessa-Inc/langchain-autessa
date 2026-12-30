# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A fake Autessa API behind the real clients, and one way to run a sync or an async agent against it."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk

from autessa.firewall import AsyncFirewall, Firewall
from autessa.firewall._result import verdict_of
from autessa.firewall.testing import SCENARIO_FIREWALL_ID, ScenarioServer
from langchain_autessa import AutessaFirewallMiddleware

INSPECT = "/clients/aaf/inspect"
VERIFY = "/clients/aaf/challenge/verify"
Json = dict[str, Any]


class ScriptedModel(GenericFakeChatModel):
    """Returns scripted replies, and records the messages and the tools of each call."""

    seen: list[list[Any]] = []
    tools: list[list[str]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:
        self.tools.append([getattr(t, "name", None) or t.get("name") for t in tools])
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)

    def _stream(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        """Everything in one chunk, its tool calls too."""
        whole = self._generate(messages).generations[0].message
        calls = [
            {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": n, "type": "tool_call_chunk"}
            for n, c in enumerate(whole.tool_calls)
        ]
        chunk = ChatGenerationChunk(message=AIMessageChunk(content=whole.content, id=whole.id, tool_call_chunks=calls))
        if run_manager is not None:
            run_manager.on_llm_new_token(chunk.text, chunk=chunk)
        yield chunk


def scripted(*replies: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies), seen=[], tools=[])


class FakeFirewall(Firewall):
    """The SDK's client, with ``rule(phase, fields)`` in place of the server: an answer, or an error to raise."""

    def __init__(self, rule: Any = None) -> None:
        super().__init__("k:s", firewall_id="fw_test")
        self.rule = rule or (lambda phase, fields: {"action": "ALLOW"})
        self.calls: list[tuple[str, str, Json]] = []

    def inspect(self, session_id: str, phase: Any, **fields: Any) -> Any:
        self.calls.append((session_id, phase, fields))
        out = self.rule(phase, fields)
        if isinstance(out, Exception):
            raise out
        return verdict_of(out, phase)


class FakeAsyncFirewall(AsyncFirewall):
    """The same for async agents."""

    def __init__(self, rule: Any = None) -> None:
        super().__init__("k:s", firewall_id="fw_test")
        self._sync = FakeFirewall(rule)
        self.calls = self._sync.calls

    async def inspect(self, session_id: str, phase: Any, **fields: Any) -> Any:
        return self._sync.inspect(session_id, phase, **fields)


class FakeAutessa:
    """Answers each check with ``verdict(phase, body)`` (None: ALLOW) and each answer to a challenge with
    ``verify(answer)``, as a body or as ``(status, body)``. It records every call except the session starts."""

    def __init__(self, verdict: Callable[[str, Json], Any], verify: Callable[[str], Any] = lambda answer: {"status": "PASSED"}) -> None:
        self.calls: list[tuple[str, Json]] = []
        start = ScenarioServer()

        def handle(request: httpx.Request) -> httpx.Response:
            path, body = request.url.path, json.loads(request.content)
            if path not in (INSPECT, VERIFY):
                return start.transport.handle_request(request)
            self.calls.append((path, body))
            out = verify(body.get("answer")) if path == VERIFY else verdict(body["phase"], body)
            status, answer = out if isinstance(out, tuple) else (200, out or {"action": "ALLOW", "enforced": True})
            return httpx.Response(status, json=answer)

        self.transport = httpx.MockTransport(handle)

    def phases(self) -> list[str]:
        return [body["phase"] for path, body in self.calls if path == INSPECT]

    def sent(self, phase: str) -> list[Json]:
        return [body for path, body in self.calls if path == INSPECT and body["phase"] == phase]

    def verified(self) -> list[Json]:
        return [body for path, body in self.calls if path == VERIFY]


def middleware(transport: Any, is_async: bool, **options: Any) -> AutessaFirewallMiddleware:
    """The middleware with the real client of one kind, on ``transport``."""
    if is_async:
        client = AsyncFirewall("k:s", firewall_id=SCENARIO_FIREWALL_ID, max_attempts=1, http_client=httpx.AsyncClient(transport=transport))
        return AutessaFirewallMiddleware(async_firewall=client, **options)
    client = Firewall("k:s", firewall_id=SCENARIO_FIREWALL_ID, max_attempts=1, http_client=httpx.Client(transport=transport))
    return AutessaFirewallMiddleware(firewall=client, **options)


def agent_of(model: Any, tools: Sequence[Any], mw: AutessaFirewallMiddleware, **options: Any) -> Any:
    return create_agent(model, tools=list(tools), middleware=[mw], **options)


async def run(agent: Any, is_async: bool, said: Any, thread: str | None = "thread-1") -> Any:
    """One run. ``said`` is the user's message, or any input of the agent."""
    given = {"messages": [HumanMessage(said)]} if isinstance(said, str) else said
    config = {"configurable": {"thread_id": thread}} if thread else {}
    return await agent.ainvoke(given, config) if is_async else agent.invoke(given, config)

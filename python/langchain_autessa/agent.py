# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A deployed Autessa agent as a LangChain Runnable, and as a tool another agent can call."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from typing import Any, Literal, Union

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig, RunnableSerializable
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from autessa.agents import Agents, AsyncAgents

from .session import MissingSession, check_missing_session, missing_session_id

__all__ = ["AutessaAgent", "AutessaAgentInput"]

#: A message as text, a LangChain message, ``{"message": ...}`` / ``{"input": ...}``, or an agent state
#: ``{"messages": [...]}`` (its last user message is sent).
AutessaAgentInput = Union[str, BaseMessage, Mapping[str, Any]]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def _message_of(value: Any) -> str:
    if isinstance(value, BaseMessage):
        return _text(value.content)
    if isinstance(value, tuple) and len(value) == 2:  # ("user", "text")
        return _text(value[1])
    if isinstance(value, Mapping) and "content" in value:
        return _text(value["content"])
    return _text(value)


def _message_from(input: Any) -> str:
    if isinstance(input, Mapping):
        for key in ("message", "input", "query", "question"):
            if isinstance(input.get(key), str):
                return input[key]
        messages = input.get("messages")
        if isinstance(messages, (list, tuple)) and messages:
            for m in reversed(messages):
                kind = getattr(m, "type", None) or (m.get("role") or m.get("type") if isinstance(m, Mapping) else None)
                if isinstance(m, tuple) and len(m) == 2:
                    kind = m[0]
                if kind in ("human", "user"):
                    return _message_of(m)
            return _message_of(messages[-1])
        raise ValueError('Give a message: a string, a message, {"message": ...} or {"messages": [...]}.')
    return _message_of(input)


class _ToolArgs(BaseModel):
    message: str = Field(description="What to ask or tell the agent, in plain words.")


class AutessaAgent(RunnableSerializable[AutessaAgentInput, str]):
    """Calls one of your deployed Autessa agents.

    Example::

        from langchain_autessa import AutessaAgent

        support = AutessaAgent(agent_id="<agent id>")
        print(support.invoke("Where is order 1042?", config={"configurable": {"thread_id": "t-1"}}))

    Each thread keeps its own conversation with the agent: the thread is the
    run's ``configurable.thread_id``, else ``session_id``. With neither, a run
    is refused (see ``missing_session``). Use :meth:`as_tool` to let another agent delegate to it.
    The agent's firewall policy runs on the server, on every turn.

    Args:
        agent_id: The deployed agent's id. Your key must be allowed to use it.
        description: What the agent does (the tool description in :meth:`as_tool`).
        session_id: The conversation to use when the run has no thread id.
        missing_session: With no thread id and no ``session_id``: ``refuse`` (default)
            raises ``MissingSessionError`` (a ``ValueError``) before anything is sent, so
            two people never share a conversation by accident; ``per_call`` starts a new
            conversation for each call (a warning is logged once).
        metadata: Values the agent's tools see, sent when a conversation starts.
        api_key: Your Autessa key (default ``AUTESSA_API_KEY``). Or pass ``agents=`` / ``async_agents=`` clients.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent_id: str
    description: str = "Ask an Autessa agent. Send one message; it answers in plain words."
    session_id: str | None = None
    missing_session: Literal["refuse", "per_call"] = "refuse"
    metadata: dict[str, Any] | None = None
    api_key: str | None = Field(default=None, repr=False)
    agents: Any = Field(default=None, exclude=True, repr=False)
    async_agents: Any = Field(default=None, exclude=True, repr=False)

    _conversations: dict[str, str] = PrivateAttr(default_factory=dict)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _async_locks: dict[str, asyncio.Lock] = PrivateAttr(default_factory=dict)

    @property
    def InputType(self) -> Any:  # noqa: N802 - LangChain's name
        return AutessaAgentInput

    @property
    def OutputType(self) -> Any:  # noqa: N802 - LangChain's name
        return str

    def _sync(self) -> Agents:
        if self.agents is None:
            self.agents = Agents(self.api_key)
        return self.agents

    def _async(self) -> AsyncAgents:
        if self.async_agents is None:
            self.async_agents = AsyncAgents(self.api_key)
        return self.async_agents

    def session_for(self, config: RunnableConfig | None = None) -> str:
        """The session a run belongs to: its thread id, else ``session_id``, else per ``missing_session``."""
        thread = ((config or {}).get("configurable") or {}).get("thread_id")
        if thread:
            return str(thread)
        if self.session_id:
            return self.session_id
        return missing_session_id(
            check_missing_session(self.missing_session), 'Pass session_id=... to AutessaAgent, or invoke with config={"configurable": {"thread_id": chat_id}}.'
        )

    def conversation_id(self, session: str | None = None) -> str | None:
        """The Autessa conversation id for a session, once it has started."""
        key = session or self.session_id
        return self._conversations.get(key) if key else None

    def _send(self, message: str, config: RunnableConfig) -> str:
        session = self.session_for(config)
        agents = self._sync()
        with self._lock:
            conversation = self._conversations.get(session)
            if conversation is None:
                reply = agents.start(self.agent_id, message, external_id=session, metadata=self.metadata)
                self._conversations[session] = str(reply.conversation_id)
                return reply.reply
        return agents.send(conversation, message, agent_id=self.agent_id).reply

    async def _asend(self, message: str, config: RunnableConfig) -> str:
        session = self.session_for(config)
        agents = self._async()
        lock = self._async_locks.setdefault(session, asyncio.Lock())
        async with lock:
            conversation = self._conversations.get(session)
            if conversation is None:
                reply = await agents.start(self.agent_id, message, external_id=session, metadata=self.metadata)
                self._conversations[session] = str(reply.conversation_id)
                return reply.reply
        return (await agents.send(conversation, message, agent_id=self.agent_id)).reply

    def invoke(self, input: AutessaAgentInput, config: RunnableConfig | None = None, **kwargs: Any) -> str:
        return self._call_with_config(
            lambda value, config: self._send(_message_from(value), config), input, config, run_type="chain"
        )

    async def ainvoke(self, input: AutessaAgentInput, config: RunnableConfig | None = None, **kwargs: Any) -> str:
        async def run(value: Any, config: RunnableConfig) -> str:
            return await self._asend(_message_from(value), config)

        return await self._acall_with_config(run, input, config, run_type="chain")

    def close(self, session: str | None = None) -> None:
        """End a session's conversation on the server, so the next message starts a new one."""
        key = session or self.session_id
        conversation = self._conversations.pop(key, None) if key else None
        if conversation is not None:
            self._sync().close(conversation, agent_id=self.agent_id)

    async def aclose(self, session: str | None = None) -> None:
        """Async version of :meth:`close`."""
        key = session or self.session_id
        conversation = self._conversations.pop(key, None) if key else None
        if conversation is not None:
            await self._async().close(conversation, agent_id=self.agent_id)

    def as_tool(  # type: ignore[override]
        self, name: str | None = None, description: str | None = None, **_: Any
    ) -> BaseTool:
        """This agent as a tool with one ``message`` argument, so another agent can delegate to it.

        The tool keeps one conversation per thread of the calling agent.
        """

        def run(message: str, config: RunnableConfig) -> str:
            return self.invoke(message, config)

        async def arun(message: str, config: RunnableConfig) -> str:
            return await self.ainvoke(message, config)

        return StructuredTool.from_function(
            func=run,
            coroutine=arun,
            name=name or self.name or "autessa_agent",
            description=description or self.description,
            args_schema=_ToolArgs,
        )

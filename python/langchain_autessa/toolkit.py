# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Autessa agent tools (search, Drive, SMS, email, approvals and your own tools) for LangChain."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit, StructuredTool
from langgraph.errors import GraphBubbleUp
from pydantic import ConfigDict

from autessa.core import AgentTools, AsyncAgentTools, AsyncAutessaClient, ConflictError, NotFoundError, ValidationError
from autessa.core.models import AgentTool, FirewallChallenge
from autessa.firewall import AsyncAskToVerify, AsyncFirewall, Firewall, ToolRun, VerifyQuestion

from .session import MissingSessionError, thread_id_of

__all__ = ["AutessaToolkit", "agent_tool_to_langchain"]


def _as_text(output: Any) -> str:
    return output if isinstance(output, str) else json.dumps(output, default=str)


#: Errors caused by the tool's input (an unknown id, a bad argument): the model gets them back
#: as text so it can correct itself. Key, permission, budget, rate-limit and server errors still raise.
_INPUT_ERRORS = (ValidationError, NotFoundError, ConflictError)


def _result_text(res: Any) -> str:
    # Never take the output of a call that was stopped for a result.
    failed = res.is_error or res.stopped is not None
    return _as_text({"error": res.output or "The tool reported an error."} if failed else res.output)


def agent_tool_to_langchain(
    tool: AgentTool,
    tools: AgentTools,
    async_tools: AsyncAgentTools | None = None,
    *,
    session_id: str | None = None,
) -> BaseTool:
    """Wrap one Autessa agent tool as a LangChain tool.

    When the tool reports an error, or Autessa rejects the call's input (an
    unknown id, a bad argument), the model gets ``{"error": ...}`` as the
    tool's text, so it can explain or try something else. Errors the model
    can't fix (the key, permissions, budget, rate limits, the server) raise.
    """

    def run(**kwargs: Any) -> str:
        try:
            res = tools.invoke(str(tool.name), kwargs, session_id=session_id)
        except _INPUT_ERRORS as err:
            return _as_text({"error": err.message})
        return _result_text(res)

    async def arun(**kwargs: Any) -> str:
        if async_tools is None:
            return run(**kwargs)
        try:
            res = await async_tools.invoke(str(tool.name), kwargs, session_id=session_id)
        except _INPUT_ERRORS as err:
            return _as_text({"error": err.message})
        return _result_text(res)

    return StructuredTool.from_function(func=run, coroutine=arun, **_about(tool))


def _about(tool: AgentTool) -> dict[str, Any]:
    schema = dict(tool.input_schema or {"type": "object", "properties": {}})
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return {"name": tool.name, "description": tool.description or tool.title or tool.name, "args_schema": schema}


@dataclass
class StartedRun:
    """One call of an Autessa tool that the firewall middleware started: for whom it runs, and what came of it."""

    session_id: str
    subject_id: str | None = None
    firewall_id: str | None = None
    voice: bool = False
    ask: AsyncAskToVerify | None = None
    run: ToolRun | None = None
    #: What is still open to ask, when nobody was asked.
    challenge: FirewallChallenge | None = None


#: Set by the middleware around a tool. A model's or a user's JSON can't reach it.
STARTED: ContextVar[StartedRun | None] = ContextVar("autessa_started_run", default=None)


class _CheckedTool(StructuredTool):
    """A tool that Autessa runs under an agent's settings. That agent's middleware doesn't check its calls again."""

    firewall_id: str = ""


def runs_for(tool: Any, firewall_id: str | None) -> bool:
    """Whether Autessa checks this tool's calls itself, under this agent's settings."""
    return isinstance(tool, _CheckedTool) and tool.firewall_id == (firewall_id or "").strip()


def _checked_tool(
    tool: AgentTool,
    firewall: Callable[[], Firewall],
    async_firewall: Callable[[], AsyncFirewall],
    firewall_id: str,
    session_id: str | None,
    subject_id: str | None,
) -> BaseTool:
    """One tool that runs through ``run_autessa_tool``: the agent's settings apply on Autessa's side."""

    def start() -> tuple[StartedRun, dict[str, Any]]:
        about = STARTED.get()
        if about is None:
            own = session_id or thread_id_of()
            if not own:
                raise MissingSessionError(
                    'Pass session_id=... to AutessaToolkit.from_api, or invoke with config={"configurable": {"thread_id": chat_id}}.'
                )
            about = StartedRun(own, subject_id)

        def keep(question: VerifyQuestion) -> None:
            """Nobody can be asked now, so only the question is kept. Never mind sends nothing."""
            about.challenge = FirewallChallenge.model_validate(
                {
                    "challengeId": question.challenge_id, "prompt": question.prompt, "methods": question.methods,
                    "attemptsLeft": question.attempts_left, "expiresAt": question.expires_at,
                }
            )

        return about, {
            "subject_id": about.subject_id, "firewall_id": about.firewall_id or firewall_id, "voice": about.voice,
            "ask": about.ask or keep,
        }

    def text_of(about: StartedRun, done: ToolRun) -> str:
        err: BaseException | None = done.error
        while err is not None:
            if isinstance(err, GraphBubbleUp):
                raise err  # ``ask`` paused the run
            err = err.__cause__
        if about.challenge is not None:
            done = ToolRun(ok=done.ok, args=done.args, ran=done.ran, waits=done.waits, text=done.text)
        about.run = done
        if done.ok:
            return _as_text({"error": done.result or "The tool reported an error."} if done.is_error else done.result)
        if isinstance(done.error, _INPUT_ERRORS) and not done.error.code.startswith(("SESSION_", "STEP_", "FIREWALL_", "CONVERSATION_")):
            return _as_text({"error": done.error.message})
        return _as_text({"error": done.text})

    def run(**kwargs: Any) -> str:
        about, options = start()
        return text_of(about, firewall().run_autessa_tool(about.session_id, str(tool.name), kwargs, **options))

    async def arun(**kwargs: Any) -> str:
        about, options = start()
        return text_of(about, await async_firewall().run_autessa_tool(about.session_id, str(tool.name), kwargs, **options))

    return _CheckedTool.from_function(func=run, coroutine=arun, firewall_id=firewall_id, **_about(tool))


class AutessaToolkit(BaseToolkit):
    """Your Autessa agent tools, as LangChain tools.

    Example::

        from langchain_autessa import AutessaToolkit

        toolkit = AutessaToolkit.from_api(only=["drive_search", "send_sms"], session_id="conversation-42")
        agent = create_agent(model, tools=toolkit.get_tools())
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tools: list[BaseTool]

    def get_tools(self) -> list[BaseTool]:
        return list(self.tools)

    @classmethod
    def from_api(
        cls,
        *,
        api_key: str | None = None,
        firewall_id: str | None = None,
        include: Sequence[str] = ("builtin", "tenant"),
        only: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        session_id: str | None = None,
        subject_id: str | None = None,
        inspect_definitions: bool = True,
        agent_tools: AgentTools | None = None,
        async_agent_tools: AsyncAgentTools | None = None,
        firewall: Firewall | None = None,
        async_firewall: AsyncFirewall | None = None,
    ) -> AutessaToolkit:
        """Load the tools this key may run.

        Args:
            firewall_id: Which external agent runs the tools. Its firewall
                config then decides on Autessa's side, whatever your app does,
                and the middleware doesn't check these calls a second time.
                Default: the ``firewall``'s own, else ``AUTESSA_FIREWALL_ID``.
                Without one there is no firewall for them, unless the middleware
                checks their calls as it does for any other tool.
            include: ``builtin`` feature tools, your company's ``tenant`` tools, or both.
            only / exclude: Pick tools by name.
            session_id, subject_id: The conversation and the person, for tools
                used without the middleware. Default: the run's thread id, and
                nobody.
            inspect_definitions: With a ``firewall_id``: check the definitions
                (TOOL_DEFINITIONS) when loading, and drop the ones the firewall
                withholds.
            firewall / async_firewall: Clients to use. Made with the same key
                when left out.
        """
        sync_tools = agent_tools or AgentTools(api_key)
        found = sync_tools.list(include=include)
        if only is not None:
            found = [t for t in found if t.name in set(only)]
        if exclude is not None:
            found = [t for t in found if t.name not in set(exclude)]
        given = firewall or async_firewall
        named = (firewall_id or (given.firewall_id if given else os.environ.get("AUTESSA_FIREWALL_ID")) or "").strip()
        if not named and given is not None:
            raise ValueError("AutessaToolkit needs a firewall_id: pass it to the Firewall, or set AUTESSA_FIREWALL_ID.")
        if named:
            made: dict[str, Any] = {"sync": firewall, "async": async_firewall}

            def sync_firewall() -> Firewall:
                if made["sync"] is None:
                    made["sync"] = Firewall(client=sync_tools.client, firewall_id=named)
                return made["sync"]  # type: ignore[no-any-return]

            def the_async_firewall() -> AsyncFirewall:
                if made["async"] is None:
                    client = async_agent_tools.client if async_agent_tools is not None else AsyncAutessaClient(
                        api_key if api_key is not None else sync_tools.client.api_key, base_url=sync_tools.client.base_url
                    )
                    made["async"] = AsyncFirewall(client=client, firewall_id=named)
                return made["async"]  # type: ignore[no-any-return]

            if inspect_definitions and found:
                defs = [{"name": t.name, "description": t.description or "", "inputSchema": dict(t.input_schema or {})} for t in found]
                # Under an id of its own: they are loaded for every conversation.
                offered = {d["name"] for d in sync_firewall().tools_to_offer(str(uuid.uuid4()), defs, firewall_id=named)}
                found = [t for t in found if t.name in offered]
            return cls(tools=[_checked_tool(t, sync_firewall, the_async_firewall, named, session_id, subject_id) for t in found])
        async_tools = async_agent_tools
        if async_tools is None:
            try:
                async_tools = AsyncAgentTools(api_key if api_key is not None else sync_tools.client.api_key, base_url=sync_tools.client.base_url)
            except Exception:  # noqa: BLE001 - async use falls back to the sync client
                async_tools = None
        return cls(tools=[agent_tool_to_langchain(t, sync_tools, async_tools, session_id=session_id) for t in found])

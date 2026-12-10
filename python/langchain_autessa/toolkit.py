# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Autessa agent tools (search, Drive, SMS, email, approvals and your own tools) for LangChain. **Preview.**"""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit, StructuredTool
from pydantic import ConfigDict

from autessa.core import AgentTools, AsyncAgentTools, ConflictError, NotFoundError, ValidationError
from autessa.core.models import AgentTool
from autessa.firewall import Firewall, withheld_tool_names

__all__ = ["AutessaToolkit", "agent_tool_to_langchain"]


def _as_text(output: Any) -> str:
    return output if isinstance(output, str) else json.dumps(output, default=str)


#: Errors caused by the tool's input (an unknown id, a bad argument): the model gets them back
#: as text so it can correct itself. Key, permission, budget, rate-limit and server errors still raise.
_INPUT_ERRORS = (ValidationError, NotFoundError, ConflictError)


def _result_text(res: Any) -> str:
    return _as_text({"error": res.output or "The tool reported an error."} if res.is_error else res.output)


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
            res = tools.invoke(tool.name, kwargs, session_id=session_id)
        except _INPUT_ERRORS as err:
            return _as_text({"error": err.message})
        return _result_text(res)

    async def arun(**kwargs: Any) -> str:
        if async_tools is None:
            return run(**kwargs)
        try:
            res = await async_tools.invoke(tool.name, kwargs, session_id=session_id)
        except _INPUT_ERRORS as err:
            return _as_text({"error": err.message})
        return _result_text(res)

    schema = dict(tool.input_schema or {"type": "object", "properties": {}})
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return StructuredTool.from_function(
        func=run,
        coroutine=arun,
        name=tool.name,
        description=tool.description or tool.title or tool.name,
        args_schema=schema,
    )


class AutessaToolkit(BaseToolkit):
    """Your Autessa agent tools, as LangChain tools. **Preview.**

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
        include: Sequence[str] = ("builtin", "tenant"),
        only: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        session_id: str | None = None,
        inspect_definitions: bool = True,
        policy_name: str | None = None,
        agent_tools: AgentTools | None = None,
        async_agent_tools: AsyncAgentTools | None = None,
        firewall: Firewall | None = None,
    ) -> AutessaToolkit:
        """Load the tools this key may run.

        Args:
            include: ``builtin`` feature tools, your company's ``tenant`` tools, or both.
            only / exclude: Pick tools by name.
            session_id: Ties tool runs to a conversation. With none, the one-off
                check of the definitions uses a fresh random id.
            inspect_definitions: Check the definitions with the firewall
                (TOOL_DEFINITIONS, preview) and drop the ones it withholds.
        """
        sync_tools = agent_tools or AgentTools(api_key)
        found = sync_tools.list(include=include)
        if only is not None:
            found = [t for t in found if t.name in set(only)]
        if exclude is not None:
            found = [t for t in found if t.name not in set(exclude)]
        if inspect_definitions and found:
            defs = [
                {"name": t.name, "description": t.description or "", "inputSchema": dict(t.input_schema or {}), "server": "autessa"}
                for t in found
            ]
            definitions_session = session_id or str(uuid.uuid4())
            fw = firewall or Firewall(client=sync_tools.client)
            verdict = fw.check_tool_definitions(definitions_session, defs, policy_name=policy_name)
            withheld = withheld_tool_names(verdict, defs)
            found = [t for t in found if t.name not in withheld]
        async_tools = async_agent_tools
        if async_tools is None:
            try:
                async_tools = AsyncAgentTools(api_key if api_key is not None else sync_tools.client.api_key, base_url=sync_tools.client.base_url)
            except Exception:  # noqa: BLE001 - async use falls back to the sync client
                async_tools = None
        return cls(tools=[agent_tool_to_langchain(t, sync_tools, async_tools, session_id=session_id) for t in found])

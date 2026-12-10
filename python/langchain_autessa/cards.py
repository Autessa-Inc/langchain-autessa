# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Autessa Agent Cards as LangChain tools: ask to pay, check the decision, cancel, see cards and vendors.

These wrap ``autessa.cards.card_tools``, so the model sees the same tools and the same text as in every other
Autessa library. That text never holds a card number. The tool's artifact (``ToolMessage.artifact``, which the
model doesn't see) holds the payment request as a dict, so your code can find the approved request and read
the card itself with ``AutessaCards.card_details``.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit, StructuredTool
from pydantic import ConfigDict

from autessa.cards import CARD_TOOL_NAMES, AgentCardIntent, AsyncAutessaCards, AutessaCards, CardTool, card_tools

__all__ = ["AutessaCardTools", "CARD_TOOL_NAMES"]

# The payment request the current tool call got back, for its artifact.
_seen: contextvars.ContextVar[list[AgentCardIntent] | None] = contextvars.ContextVar("autessa_card_request", default=None)


def _artifact() -> dict[str, Any] | None:
    got = _seen.get()
    return got[-1].model_dump(by_alias=True, mode="json", exclude_none=True) if got else None


class AutessaCardTools(BaseToolkit):
    """Autessa Agent Cards as LangChain tools.

    The model asks to pay; Autessa checks the card's limits and your rules, and may ask a person to approve
    by push notification. The model only ever sees short summaries, never a card number: read the approved
    card in your own code with ``AutessaCards.card_details`` (see the example in the README).

    Example::

        from langchain_autessa import AutessaCardTools

        card_tools = AutessaCardTools.from_api()
        agent = create_agent(model, tools=card_tools.get_tools())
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
        card_id: str | None = None,
        only: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        check_wait_seconds: float = 60,
        on_request: Callable[[AgentCardIntent], Any] | None = None,
        cards: AutessaCards | None = None,
        async_cards: AsyncAutessaCards | None = None,
    ) -> AutessaCardTools:
        """Make the tools. Nothing is fetched until the model calls one.

        Args:
            api_key: Your Autessa key (``AUTESSA_API_KEY`` when left out). It needs "Pay with Agent Cards"
                and a card bound to it.
            card_id: The card the tools pay with when the model doesn't name one. Default: the key's only card.
            only / exclude: Pick tools by name (see ``CARD_TOOL_NAMES``).
            check_wait_seconds: How long ``check_payment_request`` waits for a person's decision before it
                tells the model to check again. Default 60.
            on_request: Called with each payment request a tool gets back (sync or async).
            cards / async_cards: Your own clients (tests, shared clients).
        """
        sync = cards or AutessaCards(api_key)
        if async_cards is None:
            async_cards = AsyncAutessaCards(
                api_key if api_key is not None else sync.client.api_key, base_url=sync.client.base_url
            )

        def record(request: AgentCardIntent) -> Any:
            got = _seen.get()
            if got is not None:
                got.append(request)
            return on_request(request) if on_request is not None else None

        options: dict[str, Any] = {"card_id": card_id, "check_wait_seconds": check_wait_seconds, "only": only,
                                   "exclude": exclude, "on_request": record}
        sync_tools = card_tools(sync, **options)
        async_tools = {t.name: t for t in card_tools(async_cards, **options)}
        return cls(tools=[_to_langchain(t, async_tools[t.name]) for t in sync_tools])


def _to_langchain(sync_tool: CardTool, async_tool: CardTool) -> BaseTool:
    """Wrap one Agent Cards tool. Content is the model-safe text; the artifact is the request, for code."""

    def run(**kwargs: Any) -> tuple[str, Any]:
        token = _seen.set([])
        try:
            text = sync_tool.run(kwargs)
            return text, _artifact()
        finally:
            _seen.reset(token)

    async def arun(**kwargs: Any) -> tuple[str, Any]:
        token = _seen.set([])
        try:
            text = await async_tool.arun(kwargs)
            return text, _artifact()
        finally:
            _seen.reset(token)

    return StructuredTool.from_function(
        func=run,
        coroutine=arun,
        name=sync_tool.name,
        description=sync_tool.description,
        args_schema=sync_tool.input_schema,
        response_format="content_and_artifact",
    )

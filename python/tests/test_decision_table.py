# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a real agent run does for each of the firewall's answers, at each phase. Every other check answers ALLOW.
The JavaScript package has the same table."""

from __future__ import annotations

import pytest
from fake_autessa import FakeAutessa, agent_of, middleware, run, scripted
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

#   phase | the server's answers, in order | the person's answer to a challenge (none: no on_challenge) | checks | outcome
TABLE = """
USER_INPUT | ALLOW | none | 1 | goes ahead
USER_INPUT | FLAG | none | 1 | goes ahead
USER_INPUT | CHALLENGE | none | 1 | reply: SAFE
USER_INPUT | CHALLENGE, ALLOW | pass | 2 | goes ahead
USER_INPUT | CHALLENGE, BLOCK | pass | 2 | reply: SAFE
USER_INPUT | CHALLENGE, CHALLENGE, ALLOW | pass | 2 | reply: SAFE
USER_INPUT | CHALLENGE, ALLOW | wrong | 1 | reply: SAFE
USER_INPUT | CHALLENGE, ALLOW | declined | 1 | reply: SAFE
USER_INPUT | REQUIRE_APPROVAL | pass | 1 | reply: SAFE
USER_INPUT | BLOCK | pass | 1 | reply: SAFE
USER_INPUT | SOMETHING_NEW | pass | 1 | reply: SAFE
USER_INPUT | BLOCK monitor | none | 1 | goes ahead
USER_INPUT | CHALLENGE monitor | pass | 1 | goes ahead
USER_INPUT | SOMETHING_NEW monitor | none | 1 | goes ahead
TOOL_DEFINITIONS | ALLOW | none | 1 | goes ahead
TOOL_DEFINITIONS | FLAG | none | 1 | goes ahead
TOOL_DEFINITIONS | CHALLENGE, ALLOW | pass | 1 | tools offered: none
TOOL_DEFINITIONS | REQUIRE_APPROVAL | pass | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK | none | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK withheld | none | 1 | tools offered: lookup_order
TOOL_DEFINITIONS | FLAG withheld | none | 1 | tools offered: lookup_order
TOOL_DEFINITIONS | SOMETHING_NEW | none | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK monitor | none | 1 | goes ahead
TOOL_CALL | ALLOW | none | 1 | goes ahead
TOOL_CALL | FLAG | none | 1 | goes ahead
TOOL_CALL | CHALLENGE | none | 1 | not run: This can't be done.
TOOL_CALL | CHALLENGE, ALLOW | pass | 2 | goes ahead
TOOL_CALL | CHALLENGE, BLOCK | pass | 2 | not run: This can't be done.
TOOL_CALL | CHALLENGE, CHALLENGE, ALLOW | pass | 2 | not run: This can't be done.
TOOL_CALL | CHALLENGE, REQUIRE_APPROVAL | pass | 2 | not run: This is waiting for approval. Try the same call again once it's approved.
TOOL_CALL | CHALLENGE, ALLOW | wrong | 1 | not run: This can't be done.
TOOL_CALL | CHALLENGE, ALLOW | declined | 1 | not run: This can't be done.
TOOL_CALL | REQUIRE_APPROVAL | none | 1 | not run: This is waiting for approval. Try the same call again once it's approved.
TOOL_CALL | BLOCK | pass | 1 | not run: This can't be done.
TOOL_CALL | SOMETHING_NEW | pass | 1 | not run: This can't be done.
TOOL_CALL | BLOCK monitor | none | 1 | goes ahead
TOOL_CALL | REQUIRE_APPROVAL monitor | none | 1 | goes ahead
TOOL_RESULT | ALLOW | none | 1 | goes ahead
TOOL_RESULT | FLAG | none | 1 | goes ahead
TOOL_RESULT | CHALLENGE, ALLOW | pass | 1 | replaced: Result removed by policy.
TOOL_RESULT | REQUIRE_APPROVAL | pass | 1 | replaced: Result removed by policy.
TOOL_RESULT | BLOCK | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | SOMETHING_NEW | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | BLOCK monitor | none | 1 | goes ahead
TOOL_RESULT | FLAG masked | none | 1 | replaced: MASKED
TOOL_RESULT | FLAG masked monitor | none | 1 | goes ahead
FINAL_RESPONSE | ALLOW | none | 1 | goes ahead
FINAL_RESPONSE | FLAG | none | 1 | goes ahead
FINAL_RESPONSE | CHALLENGE, ALLOW | pass | 1 | reply: SAFE
FINAL_RESPONSE | REQUIRE_APPROVAL | pass | 1 | reply: SAFE
FINAL_RESPONSE | BLOCK | none | 1 | reply: SAFE
FINAL_RESPONSE | SOMETHING_NEW | none | 1 | reply: SAFE
FINAL_RESPONSE | BLOCK monitor | none | 1 | goes ahead
FINAL_RESPONSE | FLAG masked | none | 1 | reply: MASKED
FINAL_RESPONSE | BLOCK masked | none | 1 | reply: SAFE
"""

REPLY = "Order 1042 has shipped."
RESULT = "shipped"


async def outcome_of(phase: str, answers: list[str], person: str, is_async: bool) -> tuple[int, str]:
    queue = []
    for action, *more in (a.split(" ") for a in answers):
        queue.append(
            {
                "action": action,
                "enforced": "monitor" not in more,
                "safeReply": "SAFE",
                "eventId": "evt_1",
                **({"challenge": {"challengeId": "ch_1", "prompt": "The word of the day?"}} if action == "CHALLENGE" else {}),
                **({"redactedText": "MASKED"} if "masked" in more else {}),
                **({"withheldTools": ["langchain/issue_refund"]} if "withheld" in more else {}),
            }
        )
    api = FakeAutessa(
        lambda p, body: queue.pop(0) if p == phase else None,
        verify=lambda answer: {"status": "PASSED" if answer == "right" else "FAILED"},
    )
    ran = []

    @tool
    def lookup_order() -> str:
        """Look up an order."""
        ran.append("lookup_order")
        return RESULT

    @tool
    def issue_refund() -> str:
        """Refund an order."""
        return "refunded"

    tool_turn = phase in ("TOOL_CALL", "TOOL_RESULT")
    call = AIMessage("", tool_calls=[{"id": "c1", "name": "lookup_order", "args": {}}])
    model = scripted(*([call] if tool_turn else []), AIMessage(REPLY))
    says = {"pass": "right", "wrong": "wrong"}.get(person)
    options = {} if person == "none" else {"on_challenge": lambda event: says}
    agent = agent_of(model, [lookup_order, issue_refund], middleware(api.transport, is_async, **options))
    messages = (await run(agent, is_async, "Where is order 1042?"))["messages"]
    checks, reply = len(api.sent(phase)), messages[-1].content
    if tool_turn:
        result = next(m.content for m in messages if isinstance(m, ToolMessage))
        assert reply == REPLY  # the model is told, and the turn goes on
        return checks, "goes ahead" if result == RESULT else f"{'replaced' if ran else 'not run'}: {result}"
    if phase == "TOOL_DEFINITIONS":
        assert reply == REPLY
        offered = model.tools[0] if model.tools else []
        return checks, "goes ahead" if len(offered) == 2 else f"tools offered: {', '.join(offered) or 'none'}"
    assert len(model.seen) == (0 if phase == "USER_INPUT" and reply != REPLY else 1)
    return checks, "goes ahead" if reply == REPLY else f"reply: {reply}"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("row", TABLE.strip().split("\n"))
async def test_what_each_answer_does(row: str, is_async: bool):
    phase, answers, person, checks, outcome = row.split(" | ")
    assert await outcome_of(phase, answers.split(", "), person, is_async) == (int(checks), outcome)

# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The README opens with which points the middleware checks, and claims none it doesn't. The examples
send a subject_id and never use a fixed session (thread) id."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from autessa.firewall import InspectResult
from langchain_autessa import AutessaFirewallMiddleware

PYTHON = Path(__file__).resolve().parent.parent
README = (PYTHON / "README.md").read_text(encoding="utf-8")
ROOT_README = (PYTHON.parent / "README.md").read_text(encoding="utf-8")
HEADING = "## What the firewall middleware checks"
POINTS = ["USER_INPUT", "TOOL_DEFINITIONS", "TOOL_CALL", "TOOL_RESULT", "FINAL_RESPONSE", "VOICE"]
# A quoted literal as the thread id or session id is a fixed session id. "<...>" placeholders are fine.
FIXED_ID = re.compile(r"""\b(thread_id"?\s*:|session_id\s*=)\s*["'](?!<)""")


def table(md: str, heading: str) -> dict[str, str]:
    """The body rows of the first table under `heading`: first column -> second column."""
    assert heading in md, heading
    lines: list[str] = []
    for line in md[md.index(heading) + len(heading) :].splitlines():
        if line.startswith("|"):
            lines.append(line)
        elif lines:
            break
    cells = [[c.strip() for c in line.split("|")[1:-1]] for line in lines[2:]]
    return {c[0]: c[1] for c in cells}


def point(cell: str) -> str:
    return re.sub(r"[`*]", "", cell).split(" ")[0]


class _Model(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> _Model:
        return self


class _Firewall:
    def __init__(self) -> None:
        self.phases: list[str] = []

    def inspect(self, session_id, phase, **fields):
        self.phases.append(phase)
        return InspectResult.model_validate({"action": "ALLOW"})


@tool
def lookup_order(order_id: str) -> str:
    """Find an order by its id."""
    return "shipped"


def phases_checked() -> set[str]:
    """The phases the middleware sends in a run that reaches every point: a tool call, its result, then a reply."""
    fw = _Firewall()
    m = _Model(messages=iter([AIMessage("", tool_calls=[{"name": "lookup_order", "args": {"order_id": "1042"}, "id": "c1"}]), AIMessage("It has shipped.")]))
    agent = create_agent(m, tools=[lookup_order], middleware=[AutessaFirewallMiddleware(firewall=fw)])
    agent.invoke({"messages": [HumanMessage("Where is order 1042?")]}, {"configurable": {"thread_id": "readme-test"}})
    return set(fw.phases)


def test_points_table_comes_before_the_quickstart():
    assert 0 < README.index(HEADING) < README.index("## Quickstart")


def test_points_table_claims_only_what_the_middleware_checks():
    rows = table(README, HEADING)
    assert [point(c) for c in rows] == POINTS
    checked = phases_checked()
    for cell, answer in rows.items():
        if answer.startswith("Yes"):
            assert point(cell) in checked, f"{cell} is claimed but not checked"
        else:
            assert point(cell) not in checked, f"{cell} is checked but the README says not"


def test_features_table_covers_sessions_and_subject_id():
    text = "\n".join(table(README, "**Features that need more than one line**").values())
    assert "subject_id" in text
    assert "Never take it from the browser" in text


@pytest.mark.parametrize("path", sorted((PYTHON / "examples").glob("*.py")), ids=lambda p: p.name)
def test_examples_use_no_fixed_session_id(path: Path):
    assert not FIXED_ID.search(path.read_text(encoding="utf-8"))


def test_agent_example_sends_subject_id_and_a_thread_per_conversation():
    src = (PYTHON / "examples" / "agent.py").read_text(encoding="utf-8")
    assert "subject_id=user_id" in src
    assert "thread_id = str(uuid.uuid4())" in src
    assert '"thread_id": thread_id' in src


@pytest.mark.parametrize("md", [README, ROOT_README], ids=["python/README.md", "README.md"])
def test_readme_code_uses_no_fixed_session_id(md: str):
    code = "\n".join(re.findall(r"```python\r?\n(.*?)```", md, re.S))
    assert not FIXED_ID.search(code)
    assert "subject_id" in code

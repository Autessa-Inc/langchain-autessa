# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for AutessaAgent, AutessaSynthLoader, AutessaGrader and AutessaGradingCallback against mocked HTTP."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from autessa.agents import Agents, AsyncAgents
from autessa.evals import AsyncEvals, Evals
from autessa.synth import AsyncSynth, Synth
from langchain_autessa import AutessaAgent, AutessaGrader, AutessaGradingCallback, AutessaSynthLoader, to_turns

BASE = "https://api.test"
KEY = "kid:sec"


# -- AutessaAgent ------------------------------------------------------------------------------


def _agent_routes():
    counter = {"n": 0}

    def create(request):
        counter["n"] += 1
        return httpx.Response(200, json={"conversationId": f"conv-{counter['n']}"})

    def execute(request):
        body = json.loads(request.content)
        text = body["input"][0]["content"]
        return httpx.Response(200, json={"output": [{"outputType": "TEXT", "content": f"[{body['conversationId']}] {text}"}]})

    c = respx.post(f"{BASE}/clients/agents/execute-create").mock(side_effect=create)
    e = respx.post(f"{BASE}/clients/agents/execute").mock(side_effect=execute)
    return c, e


def _agent(**kw):
    return AutessaAgent(agent_id="agt_1", agents=Agents(KEY, base_url=BASE), async_agents=AsyncAgents(KEY, base_url=BASE), **kw)


def _external_id(execute, call=0):
    """The id the agent's tools get with the first message of a conversation."""
    return json.loads(execute.calls[call].request.content)["environmentVariables"]["externalId"]


@respx.mock
def test_agent_keeps_one_conversation_per_thread():
    create, execute = _agent_routes()
    agent = _agent()
    t1 = {"configurable": {"thread_id": "thread-a"}}
    assert agent.invoke("Where is order 1042?", t1) == "[conv-1] Where is order 1042?"
    assert agent.invoke(HumanMessage("And when will it arrive?"), t1) == "[conv-1] And when will it arrive?"
    assert agent.invoke({"message": "Hi"}, {"configurable": {"thread_id": "thread-b"}}) == "[conv-2] Hi"
    assert create.call_count == 2
    first = json.loads(create.calls[0].request.content)
    assert first["agentId"] == "agt_1" and _external_id(execute) == "thread-a"
    assert agent.conversation_id("thread-a") == "conv-1"
    assert json.loads(execute.calls[1].request.content)["conversationId"] == "conv-1"


@respx.mock
def test_agent_session_id_serves_runs_without_a_thread():
    create, execute = _agent_routes()
    agent = _agent(session_id="s-1")
    agent.invoke("one")
    agent.invoke({"messages": [SystemMessage("x"), HumanMessage("two"), AIMessage("ok")]})
    assert create.call_count == 1
    assert _external_id(execute) == "s-1"


@respx.mock
async def test_agent_async_and_close():
    _agent_routes()
    close = respx.post(f"{BASE}/clients/agents/execute-close").mock(return_value=httpx.Response(200, json={}))
    agent = _agent(session_id="s-1")
    assert await agent.ainvoke("hello") == "[conv-1] hello"
    assert await agent.ainvoke("again") == "[conv-1] again"
    await agent.aclose()
    assert json.loads(close.calls.last.request.content) == {"agentId": "agt_1", "conversationId": "conv-1"}
    assert agent.conversation_id() is None


class _ToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self


@respx.mock
def test_agent_as_tool_in_another_agent():
    _, execute = _agent_routes()
    support = _agent(name="support_agent", description="Answers order questions.")
    tool = support.as_tool()
    assert tool.name == "support_agent" and tool.description == "Answers order questions."
    assert tool.args == {"message": {"description": "What to ask or tell the agent, in plain words.", "title": "Message", "type": "string"}}
    model = _ToolModel(messages=iter([
        AIMessage("", tool_calls=[{"name": "support_agent", "args": {"message": "Status of order 1042?"}, "id": "c1"}]),
        AIMessage("Order 1042 has shipped."),
    ]))
    outer = create_agent(model, tools=[tool])
    result = outer.invoke({"messages": [HumanMessage("Ask support about order 1042.")]}, {"configurable": {"thread_id": "outer-7"}})
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.content == "[conv-1] Status of order 1042?"
    assert _external_id(execute) == "outer-7"  # follows the caller's thread


def test_agent_rejects_empty_input():
    with pytest.raises(ValueError):
        _agent().invoke({"nothing": 1})


# -- AutessaSynthLoader ------------------------------------------------------------------------


def _cell(v):
    return {"columnType": "SHORT_TEXT", "textValue": v}


@respx.mock
def test_loader_reads_every_preview_batch():
    pages = {
        None: {"batchIndex": 0, "nextBatchIndex": 1, "rows": [{"question": _cell("Reset my PIN"), "expected": _cell("Explains PIN reset")}]},
        "1": {"batchIndex": 1, "rows": [{"question": _cell("My card 4111111111111111 was charged twice"), "expected": _cell("Opens a dispute")}]},
    }
    route = respx.get(f"{BASE}/clients/synthetic-data/jobs/job_1/preview").mock(
        side_effect=lambda req: httpx.Response(200, json=pages[req.url.params.get("batchIndex")])
    )
    loader = AutessaSynthLoader("job_1", content_columns=["question"], synth=Synth(KEY, base_url=BASE))
    docs = loader.load()
    assert [d.page_content for d in docs] == ["Reset my PIN", "My card 4111111111111111 was charged twice"]
    assert docs[0].metadata == {"question": "Reset my PIN", "expected": "Explains PIN reset"}
    assert route.call_count == 2
    cases = loader.load_eval_cases({"user": "question", "expected_outcome": "expected"}, agent_instructions="You help bank customers.")
    assert cases[1] == {
        "agent_instructions": "You help bank customers.",
        "turns": [{"role": "USER", "content": "My card 4111111111111111 was charged twice"}],
        "expected_outcome": "Opens a dispute",
    }


@respx.mock
def test_loader_generates_rows_from_a_description():
    # A description alone: the columns are proposed first, then the rows generated (the quick route needs columns).
    cols = [{"columnName": "name", "columnType": "SHORT_TEXT"}, {"columnName": "ssn", "columnType": "SHORT_TEXT"}]
    respx.post(f"{BASE}/clients/synthetic-data/schema/propose").mock(
        return_value=httpx.Response(200, json={"schema": {"tableName": "Customers", "columnDefinitions": cols}})
    )
    route = respx.post(f"{BASE}/clients/synthetic-data/generate").mock(
        return_value=httpx.Response(200, json={"rows": [{"name": "Ana", "ssn": "900-12-3456"}], "rowCount": 1})
    )
    docs = AutessaSynthLoader(description="Customers", row_count=1, synth=Synth(KEY, base_url=BASE)).load()
    assert docs[0].page_content == "name: Ana\nssn: 900-12-3456"
    body = json.loads(route.calls.last.request.content)
    assert body == {"description": "Customers", "rowCount": 1, "columnDefinitions": cols}


@respx.mock
async def test_loader_async_export_after_wait():
    respx.get(f"{BASE}/clients/synthetic-data/jobs/job_2").mock(
        return_value=httpx.Response(200, json={"job": {"jobId": "job_2", "status": "COMPLETED"}})
    )
    respx.get(f"{BASE}/clients/synthetic-data/jobs/job_2/export").mock(
        return_value=httpx.Response(200, json={"downloadUrl": "https://files.test/job_2.csv"})
    )
    respx.get("https://files.test/job_2.csv").mock(return_value=httpx.Response(200, content=b"question,answer\nHi,Hello\n"))
    loader = AutessaSynthLoader("job_2", export=True, wait=True, export_format="csv", async_synth=AsyncSynth(KEY, base_url=BASE))
    docs = [d async for d in loader.alazy_load()]
    assert [d.metadata for d in docs] == [{"question": "Hi", "answer": "Hello"}]


def test_loader_validation():
    with pytest.raises(ValueError):
        AutessaSynthLoader(api_key=KEY)
    with pytest.raises(ValueError):
        AutessaSynthLoader("job", description="x", api_key=KEY)


# -- grading ---------------------------------------------------------------------------------


GRADED = {"passed": True, "expectedOutcomeVerdict": {"rating": "MET", "justification": "Gave the status."}}


def test_to_turns_maps_messages():
    turns = to_turns([
        SystemMessage("You track orders."),
        HumanMessage("Where is order 1042?"),
        AIMessage("", tool_calls=[{"name": "lookup_order", "args": {"order_id": "1042", "verbose": True}, "id": "t1"}]),
        ToolMessage("shipped", tool_call_id="t1"),
        AIMessage("It shipped."),
        ("user", "Thanks"),
    ])
    assert turns == [
        {"role": "USER", "content": "Where is order 1042?"},
        {"role": "TOOL_CALL", "toolName": "lookup_order", "arguments": {"order_id": "1042", "verbose": "true"}},
        {"role": "TOOL_RESULT", "toolName": "lookup_order", "result": "shipped"},
        {"role": "ASSISTANT", "content": "It shipped."},
        {"role": "USER", "content": "Thanks"},
    ]


@respx.mock
def test_grader_grades_an_agent_result():
    route = respx.post(f"{BASE}/clients/evaluations/grade").mock(return_value=httpx.Response(200, json=GRADED))
    grader = AutessaGrader(evals=Evals(KEY, base_url=BASE))
    result = grader.grade(
        {"messages": [SystemMessage("You track orders."), HumanMessage("Where is order 1042?"), AIMessage("It shipped.")]},
        expected_outcome="Gives the status.",
        external_id="case-1",
    )
    assert result.passed is True and result.expected_outcome_verdict.rating == "MET"
    assert json.loads(route.calls.last.request.content) == {
        "agentInstructions": "You track orders.",
        "turns": [{"role": "USER", "content": "Where is order 1042?"}, {"role": "ASSISTANT", "content": "It shipped."}],
        "expectedOutcome": "Gives the status.",
        "externalId": "case-1",
    }


@respx.mock
async def test_grader_async_case_and_missing_instructions():
    respx.post(f"{BASE}/clients/evaluations/grade").mock(return_value=httpx.Response(200, json=GRADED))
    grader = AutessaGrader(async_evals=AsyncEvals(KEY, base_url=BASE), evals=Evals(KEY, base_url=BASE))
    case = {"agent_instructions": "Help.", "turns": [{"role": "USER", "content": "Hi"}], "expected_outcome": "Greets."}
    assert (await grader.agrade_case(case)).passed is True
    with pytest.raises(ValueError):
        grader.grade([HumanMessage("Hi")])


@respx.mock
def test_callback_grades_an_agent_run_with_run_metadata():
    route = respx.post(f"{BASE}/clients/evaluations/grade").mock(return_value=httpx.Response(200, json=GRADED))
    seen = []
    grading = AutessaGradingCallback("You track orders.", evals=Evals(KEY, base_url=BASE), on_result=lambda r, t: seen.append(t))

    from langchain_core.tools import tool

    @tool
    def lookup_order(order_id: str) -> str:
        """Find an order by its id."""
        return "shipped"

    model = _ToolModel(messages=iter([
        AIMessage("", tool_calls=[{"name": "lookup_order", "args": {"order_id": "1042"}, "id": "c1"}]),
        AIMessage("Order 1042 has shipped."),
    ]))
    agent = create_agent(model, tools=[lookup_order])
    agent.invoke(
        {"messages": [HumanMessage("Where is order 1042?")]},
        {"callbacks": [grading], "metadata": {"expected_outcome": "Gives the status.", "external_id": "run-1"}},
    )
    assert len(grading.results) == 1 and grading.results[0].passed is True and not grading.errors
    body = json.loads(route.calls.last.request.content)
    assert body["expectedOutcome"] == "Gives the status." and body["externalId"] == "run-1"
    assert [t["role"] for t in body["turns"]] == ["USER", "TOOL_CALL", "TOOL_RESULT", "ASSISTANT"]
    assert seen[0] == body["turns"]


@respx.mock
def test_callback_grades_a_plain_chain_with_tools_inside():
    route = respx.post(f"{BASE}/clients/evaluations/grade").mock(return_value=httpx.Response(200, json=GRADED))
    grading = AutessaGradingCallback("Answer questions.", expected_outcome="Answers.", evals=Evals(KEY, base_url=BASE))

    from langchain_core.tools import tool

    @tool
    def weather(city: str) -> str:
        """Weather for a city."""
        return "sunny"

    chain = ChatPromptTemplate.from_messages([("human", "{question}")]) | RunnableLambda(
        lambda prompt, config: AIMessage(f"It is {weather.invoke({'city': 'Paris'}, config)}.")
    )
    chain.invoke({"question": "Weather in Paris?"}, {"callbacks": [grading]})
    body = json.loads(route.calls.last.request.content)
    assert body["turns"] == [
        {"role": "USER", "content": "Weather in Paris?"},
        {"role": "TOOL_CALL", "toolName": "weather", "arguments": {"city": "Paris"}},
        {"role": "TOOL_RESULT", "toolName": "weather", "result": "sunny"},
        {"role": "ASSISTANT", "content": "It is sunny."},
    ]
    assert body["expectedOutcome"] == "Answers."


@respx.mock
def test_callback_keeps_errors_unless_asked_to_raise():
    respx.post(f"{BASE}/clients/evaluations/grade").mock(return_value=httpx.Response(400, json={"errors": ["bad turns"]}))
    grading = AutessaGradingCallback("Help.", evals=Evals(KEY, base_url=BASE))
    RunnableLambda(lambda x: "ok").invoke("hi", {"callbacks": [grading]})
    assert grading.results == [] and len(grading.errors) == 1

# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Grade LangChain conversations and runs with Autessa evaluations."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from autessa.core.models import EvalGradeResponse
from autessa.evals import AsyncEvals, Evals

__all__ = ["AutessaGrader", "AutessaGradingCallback", "to_turns"]

_ROLES = {"human": "USER", "user": "USER", "ai": "ASSISTANT", "assistant": "ASSISTANT"}


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else str(b.get("text", "")) if isinstance(b, Mapping) and b.get("type") == "text" else ""
            for b in content
        )
    return "" if content is None else str(content)


def _str(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _as_message(m: Any) -> BaseMessage | Mapping[str, Any]:
    if isinstance(m, tuple) and len(m) == 2:
        role, content = m
        return {"role": str(role), "content": content}
    if isinstance(m, str):
        return HumanMessage(m)
    return m


def to_turns(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """LangChain messages (or ``{role, content}`` dicts, or already-graded turns) as Autessa transcript turns.

    Human messages become ``USER``, AI text ``ASSISTANT``, each tool call ``TOOL_CALL`` (with
    ``toolName`` and ``arguments``) and each tool message ``TOOL_RESULT``. System messages are left out:
    they are the agent's instructions, not the conversation.
    """
    turns: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}
    for raw in messages:
        m = _as_message(raw)
        if isinstance(m, SystemMessage):
            continue
        if isinstance(m, ToolMessage):
            name = m.name or tool_names.get(m.tool_call_id, "")
            turns.append({"role": "TOOL_RESULT", "toolName": name, "result": _text(m.content)})
            continue
        if isinstance(m, AIMessage):
            text = _text(m.content)
            if text:
                turns.append({"role": "ASSISTANT", "content": text})
            for call in m.tool_calls:
                if call.get("id"):
                    tool_names[call["id"]] = call["name"]
                args = {k: _str(v) for k, v in (call.get("args") or {}).items()}
                turns.append({"role": "TOOL_CALL", "toolName": call["name"], "arguments": args})
            continue
        if isinstance(m, BaseMessage):
            role = _ROLES.get(m.type)
            if role:
                turns.append({"role": role, "content": _text(m.content)})
            continue
        if isinstance(m, Mapping):
            role = str(m.get("role", "")).lower()
            if role == "system":
                continue
            turn = dict(m)
            turn["role"] = _ROLES.get(role, role.upper())
            if "content" in turn:
                turn["content"] = _text(turn["content"])
            turns.append(turn)
    return turns


def _system_text(messages: Sequence[Any]) -> str | None:
    for raw in messages:
        m = _as_message(raw)
        if isinstance(m, SystemMessage):
            return _text(m.content)
        if isinstance(m, Mapping) and str(m.get("role", "")).lower() == "system":
            return _text(m.get("content"))
    return None


def _messages_of(conversation: Any) -> Sequence[Any]:
    if isinstance(conversation, Mapping) and "messages" in conversation:
        return list(conversation["messages"])
    if isinstance(conversation, (BaseMessage, str)):
        return [conversation]
    return list(conversation)


class AutessaGrader:
    """Grades conversations with Autessa evaluations.

    Example::

        from langchain_autessa import AutessaGrader

        grader = AutessaGrader(agent_instructions="You help customers track orders.")
        result = agent.invoke({"messages": [{"role": "user", "content": "Where is order 1042?"}]})
        graded = grader.grade(result, expected_outcome="The agent gives the order status.")
        print(graded.passed, graded.expected_outcome_verdict.rating)

    ``grade`` takes an agent's result (``{"messages": [...]}``), a list of LangChain messages, or
    Autessa turns. The agent's instructions come from ``agent_instructions``, else the conversation's
    system message.

    Args:
        agent_instructions: What the agent was told to do.
        api_key: Your Autessa key (default ``AUTESSA_API_KEY``). Or pass ``evals=`` / ``async_evals=``.
    """

    def __init__(
        self,
        agent_instructions: str | None = None,
        *,
        api_key: str | None = None,
        evals: Evals | None = None,
        async_evals: AsyncEvals | None = None,
    ) -> None:
        self.agent_instructions = agent_instructions
        self.api_key = api_key
        self._evals = evals
        self._async_evals = async_evals

    def _sync(self) -> Evals:
        if self._evals is None:
            self._evals = Evals(self.api_key)
        return self._evals

    def _async(self) -> AsyncEvals:
        if self._async_evals is None:
            self._async_evals = AsyncEvals(self.api_key)
        return self._async_evals

    def _request(self, conversation: Any, agent_instructions: str | None) -> tuple[str, list[dict[str, Any]]]:
        messages = _messages_of(conversation)
        instructions = agent_instructions or self.agent_instructions or _system_text(messages)
        if not instructions:
            raise ValueError("Give agent_instructions= (what the agent was told to do), or include a system message.")
        turns = to_turns(messages)
        if not turns:
            raise ValueError("There is nothing to grade: the conversation has no turns.")
        return instructions, turns

    def grade(
        self,
        conversation: Any,
        *,
        expected_outcome: str | None = None,
        external_id: str | None = None,
        agent_instructions: str | None = None,
        evaluation_notes: str | None = None,
    ) -> EvalGradeResponse:
        """Grade one conversation and wait for the result (``passed``, ``evaluation``, ``expected_outcome_verdict``)."""
        instructions, turns = self._request(conversation, agent_instructions)
        return self._sync().grade(instructions, turns, expected_outcome=expected_outcome, external_id=external_id,
                                  evaluation_notes=evaluation_notes)

    async def agrade(
        self,
        conversation: Any,
        *,
        expected_outcome: str | None = None,
        external_id: str | None = None,
        agent_instructions: str | None = None,
        evaluation_notes: str | None = None,
    ) -> EvalGradeResponse:
        """Async version of :meth:`grade`."""
        instructions, turns = self._request(conversation, agent_instructions)
        return await self._async().grade(instructions, turns, expected_outcome=expected_outcome,
                                         external_id=external_id, evaluation_notes=evaluation_notes)

    def grade_case(self, case: Mapping[str, Any]) -> EvalGradeResponse:
        """Grade one case from ``AutessaSynthLoader.load_eval_cases`` (or ``to_eval_cases``)."""
        return self.grade(case["turns"], expected_outcome=case.get("expected_outcome"),
                          external_id=case.get("external_id"), agent_instructions=case.get("agent_instructions"))

    async def agrade_case(self, case: Mapping[str, Any]) -> EvalGradeResponse:
        """Async version of :meth:`grade_case`."""
        return await self.agrade(case["turns"], expected_outcome=case.get("expected_outcome"),
                                 external_id=case.get("external_id"), agent_instructions=case.get("agent_instructions"))


def _input_messages(inputs: Any) -> list[Any]:
    if isinstance(inputs, Mapping):
        if isinstance(inputs.get("messages"), (list, tuple)):
            return list(inputs["messages"])
        for key in ("input", "question", "query", "message"):
            if key in inputs:
                return [HumanMessage(_text(inputs[key]) if not isinstance(inputs[key], str) else inputs[key])]
        return [HumanMessage(json.dumps(dict(inputs), default=str))]
    if isinstance(inputs, (list, tuple)):
        return list(inputs)
    if isinstance(inputs, BaseMessage):
        return [inputs]
    return [HumanMessage(_text(inputs))]


def _output_messages(outputs: Any) -> tuple[list[Any], bool]:
    """The run's reply as messages, and whether they are the whole conversation (an agent state)."""
    if isinstance(outputs, Mapping):
        if isinstance(outputs.get("messages"), (list, tuple)):
            return list(outputs["messages"]), True
        for key in ("output", "answer", "result", "text"):
            if key in outputs:
                return [AIMessage(_text(outputs[key]) if not isinstance(outputs[key], str) else outputs[key])], False
        return [AIMessage(json.dumps(dict(outputs), default=str))], False
    if isinstance(outputs, BaseMessage):
        return [outputs], False
    return [AIMessage(_text(outputs))], False


class AutessaGradingCallback(BaseCallbackHandler):
    """Grades each top-level run of a chain or agent when it ends.

    Example::

        from langchain_autessa import AutessaGradingCallback

        grading = AutessaGradingCallback(agent_instructions="You help customers track orders.")
        agent.invoke(
            {"messages": [{"role": "user", "content": "Where is order 1042?"}]},
            config={"callbacks": [grading], "metadata": {"expected_outcome": "The agent gives the order status."}},
        )
        print(grading.results[-1].passed)

    The conversation is the run's messages (an agent's ``{"messages": [...]}`` result), or its input and
    output plus the tool calls made inside it. ``expected_outcome`` and ``external_id`` come from the
    run's metadata, else the handler's own. Results go to ``results`` and ``on_result``; a failed grading
    goes to ``errors`` (set ``raise_error=True`` to fail the run instead).
    """

    def __init__(
        self,
        agent_instructions: str | None = None,
        *,
        expected_outcome: str | None = None,
        grader: AutessaGrader | None = None,
        on_result: Callable[[EvalGradeResponse, list[dict[str, Any]]], Any] | None = None,
        raise_error: bool = False,
        api_key: str | None = None,
        evals: Evals | None = None,
    ) -> None:
        self.grader = grader or AutessaGrader(agent_instructions, api_key=api_key, evals=evals)
        if agent_instructions and grader is not None and not grader.agent_instructions:
            grader.agent_instructions = agent_instructions
        self.expected_outcome = expected_outcome
        self.on_result = on_result
        self.raise_error = raise_error
        self.results: list[EvalGradeResponse] = []
        self.errors: list[BaseException] = []
        self._runs: dict[UUID, dict[str, Any]] = {}
        self._parents: dict[UUID, UUID] = {}
        self._lock = threading.Lock()

    def _root(self, run_id: UUID | None) -> UUID | None:
        while run_id is not None and run_id not in self._runs:
            run_id = self._parents.get(run_id)
        return run_id

    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None,
                       metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        with self._lock:
            if parent_run_id is None:
                self._runs[run_id] = {"inputs": inputs, "metadata": dict(metadata or {}), "tools": []}
            else:
                self._parents[run_id] = parent_run_id

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: UUID, parent_run_id: UUID | None = None,
                      inputs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        with self._lock:
            if parent_run_id is not None:
                self._parents[run_id] = parent_run_id
            root = self._root(parent_run_id)
            if root is None:
                return
            name = (serialized or {}).get("name") or kwargs.get("name") or ""
            args = inputs if isinstance(inputs, Mapping) else {"input": input_str}
            self._runs[root]["tools"].append(AIMessage("", tool_calls=[{"name": name, "args": dict(args), "id": str(run_id)}]))

    def on_tool_end(self, output: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        with self._lock:
            root = self._root(parent_run_id)
            if root is None:
                return
            content = output.content if isinstance(output, ToolMessage) else output
            self._runs[root]["tools"].append(ToolMessage(_text(content) if not isinstance(content, str) else content,
                                                         tool_call_id=str(run_id)))

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            self._runs.pop(run_id, None)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        with self._lock:
            run = self._runs.pop(run_id, None) if parent_run_id is None else None
            if run is None:
                return
            self._parents = {k: v for k, v in self._parents.items() if self._root(v) is not None}
        replies, whole = _output_messages(outputs)
        messages = replies if whole else [*_input_messages(run["inputs"]), *run["tools"], *replies]
        meta = run["metadata"]
        try:
            result = self.grader.grade(
                messages,
                expected_outcome=meta.get("expected_outcome") or meta.get("expectedOutcome") or self.expected_outcome,
                external_id=meta.get("external_id") or meta.get("externalId"),
            )
        except Exception as exc:  # noqa: BLE001 - kept in errors unless raise_error
            self.errors.append(exc)
            if self.raise_error:
                raise
            return
        self.results.append(result)
        if self.on_result is not None:
            self.on_result(result, to_turns(messages))

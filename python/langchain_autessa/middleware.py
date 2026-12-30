# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The Autessa AI Application Firewall as LangChain v1 agent middleware."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple, TypeVar

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, hook_config
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langgraph.constants import TAG_NOSTREAM
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import PrivateAttr, RootModel

from autessa.core import AutessaError
from autessa.firewall import (
    DEFAULT_SAFE_REPLY,
    UNCHECKED_CALL,
    AsyncAskToVerify,
    AsyncFirewall,
    CheckOptions,
    Decision,
    Firewall,
    FirewallCantVerify,
    FirewallChallenge,
    InspectResult,
    ToolRun,
    VerificationOutcome,
    VerifiedCheck,
    decide,
    fail_mode_applies,
    withheld_tool_names,
)

from .changed import REASONING_BLOCKS, with_changed_calls
from .session import MissingSession, check_missing_session, missing_session_id, say_if_no_firewall_id, thread_id_of
from .toolkit import STARTED, StartedRun, runs_for

__all__ = [
    "AutessaFirewallMiddleware",
    "VerdictEvent",
    "VerificationEvent",
    "DEFAULT_SAFE_REPLY",
    "TOOL_WITHHELD_VERDICT",
    "tool_definitions_from",
]

_log = logging.getLogger("langchain_autessa")
_T = TypeVar("_T")

#: The verdict reported (through ``on_verdict``) for a call to a tool that was withheld from the model earlier in the
#: same session. Made here, without asking the server: the same reason the server gives for such a call.
TOOL_WITHHELD_VERDICT = InspectResult.model_validate({"action": "BLOCK", "enforced": True, "reasons": ["TOOL_WITHHELD"]})
#: What stays in the conversation in place of a stopped message when the server sends no text.
_REMOVED = decide({"action": "BLOCK"}, phase="USER_INPUT").tombstone or ""

#: How many sessions, or tool calls, are remembered (oldest forgotten first).
_MAX_REMEMBERED = 1000
#: How long the check of a call the model just made counts for running it, in seconds. After that it is checked again.
_EARLY_SECONDS = 60.0


@dataclass
class VerdictEvent:
    """One firewall verdict, passed to ``on_verdict``."""

    phase: str
    session_id: str
    verdict: InspectResult
    tool_name: str | None = None
    tool_call_id: str | None = None
    #: Tools withheld from the model (TOOL_DEFINITIONS).
    blocked_tools: list[str] = field(default_factory=list)


@dataclass
class VerificationEvent:
    """How verifying the person went for one step, passed to ``on_verification``. It never has their answer."""

    phase: str
    session_id: str
    tool_name: str | None = None
    tool_call_id: str | None = None
    #: How asking ended, when they were asked: ``PASSED``, ``DECLINED``, ``EXPIRED`` or ``LOCKED_OUT``. It doesn't say
    #: whether the step went ahead. Never tell a person that they passed and were stopped all the same.
    verification: VerificationOutcome | None = None
    #: They have to verify and can't: ``code`` (``LOCKED_OUT``, ``NO_METHOD``, ``NO_SUBJECT`` or ``UNAVAILABLE``) and a
    #: ``message`` for your logs.
    cant_verify: FirewallCantVerify | None = None
    #: The question that is still open, when nobody was asked. Keep its ``challenge_id`` with the chat on your server,
    #: call ``firewall.handle_challenge(challenge_id, answer)`` when they answer, and let the agent go on.
    challenge: FirewallChallenge | None = None

    @property
    def until(self) -> str | None:
        """When a lockout ends (an ISO time)."""
        return self.cant_verify.until if self.cant_verify is not None else None


class _Session(NamedTuple):
    """One conversation, and what is sent with each of its checks."""

    id: str
    about: CheckOptions


def same_json(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


#: For a call that goes ahead without a check.
_PASSES = VerifiedCheck(InspectResult.model_validate({"action": "ALLOW"}), Decision())


class _EarlyCheck:
    """The answer to the check of a call, made when the model asked for it."""

    def __init__(self, args: dict[str, Any], verdict: InspectResult | None = None, error: Exception | None = None, changed: bool = False) -> None:
        self.args = args  # the ones the call has now
        self.verdict = verdict
        self.error = error
        self.changed = changed
        self._until = time.monotonic() + _EARLY_SECONDS

    def is_for(self, args: Any) -> bool:
        return time.monotonic() < self._until and same_json(args, self.args)


class _NothingToCheck(Exception):
    """Leaves ``run_tool`` without checking the result: the tool returned nothing the model reads, or that check is
    turned off."""

    def __init__(self, output: Any, ran_with: dict[str, Any]) -> None:
        super().__init__("nothing to check")
        self.output = output
        self.ran_with = ran_with


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [] if value is None else [value]


def _with_message(output: Any, call_id: str, change: Callable[[ToolMessage], ToolMessage]) -> tuple[Any, ToolMessage | None]:
    """What a tool step returned, with ``change`` made to the message that has the tool's result, and that message."""
    if isinstance(output, ToolMessage):
        return (change(output), output) if output.tool_call_id == call_id else (output, None)
    if isinstance(output, Command) and isinstance(output.update, Mapping):
        messages, found = _with_message(_as_list(output.update.get("messages")), call_id, change)
        return (replace(output, update={**output.update, "messages": messages}), found) if found else (output, None)
    if isinstance(output, (list, tuple)):
        parts = [_with_message(o, call_id, change) for o in output]
        return [p for p, _ in parts], next((m for _, m in parts if m is not None), None)
    return output, None


class _Output(RootModel[Any]):
    """What a tool step returned, as the value the model reads. It is checked, and can wait, in this form."""

    _step: Any = PrivateAttr(None)
    _call_id: str = PrivateAttr("")

    def for_call(self, call_id: str) -> Any:
        """The step's own output, for the call that gets it: another one than it ran for, when it waited."""
        if call_id == self._call_id:
            return self._step
        return _with_message(self._step, self._call_id, lambda m: m.model_copy(update={"tool_call_id": call_id, "id": None}))[0]


def _output(step: Any, call_id: str, args: dict[str, Any]) -> _Output:
    _, message = _with_message(step, call_id, lambda m: m)
    if message is None:
        raise _NothingToCheck(step, args)
    output = _Output(_value_of(message))
    output._step, output._call_id = step, call_id
    return output


def _value_of(message: ToolMessage) -> Any:
    """What a tool's message says, to be checked.

    LangChain gives the model an object as JSON text. It is checked as the object, so that limits can count its
    records, but only when the text says exactly that.
    """
    text = message_text(message)
    if text[:1] not in ("[", "{"):
        return text
    try:
        value = json.loads(text)
        return value if json.dumps(value, ensure_ascii=False) == text else text
    except ValueError:
        return text


def _interrupt_in(err: BaseException | None) -> BaseException | None:
    """The LangGraph interrupt an error came of, when ``ask`` paused the run with one."""
    for _ in range(10):
        if err is None or isinstance(err, GraphBubbleUp):
            return err
        err = err.__cause__ or err.__context__
    return None


def _kind_of(err: Exception) -> str:
    """An error for the log. Its text can quote what a person answered."""
    return f"{type(err).__name__} {getattr(err, 'code', '')}".rstrip()


def _quiet(model: Any) -> Any:
    """``model`` with the tag that keeps LangGraph from streaming its tokens."""
    if isinstance(model, BaseChatModel):
        return model.model_copy(update={"tags": [*(model.tags or []), TAG_NOSTREAM]})
    return model.with_config(tags=[TAG_NOSTREAM])


def _messages_of(state: Any) -> list[Any]:
    return list((state.get("messages") if isinstance(state, Mapping) else getattr(state, "messages", None)) or [])


def _remember(kept: dict[Any, Any], key: Any, value: Any) -> None:
    kept.pop(key, None)
    kept[key] = value
    while len(kept) > _MAX_REMEMBERED:
        kept.pop(next(iter(kept)), None)


# The rules are written once, as coroutines that take ``is_async``. With ``is_async`` False they use the sync client and
# never wait, so _now() can run them for a sync agent.


def _now(step: Coroutine[Any, Any, _T]) -> _T:
    """Run a step of a sync agent to its end."""
    try:
        step.send(None)
    except StopIteration as done:
        return done.value
    step.close()
    raise RuntimeError("A step of a sync agent can't wait.")


async def _value(value: Any, is_async: bool, name: str) -> Any:
    """``value``, awaited when the agent is async."""
    if not inspect.isawaitable(value):
        return value
    if is_async:
        return await value
    if inspect.iscoroutine(value):
        value.close()
    raise TypeError(f"{name} is async; use the agent's async methods (ainvoke/astream).")


def message_text(message: Any) -> str:
    """The plain text of a message, whatever its content shape."""
    content = getattr(message, "content", message)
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
    return ""


def _with_text(original: Any, text: str) -> Any:
    """``original`` content with its text replaced by ``text``.

    Plain string content becomes ``text``. In a list of content blocks, the text blocks are replaced by one block
    holding ``text`` (where the first text block was), and every other block stays as it was, except reasoning: it can
    hold the text that was replaced.
    """
    if not isinstance(original, list):
        return text
    out: list[Any] = []
    placed = False
    for block in original:
        kind = "text" if isinstance(block, str) else block.get("type") if isinstance(block, Mapping) else None
        if kind in REASONING_BLOCKS:
            continue
        if kind != "text":
            out.append(block)
        elif not placed:
            out.append({"type": "text", "text": text})
            placed = True
    if not placed:
        first_call = next(
            (i for i, b in enumerate(out) if isinstance(b, Mapping) and b.get("type") in ("tool_use", "tool_call")), len(out)
        )
        out.insert(first_call, {"type": "text", "text": text})
    return out


def _with_reply(ai: AIMessage, text: str) -> AIMessage:
    """The model's message with its text replaced. Its reasoning goes too. Everything else stays: tool calls, other
    content blocks, ``response_metadata``, ``usage_metadata`` and the id."""
    # Providers that return reasoning, or the parsed answer, outside the content blocks.
    extra = {k: v for k, v in (ai.additional_kwargs or {}).items() if k not in ("reasoning_content", "reasoning", "parsed")}
    return ai.model_copy(update={"content": _with_text(ai.content, text), "additional_kwargs": extra})


def _input_schema(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "args_schema", None)
    if isinstance(schema, Mapping):
        return dict(schema)
    if schema is not None and hasattr(schema, "model_json_schema"):
        try:
            return schema.model_json_schema()
        except Exception:  # noqa: BLE001 - an unreadable schema is sent as empty
            return {}
    return {}


def tool_definitions_from(tools: Sequence[Any], *, server: str | Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Turn LangChain tools (``BaseTool`` objects or tool dicts) into firewall tool definitions.

    ``server`` is the MCP server they are on, or a dict with the server of each tool that is on one.
    """
    out: list[dict[str, Any]] = []
    for tool in tools or []:
        if isinstance(tool, Mapping):
            fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
            name = fn.get("name")
            if not name:
                continue
            d = {
                "name": str(name),
                "description": str(fn.get("description") or ""),
                "inputSchema": dict(fn.get("parameters") or fn.get("input_schema") or fn.get("inputSchema") or {}),
            }
        elif getattr(tool, "name", None):
            d = {"name": tool.name, "description": getattr(tool, "description", "") or "", "inputSchema": _input_schema(tool)}
        else:
            continue
        on = server.get(str(d["name"])) if isinstance(server, Mapping) else server
        if on:
            d["server"] = on
        out.append(d)
    return out


def _tool_name(tool: Any) -> str | None:
    if isinstance(tool, Mapping):
        fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
        return fn.get("name")
    return getattr(tool, "name", None)


class AutessaFirewallMiddleware(AgentMiddleware):
    """Checks every step of a LangChain agent with the Autessa firewall, and does what its answer says
    (:func:`autessa.firewall.decide`). Put it first in the list, so it sees what the others do.

    =====================  ==================  ====================================================
    Hook                   Phase               When the firewall stops it
    =====================  ==================  ====================================================
    ``before_model``       USER_INPUT          The run ends with the reply from the agent's config.
                                               The model is not called, and the message is replaced
                                               in the conversation, so the model never reads it.
    ``wrap_model_call``    TOOL_DEFINITIONS    Withheld tools are removed before the model sees
                                               them.
    ``wrap_model_call``    FINAL_RESPONSE      The reply is replaced with the config's reply, or
                                               with what is left when something is taken out.
    ``wrap_model_call``,   TOOL_CALL           The tool doesn't run. The model gets the firewall's
    ``wrap_tool_call``                         text as its result. Or the tool runs without what
                                               had to be taken out of its arguments.
    ``wrap_tool_call``     TOOL_RESULT         The model gets the firewall's text instead.
    =====================  ==================  ====================================================

    The model's reply and its tool calls are checked as the model call returns, before the message is added to the
    conversation. So what is stopped or taken out never shows in the agent's state, in ``invoke``'s result, in a
    checkpoint or in ``stream``. ``astream_events`` and callbacks see the model's raw output as it is made, before this
    check.

    Args:
        firewall_id: Which external agent this is: its firewall config in
            Autessa decides. Default: the client's own, else
            ``AUTESSA_FIREWALL_ID``. Without one nothing can be checked, so
            nothing goes ahead.
        firewall / async_firewall: Clients to use (made from ``api_key`` or
            ``AUTESSA_API_KEY`` when left out). Sync agents use ``firewall``;
            async agents use ``async_firewall``. Make one for the whole server
            and pass it to every middleware: it keeps the signed session ids
            and the results that wait.
        session_secret: Your session signing secret, so session ids are signed
            here. Default: ``AUTESSA_SESSION_SECRET``, else Autessa signs them.
        session_environment: ``PRODUCTION`` (default) or ``SANDBOX``. This,
            ``session_secret`` and ``timeout`` are for the clients this
            middleware makes.
        session_id: Your own conversation id, or a function of the runtime.
            Default: the run's ``configurable.thread_id``. With neither, see
            ``missing_session``. An id that can't stand for one conversation (a
            placeholder such as ``demo``, or under 8 bytes) raises.
        missing_session: What to do when there is no conversation id. ``refuse``
            (default) raises :class:`MissingSessionError` (a ``ValueError``) before any
            firewall call, so what is held for one person never counts for
            another by accident. ``per_call`` checks each call, or each
            conversation the messages identify (by the first message's id), on its
            own (a warning is logged once).
        subject_id: Your own id for the signed-in person, the same one for the
            whole conversation, or a function of the runtime. Take it from your
            server's sign-in, never from the browser or the model: Autessa
            can't check that it is the right person. Without it nobody can
            verify, and limits for each person can't count.
        call_id: On a phone call to an Autessa number: the one your agent got
            when the call started. Or a function of the runtime.
        voice: True when the person speaks their answers. A question is then
            worded for it.
        origin: Where the person is (``ip``, ``country``, ``userAgent``), or a
            function of the runtime.
        safe_reply: What the user sees when something is stopped and the
            firewall sends no reply of its own.
        inspect_tool_definitions: Check the list of tools. Default True.
        tool_server: The name of the MCP server the tools are on, or a dict with
            the server of each tool that is on one. Leave it out for tools of
            your own app.
        gated_tools: Names of tools that need a verified person. This and the
            next two can only add protection: the agent's config comes first.
        sensitive_tools: Names of tools that return sensitive records.
        tool_types: What kind of tool each one is, by name, for example
            ``{"send_invoice": "SEND_EMAIL"}``.
        checks: Turn single checks off, for example ``{"tool_results": False}``.
            Keys: ``user_input``, ``tool_calls``, ``tool_results``, ``final_response``.
            A setting that needs a step you don't send can't work.
        on_verdict: Called with a :class:`VerdictEvent` for every check (sync or async).
        ask: Asks the person to verify, while the run waits. Gets a
            ``VerifyQuestion``; show your own masked input and return what was
            typed (a text or a ``VerifyAnswer``), or None for never mind. After a
            wrong answer it is called again, until the server locks them out.
            Sync agents need a sync function. The answer goes to Autessa's
            verify endpoint only: never to the messages, the model, an event or
            a log. Without it the model is told that the person has to verify,
            and ``on_verification`` gets the open question.
        on_verification: Called with a :class:`VerificationEvent` when a step
            needed the person to verify (sync or async).
        fail_open: When a check can't be made because Autessa can't be reached,
            doesn't answer in time or fails (a 5xx): False (default) stops the step;
            True carries on without that check. It never counts for a refusal
            (the key, the account, the session id or the request), an answer
            that isn't a verdict, a step that was already held, or a result that
            waits. A tool call that can't be checked doesn't run, and the model
            is told; any other step that can't be checked fails the run.
        timeout: The most seconds one check may take, retries included. Default: 30. A check
            with an AI review can take about 20, so with less than 25 you can
            miss an answer.
        stream_tokens: ``stream_mode="messages"`` gives each reply whole, once it
            is checked. True lets it stream the model's raw tokens instead,
            **before any check**: never show those to the person.
    """

    def __init__(
        self,
        *,
        firewall_id: str | None = None,
        firewall: Firewall | None = None,
        async_firewall: AsyncFirewall | None = None,
        api_key: str | None = None,
        session_secret: str | None = None,
        session_environment: Literal["PRODUCTION", "SANDBOX"] | None = None,
        session_id: str | Callable[[Any], str | None] | None = None,
        missing_session: MissingSession = "refuse",
        subject_id: str | Callable[[Any], str | None] | None = None,
        call_id: str | Callable[[Any], str | None] | None = None,
        voice: bool = False,
        origin: Mapping[str, Any] | Callable[[Any], Mapping[str, Any] | None] | None = None,
        safe_reply: str = DEFAULT_SAFE_REPLY,
        inspect_tool_definitions: bool = True,
        tool_server: str | Mapping[str, str] | None = None,
        gated_tools: Collection[str] = (),
        sensitive_tools: Collection[str] = (),
        tool_types: Mapping[str, str] | None = None,
        checks: Mapping[str, bool] | None = None,
        on_verdict: Callable[[VerdictEvent], Any] | None = None,
        ask: AsyncAskToVerify | None = None,
        on_verification: Callable[[VerificationEvent], Any] | None = None,
        fail_open: bool = False,
        timeout: float | None = None,
        stream_tokens: bool = False,
    ) -> None:
        super().__init__()
        self._missing_session = check_missing_session(missing_session)
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be more than 0, or None.")
        self._api_key = api_key
        self._firewall = firewall
        self._async_firewall = async_firewall
        self._client_options: dict[str, Any] = {
            "firewall_id": firewall_id, "session_secret": session_secret, "session_environment": session_environment,
            "timeout": timeout,
        }
        self.firewall_id = firewall_id
        given = firewall or async_firewall
        say_if_no_firewall_id(firewall_id or (given.firewall_id if given else os.environ.get("AUTESSA_FIREWALL_ID")))
        self._session_id = session_id
        #: First message id -> random session id, for runs without a thread id.
        self._conversations: dict[str, str] = {}
        self._subject_id = subject_id
        self._call_id = call_id
        self._origin = origin
        self.voice = voice
        self.safe_reply = safe_reply or DEFAULT_SAFE_REPLY
        self.inspect_tool_definitions = inspect_tool_definitions
        self.tool_server = tool_server
        self.gated_tools = frozenset(gated_tools)
        self.sensitive_tools = frozenset(sensitive_tools)
        self.tool_types = dict(tool_types or {})
        self.checks = {"user_input": True, "tool_calls": True, "tool_results": True, "final_response": True}
        self.checks.update(checks or {})
        self.on_verdict = on_verdict
        self.ask = ask
        self.on_verification = on_verification
        self.fail_open = fail_open
        self.stream_tokens = stream_tokens
        #: Session id -> the tools the model wasn't given the last time it got its tools. A call to one never runs.
        self._withheld: dict[str, set[str]] = {}
        #: Call -> the check made when the model asked for it, so running it doesn't check it again.
        self._early: dict[tuple[str, str], _EarlyCheck] = {}
        #: Call -> the arguments it ran with, when they were changed after it was already in the conversation.
        self._changed_late: dict[tuple[str, str], dict[str, Any]] = {}

    # -- plumbing ----------------------------------------------------------------

    @property
    def firewall(self) -> Firewall:
        if self._firewall is None:
            self._firewall = Firewall(self._api_key, **self._client_options)
        return self._firewall

    @property
    def async_firewall(self) -> AsyncFirewall:
        if self._async_firewall is None:
            self._async_firewall = AsyncFirewall(self._api_key, **self._client_options)
        return self._async_firewall

    def _client(self, is_async: bool) -> Any:
        return self.async_firewall if is_async else self.firewall

    def _agent(self, is_async: bool) -> str | None:
        """The external agent this middleware checks for."""
        if self.firewall_id is not None:
            return self.firewall_id
        named: str | None = self._client(is_async).firewall_id
        return named

    def _session(self, runtime: Any = None, state: Any = None) -> _Session:
        """The explicit ``session_id``, else the run's thread id; else per ``missing_session``.

        The first message's id is never a conversation id under ``refuse``: a stateless server re-sending history
        gets fresh ids, and a client-supplied history would let the user pick the id. With ``per_call`` it only
        lets the hooks of one run share an id.
        """

        def of(value: Any) -> Any:
            return value(runtime) if callable(value) else value

        about: CheckOptions = {}
        if self.firewall_id is not None:
            about["firewall_id"] = self.firewall_id
        if subject_id := of(self._subject_id):
            about["subject_id"] = subject_id
        if call_id := of(self._call_id):
            about["call_id"] = call_id
        if self.voice:
            about["voice"] = True
        if origin := of(self._origin):
            about["origin"] = origin
        found = of(self._session_id) or thread_id_of()
        if found:
            return _Session(found, about)
        pass_what = 'Pass session_id=... to AutessaFirewallMiddleware, or invoke with config={"configurable": {"thread_id": chat_id}}.'
        messages = _messages_of(state)
        first = getattr(messages[0], "id", None) if messages else None
        key = str(first) if first else None
        known = self._conversations.get(key) if key else None
        found = missing_session_id(self._missing_session, pass_what, known=known)
        if key and known is None:
            _remember(self._conversations, key, found)
        return _Session(found, about)

    async def _report(self, event: VerdictEvent, is_async: bool) -> None:
        if self.on_verdict is not None:
            await _value(self.on_verdict(event), is_async, "on_verdict")

    async def _report_verification(self, event: VerificationEvent, is_async: bool) -> None:
        if self.on_verification is not None and (event.verification or event.cant_verify or event.challenge):
            await _value(self.on_verification(event), is_async, "on_verification")

    async def _stopped(self, session: _Session, phase: Literal["USER_INPUT", "FINAL_RESPONSE"], text: str, is_async: bool) -> Decision | None:
        """Checks the user's message or the reply. None: it goes on as it is."""
        try:
            verdict: InspectResult = await _value(
                self._client(is_async).inspect(session.id, phase, text=text, **session.about), is_async, "inspect"
            )
        except AutessaError as err:
            if self.fail_open and fail_mode_applies(err):
                return None
            raise
        await self._report(VerdictEvent(phase, session.id, verdict), is_async)
        # With this middleware's ``safe_reply`` when the server sends none.
        decision = decide(verdict.model_copy(update={"safe_reply": verdict.reply_or(self.safe_reply)}), phase=phase)
        return None if decision.proceed else decision

    # -- before_model: USER_INPUT -------------------------------------------------

    @staticmethod
    def _human_with_text(original: Any, text: str) -> HumanMessage:
        """The user's message with only ``text`` left, under the same id, so the messages reducer swaps it in place."""
        return HumanMessage(
            content=text,
            id=original.id,
            name=getattr(original, "name", None),
            additional_kwargs=dict(getattr(original, "additional_kwargs", None) or {}),
            response_metadata=dict(getattr(original, "response_metadata", None) or {}),
        )

    async def _check_input(self, state: AgentState, runtime: Runtime, is_async: bool) -> dict[str, Any] | None:
        messages = _messages_of(state)
        # Every user message the model hasn't answered yet: several sent at once, or one left by a run that failed.
        waiting: list[Any] = []
        for message in reversed(messages if self.checks["user_input"] else []):
            if getattr(message, "type", None) != "human":
                break
            if message_text(message).strip():
                waiting.insert(0, message)
        if not waiting and not self._changed_late:
            return None
        session = self._session(runtime, state)
        changed: list[Any] = self._clean_calls(messages, session)
        reply: str | None = None
        for message in waiting:
            stopped = await self._stopped(session, "USER_INPUT", message_text(message), is_async)
            if stopped is None:
                continue
            reply = reply or stopped.reply or self.safe_reply
            # Replaced in the conversation (same id), so the model never reads it later.
            if message.id:
                changed.append(self._human_with_text(message, stopped.tombstone or _REMOVED))
        if reply is not None:
            return {"messages": [*changed, AIMessage(reply)], "jump_to": "end"}
        return {"messages": changed} if changed else None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return _now(self._check_input(state, runtime, False))

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return await self._check_input(state, runtime, True)

    # For a run that ends with its tools, without another model call.
    def after_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        if not self._changed_late:
            return None
        cleaned = self._clean_calls(_messages_of(state), self._session(runtime, state))
        return {"messages": cleaned} if cleaned else None

    async def aafter_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return self.after_agent(state, runtime)

    # -- wrap_model_call: TOOL_DEFINITIONS, FINAL_RESPONSE and the calls the model makes --------------
    # What the model says is checked before its message is added to the conversation. So a reply the firewall stops, and
    # arguments it takes something out of, never show in the agent's state, a checkpoint or a stream of it.

    async def _offered(self, request: ModelRequest, session: _Session, is_async: bool) -> ModelRequest:
        """The request without the tools the firewall withholds. A list that can't be checked raises."""
        if not self.inspect_tool_definitions or not request.tools:
            return request
        defs = tool_definitions_from(request.tools, server=self.tool_server)
        if not defs:
            return request
        client = self._client(is_async)
        events: list[VerdictEvent] = []

        def seen(verdict: InspectResult, _phase: str) -> None:
            blocked = sorted(withheld_tool_names(verdict, defs))
            events.append(VerdictEvent("TOOL_DEFINITIONS", session.id, verdict, blocked_tools=blocked))

        try:
            offered = await _value(
                client.tools_to_offer(session.id, defs, on_verdict=seen, **session.about), is_async, "tools"
            )
        except AutessaError as err:
            if self.fail_open and fail_mode_applies(err):
                return request
            raise
        finally:
            for event in events:
                await self._report(event, is_async)
        withheld = {d["name"] for d in defs} - {d["name"] for d in offered}
        self._withheld.pop(session.id, None)
        if not withheld:
            return request
        _remember(self._withheld, session.id, withheld)
        return request.override(tools=[t for t in request.tools if _tool_name(t) not in withheld])

    async def _check_call_early(self, session: _Session, call: Mapping[str, Any], is_async: bool) -> _EarlyCheck:
        args = call.get("args") or {}
        try:
            verdict: InspectResult = await _value(
                self._client(is_async).check_tool_call(session.id, call["name"], args, **session.about, **self._about_tool(call["name"])),
                is_async,
                "inspect",
            )
        except Exception as err:  # noqa: BLE001 - raised again when the call is about to run
            return _EarlyCheck(args, error=err)
        await self._report(VerdictEvent("TOOL_CALL", session.id, verdict, call["name"], call.get("id")), is_async)
        changed = decide(verdict, phase="TOOL_CALL", can_change_args=True, can_verify=True).args
        return _EarlyCheck(args if changed is None else changed, verdict=verdict, changed=changed is not None)

    async def _calls_checked(self, ai: AIMessage, session: _Session, own: Collection[str], skip: Collection[str], is_async: bool) -> AIMessage:
        """Checks the calls the model just made. ``own``: tools that Autessa checks where they run."""
        withheld = self._withheld.get(session.id, ())
        calls = [
            c for c in ai.tool_calls
            if c["id"] and c["id"] not in skip and c["name"] not in withheld and c["name"] not in own
        ]
        if not self.checks["tool_calls"] or not calls:
            return ai
        if is_async:
            found = await asyncio.gather(*[self._check_call_early(session, c, True) for c in calls])
        elif len(calls) == 1:
            found = [await self._check_call_early(session, calls[0], False)]
        else:  # side by side, as the tools run
            with ContextThreadPoolExecutor(max_workers=min(len(calls), 8)) as pool:
                found = list(pool.map(lambda c: _now(self._check_call_early(session, c, False)), calls))
        changed: dict[str | None, dict[str, Any]] = {}
        for call, check in zip(calls, found):
            _remember(self._early, (session.id, call["id"] or ""), check)
            if check.changed:
                changed[call["id"]] = check.args
        return with_changed_calls(ai, changed) if changed else ai

    async def _screened(self, response: Any, request: ModelRequest, session: _Session, is_async: bool) -> ModelResponse:
        """The model's response as it may enter the conversation."""
        response = ModelResponse(result=[response]) if isinstance(response, AIMessage) else response
        at = next((i for i in reversed(range(len(response.result))) if isinstance(response.result[i], AIMessage)), None)
        if at is None:
            return response
        ai: AIMessage = response.result[at]
        # Structured output through a tool call comes with its result already. That call is no tool's.
        answered = {m.tool_call_id for m in response.result if isinstance(m, ToolMessage)}
        agent = self._agent(is_async)
        own = {str(_tool_name(t)) for t in request.tools or [] if runs_for(t, agent)}
        checked = await self._calls_checked(ai, session, own, answered, is_async)
        structured, text = response.structured_response, message_text(ai)
        if self.checks["final_response"] and text.strip():
            stopped = await self._stopped(session, "FINAL_RESPONSE", text, is_async)
            if stopped is not None:
                checked = _with_reply(checked, stopped.reply or self.safe_reply)
                structured = None  # it was read from the text that doesn't go out
        if checked is ai:
            return response
        result = [*response.result[:at], checked, *response.result[at + 1 :]]
        return replace(response, result=result, structured_response=structured)

    def _asked(self, request: ModelRequest) -> ModelRequest:
        """The request for a model whose tokens aren't streamed before they are checked."""
        return request if self.stream_tokens else request.override(model=_quiet(request.model))

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        session = self._session(request.runtime, request.state)
        response = handler(self._asked(_now(self._offered(request, session, False))))
        return _now(self._screened(response, request, session, False))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        session = self._session(request.runtime, request.state)
        response = await handler(self._asked(await self._offered(request, session, True)))
        return await self._screened(response, request, session, True)

    # -- wrap_tool_call: TOOL_CALL and TOOL_RESULT ----------------------------------
    # A stopped call stays in the model's message and gets the firewall's text as its result, so the two stay paired.

    def _about_tool(self, name: str) -> CheckOptions:
        """What a TOOL_CALL or TOOL_RESULT check says about the tool."""
        about: CheckOptions = {}
        server = self.tool_server.get(name) if isinstance(self.tool_server, Mapping) else self.tool_server
        if server:
            about["tool_server"] = server
        if name in self.gated_tools:
            about["tool_gated"] = True
        if name in self.sensitive_tools:
            about["tool_disclosure"] = {"sensitive": True}
        if name in self.tool_types:
            about["tool_type"] = self.tool_types[name]
        return about

    async def _checked_call(
        self, session: _Session, call: Mapping[str, Any], early: _EarlyCheck, seen: list[tuple[InspectResult, str]], is_async: bool
    ) -> VerifiedCheck:
        """Goes on from the check made when the model asked for the call: asks the person to verify if it has to."""
        client, name = self._client(is_async), call["name"]
        if early.error is not None:
            # Only an error of the client's own says that Autessa couldn't be reached.
            if self.fail_open and isinstance(early.error, AutessaError) and fail_mode_applies(early.error):
                _log.warning("Autessa firewall: %s runs without a check of its call (%s).", name, _kind_of(early.error))
                return _PASSES
            raise early.error
        known = [early.verdict]

        def noted(verdict: InspectResult) -> InspectResult:
            seen.append((verdict, "TOOL_CALL"))
            return verdict

        def again() -> Any:
            return client.check_tool_call(session.id, name, call.get("args") or {}, **session.about, **self._about_tool(name))

        def check() -> InspectResult:
            first = known.pop() if known else None
            return noted(again() if first is None else first)

        async def check_async() -> InspectResult:
            first = known.pop() if known else None
            return noted(await again() if first is None else first)

        checked: VerifiedCheck = await _value(
            client.check_with_verification(
                check_async if is_async else check,
                self.ask,
                can_change_args=True,
                conversation_id=session.id,
                subject_id=session.about.get("subject_id"),
                tool_name=name,
                voice=self.voice,
            ),
            is_async,
            "check_with_verification",
        )
        return checked

    async def _run_call(self, request: Any, handler: Callable[[Any], Any], is_async: bool) -> Any:
        call = request.tool_call
        name, call_id = call["name"], call.get("id") or ""
        session = self._session(getattr(request, "runtime", None), getattr(request, "state", None))
        if self.ask is not None and not is_async and inspect.iscoroutinefunction(self.ask):
            raise TypeError("ask is async; use the agent's async methods (ainvoke/astream).")

        def say(content: Any) -> ToolMessage:
            return ToolMessage(content=content, tool_call_id=call_id, name=name, status="error")

        if name in self._withheld.get(session.id, ()):
            verdict = TOOL_WITHHELD_VERDICT.model_copy(deep=True)
            await self._report(VerdictEvent("TOOL_CALL", session.id, verdict, name, call_id), is_async)
            return say(decide(verdict, phase="TOOL_CALL").tool_result)
        if runs_for(getattr(request, "tool", None), self._agent(is_async)):
            return await self._run_autessa_tool(request, handler, session, is_async)

        seen: list[tuple[InspectResult, str]] = []
        early = self._early.pop((session.id, call_id), None)
        if early is not None and not early.is_for(call.get("args") or {}):
            early = None

        def with_args(args: dict[str, Any]) -> Any:
            return request.override(tool_call={**call, "args": args})

        def output(step: Any, args: dict[str, Any]) -> _Output:
            if not self.checks["tool_results"]:
                raise _NothingToCheck(step, args)
            return _output(step, call_id, args)

        def run(args: dict[str, Any]) -> _Output:
            return output(handler(with_args(args)), args)

        async def run_async(args: dict[str, Any]) -> _Output:
            return output(await handler(with_args(args)), args)

        checked = None if self.checks["tool_calls"] else _PASSES
        done: ToolRun | None = None
        if checked is None and early is not None:
            try:
                checked = await self._checked_call(session, call, early, seen, is_async)
            except Exception as err:  # noqa: BLE001 - whatever went wrong, the tool wasn't cleared to run
                done = ToolRun(ok=False, args=call.get("args") or {}, ran=False, text=UNCHECKED_CALL, error=err)
        unchecked: _NothingToCheck | None = None
        if done is None:
            try:
                done = await _value(
                    self._client(is_async).run_tool(
                        session.id,
                        name,
                        call.get("args") or {},
                        run_async if is_async else run,
                        ask=self.ask,
                        fail_open=self.fail_open,
                        on_verdict=lambda verdict, phase: seen.append((verdict, phase)),
                        checked=checked,
                        **session.about,
                        **self._about_tool(name),
                    ),
                    is_async,
                    "run_tool",
                )
            except _NothingToCheck as nothing:
                unchecked = nothing
                verification = checked.verification if checked is not None else None
                done = ToolRun(ok=True, args=nothing.ran_with, ran=True, verification=verification)
        paused = _interrupt_in(done.error)
        for verdict, phase in seen:
            if early is None or verdict is not early.verdict:
                await self._report(VerdictEvent(phase, session.id, verdict, name, call_id), is_async)
        if paused is not None:
            raise paused  # LangGraph saves the run here, and starts this step again when it is resumed
        if done.error is not None:
            step = "result" if done.ran else "call"
            _log.warning("Autessa firewall: the %s of %s couldn't be checked (%s).", step, name, _kind_of(done.error))
        await self._report_run(session, call, done, seen, is_async)
        if not done.ok:
            return self._with_clean_history(say(done.text), session, call, done.args, request)
        given = unchecked.output if unchecked is not None else done.result.for_call(call_id)
        return self._with_clean_history(given, session, call, done.args, request)

    async def _report_run(self, session: _Session, call: Mapping[str, Any], done: ToolRun, seen: list[tuple[InspectResult, str]], is_async: bool) -> None:
        verdict, phase = seen[-1] if seen else (None, "TOOL_CALL")
        challenge: FirewallChallenge | None = None
        if verdict is not None and done.verification is None and not done.ok and done.error is None:
            hold = decide(verdict, phase=phase, can_verify=True, can_change_args=True).hold
            if hold is not None and hold.kind == "VERIFY":
                known = verdict.challenge or FirewallChallenge.model_validate({})
                challenge = known.model_copy(update={"challenge_id": hold.id})
        event = VerificationEvent(phase, session.id, call["name"], call.get("id"), done.verification, done.cant_verify, challenge)
        await self._report_verification(event, is_async)

    async def _run_autessa_tool(self, request: Any, handler: Callable[[Any], Any], session: _Session, is_async: bool) -> Any:
        """One of Autessa's own tools: Autessa checks the call and its result where the tool runs."""
        started = StartedRun(
            session.id, session.about.get("subject_id"), session.about.get("firewall_id"), self.voice, self.ask
        )
        token = STARTED.set(started)
        try:
            result = await _value(handler(request), is_async, "the tool")
        finally:
            STARTED.reset(token)
        done = started.run
        if done is None:
            return result
        event = VerificationEvent(
            "TOOL_RESULT" if done.ran and not done.ok else "TOOL_CALL", session.id, request.tool_call["name"],
            request.tool_call.get("id"), done.verification, done.cant_verify, started.challenge,
        )
        await self._report_verification(event, is_async)
        if not done.ok and isinstance(result, ToolMessage):
            result = result.model_copy(update={"status": "error"})
        return self._with_clean_history(result, session, request.tool_call, done.args, request)

    def _with_clean_history(self, result: Any, session: _Session, call: Mapping[str, Any], args: dict[str, Any], request: Any) -> Any:
        """``result`` as the tool step's output, with the call in the conversation changed to what it ran with."""
        if not call.get("id") or same_json(args, call.get("args") or {}):
            return result
        _remember(self._changed_late, (session.id, call["id"]), args)
        cleaned = self._clean_calls(_messages_of(getattr(request, "state", None)), session)
        if not cleaned:
            return result
        if isinstance(result, ToolMessage):
            return Command(update={"messages": [*cleaned, result]})
        if isinstance(result, Command) and result.graph is None and isinstance(result.update, Mapping):
            messages = _as_list(result.update.get("messages"))
            return replace(result, update={**result.update, "messages": [*cleaned, *messages]})
        return result  # cleaned before the next model call

    def _clean_calls(self, messages: Sequence[Any], session: _Session) -> list[Any]:
        """The model's messages that still have the original of a call that was changed later, with it replaced, under
        their ids."""
        out: list[Any] = []
        for message in messages if self._changed_late else ():
            if not isinstance(message, AIMessage) or not message.id:
                continue
            changed: dict[str | None, dict[str, Any]] = {}
            for call in message.tool_calls:
                args = self._changed_late.get((session.id, call["id"] or ""))
                if args is not None and not same_json(args, call["args"]):
                    changed[call["id"]] = args
            if changed:
                out.append(with_changed_calls(message, changed))
        return out

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return _now(self._run_call(request, handler, False))

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        return await self._run_call(request, handler, True)

# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The Autessa AI Application Firewall as LangChain v1 agent middleware."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple, TypeVar
from weakref import WeakValueDictionary

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from autessa.core import AutessaError, AutessaTimeoutError
from autessa.firewall import (
    DEFAULT_SAFE_REPLY,
    AsyncFirewall,
    Decision,
    Firewall,
    InspectResult,
    decide,
    fail_mode_applies,
    withheld_tool_names,
)

from .session import MissingSession, check_missing_session, missing_session_id

__all__ = [
    "AutessaFirewallMiddleware",
    "ChallengeEvent",
    "VerdictEvent",
    "DEFAULT_SAFE_REPLY",
    "TOOL_WITHHELD_VERDICT",
    "redacted_text_of",
    "tool_definitions_from",
]

_log = logging.getLogger("langchain_autessa")
_T = TypeVar("_T")


def redacted_text_of(verdict: InspectResult | None) -> str | None:
    """The firewall's masked text (``redacted_text``), to use in place of the original.

    None when there is none, and in monitor mode (``enforced`` False), where nothing is changed.
    """
    if verdict is None or verdict.enforced is False:
        return None
    text = verdict.redacted_text
    return text if isinstance(text, str) and text.strip() else None


#: The verdict reported (through ``on_verdict``) for a call to a tool that was withheld at TOOL_DEFINITIONS earlier
#: in the same session. Made here, without asking the server: the same reason the server gives for such a call.
TOOL_WITHHELD_VERDICT = InspectResult.model_validate({"action": "BLOCK", "enforced": True, "reasons": ["TOOL_WITHHELD"]})

#: How many sessions' withheld tools are remembered (oldest forgotten first).
_MAX_SESSIONS = 1000


@dataclass
class VerdictEvent:
    """One firewall verdict, passed to ``on_verdict``."""

    phase: str
    session_id: str
    verdict: InspectResult
    tool_name: str | None = None
    #: Tools withheld from the model (TOOL_DEFINITIONS).
    blocked_tools: list[str] = field(default_factory=list)


@dataclass
class ChallengeEvent:
    """What ``on_challenge`` is given when the firewall asks the person to verify. It never holds an answer."""

    #: What is waiting: ``USER_INPUT`` (the user's message) or ``TOOL_CALL`` (a tool call the model asked for).
    phase: str
    session_id: str
    #: The challenge to answer.
    challenge_id: str
    #: The verdict that asked for the challenge.
    verdict: InspectResult
    #: What to show the person, for example "Please enter the word of the day."
    prompt: str | None = None
    #: The ways the person can answer (``WORD_OF_DAY``, ``PASSPHRASE``, ``TOTP``).
    methods: list[str] = field(default_factory=list)
    #: The tool that is waiting (TOOL_CALL).
    tool_name: str | None = None


class _Session(NamedTuple):
    """One conversation. ``own`` is False when each call is its own conversation, so nothing can be picked up later."""

    id: str
    own: bool


class _Checked(NamedTuple):
    """What to do with a step: ``stopped`` says what to do instead, ``masked`` is the text to use when it goes on."""

    stopped: Decision | None = None
    masked: str | None = None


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


_REASONING_BLOCKS = ("reasoning", "thinking", "redacted_thinking")


def _with_text(original: Any, text: str, drop_reasoning: bool = False) -> Any:
    """``original`` content with its text replaced by ``text``.

    Plain string content becomes ``text``. In a list of content blocks, the text blocks are replaced by one block
    holding ``text`` (where the first text block was), and every other block stays as it was. With ``drop_reasoning``
    reasoning blocks go too: they can hold the text that was replaced.
    """
    if not isinstance(original, list):
        return text
    out: list[Any] = []
    placed = False
    for block in original:
        kind = "text" if isinstance(block, str) else block.get("type") if isinstance(block, Mapping) else None
        if drop_reasoning and kind in _REASONING_BLOCKS:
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
    # Providers that return reasoning outside the content blocks.
    extra = {k: v for k, v in (ai.additional_kwargs or {}).items() if k not in ("reasoning_content", "reasoning")}
    return ai.model_copy(update={"content": _with_text(ai.content, text, drop_reasoning=True), "additional_kwargs": extra})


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


def tool_definitions_from(tools: Sequence[Any], *, server: str | None = "langchain") -> list[dict[str, Any]]:
    """Turn LangChain tools (``BaseTool`` objects or tool dicts) into firewall tool definitions."""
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
        if server:
            d["server"] = server
        out.append(d)
    return out


def _tool_name(tool: Any) -> str | None:
    if isinstance(tool, Mapping):
        fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
        return fn.get("name")
    return getattr(tool, "name", None)


def _thread_id() -> str | None:
    try:
        from langgraph.config import get_config

        value = (get_config().get("configurable") or {}).get("thread_id")
    except Exception:  # noqa: BLE001 - outside a run there is no config
        return None
    return str(value) if value else None


class AutessaFirewallMiddleware(AgentMiddleware):
    """Checks every step of a LangChain agent with the Autessa firewall, and does what its answer says
    (:func:`autessa.firewall.decide`).

    =====================  ==================  ====================================================
    Hook                   Phase               When the firewall stops it
    =====================  ==================  ====================================================
    ``before_model``       USER_INPUT          The run ends with the firewall's reply. The model is
                                               not called, and the message is replaced in the
                                               conversation, so the model never reads it later.
    ``wrap_model_call``    TOOL_DEFINITIONS    Withheld tools are removed before the model sees
                                               them. Checked once per distinct tool set.
    ``wrap_model_call``    FINAL_RESPONSE      The reply is replaced with the firewall's reply.
    ``wrap_tool_call``     TOOL_CALL           The tool doesn't run. The model gets the firewall's
                                               text as its result.
    ``wrap_tool_call``     TOOL_RESULT         The model gets the firewall's text instead.
    =====================  ==================  ====================================================

    The model's reply is checked as the model call returns, before the message is added to the conversation. So a
    stopped or masked reply never shows in the agent's state, in ``invoke``'s result, or in ``stream_mode="updates"``
    or ``"values"``. Token streaming (``stream_mode="messages"``), ``astream_events`` and callbacks see the model's raw
    output as it is made, before this check.

    Two answers can wait for a person. When the firewall asks the person to verify, see ``on_challenge``. When a tool
    call needs an admin's approval, the model is told it is waiting, and the same call made again in the same
    conversation runs once it is approved.

    When a check returns ``redacted_text`` (personal data masked), the masked text is used in place of the original:
    the user's message as the model sees it, a tool's result, or the reply. In monitor mode nothing is stopped or
    changed.

    Args:
        firewall / async_firewall: Clients to use (made from ``api_key`` or
            ``AUTESSA_API_KEY`` when left out). Sync agents use ``firewall``;
            async agents use ``async_firewall``.
        session_secret: Your session signing secret, so session ids are signed
            here. Default: ``AUTESSA_SESSION_SECRET``, else Autessa signs them.
        session_environment: ``PRODUCTION`` (default) or ``SANDBOX``. This and
            ``session_secret`` are for the clients this middleware makes.
        session_id: Your own conversation id, or a function of the runtime.
            Default: the run's ``configurable.thread_id``. With neither, see
            ``missing_session``. An id that can't stand for one conversation (a
            placeholder such as ``demo``, or under 8 bytes) raises.
        missing_session: What to do when there is no conversation id. ``refuse``
            (default) raises :class:`MissingSessionError` (a ``ValueError``) before any
            firewall call, so holds, tries and approvals are never shared between
            conversations by accident. ``per_call`` checks each call, or each
            conversation the messages identify (by the first message's id), on its
            own (a warning is logged once). A tool call then can't wait for an
            approval.
        policy_name: The firewall policy to use. Default: your company's.
        subject_id: Your own id for the signed-in person, sent with every check.
            Verification and approvals need it.
        profile: ``fast``, ``balanced`` or ``thorough``.
        safe_reply: What the user sees when something is stopped and the
            firewall sends no reply of its own.
        inspect_tool_definitions: Check tool definitions. Default True.
        tool_server: Name sent as the tools' source, with their definitions,
            calls and results. Default ``langchain``; ``""`` sends none.
        gated_tools: Names of tools that need a verified person. This and the
            next two can only add protection: when your policy has a setting for
            the tool, the policy's is used.
        sensitive_tools: Names of tools that return sensitive records.
        tool_types: What kind of tool each one is, by name, for example
            ``{"send_invoice": "SEND_EMAIL"}``.
        checks: Turn single checks off, for example ``{"tool_results": False}``.
            Keys: ``user_input``, ``tool_calls``, ``tool_results``, ``final_response``.
        on_verdict: Called with a :class:`VerdictEvent` for every check (sync or async).
        fail_open: When a check can't be made because Autessa can't be reached,
            times out, is overloaded or fails: False (default) raises the error
            and the run fails; True carries on without that check. Any other
            error is always raised: a problem with the key or the request, an
            account out of credit, a refused session id, or an answer that can't
            be read as a verdict.
        timeout: Seconds to wait for each check. Default: the client's own
            timeout (30 seconds per request). It applies to the clients this
            middleware makes; async checks are also cut off after ``timeout``
            whatever client you pass. A check that runs out of time follows
            ``fail_open``.
        on_challenge: Lets the person verify when the firewall asks for it on
            their message or on a tool call. Called with a
            :class:`ChallengeEvent`; show your own masked input and return what
            was typed (or None to cancel). Sync agents need a sync function. The
            answer goes to Autessa's verify endpoint only: never to the
            messages, the model, ``on_verdict`` or a log. When it passes, the
            same step is checked again and the new answer decides. Without this
            hook, when the person doesn't pass, or when the second check can't
            be made (even with ``fail_open``), the step is stopped. Called for
            one step of a conversation at a time.
    """

    def __init__(
        self,
        *,
        firewall: Firewall | None = None,
        async_firewall: AsyncFirewall | None = None,
        api_key: str | None = None,
        session_secret: str | None = None,
        session_environment: Literal["PRODUCTION", "SANDBOX"] | None = None,
        session_id: str | Callable[[Any], str | None] | None = None,
        policy_name: str | None = None,
        subject_id: str | None = None,
        profile: Literal["fast", "balanced", "thorough"] | None = None,
        safe_reply: str = DEFAULT_SAFE_REPLY,
        inspect_tool_definitions: bool = True,
        tool_server: str = "langchain",
        gated_tools: Collection[str] = (),
        sensitive_tools: Collection[str] = (),
        tool_types: Mapping[str, str] | None = None,
        checks: Mapping[str, bool] | None = None,
        on_verdict: Callable[[VerdictEvent], Any] | None = None,
        fail_open: bool = False,
        timeout: float | None = None,
        on_challenge: Callable[[ChallengeEvent], str | None | Awaitable[str | None]] | None = None,
        missing_session: MissingSession = "refuse",
    ) -> None:
        super().__init__()
        self._missing_session = check_missing_session(missing_session)
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be more than 0, or None.")
        self._api_key = api_key
        self._firewall = firewall
        self._async_firewall = async_firewall
        self._client_options: dict[str, Any] = {"session_secret": session_secret, "session_environment": session_environment}
        if timeout is not None:
            self._client_options["timeout"] = timeout
        self._session_id = session_id
        #: First message id -> random session id, for runs without a thread id.
        self._conversations: dict[str, str] = {}
        self._base: dict[str, Any] = {"policy_name": policy_name, "subject_id": subject_id, "profile": profile}
        self.safe_reply = safe_reply or DEFAULT_SAFE_REPLY
        self.inspect_tool_definitions = inspect_tool_definitions
        self.tool_server = tool_server
        self.gated_tools = frozenset(gated_tools)
        self.sensitive_tools = frozenset(sensitive_tools)
        self.tool_types = dict(tool_types or {})
        self.checks = {"user_input": True, "tool_calls": True, "tool_results": True, "final_response": True}
        self.checks.update(checks or {})
        self.on_verdict = on_verdict
        self.fail_open = fail_open
        self.timeout = timeout
        self.on_challenge = on_challenge
        self._definition_cache: dict[str, set[str]] = {}
        #: Session id -> tools withheld from the model at TOOL_DEFINITIONS in that session (lower case, as the
        #: server compares them). A call to one is refused.
        self._withheld_by_session: dict[str, set[str]] = {}
        #: A lock per conversation, held while the person is asked. It goes when nobody holds it.
        self._asking: WeakValueDictionary[tuple[str, bool], Any] = WeakValueDictionary()
        self._asking_guard = threading.Lock()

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

    def _session(self, runtime: Any = None, state: Any = None) -> _Session:
        """The explicit ``session_id``, else the run's thread id; else per ``missing_session``.

        The first message's id is never a conversation id under ``refuse``: a stateless server re-sending history
        gets fresh ids, and a client-supplied history would let the user pick the id. With ``per_call`` it only
        lets the hooks of one run share an id.
        """
        explicit = self._session_id(runtime) if callable(self._session_id) else self._session_id
        found = explicit or _thread_id()
        if found:
            return _Session(found, own=True)
        pass_what = 'Pass session_id=... to AutessaFirewallMiddleware, or invoke with config={"configurable": {"thread_id": chat_id}}.'
        messages = (state.get("messages") if isinstance(state, Mapping) else getattr(state, "messages", None)) or []
        first = getattr(messages[0], "id", None) if messages else None
        key = str(first) if first else None
        known = self._conversations.get(key) if key else None
        found = missing_session_id(self._missing_session, pass_what, known=known)
        if key and known is None:
            self._conversations[key] = found
            while len(self._conversations) > _MAX_SESSIONS:
                del self._conversations[next(iter(self._conversations))]
        return _Session(found, own=False)

    async def _call(self, name: str, is_async: bool, *args: Any, **kwargs: Any) -> Any:
        """Calls a method of the firewall client. The async client is cut off after ``timeout``."""
        if not is_async:
            return getattr(self.firewall, name)(*args, **kwargs)
        try:
            return await asyncio.wait_for(getattr(self.async_firewall, name)(*args, **kwargs), timeout=self.timeout)
        except asyncio.TimeoutError as err:
            raise AutessaTimeoutError(
                f"The Autessa firewall took longer than {self.timeout or 0:g} seconds to answer.", code="TIMEOUT"
            ) from err

    async def _report(self, event: VerdictEvent, is_async: bool) -> None:
        if self.on_verdict is not None:
            await _value(self.on_verdict(event), is_async, "on_verdict")

    async def _inspect(self, session_id: str, phase: str, is_async: bool, **fields: Any) -> InspectResult | None:
        """One check. None when it couldn't be made and ``fail_open`` lets the step go on without it."""
        sent = {**{k: v for k, v in self._base.items() if v is not None}, **fields}
        try:
            verdict = await self._call("inspect", is_async, session_id, phase, **sent)
        except AutessaError as err:
            if self.fail_open and fail_mode_applies(err):
                return None
            raise
        blocked = sorted(withheld_tool_names(verdict, fields.get("tools") or [])) if phase == "TOOL_DEFINITIONS" else []
        await self._report(VerdictEvent(phase, session_id, verdict, fields.get("tool_name"), blocked), is_async)
        return verdict

    def _decide(self, verdict: InspectResult, phase: str, *, can_verify: bool = False, can_approve: bool = False) -> Decision:
        """``decide()``, with this middleware's ``safe_reply`` when the server sends none."""
        verdict = verdict.model_copy(update={"safe_reply": verdict.reply_or(self.safe_reply)})
        return decide(verdict, phase=phase, can_verify=can_verify, can_approve=can_approve)

    async def _check(self, session: _Session, phase: str, is_async: bool, **fields: Any) -> _Checked:
        """Checks one step and says what to do with it.

        When the firewall asks the person to verify and ``on_challenge`` gets an answer that passes, the same step is
        checked again, once, and only the new answer counts. When that check can't be made, the step is stopped, even
        with ``fail_open``: a pass alone never lets it run.
        """
        # An approved call is found again only in the same conversation.
        can_approve = phase == "TOOL_CALL" and session.own
        verdict = await self._inspect(session.id, phase, is_async, **fields)
        if verdict is None:
            return _Checked()
        decision = self._decide(verdict, phase, can_verify=self.on_challenge is not None, can_approve=can_approve)
        if decision.hold is not None and decision.hold.kind == "VERIFY":
            if await self._verifies(decision.hold.id, session.id, phase, verdict, fields.get("tool_name"), is_async):
                verdict = await self._inspect(session.id, phase, is_async, **fields) or verdict
            decision = self._decide(verdict, phase, can_approve=can_approve)
        return _Checked(masked=redacted_text_of(verdict)) if decision.proceed else _Checked(stopped=decision)

    @asynccontextmanager
    async def _asking_in(self, session_id: str, is_async: bool) -> AsyncIterator[None]:
        """One question at a time in a conversation, so the app shows one input."""
        with self._asking_guard:
            lock: Any = self._asking.get((session_id, is_async))
            if lock is None:
                lock = self._asking[(session_id, is_async)] = asyncio.Lock() if is_async else threading.Lock()
        if is_async:
            async with lock:
                yield
        else:
            with lock:
                yield

    async def _verifies(
        self, challenge_id: str | None, session_id: str, phase: str, verdict: InspectResult, tool_name: str | None, is_async: bool
    ) -> bool:
        """Asks the person through ``on_challenge`` and sends their answer to Autessa. True only when it passed."""
        if not challenge_id or self.on_challenge is None:
            return False
        challenge = verdict.challenge
        event = ChallengeEvent(
            phase=phase,
            session_id=session_id,
            challenge_id=challenge_id,
            verdict=verdict,
            prompt=challenge.prompt if challenge else None,
            methods=list(challenge.methods or []) if challenge else [],
            tool_name=tool_name,
        )
        async with self._asking_in(session_id, is_async):
            answer = await _value(self.on_challenge(event), is_async, "on_challenge")
            if not isinstance(answer, str) or not answer.strip():
                return False
            try:
                return bool((await self._call("handle_challenge", is_async, challenge_id, answer)).passed)
            except AutessaError as err:
                _log.warning("Autessa firewall: the answer couldn't be verified, so the step is stopped (%s).", err.code)
                return False

    # -- before_model: USER_INPUT -------------------------------------------------

    @staticmethod
    def _human_with_text(original: Any, text: str, *, text_only: bool) -> HumanMessage:
        """The user's message with its text replaced, under the same id, so the messages reducer swaps it in place.

        Other content blocks (images, files) are kept unless ``text_only``.
        """
        content = text if text_only or not isinstance(original.content, list) else _with_text(original.content, text)
        return HumanMessage(
            content=content,
            id=original.id,
            name=getattr(original, "name", None),
            additional_kwargs=dict(getattr(original, "additional_kwargs", None) or {}),
            response_metadata=dict(getattr(original, "response_metadata", None) or {}),
        )

    async def _check_input(self, state: AgentState, runtime: Runtime, is_async: bool) -> dict[str, Any] | None:
        if not self.checks["user_input"]:
            return None
        # Every user message the model hasn't answered yet: several sent at once, or one left by a run that failed.
        waiting: list[tuple[Any, str]] = []
        for message in reversed(state.get("messages") or []):
            if getattr(message, "type", None) != "human":
                break
            if message_text(message).strip():
                waiting.insert(0, (message, message_text(message)))
        if not waiting:
            return None
        session = self._session(runtime, state)
        changed: list[Any] = []
        reply: str | None = None
        for message, text in waiting:
            stopped, masked = await self._check(session, "USER_INPUT", is_async, text=text)
            if stopped is not None:
                reply = reply or stopped.reply or self.safe_reply
                # Replaced in the conversation (same id), so the model never reads it later.
                if message.id:
                    changed.append(self._human_with_text(message, stopped.tombstone or "", text_only=True))
            elif masked is not None and masked != text and message.id:
                changed.append(self._human_with_text(message, masked, text_only=False))
        if reply is not None:
            return {"messages": [*changed, AIMessage(reply)], "jump_to": "end"}
        return {"messages": changed} if changed else None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return _now(self._check_input(state, runtime, False))

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return await self._check_input(state, runtime, True)

    # -- wrap_model_call: TOOL_DEFINITIONS and FINAL_RESPONSE -----------------------
    # The reply is checked before the model's message is added to the conversation, so a reply the firewall stops never
    # shows in the agent's state or in a stream of its updates or values.

    def _remember_withheld(self, session_id: str, sent: Sequence[str], withheld: set[str]) -> None:
        """After a definitions check, as the server does: the tools it was sent are forgotten (one that now
        passes can be called again), then the ones it withheld are remembered."""
        known = self._withheld_by_session.pop(session_id, None)
        if known is None and not withheld:
            return
        names = known or set()
        names.difference_update(n.lower() for n in sent)
        names.update(n.lower() for n in withheld)
        if names:
            self._withheld_by_session[session_id] = names
            while len(self._withheld_by_session) > _MAX_SESSIONS:
                del self._withheld_by_session[next(iter(self._withheld_by_session))]

    async def _offered(self, request: ModelRequest, session_id: str, is_async: bool) -> ModelRequest:
        """The request with the tools the firewall withheld (TOOL_DEFINITIONS) taken out."""
        if not self.inspect_tool_definitions or not request.tools:
            return request
        defs = tool_definitions_from(request.tools, server=self.tool_server)
        if not defs:
            return request
        key = hashlib.sha256(json.dumps(defs, sort_keys=True, default=str).encode()).hexdigest()
        blocked = self._definition_cache.get(key)
        if blocked is None:
            verdict = await self._inspect(session_id, "TOOL_DEFINITIONS", is_async, tools=defs)
            blocked = set(withheld_tool_names(verdict, defs)) if verdict is not None else set()
            if verdict is not None:
                self._definition_cache[key] = blocked
        self._remember_withheld(session_id, [d["name"] for d in defs], blocked)
        if not blocked:
            return request
        return request.override(tools=[t for t in request.tools if _tool_name(t) not in blocked])

    async def _screened(self, response: Any, session: _Session, is_async: bool) -> ModelResponse:
        """The model's response as it may enter the conversation: its text replaced or masked as the firewall says."""
        response = ModelResponse(result=[response]) if isinstance(response, AIMessage) else response
        ai = response.result[-1] if response.result else None
        if not self.checks["final_response"] or not isinstance(ai, AIMessage):
            return response
        text = message_text(ai)
        if not text.strip():
            return response
        stopped, masked = await self._check(session, "FINAL_RESPONSE", is_async, text=text)
        instead = (stopped.reply or self.safe_reply) if stopped is not None else masked
        if instead is None:
            return response
        return replace(response, result=[*response.result[:-1], _with_reply(ai, instead)])

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        session = self._session(request.runtime, request.state)
        response = handler(_now(self._offered(request, session.id, False)))
        return _now(self._screened(response, session, False))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        session = self._session(request.runtime, request.state)
        response = await handler(await self._offered(request, session.id, True))
        return await self._screened(response, session, True)

    # -- wrap_tool_call: TOOL_CALL and TOOL_RESULT ----------------------------------
    # A stopped call stays in the model's message and gets the firewall's text as its result, so the two stay paired.

    def _about_tool(self, name: str) -> dict[str, Any]:
        """What a TOOL_CALL or TOOL_RESULT check says about the tool."""
        about: dict[str, Any] = {"tool_name": name}
        if self.tool_server:
            about["tool_server"] = self.tool_server
        if name in self.gated_tools:
            about["tool_gated"] = True
        if name in self.sensitive_tools:
            about["tool_disclosure"] = {"sensitive": True}
        if name in self.tool_types:
            about["tool_type"] = self.tool_types[name]
        return about

    @staticmethod
    def _stopped_tool(tool_call_id: str | None, name: str, decision: Decision) -> ToolMessage:
        """The tool's result for the model when the firewall stopped the call or what it returned."""
        return ToolMessage(content=decision.tool_result or "", tool_call_id=tool_call_id or "", name=name, status="error")

    async def _before_tool(self, call: Mapping[str, Any], session: _Session, is_async: bool) -> ToolMessage | None:
        """The result to give the model when the call doesn't run, else None."""
        name = call["name"]
        if str(name).lower() in self._withheld_by_session.get(session.id, ()):
            verdict = TOOL_WITHHELD_VERDICT.model_copy(deep=True)
            await self._report(VerdictEvent("TOOL_CALL", session.id, verdict, name), is_async)
            return self._stopped_tool(call.get("id"), name, self._decide(TOOL_WITHHELD_VERDICT, "TOOL_CALL"))
        if not self.checks["tool_calls"]:
            return None
        stopped, _ = await self._check(session, "TOOL_CALL", is_async, **self._about_tool(name), args=call.get("args") or {})
        return None if stopped is None else self._stopped_tool(call.get("id"), name, stopped)

    async def _after_tool(self, call: Mapping[str, Any], result: Any, session: _Session, is_async: bool) -> Any:
        """The result the model gets: as it is, masked, or the firewall's text."""
        if not self.checks["tool_results"] or not isinstance(result, ToolMessage):
            return result
        about = self._about_tool(call["name"])
        stopped, masked = await self._check(session, "TOOL_RESULT", is_async, **about, result=message_text(result))
        if stopped is not None:
            return self._stopped_tool(result.tool_call_id, call["name"], stopped)
        if masked is None:
            return result
        # The artifact (from a content_and_artifact tool) holds the unmasked data, so it goes too.
        return result.model_copy(update={"content": masked, "artifact": None})

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        session = self._session(getattr(request, "runtime", None), getattr(request, "state", None))
        stopped = _now(self._before_tool(request.tool_call, session, False))
        if stopped is not None:
            return stopped
        return _now(self._after_tool(request.tool_call, handler(request), session, False))

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        session = self._session(getattr(request, "runtime", None), getattr(request, "state", None))
        stopped = await self._before_tool(request.tool_call, session, True)
        if stopped is not None:
            return stopped
        return await self._after_tool(request.tool_call, await handler(request), session, True)

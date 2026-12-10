# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The Autessa AI Application Firewall as LangChain v1 agent middleware."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from autessa.core import AutessaConnectionError, AutessaError, AutessaTimeoutError, RateLimitError, ServerError
from autessa.firewall import AsyncFirewall, Firewall, InspectResult, withheld_tool_names
from autessa.firewall import stops as _core_stops

from .session import MissingSession, check_missing_session, missing_session_id
from .store import MemorySessionStore, SessionStore

__all__ = [
    "AutessaFirewallMiddleware",
    "ChallengeEvent",
    "VerdictEvent",
    "DEFAULT_SAFE_REPLY",
    "TOOL_WITHHELD_VERDICT",
    "NOT_AVAILABLE",
    "is_enforced_duress",
    "REMOVED_PLACEHOLDER",
    "redacted_text_of",
    "tool_definitions_from",
]

DEFAULT_SAFE_REPLY = "Sorry, I can't help with that request."
WITHHELD = "This tool result was withheld by the Autessa firewall."
#: What the model gets as the tool's result when a tool call is stopped for DURESS: the same answer an Autessa agent
#: gives. No code and no reason, so nothing reveals the duress.
NOT_AVAILABLE = "That isn't available right now."


def is_enforced_duress(verdict: InspectResult | None) -> bool:
    """True for an enforced DURESS: the person used their duress word.

    At a tool call the tool doesn't run, and at a tool result the result is withheld; either way the model is told
    only :data:`NOT_AVAILABLE`. Checked here rather than through ``stops``, so it holds whichever
    ``autessa-firewall`` is installed.
    """
    return verdict is not None and verdict.enforced is not False and verdict.action == "DURESS"


try:
    _STOPS_TAKES_PHASE = len(inspect.signature(_core_stops).parameters) > 1
except (TypeError, ValueError):  # pragma: no cover - a builtin without a signature
    _STOPS_TAKES_PHASE = False


def _stops_at(verdict: InspectResult | None, phase: str) -> bool:
    """``stops`` with the phase passed explicitly.

    A newer ``autessa-firewall`` takes the phase (DURESS stops at TOOL_CALL and TOOL_RESULT); the pinned one takes
    only the verdict. DURESS is handled before this is called, so both give the same answer.
    """
    if verdict is None:
        return False
    return _core_stops(verdict, phase) if _STOPS_TAKES_PHASE else _core_stops(verdict)


def _can_fail_open(error: BaseException) -> bool:
    """True when a failed check may follow ``fail_open``: Autessa couldn't be reached, ran out of time (including a
    408), failed on its side (5xx), or was still too busy to answer after the client's retries (429).

    Any other error (a missing, wrong or revoked key, a key without permission, an account out of credit, a request
    Autessa rejected) is a setup problem that ``fail_open`` would hide, so it is always raised.
    """
    if isinstance(error, (AutessaConnectionError, AutessaTimeoutError, ServerError, RateLimitError)):
        return True
    return isinstance(error, AutessaError) and error.status == 408


#: What a stopped user message becomes in the conversation, so the model never reads it on a later turn. The same
#: text the LiveKit adapter uses.
REMOVED_PLACEHOLDER = "[message removed by the firewall]"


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
    """One firewall decision, passed to ``on_verdict``."""

    phase: str
    session_id: str
    verdict: InspectResult
    tool_name: str | None = None
    #: Tools withheld from the model (TOOL_DEFINITIONS).
    blocked_tools: list[str] = field(default_factory=list)


@dataclass
class ChallengeEvent:
    """What ``on_challenge`` is given when the firewall asks the person to verify. It never holds an answer."""

    #: ``USER_INPUT`` (the user's message) or ``TOOL_CALL`` (a tool call the model asked for).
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


#: How a challenge ended. ``passed``: the request that was waiting runs. ``duress``: the person gave their duress
#: word; to them it is a pass like any other, but the request that was waiting doesn't run (the model gets
#: ``NOT_AVAILABLE``). ``failed``: a wrong answer, a lock, a cancel, no hook, or verify couldn't be done.
_PASSED, _DURESS, _FAILED = "passed", "duress", "failed"


def _outcome(response: Any) -> str:
    """The duress word passes like the real word (``duress``); a wrong answer or a lock is ``failed``."""
    if getattr(response, "status", None) != "PASSED":
        return _FAILED
    return _DURESS if getattr(response, "duress", None) else _PASSED


def verify_answer(firewall: Firewall, challenge_id: str, answer: str) -> str:
    """Send one typed answer to ``POST /clients/aaf/challenge/verify``. Returns ``passed``, ``duress`` or ``failed``.

    With :func:`averify_answer`, the only place this package sends an answer, so both can move to the core SDK's
    challenge helper in one change.
    """
    return _outcome(firewall.challenge.verify(challenge_id, answer))


async def averify_answer(firewall: AsyncFirewall, challenge_id: str, answer: str, timeout: float | None = None) -> str:
    """Async :func:`verify_answer`. ``timeout`` limits the verify call only."""
    return _outcome(await asyncio.wait_for(firewall.challenge.verify(challenge_id, answer), timeout=timeout))


#: How many guarded tools are remembered for one session (the oldest is forgotten first).
_MAX_GUARDED_TOOLS = 100


class _DuressSessions:
    """Sessions where the person gave their duress word, as an Autessa agent keeps them.

    For the rest of the session a challenge isn't asked again (the request gets ``NOT_AVAILABLE``), and the tool
    the duress answer guarded never runs, even when the firewall would now allow it. Kept in ``store`` under
    ``autessa:duress:<session_id>`` as ``{"tools": [...]}``. The default store is in memory, in this middleware,
    and holds the most recent 1,000 sessions. This memory is best effort; the backend switch
    ``AAF_DURESS_REFUSES_ALL_CHALLENGES`` is what makes the firewall itself refuse later challenges in the session.
    """

    def __init__(self, store: SessionStore | None = None) -> None:
        self._store: SessionStore = store if store is not None else MemorySessionStore(1000)

    @staticmethod
    def _key(session_id: str) -> str:
        return f"autessa:duress:{session_id}"

    @staticmethod
    def _parse(raw: Any) -> list[str] | None:
        if raw is None:
            return None
        try:
            tools = json.loads(raw).get("tools")
        except (TypeError, ValueError, AttributeError):
            return []  # unreadable: still a session with a duress answer
        return [t for t in tools if isinstance(t, str)] if isinstance(tools, list) else []

    @staticmethod
    def _sync(value: Any) -> Any:
        if inspect.isawaitable(value):
            if inspect.iscoroutine(value):
                value.close()
            raise TypeError("store is async; use the agent's async methods (ainvoke/astream).")
        return value

    def _tools(self, session_id: str) -> list[str] | None:
        return self._parse(self._sync(self._store.get(self._key(session_id))))

    async def _atools(self, session_id: str) -> list[str] | None:
        raw = self._store.get(self._key(session_id))
        return self._parse(await raw if inspect.isawaitable(raw) else raw)

    @staticmethod
    def _with(tools: list[str] | None, tool_name: str | None) -> str:
        tools = list(tools or [])
        if tool_name and tool_name not in tools:
            tools.append(tool_name)
        return json.dumps({"tools": tools[-_MAX_GUARDED_TOOLS:]})

    def add(self, session_id: str, tool_name: str | None = None) -> None:
        self._sync(self._store.set(self._key(session_id), self._with(self._tools(session_id), tool_name)))

    async def aadd(self, session_id: str, tool_name: str | None = None) -> None:
        out = self._store.set(self._key(session_id), self._with(await self._atools(session_id), tool_name))
        if inspect.isawaitable(out):
            await out

    def has(self, session_id: str) -> bool:
        return self._tools(session_id) is not None

    async def ahas(self, session_id: str) -> bool:
        return (await self._atools(session_id)) is not None

    def guards(self, session_id: str, tool_name: str) -> bool:
        """True when ``tool_name`` is a tool a duress answer guarded in ``session_id``."""
        return tool_name in (self._tools(session_id) or ())

    async def aguards(self, session_id: str, tool_name: str) -> bool:
        return tool_name in ((await self._atools(session_id)) or ())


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


def _with_text(original: Any, text: str, drop_call_ids: set[Any], drop_reasoning: bool = False) -> Any:
    """``original`` content with its text replaced by ``text``.

    Plain string content becomes ``text``. In a list of content blocks, the
    text blocks are replaced by one block holding ``text`` (where the first
    text block was), tool-call blocks for ``drop_call_ids`` are removed, and
    every other block (reasoning, kept tool calls) stays as it was. With
    ``drop_reasoning`` (the reply itself was stopped), reasoning blocks go too:
    they can hold the very text the firewall stopped.
    """
    if not isinstance(original, list):
        return text
    out: list[Any] = []
    placed = False
    for block in original:
        kind = "text" if isinstance(block, str) else block.get("type") if isinstance(block, Mapping) else None
        if drop_reasoning and kind in _REASONING_BLOCKS:
            continue
        if kind == "text":
            if not placed and text:
                out.append({"type": "text", "text": text})
            placed = True
            continue
        if kind in ("tool_use", "tool_call") and block.get("id") in drop_call_ids:
            continue
        out.append(block)
    if not placed and text:
        first_call = next(
            (i for i, b in enumerate(out) if isinstance(b, Mapping) and b.get("type") in ("tool_use", "tool_call")), len(out)
        )
        out.insert(first_call, {"type": "text", "text": text})
    return out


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


def _as_model_response(response: Any) -> ModelResponse:
    return ModelResponse(result=[response]) if isinstance(response, AIMessage) else response


def _last_ai_of(response: ModelResponse) -> AIMessage | None:
    """The message the model step will add last, when it is the model's own."""
    last = response.result[-1] if response.result else None
    return last if isinstance(last, AIMessage) else None


def _with_last(response: ModelResponse, message: AIMessage) -> ModelResponse:
    if message is response.result[-1]:
        return response
    return replace(response, result=[*response.result[:-1], message])


def _thread_id() -> str | None:
    try:
        from langgraph.config import get_config

        value = (get_config().get("configurable") or {}).get("thread_id")
    except Exception:  # noqa: BLE001 - outside a run there is no config
        return None
    return str(value) if value else None


class AutessaFirewallMiddleware(AgentMiddleware):
    """Checks every step of a LangChain agent with the Autessa firewall.

    =====================  ==================  ====================================================
    Hook                   Phase               When it stops
    =====================  ==================  ====================================================
    ``before_model``       USER_INPUT          The run ends with ``safe_reply`` (or the challenge
                                               question). The model is not called, and the
                                               message is replaced in the conversation, so the
                                               model never reads it later.
    ``wrap_model_call``    TOOL_DEFINITIONS    Withheld tools are removed before the model sees
                           (preview)           them. Checked once per distinct tool set.
    ``wrap_model_call``    TOOL_CALL           The call is removed and never runs. On DURESS the
                                               tool doesn't run either, and the model is told only
                                               "That isn't available right now."
    ``wrap_model_call``    FINAL_RESPONSE      The reply is replaced with ``safe_reply``.
    ``wrap_tool_call``     TOOL_RESULT         The result is replaced with a note. On DURESS the
                                               model gets only "That isn't available right now."
    =====================  ==================  ====================================================

    The model's message (its tool calls and its reply) is checked as the model call returns, before the message is
    added to the conversation. So a stopped or masked reply never shows in the agent's state, in ``invoke``'s result,
    or in ``stream_mode="updates"`` or ``"values"``. Token streaming (``stream_mode="messages"``), ``astream_events``
    and callbacks see the model's raw output as it is made, before this check.

    FLAG never changes what the user sees; use ``on_verdict`` to alert on it. DURESS at a tool call stops the tool
    and at a tool result withholds the result (either way the model gets :data:`NOT_AVAILABLE`); at any other point
    the run carries on. Never show DURESS to the person.

    When a check returns ``redacted_text`` (personal data masked), the masked text is used in place of the original:
    the user's message as the model sees it, a tool's result, or the reply. Not in monitor mode.

    Args:
        firewall / async_firewall: Clients to use (made from ``api_key`` or
            ``AUTESSA_API_KEY`` when left out). Sync agents use ``firewall``;
            async agents use ``async_firewall``.
        session_id: A conversation id, or a function of the runtime. Default: the
            run's ``configurable.thread_id``. With neither, see ``missing_session``.
        missing_session: What to do when there is no conversation id. ``refuse``
            (default) raises :class:`MissingSessionError` (a ``ValueError``) before any
            firewall call, so holds, tries and approvals are never shared between
            conversations by accident. ``per_call`` checks each call, or each
            conversation the messages identify (by the first message's id), on its
            own (a warning is logged once).
        policy_name, subject_id: Sent with every check.
        profile: **Preview.** ``fast``, ``balanced`` or ``thorough``.
        safe_reply: What the user sees when something is stopped.
        inspect_tool_definitions: Check tool definitions (preview). Default True.
        tool_server: The name recorded as the tools' source. Default ``langchain``.
        checks: Turn single checks off, for example ``{"tool_results": False}``.
            Keys: ``user_input``, ``tool_calls``, ``tool_results``, ``final_response``.
        on_verdict: Called with a :class:`VerdictEvent` for every check (sync or async).
        fail_open: When a check can't be done because Autessa can't be reached,
            times out (including a 408), fails on its side (5xx), is still too
            busy after the client's retries (429) or takes longer than
            ``timeout``: False
            (the default) raises the error and the run fails; True carries on
            unchecked. A setup error is always raised, whatever this is set
            to: a missing, wrong or revoked key, a key without permission, an
            account out of credit, or a request Autessa rejects.
        timeout: Seconds to wait for each check. Default: the client's own
            timeout (30 seconds per request). It applies to the clients this
            middleware makes; async checks are also cut off after ``timeout``
            whatever client you pass. A check that runs out of time follows
            ``fail_open``.
        on_challenge: Lets the person answer an "Ask to verify" (CHALLENGE) on
            their message or on a tool call without the answer passing through
            the model. Called with a :class:`ChallengeEvent`; show your own
            masked input and return what was typed (or None to cancel). Sync
            agents need a sync function. The answer goes to Autessa's verify
            endpoint only; it is never added to the messages or passed to
            ``on_verdict``. On a pass the request that was waiting runs (the
            model call, or the tool call). A wrong answer, a cancel or a lock
            stops it as without a hook. The duress word passes like the real
            word, as in an Autessa agent, but the request that was waiting
            doesn't run: a tool call's result is "That isn't available right
            now.", and so is the reply to a message. For the rest of that
            session no challenge is asked again (the request gets the same
            answer) and the tool the duress answer guarded never runs. If
            verify can't be done, the error is raised, or with ``fail_open``
            (for the errors it covers) the request stops: it never runs unverified. Without this hook the run ends with the
            challenge prompt, as before.
        store: Where a duress answer is remembered for the rest of the session
            (a :class:`SessionStore`). Default: in memory, in this
            middleware (at most 1,000 sessions, the least recently used
            forgotten first): lost on restart, not shared between workers,
            and empty in a middleware built per request. Pass a shared store
            (Redis, your database) to keep it across those. Either way this
            memory is best effort: the backend switch
            ``AAF_DURESS_REFUSES_ALL_CHALLENGES`` is what makes the firewall
            itself refuse every later challenge in the session.
    """

    def __init__(
        self,
        *,
        firewall: Firewall | None = None,
        async_firewall: AsyncFirewall | None = None,
        api_key: str | None = None,
        session_id: str | Callable[[Any], str | None] | None = None,
        policy_name: str | None = None,
        subject_id: str | None = None,
        profile: Literal["fast", "balanced", "thorough"] | None = None,
        safe_reply: str = DEFAULT_SAFE_REPLY,
        inspect_tool_definitions: bool = True,
        tool_server: str = "langchain",
        checks: Mapping[str, bool] | None = None,
        on_verdict: Callable[[VerdictEvent], Any] | None = None,
        fail_open: bool = False,
        timeout: float | None = None,
        on_challenge: Callable[[ChallengeEvent], str | None | Awaitable[str | None]] | None = None,
        store: SessionStore | None = None,
        missing_session: MissingSession = "refuse",
    ) -> None:
        super().__init__()
        self._missing_session = check_missing_session(missing_session)
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be more than 0, or None.")
        self._api_key = api_key
        self._firewall = firewall
        self._async_firewall = async_firewall
        self._session_id = session_id
        #: First message id -> random session id, for runs without a thread id.
        self._conversations: dict[str, str] = {}
        self._base: dict[str, Any] = {"policy_name": policy_name, "subject_id": subject_id, "profile": profile}
        self.safe_reply = safe_reply
        self.inspect_tool_definitions = inspect_tool_definitions
        self.tool_server = tool_server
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
        self._checked_calls: set[str] = set()
        #: Tool calls the model call's check kept for the model but won't run, because of a DURESS verdict or a duress answer to a
        #: challenge: wrap_tool_call answers them with NOT_AVAILABLE instead of running the tool.
        self._duress_calls: set[str] = set()
        self._duress = _DuressSessions(store)

    # -- plumbing ----------------------------------------------------------------

    @property
    def firewall(self) -> Firewall:
        if self._firewall is None:
            self._firewall = Firewall(self._api_key, **self._client_options())
        return self._firewall

    @property
    def async_firewall(self) -> AsyncFirewall:
        if self._async_firewall is None:
            self._async_firewall = AsyncFirewall(self._api_key, **self._client_options())
        return self._async_firewall

    def _client_options(self) -> dict[str, Any]:
        return {"timeout": self.timeout} if self.timeout is not None else {}

    def _session(self, runtime: Any = None, state: Any = None) -> str:
        """The explicit ``session_id``, else the run's thread id; else per ``missing_session``.

        The first message's id is never a conversation id under ``refuse``: a stateless server re-sending history
        gets fresh ids, and a client-supplied history would let the user pick the id. With ``per_call`` it only
        lets the hooks of one run share an id.
        """
        explicit = self._session_id(runtime) if callable(self._session_id) else self._session_id
        found = explicit or _thread_id()
        if found:
            return found
        pass_what = 'Pass session_id=... to AutessaFirewallMiddleware, or invoke with config={"configurable": {"thread_id": chat_id}}.'
        if self._missing_session != "per_call":
            return missing_session_id(self._missing_session, pass_what)
        messages = (state.get("messages") if isinstance(state, Mapping) else getattr(state, "messages", None)) or []
        first = getattr(messages[0], "id", None) if messages else None
        key = str(first) if first else None
        known = self._conversations.get(key) if key else None
        found = missing_session_id(self._missing_session, pass_what, known=known)
        if key and known is None:
            self._conversations[key] = found
            while len(self._conversations) > _MAX_SESSIONS:
                del self._conversations[next(iter(self._conversations))]
        return found

    def _fields(self, fields: dict[str, Any]) -> dict[str, Any]:
        return {**{k: v for k, v in self._base.items() if v is not None}, **fields}

    def _event(self, phase: str, session_id: str, verdict: InspectResult, fields: dict[str, Any]) -> VerdictEvent:
        blocked = sorted(withheld_tool_names(verdict, fields.get("tools") or [])) if phase == "TOOL_DEFINITIONS" else []
        return VerdictEvent(phase, session_id, verdict, fields.get("tool_name"), blocked)

    def _check(self, session_id: str, phase: str, **fields: Any) -> InspectResult | None:
        try:
            verdict = self.firewall.inspect(session_id, phase, **self._fields(fields))  # type: ignore[arg-type]
        except AutessaError as err:
            if self.fail_open and _can_fail_open(err):
                return None
            raise
        if self.on_verdict is not None:
            out = self.on_verdict(self._event(phase, session_id, verdict, fields))
            if inspect.isawaitable(out):
                raise TypeError("on_verdict is async; use the agent's async methods (ainvoke/astream).")
        return verdict

    async def _acheck(self, session_id: str, phase: str, **fields: Any) -> InspectResult | None:
        try:
            verdict = await asyncio.wait_for(
                self.async_firewall.inspect(session_id, phase, **self._fields(fields)),  # type: ignore[arg-type]
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as err:
            if self.fail_open:
                return None
            raise AutessaTimeoutError(
                f"The Autessa firewall check ({phase}) took longer than {self.timeout:g} seconds.", code="TIMEOUT"
            ) from err
        except AutessaError as err:
            if self.fail_open and _can_fail_open(err):
                return None
            raise
        if self.on_verdict is not None:
            out = self.on_verdict(self._event(phase, session_id, verdict, fields))
            if inspect.isawaitable(out):
                await out
        return verdict

    def _reply_for(self, verdict: InspectResult) -> str:
        if verdict.needs_challenge and verdict.challenge and verdict.challenge.prompt:
            return verdict.challenge.prompt
        return verdict.reply_or(self.safe_reply)

    # -- withheld tools (TOOL_WITHHELD) --------------------------------------------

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

    def _is_withheld(self, session_id: str, tool_name: str) -> bool:
        return str(tool_name).lower() in self._withheld_by_session.get(session_id, ())

    def _report_withheld(self, session_id: str, tool_name: str) -> None:
        """Reports a refused call to a withheld tool the way a BLOCK is reported. No server call."""
        if self.on_verdict is not None:
            out = self.on_verdict(VerdictEvent("TOOL_CALL", session_id, TOOL_WITHHELD_VERDICT.model_copy(deep=True), tool_name))
            if inspect.isawaitable(out):
                if inspect.iscoroutine(out):
                    out.close()
                raise TypeError("on_verdict is async; use the agent's async methods (ainvoke/astream).")

    async def _areport_withheld(self, session_id: str, tool_name: str) -> None:
        if self.on_verdict is not None:
            out = self.on_verdict(VerdictEvent("TOOL_CALL", session_id, TOOL_WITHHELD_VERDICT.model_copy(deep=True), tool_name))
            if inspect.isawaitable(out):
                await out

    # -- on_challenge: the person answers outside the model ------------------------

    def _challenge_event(self, verdict: InspectResult, phase: str, session_id: str, tool_name: str | None) -> ChallengeEvent | None:
        challenge = verdict.challenge
        if self.on_challenge is None or not verdict.needs_challenge or challenge is None or not challenge.challenge_id:
            return None
        return ChallengeEvent(
            phase=phase,
            session_id=session_id,
            challenge_id=challenge.challenge_id,
            verdict=verdict,
            prompt=challenge.prompt,
            methods=list(challenge.methods or []),
            tool_name=tool_name,
        )

    def _under_duress(self, verdict: InspectResult, session_id: str) -> bool:
        """A challenge in a session under duress is not asked again: the request gets ``NOT_AVAILABLE``."""
        return bool(verdict.needs_challenge) and self._duress.has(session_id)

    async def _aunder_duress(self, verdict: InspectResult, session_id: str) -> bool:
        return bool(verdict.needs_challenge) and await self._duress.ahas(session_id)

    def _ended(self, outcome: str, session_id: str, tool_name: str | None) -> str:
        if outcome == _DURESS:
            self._duress.add(session_id, tool_name)
        return outcome

    async def _aended(self, outcome: str, session_id: str, tool_name: str | None) -> str:
        if outcome == _DURESS:
            await self._duress.aadd(session_id, tool_name)
        return outcome

    def _pass_challenge(self, verdict: InspectResult, phase: str, session_id: str, tool_name: str | None = None) -> str:
        """How a stopping verdict's CHALLENGE ends through ``on_challenge``: ``passed``, ``duress`` or ``failed``."""
        if self._under_duress(verdict, session_id):
            return _DURESS
        event = self._challenge_event(verdict, phase, session_id, tool_name)
        if event is None:
            return _FAILED
        answer = self.on_challenge(event)  # type: ignore[misc]
        if inspect.isawaitable(answer):
            if inspect.iscoroutine(answer):
                answer.close()
            raise TypeError("on_challenge is async; use the agent's async methods (ainvoke/astream).")
        if not isinstance(answer, str) or not answer:
            return _FAILED
        try:
            return self._ended(verify_answer(self.firewall, event.challenge_id, answer), session_id, tool_name)
        except AutessaError as err:
            if self.fail_open and _can_fail_open(err):
                return _FAILED
            raise

    async def _apass_challenge(self, verdict: InspectResult, phase: str, session_id: str, tool_name: str | None = None) -> str:
        if await self._aunder_duress(verdict, session_id):
            return _DURESS
        event = self._challenge_event(verdict, phase, session_id, tool_name)
        if event is None:
            return _FAILED
        answer = self.on_challenge(event)  # type: ignore[misc]
        if inspect.isawaitable(answer):
            answer = await answer
        if not isinstance(answer, str) or not answer:
            return _FAILED
        try:
            outcome = await averify_answer(self.async_firewall, event.challenge_id, answer, self.timeout)
        except asyncio.TimeoutError as err:
            if self.fail_open:
                return _FAILED
            raise AutessaTimeoutError(
                f"The Autessa challenge check took longer than {self.timeout:g} seconds.", code="TIMEOUT"
            ) from err
        except AutessaError as err:
            if self.fail_open and _can_fail_open(err):
                return _FAILED
            raise
        return await self._aended(outcome, session_id, tool_name)

    # -- before_model: USER_INPUT -------------------------------------------------

    @staticmethod
    def _last_human(state: AgentState) -> tuple[Any, str] | None:
        messages = state.get("messages") or []
        if not messages or getattr(messages[-1], "type", None) != "human":
            return None
        text = message_text(messages[-1])
        return (messages[-1], text) if text.strip() else None

    @staticmethod
    def _human_with_text(original: Any, text: str, *, text_only: bool) -> HumanMessage:
        """The user's message with its text replaced, under the same id, so the messages reducer swaps it in place.

        Other content blocks (images, files) are kept unless ``text_only``.
        """
        content = text if text_only or not isinstance(original.content, list) else _with_text(original.content, text, set())
        return HumanMessage(
            content=content,
            id=original.id,
            name=getattr(original, "name", None),
            additional_kwargs=dict(getattr(original, "additional_kwargs", None) or {}),
            response_metadata=dict(getattr(original, "response_metadata", None) or {}),
        )

    def _after_input_check(self, message: Any, text: str, verdict: InspectResult | None, outcome: str | None) -> dict[str, Any] | None:
        """What follows the USER_INPUT check. ``outcome``: how a stopping verdict's challenge ended through
        ``on_challenge`` (None when the verdict doesn't stop)."""
        if _stops_at(verdict, "USER_INPUT") and outcome != _PASSED:
            if outcome == _DURESS:
                # Duress: to the person it passed, but the message isn't answered; the model is not called. The message
                # stays as it is, so nothing in the conversation shows that anything was stopped.
                return {"messages": [AIMessage(NOT_AVAILABLE)], "jump_to": "end"}
            # The stopped message is replaced in the conversation (same id), so it never reaches the model later.
            removed = [self._human_with_text(message, REMOVED_PLACEHOLDER, text_only=True)] if message.id else []
            return {"messages": [*removed, AIMessage(self._reply_for(verdict))], "jump_to": "end"}
        masked = redacted_text_of(verdict)
        if masked is not None and masked != text and message.id:
            return {"messages": [self._human_with_text(message, masked, text_only=False)]}
        return None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        found = self._last_human(state) if self.checks["user_input"] else None
        if found is None:
            return None
        message, text = found
        session_id = self._session(runtime, state)
        verdict = self._check(session_id, "USER_INPUT", text=text)
        outcome = self._pass_challenge(verdict, "USER_INPUT", session_id) if verdict is not None and _stops_at(verdict, "USER_INPUT") else None
        return self._after_input_check(message, text, verdict, outcome)

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        found = self._last_human(state) if self.checks["user_input"] else None
        if found is None:
            return None
        message, text = found
        session_id = self._session(runtime, state)
        verdict = await self._acheck(session_id, "USER_INPUT", text=text)
        outcome = await self._apass_challenge(verdict, "USER_INPUT", session_id) if verdict is not None and _stops_at(verdict, "USER_INPUT") else None
        return self._after_input_check(message, text, verdict, outcome)

    # -- wrap_model_call: TOOL_DEFINITIONS -----------------------------------------

    def _defs_and_key(self, request: ModelRequest) -> tuple[list[dict[str, Any]], str] | None:
        if not self.inspect_tool_definitions or not request.tools:
            return None
        defs = tool_definitions_from(request.tools, server=self.tool_server)
        if not defs:
            return None
        key = hashlib.sha256(json.dumps(defs, sort_keys=True, default=str).encode()).hexdigest()
        return defs, key

    @staticmethod
    def _without(request: ModelRequest, blocked: set[str]) -> ModelRequest:
        if not blocked:
            return request
        return request.override(tools=[t for t in request.tools if _tool_name(t) not in blocked])

    def _offered(self, request: ModelRequest, session_id: str) -> ModelRequest:
        """The request with the tools the firewall withheld (TOOL_DEFINITIONS) taken out."""
        found = self._defs_and_key(request)
        if found is None:
            return request
        defs, key = found
        blocked = self._definition_cache.get(key)
        if blocked is None:
            verdict = self._check(session_id, "TOOL_DEFINITIONS", tools=defs)
            blocked = withheld_tool_names(verdict, defs) if verdict is not None else set()
            if verdict is not None:
                self._definition_cache[key] = blocked
        self._remember_withheld(session_id, [d["name"] for d in defs], blocked)
        return self._without(request, blocked)

    async def _aoffered(self, request: ModelRequest, session_id: str) -> ModelRequest:
        found = self._defs_and_key(request)
        if found is None:
            return request
        defs, key = found
        blocked = self._definition_cache.get(key)
        if blocked is None:
            verdict = await self._acheck(session_id, "TOOL_DEFINITIONS", tools=defs)
            blocked = withheld_tool_names(verdict, defs) if verdict is not None else set()
            if verdict is not None:
                self._definition_cache[key] = blocked
        self._remember_withheld(session_id, [d["name"] for d in defs], blocked)
        return self._without(request, blocked)

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        session_id = self._session(request.runtime, request.state)
        response = _as_model_response(handler(self._offered(request, session_id)))
        ai = _last_ai_of(response)
        return response if ai is None else _with_last(response, self._screened_reply(ai, session_id))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        session_id = self._session(request.runtime, request.state)
        response = _as_model_response(await handler(await self._aoffered(request, session_id)))
        ai = _last_ai_of(response)
        return response if ai is None else _with_last(response, await self._ascreened_reply(ai, session_id))

    # -- the model's message: TOOL_CALL and FINAL_RESPONSE -------------------------
    # Checked inside the model call (wrap_model_call), before the message is added to the conversation, so a reply
    # or tool call the firewall stops never shows in the agent's state or in a stream of its updates or values.

    def _rewrite(self, ai: AIMessage, blocked_calls: list[dict[str, Any]], text_verdict: InspectResult | None) -> AIMessage:
        if _stops_at(text_verdict, "FINAL_RESPONSE"):
            replace_text: str | None = self._reply_for(text_verdict)
        else:
            replace_text = redacted_text_of(text_verdict)
        if not blocked_calls and replace_text is None:
            return ai
        # A removed call never reaches the tool step, which is the only place these ids are forgotten.
        for c in blocked_calls:
            self._checked_calls.discard(c.get("id") or "")
            self._duress_calls.discard(c.get("id") or "")
        blocked_ids = {id(c) for c in blocked_calls}
        kept = [c for c in ai.tool_calls if id(c) not in blocked_ids]
        content = replace_text if replace_text is not None else message_text(ai)
        if blocked_calls:
            note = f"I wasn't allowed to run {', '.join(c['name'] for c in blocked_calls)}."
            content = f"{content}\n\n{note}" if content else note
        # Keep everything else on the model's message: reasoning (unless the reply
        # itself was stopped) and other content blocks, response_metadata, usage_metadata. The same id makes
        # the messages reducer replace the model's message instead of adding one.
        blocked_call_ids = {c.get("id") for c in blocked_calls if c.get("id")}
        reply_stopped = replace_text is not None
        update: dict[str, Any] = {
            "tool_calls": kept,
            "content": _with_text(ai.content, content, blocked_call_ids, drop_reasoning=reply_stopped),
        }
        extra = ai.additional_kwargs
        if isinstance(extra, Mapping) and (blocked_call_ids or reply_stopped):
            new_extra = dict(extra)
            if blocked_call_ids and isinstance(extra.get("tool_calls"), list):
                new_extra["tool_calls"] = [
                    t for t in extra["tool_calls"] if not (isinstance(t, Mapping) and t.get("id") in blocked_call_ids)
                ]
            if reply_stopped:
                # Providers that return reasoning outside the content blocks (reasoning_content, reasoning).
                new_extra.pop("reasoning_content", None)
                new_extra.pop("reasoning", None)
            update["additional_kwargs"] = new_extra
        return ai.model_copy(update=update)

    def _keep_or_block(self, call: dict[str, Any], outcome: str, blocked: list[dict[str, Any]]) -> None:
        """A passed call runs. Under duress the call stays in the message, so the model gets a result for it, and
        wrap_tool_call answers it with ``NOT_AVAILABLE`` instead of running the tool. Otherwise it is removed."""
        if outcome == _DURESS and call.get("id"):
            self._duress_calls.add(call["id"])
        elif outcome == _FAILED:
            blocked.append(call)

    def _screened_reply(self, ai: AIMessage, session_id: str) -> AIMessage:
        """The model's message as it may enter the conversation: stopped tool calls removed, the reply replaced or
        masked as the firewall says."""
        blocked: list[dict[str, Any]] = []
        # A call to a tool withheld from the model in this session is refused here, without asking the server.
        for call in ai.tool_calls:
            if self._is_withheld(session_id, call["name"]):
                self._report_withheld(session_id, call["name"])
                blocked.append(call)
        if self.checks["tool_calls"]:
            for call in ai.tool_calls:
                if any(call is b for b in blocked):
                    continue
                verdict = self._check(session_id, "TOOL_CALL", tool_name=call["name"], args=call.get("args") or {})
                if call.get("id"):
                    self._checked_calls.add(call["id"])
                if is_enforced_duress(verdict):
                    # The call stays in the message, so the model gets a result for it: NOT_AVAILABLE.
                    if call.get("id"):
                        self._duress_calls.add(call["id"])
                    continue
                if self._duress.guards(session_id, call["name"]):
                    outcome = _DURESS
                elif _stops_at(verdict, "TOOL_CALL"):
                    outcome = self._pass_challenge(verdict, "TOOL_CALL", session_id, call["name"])
                else:
                    continue
                self._keep_or_block(call, outcome, blocked)
        text = message_text(ai)
        text_verdict = self._check(session_id, "FINAL_RESPONSE", text=text) if self.checks["final_response"] and text.strip() else None
        return self._rewrite(ai, blocked, text_verdict)

    async def _ascreened_reply(self, ai: AIMessage, session_id: str) -> AIMessage:
        blocked: list[dict[str, Any]] = []
        # A call to a tool withheld from the model in this session is refused here, without asking the server.
        for call in ai.tool_calls:
            if self._is_withheld(session_id, call["name"]):
                await self._areport_withheld(session_id, call["name"])
                blocked.append(call)
        if self.checks["tool_calls"]:
            for call in ai.tool_calls:
                if any(call is b for b in blocked):
                    continue
                verdict = await self._acheck(session_id, "TOOL_CALL", tool_name=call["name"], args=call.get("args") or {})
                if call.get("id"):
                    self._checked_calls.add(call["id"])
                if is_enforced_duress(verdict):
                    # The call stays in the message, so the model gets a result for it: NOT_AVAILABLE.
                    if call.get("id"):
                        self._duress_calls.add(call["id"])
                    continue
                if await self._duress.aguards(session_id, call["name"]):
                    outcome = _DURESS
                elif _stops_at(verdict, "TOOL_CALL"):
                    outcome = await self._apass_challenge(verdict, "TOOL_CALL", session_id, call["name"])
                else:
                    continue
                self._keep_or_block(call, outcome, blocked)
        text = message_text(ai)
        text_verdict = (
            await self._acheck(session_id, "FINAL_RESPONSE", text=text) if self.checks["final_response"] and text.strip() else None
        )
        return self._rewrite(ai, blocked, text_verdict)

    # -- wrap_tool_call: TOOL_CALL (when not seen yet) and TOOL_RESULT -------------

    @staticmethod
    def _refused(call: Mapping[str, Any]) -> ToolMessage:
        return ToolMessage(
            content=f"The Autessa firewall did not allow {call['name']} to run.",
            tool_call_id=call.get("id") or "",
            name=call["name"],
            status="error",
        )

    @staticmethod
    def _not_available(call: Mapping[str, Any]) -> ToolMessage:
        """The result the model gets for a tool call that doesn't run because of duress: only NOT_AVAILABLE, no error."""
        return ToolMessage(content=NOT_AVAILABLE, tool_call_id=call.get("id") or "", name=call["name"])

    def _duress_known(self, call: Mapping[str, Any]) -> bool:
        call_id = call.get("id")
        if call_id and call_id in self._duress_calls:
            self._duress_calls.discard(call_id)
            return True
        return False

    @staticmethod
    def _withheld(call: Mapping[str, Any], result: ToolMessage) -> ToolMessage:
        return ToolMessage(content=WITHHELD, tool_call_id=result.tool_call_id, name=call["name"], status="error")

    def _screened_result(self, call: Mapping[str, Any], result: ToolMessage, verdict: InspectResult | None) -> ToolMessage:
        """The result the model gets: on DURESS only NOT_AVAILABLE (the result is withheld), the note when stopped, the
        masked text when masked."""
        if is_enforced_duress(verdict):
            return ToolMessage(content=NOT_AVAILABLE, tool_call_id=result.tool_call_id, name=call["name"])
        if _stops_at(verdict, "TOOL_RESULT"):
            return self._withheld(call, result)
        masked = redacted_text_of(verdict)
        if masked is not None:
            # The artifact (from a content_and_artifact tool) holds the unmasked data: drop it, as the JS middleware does,
            # so it never stays in the run's messages or the checkpointer.
            return result.model_copy(update={"content": masked, "artifact": None})
        return result


    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        call = request.tool_call
        session_id = self._session(getattr(request, "runtime", None), getattr(request, "state", None))
        already = bool(call.get("id")) and call["id"] in self._checked_calls
        self._checked_calls.discard(call.get("id") or "")
        if self._duress_known(call):
            return self._not_available(call)
        if self._is_withheld(session_id, call["name"]):
            self._report_withheld(session_id, call["name"])
            return self._refused(call)
        if self.checks["tool_calls"] and not already:
            verdict = self._check(session_id, "TOOL_CALL", tool_name=call["name"], args=call.get("args") or {})
            if is_enforced_duress(verdict):
                return self._not_available(call)
            if self._duress.guards(session_id, call["name"]):
                return self._not_available(call)
            if _stops_at(verdict, "TOOL_CALL"):
                outcome = self._pass_challenge(verdict, "TOOL_CALL", session_id, call["name"])
                if outcome == _DURESS:
                    return self._not_available(call)
                if outcome == _FAILED:
                    return self._refused(call)
        elif self._duress.guards(session_id, call["name"]):
            return self._not_available(call)
        result = handler(request)
        if not self.checks["tool_results"] or not isinstance(result, ToolMessage):
            return result
        verdict = self._check(session_id, "TOOL_RESULT", tool_name=call["name"], result=message_text(result))
        return self._screened_result(call, result, verdict)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        call = request.tool_call
        session_id = self._session(getattr(request, "runtime", None), getattr(request, "state", None))
        already = bool(call.get("id")) and call["id"] in self._checked_calls
        self._checked_calls.discard(call.get("id") or "")
        if self._duress_known(call):
            return self._not_available(call)
        if self._is_withheld(session_id, call["name"]):
            await self._areport_withheld(session_id, call["name"])
            return self._refused(call)
        if self.checks["tool_calls"] and not already:
            verdict = await self._acheck(session_id, "TOOL_CALL", tool_name=call["name"], args=call.get("args") or {})
            if is_enforced_duress(verdict):
                return self._not_available(call)
            if await self._duress.aguards(session_id, call["name"]):
                return self._not_available(call)
            if _stops_at(verdict, "TOOL_CALL"):
                outcome = await self._apass_challenge(verdict, "TOOL_CALL", session_id, call["name"])
                if outcome == _DURESS:
                    return self._not_available(call)
                if outcome == _FAILED:
                    return self._refused(call)
        elif await self._duress.aguards(session_id, call["name"]):
            return self._not_available(call)
        result = await handler(request)
        if not self.checks["tool_results"] or not isinstance(result, ToolMessage):
            return result
        verdict = await self._acheck(session_id, "TOOL_RESULT", tool_name=call["name"], result=message_text(result))
        return self._screened_result(call, result, verdict)

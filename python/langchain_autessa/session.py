# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What to do when a run has no conversation id."""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Literal

from langgraph.config import get_config

__all__ = [
    "MissingSession",
    "MissingSessionError",
    "check_missing_session",
    "missing_session_id",
    "say_if_no_firewall_id",
    "thread_id_of",
]

#: ``refuse`` raises :class:`MissingSessionError`; ``per_call`` checks each call as a new conversation.
MissingSession = Literal["refuse", "per_call"]

_log = logging.getLogger("langchain_autessa")
_warn_lock = threading.Lock()
_warned = False
_said_no_firewall_id = False


class MissingSessionError(ValueError):
    """There is no conversation id and ``missing_session`` is ``refuse``. Not an ``AutessaError``, so ``fail_open`` never hides it."""


def check_missing_session(value: object) -> MissingSession:
    """``value`` if it is ``refuse`` or ``per_call``, else a ``ValueError``."""
    if value not in ("refuse", "per_call"):
        raise ValueError(f"missing_session must be 'refuse' or 'per_call', not {value!r}.")
    return value  # type: ignore[return-value]


def missing_session_id(mode: MissingSession, pass_what: str, *, known: str | None = None) -> str:
    """For ``refuse``, raises. For ``per_call``, ``known`` if given (an id kept for this run), else a new random id.

    ``pass_what`` says what to pass, in the caller's terms. A warning is logged once per process.
    """
    global _warned
    if mode != "per_call":
        raise MissingSessionError(
            "Autessa firewall needs a conversation id so what is held for one person never counts for another. "
            f"{pass_what} To check each call on its own instead, set missing_session='per_call'."
        )
    with _warn_lock:
        first, _warned = not _warned, True
    if first:
        _log.warning(
            "Autessa firewall: no conversation id, so each call is checked as a new conversation; "
            "nothing carries across turns."
        )
    return known or str(uuid.uuid4())


def thread_id_of() -> str | None:
    """The ``configurable.thread_id`` of the run this is called in."""
    try:
        value = (get_config().get("configurable") or {}).get("thread_id")
    except Exception:  # noqa: BLE001 - outside a run there is no config
        return None
    return str(value) if value else None


def say_if_no_firewall_id(firewall_id: str | None) -> None:
    """Say once, at start-up, that no check can be made."""
    global _said_no_firewall_id
    if (firewall_id or "").strip():
        return
    with _warn_lock:
        first, _said_no_firewall_id = not _said_no_firewall_id, True
    if first:
        _log.error(
            "Autessa firewall: no firewall_id, so every check will fail. Pass firewall_id=, or set AUTESSA_FIREWALL_ID. "
            "It is on the external agent's page in Autessa."
        )

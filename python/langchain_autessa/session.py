# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What to do when a run has no conversation id."""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Literal

__all__ = ["MissingSession", "MissingSessionError", "check_missing_session", "missing_session_id"]

#: ``refuse`` raises :class:`MissingSessionError`; ``per_call`` checks each call as a new conversation.
MissingSession = Literal["refuse", "per_call"]

_log = logging.getLogger("langchain_autessa")
_warn_lock = threading.Lock()
_warned = False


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
            "Autessa firewall needs a conversation id so holds, tries and approvals stay with one conversation. "
            f"{pass_what} To check each call on its own instead, set missing_session='per_call'."
        )
    with _warn_lock:
        first, _warned = not _warned, True
    if first:
        _log.warning(
            "Autessa firewall: no conversation id, so each call is checked as a new conversation; "
            "holds, tries and approvals won't carry across turns."
        )
    return known or str(uuid.uuid4())

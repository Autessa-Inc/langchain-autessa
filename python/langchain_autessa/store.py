# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where the firewall middleware keeps what it remembers about a session between calls."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Awaitable
from typing import Protocol, runtime_checkable

__all__ = ["SessionStore", "MemorySessionStore"]


@runtime_checkable
class SessionStore(Protocol):
    """Where the middleware keeps what it remembers about a session. Values are JSON strings, one key per session.

    The default (:class:`MemorySessionStore`) lives in one middleware instance: it is lost on restart, isn't shared
    between workers or server instances, and starts empty when you build a new middleware per request. Pass a store
    backed by something shared (Redis, your database) to keep it across all of those. Sync agents need sync methods;
    async agents (``ainvoke``/``astream``) may use sync or async ones.
    """

    def get(self, key: str) -> str | None | Awaitable[str | None]: ...

    def set(self, key: str, value: str) -> None | Awaitable[None]: ...


class MemorySessionStore:
    """The default :class:`SessionStore`: in memory, in this process.

    Holds at most ``max_keys`` keys (sessions); the least recently used is forgotten first, so an active session is
    kept while traffic from others comes and goes.
    """

    def __init__(self, max_keys: int = 1000) -> None:
        self.max_keys = max_keys
        self._entries: OrderedDict[str, str] = OrderedDict()

    def get(self, key: str) -> str | None:
        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: str) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_keys:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

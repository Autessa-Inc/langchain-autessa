# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A LangChain retriever over Autessa tables (AutessaDB) and Drive."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr, model_validator

from autessa.rag import AsyncRag, Hit, Rag

__all__ = ["AutessaRetriever"]


class AutessaRetriever(BaseRetriever):
    """Finds passages in an Autessa table or drive.

    Example::

        from langchain_autessa import AutessaRetriever

        docs = AutessaRetriever(drive="<drive id>", top_k=3).invoke("refund policy")
        for doc in docs:
            print(doc.metadata["source"], doc.page_content[:60])

    Each ``Document`` has the passage as ``page_content``, and ``id``, ``score``
    and ``source`` (the file path, or ``table:<id>``) in ``metadata``, plus the
    page and line numbers for Drive, or the row's other columns for a table.
    ``autessaSource`` is the source Autessa reported for the hit (for Drive, the
    result's own ``source`` field when it has one); it never replaces ``source``.

    Args:
        table: A table id (then ``column`` is the text column to search), or
        drive: a drive id.
        top_k: How many passages (default 5).
        filters: Keep only matching hits, for example ``{"status": "published"}``.
        mode: Drive only: ``hybrid`` (default), ``lexical``, ``semantic`` or ``keyword``.
        path, glob: Drive only: search one folder or file pattern.
        api_key: Your Autessa key (default ``AUTESSA_API_KEY``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    table: str | None = None
    drive: str | None = None
    column: str | None = None
    top_k: int = 5
    filters: dict[str, Any] | None = None
    mode: Literal["hybrid", "lexical", "semantic", "keyword"] | None = None
    path: str | None = None
    glob: str | None = None
    score_threshold: float | None = None
    api_key: str | None = Field(default=None, repr=False)
    rag: Any = Field(default=None, exclude=True, repr=False)
    async_rag: Any = Field(default=None, exclude=True, repr=False)

    _rag: Rag | None = PrivateAttr(default=None)
    _async_rag: AsyncRag | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check_source(self) -> AutessaRetriever:
        if (self.table is None) == (self.drive is None):
            raise ValueError("Pass exactly one of table= or drive=.")
        if self.table is not None and not self.column:
            raise ValueError("A table retriever needs column= (the text column to search).")
        return self

    def _options(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "drive": self.drive,
            "column": self.column,
            "top_k": self.top_k,
            "filters": self.filters,
            "mode": self.mode,
            "path": self.path,
            "glob": self.glob,
            "score_threshold": self.score_threshold,
        }

    @staticmethod
    def _document(hit: Hit) -> Document:
        # metadata["source"] is the hit's source: the Drive file path, or table:<id>. A Drive result can carry
        # its own "source" field too; it goes in "autessaSource" so it never replaces the path.
        meta = dict(hit.metadata or {})
        own_source = meta.pop("source", None)
        metadata = {**meta, "id": hit.id, "score": hit.score, "source": hit.source}
        metadata["autessaSource"] = own_source if own_source is not None else hit.source
        return Document(page_content=hit.text, metadata=metadata, id=hit.id or None)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        rag = self.rag or self._rag
        if rag is None:
            rag = self._rag = Rag(self.api_key)
        return [self._document(h) for h in rag.search(query, **self._options()).hits]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        rag = self.async_rag or self._async_rag
        if rag is None:
            rag = self._async_rag = AsyncRag(self.api_key)
        result = await rag.search(query, **self._options())
        return [self._document(h) for h in result.hits]

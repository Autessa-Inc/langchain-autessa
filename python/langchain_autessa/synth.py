# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A LangChain document loader over Autessa synthetic data, plus eval cases from the same rows."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from autessa.synth import AsyncSynth, Synth, to_eval_cases, to_seed

__all__ = ["AutessaSynthLoader"]


def _rows_from_file(data: bytes) -> list[dict[str, Any]]:
    """Rows from an exported dataset file: JSON (a list, or ``{"rows": [...]}``), JSON Lines, or CSV."""
    text = data.decode("utf-8-sig").strip()
    if not text:
        return []
    if text[0] in "[{":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if isinstance(parsed, Mapping):
            parsed = parsed.get("rows", [parsed])
        return [dict(r) for r in parsed]
    return [dict(r) for r in csv.DictReader(io.StringIO(text))]


def _cell(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


class AutessaSynthLoader(BaseLoader):
    """Loads synthetic rows from Autessa as Documents.

    Example::

        from langchain_autessa import AutessaSynthLoader

        docs = AutessaSynthLoader(description="Support tickets for a phone company", row_count=5).load()
        docs = AutessaSynthLoader(job_id="<job id>", content_columns=["question"]).load()

    Give a ``job_id`` (rows of a synthetic-data job: its staged batches, or its
    exported file with ``export=True``), or a ``description`` and/or ``columns``
    for a few rows generated right away.

    Each Document's ``page_content`` is the ``content_columns`` (one column: its
    value; several, or all by default: ``column: value`` lines), and its
    ``metadata`` is the whole row as plain values.

    Args:
        job_id: A synthetic-data job.
        export: Read the job's exported dataset file instead of its staged batches.
        export_format: The file format to ask the export for (``json``, ``csv``, ...).
        wait: Wait for the job to finish (or reach review) first.
        description, columns, row_count, examples: For a quick generate.
        content_columns: Which columns make up ``page_content``.
        api_key: Your Autessa key (default ``AUTESSA_API_KEY``). Or pass ``synth=`` / ``async_synth=``.
    """

    def __init__(
        self,
        job_id: str | None = None,
        *,
        description: str | None = None,
        columns: Sequence[Any] | None = None,
        row_count: int | None = None,
        examples: Sequence[Mapping[str, Any]] | str | None = None,
        content_columns: Sequence[str] | None = None,
        export: bool = False,
        export_format: str | None = None,
        wait: bool = False,
        api_key: str | None = None,
        synth: Synth | None = None,
        async_synth: AsyncSynth | None = None,
    ) -> None:
        if job_id is None and not description and not columns:
            raise ValueError("Pass job_id=, or description= and/or columns= to generate rows.")
        if job_id is not None and (description or columns):
            raise ValueError("Pass job_id= or a description to generate from, not both.")
        self.job_id = job_id
        self.description = description
        self.columns = columns
        self.row_count = row_count
        self.examples = examples
        self.content_columns = list(content_columns) if content_columns else None
        self.export = export
        self.export_format = export_format
        self.wait = wait
        self.api_key = api_key
        self._synth = synth
        self._async_synth = async_synth

    def _sync(self) -> Synth:
        if self._synth is None:
            self._synth = Synth(self.api_key)
        return self._synth

    def _async(self) -> AsyncSynth:
        if self._async_synth is None:
            self._async_synth = AsyncSynth(self.api_key)
        return self._async_synth

    # -- rows ----------------------------------------------------------------------------------

    def lazy_rows(self) -> Iterator[dict[str, Any]]:
        """The rows as plain ``{column: value}`` dicts."""
        synth = self._sync()
        if self.job_id is None:
            res = synth.generate(description=self.description, columns=self.columns, row_count=self.row_count,
                                 examples=self.examples)
            yield from to_seed(res.rows or [])  # type: ignore[misc]
            return
        if self.wait:
            synth.wait_for_job(self.job_id)
        if self.export:
            link = synth.export(self.job_id, format=self.export_format)
            if not link.download_url:
                raise ValueError(f"Job {self.job_id} has no file to export.")
            yield from to_seed(_rows_from_file(synth.download(link.download_url)))  # type: ignore[misc]
            return
        batch: int | None = None
        seen: set[int] = set()
        while True:
            page = synth.preview(self.job_id, batch_index=batch)
            yield from to_seed(page.rows or [])  # type: ignore[misc]
            nxt = page.next_batch_index
            if nxt is None or nxt in seen or nxt == page.batch_index:
                return
            seen.add(nxt)
            batch = nxt

    async def alazy_rows(self) -> AsyncIterator[dict[str, Any]]:
        """Async version of :meth:`lazy_rows`."""
        synth = self._async()
        if self.job_id is None:
            res = await synth.generate(description=self.description, columns=self.columns, row_count=self.row_count,
                                       examples=self.examples)
            for row in to_seed(res.rows or []):
                yield row  # type: ignore[misc]
            return
        if self.wait:
            await synth.wait_for_job(self.job_id)
        if self.export:
            link = await synth.export(self.job_id, format=self.export_format)
            if not link.download_url:
                raise ValueError(f"Job {self.job_id} has no file to export.")
            for row in to_seed(_rows_from_file(await synth.download(link.download_url))):
                yield row  # type: ignore[misc]
            return
        batch: int | None = None
        seen: set[int] = set()
        while True:
            page = await synth.preview(self.job_id, batch_index=batch)
            for row in to_seed(page.rows or []):
                yield row  # type: ignore[misc]
            nxt = page.next_batch_index
            if nxt is None or nxt in seen or nxt == page.batch_index:
                return
            seen.add(nxt)
            batch = nxt

    def load_rows(self) -> list[dict[str, Any]]:
        """All rows as plain dicts."""
        return list(self.lazy_rows())

    # -- documents -----------------------------------------------------------------------------

    def _document(self, row: dict[str, Any]) -> Document:
        cols = self.content_columns or list(row)
        if len(cols) == 1:
            content = _cell(row.get(cols[0], ""))
        else:
            content = "\n".join(f"{c}: {_cell(row.get(c, ''))}" for c in cols)
        return Document(page_content=content, metadata=dict(row))

    def lazy_load(self) -> Iterator[Document]:
        for row in self.lazy_rows():
            yield self._document(row)

    async def alazy_load(self) -> AsyncIterator[Document]:
        async for row in self.alazy_rows():
            yield self._document(row)

    # -- eval cases ----------------------------------------------------------------------------

    def load_eval_cases(self, mapping: Mapping[str, str], *, agent_instructions: str | None = None) -> list[dict[str, Any]]:
        """The rows as grading cases (``to_eval_cases``): pass each to ``AutessaGrader.grade_case`` or ``Evals.grade``.

        ``mapping`` names the column for ``user`` (and optional ``assistant``) or ``turns``, plus optional
        ``expected_outcome``, ``external_id`` and ``agent_instructions``.
        """
        return to_eval_cases(self.load_rows(), mapping, agent_instructions=agent_instructions)  # type: ignore[arg-type]

    async def aload_eval_cases(
        self, mapping: Mapping[str, str], *, agent_instructions: str | None = None
    ) -> list[dict[str, Any]]:
        """Async version of :meth:`load_eval_cases`."""
        rows = [r async for r in self.alazy_rows()]
        return to_eval_cases(rows, mapping, agent_instructions=agent_instructions)  # type: ignore[arg-type]

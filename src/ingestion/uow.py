"""Unit-of-work contract used by the transactional ingestion pipeline (v3)."""

from __future__ import annotations

from types import TracebackType
from typing import Protocol
from uuid import UUID

from src.ingestion.models import ChunkRecord, DocumentRecord, EdgeRecord, OutboxEvent
from src.ingestion.resolver import EntityRepository


class UnitOfWork(Protocol):
    """A single ACID transaction spanning documents, graph and the outbox.

    Implementations must be usable as a context manager. ``commit`` finalizes
    the transaction; leaving the ``with`` block without committing rolls back.
    """

    @property
    def entities(self) -> EntityRepository: ...

    def document_version_exists(
        self, tenant_id: UUID, document_id: str, doc_version: int
    ) -> bool: ...

    def insert_document(self, document: DocumentRecord) -> None: ...

    def insert_chunk(self, chunk: ChunkRecord) -> None: ...

    def find_chunk_embedding(
        self, tenant_id: UUID, document_id: str, content_hash: str
    ) -> list[float] | None: ...

    def insert_edge(self, edge: EdgeRecord) -> None: ...

    def enqueue_event(self, event: OutboxEvent) -> None: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def __enter__(self) -> UnitOfWork: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None: ...


class UnitOfWorkFactory(Protocol):
    """Callable returning a fresh :class:`UnitOfWork` context manager."""

    def __call__(self) -> UnitOfWork: ...

"""Transactional ingestion pipeline.

PostgreSQL is the source of truth. A single ACID transaction writes the
document, chunks + embeddings, canonical entities/aliases, edges and the
matching outbox events. Neo4j is never written here; the projector consumes the
outbox asynchronously.
"""

from __future__ import annotations

import hashlib
from uuid import UUID, uuid5

from src.config import Settings
from src.ingestion.chunking import chunk_text
from src.ingestion.models import (
    ChunkRecord,
    DocumentRecord,
    EdgeRecord,
    IngestResult,
    ResolvedEntity,
)
from src.ingestion.normalization import normalize_name
from src.ingestion.outbox import edge_event, entity_event
from src.ingestion.resolver import EntityResolver
from src.ingestion.schemas import IngestionDocument
from src.ingestion.uow import UnitOfWorkFactory
from src.providers.base import EmbeddingProvider


class IngestionPipeline:
    """Orchestrates ontology-constrained, idempotent document ingestion."""

    def __init__(
        self,
        *,
        uow_factory: UnitOfWorkFactory,
        resolver: EntityResolver,
        embedder: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self._uow_factory = uow_factory
        self._resolver = resolver
        self._embedder = embedder
        self._settings = settings
        self._namespace = settings.uuid_namespace

    def ingest(self, document: IngestionDocument) -> IngestResult:
        content_hash = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
        document_id = self._mint(f"{document.tenant_id}|document|{content_hash}")

        with self._uow_factory() as uow:
            if uow.document_exists(document.tenant_id, content_hash):
                return IngestResult(
                    document_id=document_id,
                    chunk_count=0,
                    entity_count=0,
                    edge_count=0,
                    duplicate=True,
                )

            by_name: dict[str, ResolvedEntity] = {}
            unique_entities: dict[UUID, ResolvedEntity] = {}
            for extracted in document.entities:
                resolved = self._resolver.resolve(
                    uow.entities,
                    tenant_id=document.tenant_id,
                    entity_type=extracted.entity_type,
                    name=extracted.name,
                    aliases=extracted.aliases,
                )
                by_name[normalize_name(extracted.name)] = resolved
                unique_entities.setdefault(resolved.entity.id, resolved)

            uow.insert_document(
                DocumentRecord(
                    id=document_id,
                    tenant_id=document.tenant_id,
                    title=document.title,
                    source_uri=document.source_uri,
                    content_hash=content_hash,
                    text=document.text,
                )
            )

            chunks = chunk_text(
                document.text,
                size=self._settings.chunk_size,
                overlap=self._settings.chunk_overlap,
            )
            embeddings = self._embedder.embed(chunks) if chunks else []
            if len(embeddings) != len(chunks):
                raise RuntimeError("embedding provider returned an unexpected batch size")

            chunk_ids: list[UUID] = []
            for index, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
                chunk_id = self._mint(f"{document_id}|chunk|{index}")
                chunk_ids.append(chunk_id)
                uow.insert_chunk(
                    ChunkRecord(
                        id=chunk_id,
                        document_id=document_id,
                        tenant_id=document.tenant_id,
                        chunk_index=index,
                        text=text,
                        embedding=embedding,
                        metadata={"embedding_model": self._embedder.model_id},
                    )
                )
                for entity_id in unique_entities:
                    uow.link_chunk_entity(chunk_id, entity_id)

            edge_count = 0
            for extracted_edge in document.edges:
                src = by_name[normalize_name(extracted_edge.source)].entity
                dst = by_name[normalize_name(extracted_edge.target)].entity
                edge = EdgeRecord(
                    id=self._mint(
                        f"{document.tenant_id}|edge|{src.id}|{extracted_edge.rel_type}|{dst.id}"
                    ),
                    tenant_id=document.tenant_id,
                    src_id=src.id,
                    dst_id=dst.id,
                    rel_type=extracted_edge.rel_type,
                    properties=extracted_edge.properties,
                )
                uow.insert_edge(edge)
                uow.enqueue_event(edge_event(edge))
                edge_count += 1

            for resolved in unique_entities.values():
                uow.enqueue_event(entity_event(resolved.entity))

            uow.commit()

        return IngestResult(
            document_id=document_id,
            chunk_count=len(chunks),
            entity_count=len(unique_entities),
            edge_count=edge_count,
            duplicate=False,
        )

    def _mint(self, key: str) -> UUID:
        return uuid5(self._namespace, key)

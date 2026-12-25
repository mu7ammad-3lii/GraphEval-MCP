"""Transactional ingestion pipeline (v3).

PostgreSQL is the source of truth. A single ACID transaction writes the versioned
document, chunks + embeddings, canonical entities/aliases, edges and the matching
outbox events. Neo4j is never written here; the projector consumes the outbox
asynchronously.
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
from src.ingestion.outbox import edge_delete_event, edge_event, entity_event
from src.ingestion.resolver import EntityResolver
from src.ingestion.schemas import IngestionDocument
from src.ingestion.uow import UnitOfWorkFactory
from src.providers.base import EmbeddingProvider


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class IngestionPipeline:
    """Orchestrates ontology-constrained, versioned, idempotent ingestion."""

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
        tenant_id = document.tenant_id
        doc_version = document.doc_version
        content_hash = _sha256(document.text)
        document_id = document.document_id or content_hash

        with self._uow_factory() as uow:
            if uow.document_version_exists(tenant_id, document_id, doc_version):
                return IngestResult(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    doc_version=doc_version,
                    chunk_count=0,
                    entity_count=0,
                    edge_count=0,
                    duplicate=True,
                )

            latest_version = uow.latest_document_version(tenant_id, document_id)

            by_name: dict[str, ResolvedEntity] = {}
            unique_entities: dict[UUID, ResolvedEntity] = {}
            for extracted in document.entities:
                resolved = self._resolver.resolve(
                    uow.entities,
                    tenant_id=tenant_id,
                    entity_type=extracted.entity_type,
                    name=extracted.name,
                    aliases=extracted.aliases,
                )
                by_name[normalize_name(extracted.name)] = resolved
                unique_entities.setdefault(resolved.entity.canonical_id, resolved)

            uow.insert_document(
                DocumentRecord(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    doc_version=doc_version,
                    title=document.title,
                    source_uri=document.source_uri,
                    content_hash=content_hash,
                    text=document.text,
                )
            )

            contents = chunk_text(
                document.text,
                size_tokens=self._settings.chunk_size_tokens,
                overlap_tokens=self._settings.chunk_overlap_tokens,
                encoding_name=self._settings.tokenizer_encoding,
            )
            content_hashes = [_sha256(content) for content in contents]
            embeddings: list[list[float] | None] = [
                uow.find_chunk_embedding(tenant_id, document_id, content_hash)
                for content_hash in content_hashes
            ]
            missing = [index for index, embedding in enumerate(embeddings) if embedding is None]
            if missing:
                generated = self._embedder.embed([contents[index] for index in missing])
                if len(generated) != len(missing):
                    raise RuntimeError("embedding provider returned an unexpected batch size")
                for index, vector in zip(missing, generated, strict=True):
                    embeddings[index] = vector

            chunk_ids: list[UUID] = []
            for index, content in enumerate(contents):
                embedding = embeddings[index]
                if embedding is None:  # pragma: no cover - defensive
                    raise RuntimeError("missing embedding after generation")
                chunk_id = self._mint(f"{tenant_id}|{document_id}|{doc_version}|chunk|{index}")
                chunk_ids.append(chunk_id)
                uow.insert_chunk(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        tenant_id=tenant_id,
                        document_id=document_id,
                        doc_version=doc_version,
                        chunk_index=index,
                        content=content,
                        content_hash=content_hashes[index],
                        embedding=embedding,
                        metadata={"embedding_model": self._embedder.model_id},
                    )
                )

            # Enqueue entity upserts before edge upserts so the projector always
            # materialises endpoints before the relationships that reference them.
            for resolved in unique_entities.values():
                uow.enqueue_event(entity_event(resolved.entity))

            if document.edges and not chunk_ids:
                raise ValueError("cannot attach edges to a document with no chunks")

            edge_count = 0
            if doc_version > latest_version:
                existing_edges = uow.list_document_edges(tenant_id, document_id)
                active_edge_ids: set[UUID] = set()
                for extracted_edge in document.edges:
                    if extracted_edge.evidence_chunk_index >= len(chunk_ids):
                        raise ValueError(
                            f"edge evidence_chunk_index {extracted_edge.evidence_chunk_index} "
                            f"out of range (chunks={len(chunk_ids)})"
                        )
                    src = by_name[normalize_name(extracted_edge.source)].entity
                    dst = by_name[normalize_name(extracted_edge.target)].entity
                    edge = EdgeRecord(
                        edge_id=self._mint(
                            f"{tenant_id}|edge|{src.canonical_id}|"
                            f"{extracted_edge.rel_type}|{dst.canonical_id}"
                        ),
                        tenant_id=tenant_id,
                        document_id=document_id,
                        doc_version=doc_version,
                        source_id=src.canonical_id,
                        target_id=dst.canonical_id,
                        relation_type=extracted_edge.rel_type,
                        evidence_chunk_id=chunk_ids[extracted_edge.evidence_chunk_index],
                        weight=extracted_edge.weight,
                        properties=extracted_edge.properties,
                    )
                    if uow.insert_edge(edge):
                        active_edge_ids.add(edge.edge_id)
                        uow.enqueue_event(edge_event(edge))
                        edge_count += 1

                for stale in existing_edges:
                    if stale.edge_id in active_edge_ids:
                        continue
                    if uow.delete_edge(tenant_id, stale.edge_id):
                        uow.enqueue_event(
                            edge_delete_event(tenant_id, stale.edge_id, stale.relation_type)
                        )

            uow.commit()

        return IngestResult(
            tenant_id=tenant_id,
            document_id=document_id,
            doc_version=doc_version,
            chunk_count=len(chunk_ids),
            entity_count=len(unique_entities),
            edge_count=edge_count,
            duplicate=False,
        )

    def _mint(self, key: str) -> UUID:
        return uuid5(self._namespace, key)

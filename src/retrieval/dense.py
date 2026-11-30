"""Qdrant vector storage and dense semantic retrieval for AtlasRAG Milestone 5."""

import hashlib
import logging
from typing import Any, Dict, List, Optional, Sequence
import uuid

from src.retrieval.config import DenseRetrieverConfig
from src.retrieval.interfaces import DenseRetriever, EmbeddingModel, MetadataFilter
from src.retrieval.schemas import ChunkProvenance, MetadataFilterSpec, RetrievalQuery, ScoredChunk

logger = logging.getLogger(__name__)

_DISTANCE_MAP = {
    "cosine": "Cosine",
    "dot": "Dot",
    "euclidean": "Euclidean",
}


def _chunk_id_to_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID string from chunk_id for Qdrant point IDs."""
    digest = hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()[:32]
    return str(uuid.UUID(digest))


def _extract_provenance(chunk: Dict[str, Any]) -> ChunkProvenance:
    """Build ChunkProvenance from an ingestion chunk dictionary or nested metadata."""
    meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}

    def _pick(key: str, default: Any = None) -> Any:
        if key in chunk and chunk[key] is not None:
            return chunk[key]
        return meta.get(key, default)

    document_id = _pick("document_id")
    chunk_id = _pick("chunk_id")
    chunk_index = _pick("chunk_index", 0)

    if not document_id or not isinstance(document_id, str):
        raise ValueError("Chunk is missing valid 'document_id' provenance.")
    if not chunk_id or not isinstance(chunk_id, str):
        raise ValueError("Chunk is missing valid 'chunk_id' provenance.")

    return ChunkProvenance(
        document_id=document_id,
        chunk_id=chunk_id,
        chunk_index=int(chunk_index),
        content_hash=_pick("content_hash"),
        title=_pick("title"),
        source_url=_pick("source_url"),
        language=_pick("language"),
        page_start=_pick("page_start"),
        page_end=_pick("page_end"),
        section=_pick("section"),
        version=_pick("version"),
        disaster_type=_pick("disaster_type"),
        location=_pick("location"),
        document_type=_pick("document_type"),
        organization=_pick("organization"),
        publication_date=_pick("publication_date"),
    )


def _extract_text(chunk: Dict[str, Any]) -> str:
    """Extract original chunk text without modifying or translating it."""
    for key in ("chunk_text", "text", "content"):
        val = chunk.get(key)
        if isinstance(val, str):
            return val
    raise ValueError("Chunk is missing text content ('chunk_text', 'text', or 'content').")


class QdrantDenseRetriever(DenseRetriever):
    """Dense semantic retriever backed by Qdrant and an EmbeddingModel (BAAI/bge-m3 baseline)."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        config: Optional[DenseRetrieverConfig] = None,
        client: Optional[Any] = None,
        metadata_filter: Optional[MetadataFilter] = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.config = config or DenseRetrieverConfig()
        self.metadata_filter = metadata_filter
        self._client = client if client is not None else self._create_client()
        self._indexed_chunks: Dict[str, tuple[str, ChunkProvenance]] = {}

    def _create_client(self) -> Any:
        """Instantiate a QdrantClient from DenseRetrieverConfig."""
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is required for QdrantDenseRetriever. "
                "Install 'qdrant-client' or pass a client instance."
            ) from exc

        if self.config.url:
            logger.info("Connecting QdrantDenseRetriever to URL: %s", self.config.url)
            return QdrantClient(url=self.config.url)
        if self.config.path:
            logger.info("Opening local Qdrant storage at path: %s", self.config.path)
            return QdrantClient(path=self.config.path)
        logger.info("Starting in-memory QdrantClient for DenseRetriever.")
        return QdrantClient(":memory:")

    def _resolve_distance(self) -> Any:
        """Map configured distance metric to qdrant_client.models.Distance."""
        metric_key = self.config.distance_metric.lower()
        if metric_key not in _DISTANCE_MAP:
            raise ValueError(f"Unsupported distance metric: {self.config.distance_metric}")
        from qdrant_client import models

        return getattr(models.Distance, _DISTANCE_MAP[metric_key].upper())

    def ensure_collection(self, vector_size: int) -> None:
        """Create the Qdrant collection if it does not already exist."""
        from qdrant_client import models

        collection_name = self.config.collection_name
        exists = False
        if hasattr(self._client, "collection_exists"):
            exists = bool(self._client.collection_exists(collection_name))
        elif hasattr(self._client, "get_collection"):
            try:
                self._client.get_collection(collection_name)
                exists = True
            except Exception:
                exists = False

        if not exists:
            logger.info(
                "Creating Qdrant collection '%s' (dim=%d, metric=%s)",
                collection_name,
                vector_size,
                self.config.distance_metric,
            )
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=self._resolve_distance(),
                ),
            )

    def _build_qdrant_filter(self, filter_spec: Optional[MetadataFilterSpec]) -> Optional[Any]:
        """Convert active MetadataFilterSpec fields into a Qdrant Filter object."""
        if filter_spec is None or not filter_spec.has_active_filters():
            return None

        from qdrant_client import models

        conditions = []
        filter_fields = (
            "language",
            "disaster_type",
            "location",
            "document_type",
            "organization",
            "publication_date",
            "version",
            "document_id",
        )
        for field_name in filter_fields:
            value = getattr(filter_spec, field_name)
            if value is not None:
                conditions.append(
                    models.FieldCondition(
                        key=field_name,
                        match=models.MatchValue(value=value),
                    )
                )
        if not conditions:
            return None
        return models.Filter(must=conditions)

    def index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        """Embed chunks via EmbeddingModel and upsert points + provenance payloads into Qdrant."""
        if not chunks:
            logger.info("No chunks provided to QdrantDenseRetriever.index_chunks; 0 indexed.")
            return 0

        from qdrant_client import models

        texts: List[str] = []
        provenances: List[ChunkProvenance] = []
        for chunk in chunks:
            text = _extract_text(chunk)
            prov = _extract_provenance(chunk)
            texts.append(text)
            provenances.append(prov)

        vectors = self.embedding_model.embed_texts(texts)
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}."
            )
        if not vectors or not vectors[0]:
            raise RuntimeError("Embedding model returned empty vectors.")

        self.ensure_collection(len(vectors[0]))

        points = []
        for text, prov, vec in zip(texts, provenances, vectors):
            payload = prov.model_dump()
            payload["text"] = text
            points.append(
                models.PointStruct(
                    id=_chunk_id_to_point_id(prov.chunk_id),
                    vector=vec,
                    payload=payload,
                )
            )
            self._indexed_chunks[prov.chunk_id] = (text, prov)

        self._client.upsert(
            collection_name=self.config.collection_name,
            points=points,
        )
        logger.info(
            "Indexed %d chunks into Qdrant collection '%s'.",
            len(points),
            self.config.collection_name,
        )
        return len(points)

    def _parse_hit(self, hit: Any, rank: int, active_filter: Optional[MetadataFilterSpec]) -> Optional[ScoredChunk]:
        """Convert a Qdrant search/query hit into a ScoredChunk with provenance."""
        payload = getattr(hit, "payload", None) or {}
        if not isinstance(payload, dict):
            payload = {}

        if self.metadata_filter is not None and self.metadata_filter.is_applicable(active_filter):
            if not self.metadata_filter.matches_payload(payload, active_filter):
                return None

        chunk_id = payload.get("chunk_id")
        text = payload.get("text")
        cached = self._indexed_chunks.get(chunk_id) if isinstance(chunk_id, str) else None

        if not isinstance(chunk_id, str) or not chunk_id:
            if cached is not None:
                chunk_id = cached[1].chunk_id
            else:
                chunk_id = str(getattr(hit, "id", f"qdrant_hit_{rank}"))

        if not isinstance(text, str):
            text = cached[0] if cached is not None else ""

        if cached is not None:
            prov = cached[1]
        else:
            prov = ChunkProvenance(
                document_id=payload.get("document_id") or "unknown_document",
                chunk_id=chunk_id,
                chunk_index=int(payload.get("chunk_index") or 0),
                content_hash=payload.get("content_hash"),
                title=payload.get("title"),
                source_url=payload.get("source_url"),
                language=payload.get("language"),
                page_start=payload.get("page_start"),
                page_end=payload.get("page_end"),
                section=payload.get("section"),
                version=payload.get("version"),
                disaster_type=payload.get("disaster_type"),
                location=payload.get("location"),
                document_type=payload.get("document_type"),
                organization=payload.get("organization"),
                publication_date=payload.get("publication_date"),
            )

        score = float(getattr(hit, "score", 0.0))
        return ScoredChunk(
            chunk_id=chunk_id,
            text=text,
            score=score,
            rank=rank,
            source_stage="dense",
            provenance=prov,
            stage_ranks={"dense": rank},
            stage_scores={"dense": score},
            extra={"collection": self.config.collection_name, "metric": self.config.distance_metric},
        )

    def search(
        self,
        query: RetrievalQuery,
        top_n: Optional[int] = None,
        filter_spec: Optional[MetadataFilterSpec] = None,
    ) -> List[ScoredChunk]:
        """Search Qdrant by cosine similarity for query and return top_n ScoredChunks."""
        limit = top_n if top_n is not None else (query.top_n if query.top_n is not None else self.config.top_n)
        if limit < 1:
            raise ValueError("top_n must be >= 1.")

        active_filter = filter_spec if filter_spec is not None else query.filters
        query_vector = self.embedding_model.embed_query(query.query_text)
        qdrant_filter = self._build_qdrant_filter(active_filter)

        try:
            if hasattr(self._client, "query_points"):
                response = self._client.query_points(
                    collection_name=self.config.collection_name,
                    query=query_vector,
                    query_filter=qdrant_filter,
                    limit=limit,
                    with_payload=True,
                )
                raw_hits = getattr(response, "points", response)
            elif hasattr(self._client, "search"):
                raw_hits = self._client.search(
                    collection_name=self.config.collection_name,
                    query_vector=query_vector,
                    query_filter=qdrant_filter,
                    limit=limit,
                    with_payload=True,
                )
            else:
                raise RuntimeError("Qdrant client supports neither 'query_points' nor 'search'.")
        except Exception as exc:
            logger.error("Qdrant dense search failed on collection '%s': %s", self.config.collection_name, exc)
            raise

        scored: List[ScoredChunk] = []
        for idx, hit in enumerate(raw_hits or [], start=1):
            parsed = self._parse_hit(hit, rank=idx, active_filter=active_filter)
            if parsed is not None:
                scored.append(parsed)
            if len(scored) >= limit:
                break

        for final_rank, item in enumerate(scored, start=1):
            item.rank = final_rank
            item.stage_ranks["dense"] = final_rank

        return scored
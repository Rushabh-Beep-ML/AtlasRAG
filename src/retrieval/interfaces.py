"""Abstract interfaces for AtlasRAG Milestone 5 retrieval components."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

from src.retrieval.schemas import MetadataFilterSpec, RetrievalQuery, ScoredChunk


class EmbeddingModel(ABC):
    """Interface for generating dense vector embeddings from text or queries."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a sequence of document/chunk texts into dense vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string into a dense vector."""

    @property
    @abstractmethod
    def embedding_dimension(self) -> int:
        """Return the dimensionality of produced dense embeddings."""


class MetadataFilter(ABC):
    """Interface for translating and applying optional metadata constraints."""

    @abstractmethod
    def is_applicable(self, filter_spec: Optional[MetadataFilterSpec]) -> bool:
        """Return True when active metadata filter criteria are present."""

    @abstractmethod
    def matches_payload(self, payload: Dict[str, Any], filter_spec: Optional[MetadataFilterSpec]) -> bool:
        """Evaluate whether a chunk metadata payload satisfies filter_spec."""


class DenseRetriever(ABC):
    """Interface for dense vector indexing and similarity retrieval."""

    @abstractmethod
    def index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        """Index chunk records with embeddings and provenance payloads; return count indexed."""

    @abstractmethod
    def search(
        self,
        query: RetrievalQuery,
        top_n: int = 20,
        filter_spec: Optional[MetadataFilterSpec] = None,
    ) -> List[ScoredChunk]:
        """Retrieve top_n dense candidates matching query and optional metadata filters."""


class SparseRetriever(ABC):
    """Interface for sparse lexical indexing and retrieval (e.g., BM25)."""

    @abstractmethod
    def index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        """Index chunk records for sparse lexical retrieval; return count indexed."""

    @abstractmethod
    def search(
        self,
        query: RetrievalQuery,
        top_n: int = 20,
        filter_spec: Optional[MetadataFilterSpec] = None,
    ) -> List[ScoredChunk]:
        """Retrieve top_n sparse candidates matching query and optional metadata filters."""


class RankFusion(ABC):
    """Interface for combining ranked candidate lists from multiple retrievers."""

    @abstractmethod
    def fuse(
        self,
        ranked_lists: Sequence[Sequence[ScoredChunk]],
        top_n: int = 20,
        rrf_k: int = 60,
    ) -> List[ScoredChunk]:
        """Merge ranked lists into a deduplicated top_n candidate list."""


class Reranker(ABC):
    """Interface for reranking candidate chunks to select final Top-K evidence."""

    @abstractmethod
    def rerank(
        self,
        query: RetrievalQuery,
        candidates: Sequence[ScoredChunk],
        top_k: int = 5,
    ) -> List[ScoredChunk]:
        """Score/order candidates and return up to top_k chunks with preserved provenance."""
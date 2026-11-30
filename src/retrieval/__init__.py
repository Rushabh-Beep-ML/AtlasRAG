"""AtlasRAG Milestone 5 retrieval package: contracts, configs, interfaces, and pipeline."""

from src.retrieval.config import (
    DenseRetrieverConfig,
    EmbeddingConfig,
    FusionConfig,
    RerankerConfig,
    RetrievalConfig,
    SparseRetrieverConfig,
)
from src.retrieval.dense import QdrantDenseRetriever
from src.retrieval.embeddings import BGEEmbeddingModel
from src.retrieval.filters import FILTERABLE_FIELDS, PayloadMetadataFilter, resolve_effective_filters
from src.retrieval.fusion import ReciprocalRankFusion
from src.retrieval.interfaces import (
    DenseRetriever,
    EmbeddingModel,
    MetadataFilter,
    RankFusion,
    Reranker,
    SparseRetriever,
)
from src.retrieval.pipeline import HybridRetrievalPipeline
from src.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from src.retrieval.schemas import (
    ChunkProvenance,
    MetadataFilterSpec,
    RetrievalQuery,
    RetrievalResponse,
    ScoredChunk,
)
from src.retrieval.sparse import BM25SparseRetriever, default_multilingual_tokenizer

__all__ = [
    "BGEEmbeddingModel",
    "BM25SparseRetriever",
    "ChunkProvenance",
    "CrossEncoderReranker",
    "DenseRetriever",
    "DenseRetrieverConfig",
    "EmbeddingConfig",
    "EmbeddingModel",
    "FILTERABLE_FIELDS",
    "FusionConfig",
    "HybridRetrievalPipeline",
    "MetadataFilter",
    "MetadataFilterSpec",
    "NoOpReranker",
    "PayloadMetadataFilter",
    "QdrantDenseRetriever",
    "RankFusion",
    "ReciprocalRankFusion",
    "Reranker",
    "RerankerConfig",
    "RetrievalConfig",
    "RetrievalQuery",
    "RetrievalResponse",
    "ScoredChunk",
    "SparseRetriever",
    "SparseRetrieverConfig",
    "default_multilingual_tokenizer",
    "resolve_effective_filters",
]
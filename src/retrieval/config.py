"""Configuration models for AtlasRAG Milestone 5 retrieval components."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class EmbeddingConfig(BaseModel):
    """Configuration for the dense embedding baseline (BAAI/bge-m3)."""

    model_name: str = Field(default="BAAI/bge-m3", description="Dense embedding model identifier.")
    vector_size: Optional[int] = Field(default=None, ge=1, description="Optional expected vector dimension.")
    batch_size: int = Field(default=32, ge=1, description="Batch size for embedding generation.")
    normalize_embeddings: bool = Field(default=True, description="Whether to normalize dense vectors.")
    device: Optional[str] = Field(default=None, description="Optional device override (e.g., 'cpu', 'cuda').")


class DenseRetrieverConfig(BaseModel):
    """Configuration for Qdrant-backed dense semantic retrieval."""

    collection_name: str = Field(default="atlasrag_chunks", description="Target Qdrant collection name.")
    distance_metric: Literal["cosine", "dot", "euclidean"] = Field(
        default="cosine", description="Vector similarity metric (cosine baseline)."
    )
    url: Optional[str] = Field(default=None, description="Optional Qdrant server URL.")
    path: Optional[str] = Field(default=None, description="Optional local/on-disk Qdrant storage path.")
    in_memory: bool = Field(default=False, description="Whether to run Qdrant in in-memory mode.")
    top_n: int = Field(default=20, ge=1, description="Candidate retrieval depth before fusion/reranking.")


class SparseRetrieverConfig(BaseModel):
    """Configuration for BM25 lexical retrieval baseline."""

    k1: float = Field(default=1.5, gt=0.0, description="BM25 term-frequency saturation parameter.")
    b: float = Field(default=0.75, ge=0.0, le=1.0, description="BM25 length normalization parameter.")
    top_n: int = Field(default=20, ge=1, description="Candidate retrieval depth for sparse search.")


class FusionConfig(BaseModel):
    """Configuration for rank fusion (Reciprocal Rank Fusion baseline k=60)."""

    method: Literal["rrf"] = Field(default="rrf", description="Rank fusion algorithm.")
    rrf_k: int = Field(default=60, ge=1, description="RRF smoothing constant (baseline k=60).")
    candidate_pool_size: int = Field(
        default=20, ge=1, description="Top-N candidate pool size after fusion (baseline N=20)."
    )


class RerankerConfig(BaseModel):
    """Configuration for cross-encoder reranking (model selection pending)."""

    enabled: bool = Field(default=False, description="Whether reranking is active in the pipeline.")
    model_name: Optional[str] = Field(
        default=None, description="Reranker model identifier (Decision Pending until validated)."
    )
    top_k: int = Field(default=5, ge=1, description="Final Top-K evidence chunks returned (baseline K=5).")
    batch_size: int = Field(default=16, ge=1, description="Batch size for reranker scoring.")


class RetrievalConfig(BaseModel):
    """Top-level configurable retrieval pipeline specification."""

    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    dense: DenseRetrieverConfig = Field(default_factory=DenseRetrieverConfig)
    sparse: SparseRetrieverConfig = Field(default_factory=SparseRetrieverConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    allow_filter_fallback: bool = Field(
        default=False,
        description="If True, may retry without metadata filters when a filtered query returns no hits.",
    )
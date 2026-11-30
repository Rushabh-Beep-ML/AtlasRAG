"""Data contracts for AtlasRAG retrieval queries, filters, candidates, and outputs."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class MetadataFilterSpec(BaseModel):
    """Optional metadata constraints for filtering/scoping retrieval."""

    language: Optional[str] = Field(default=None, description="Language code filter (e.g., 'en', 'hi', 'mr').")
    disaster_type: Optional[str] = Field(default=None, description="Disaster category filter.")
    location: Optional[str] = Field(default=None, description="Geographic location/region filter.")
    document_type: Optional[str] = Field(default=None, description="Document type filter.")
    organization: Optional[str] = Field(default=None, description="Issuing organization filter.")
    publication_date: Optional[str] = Field(default=None, description="Publication date filter.")
    version: Optional[str] = Field(default=None, description="Document version filter.")
    document_id: Optional[str] = Field(default=None, description="Optional logical document ID filter.")

    def has_active_filters(self) -> bool:
        """Return True if at least one filter field is non-null."""
        return any(value is not None for value in self.model_dump().values())


class RetrievalQuery(BaseModel):
    """Query input contract preserving original text and optional metadata constraints."""

    query_text: str = Field(..., min_length=1, description="Original user query text (never auto-translated).")
    query_language: Optional[str] = Field(
        default=None, description="Optional detected or caller-supplied query language code."
    )
    query_language_confidence: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Optional language detection confidence."
    )
    target_language: Optional[str] = Field(
        default=None, description="Optional target document language for cross-lingual filtering."
    )
    filters: Optional[MetadataFilterSpec] = Field(default=None, description="Optional metadata filters.")
    top_n: Optional[int] = Field(default=None, ge=1, description="Optional per-query candidate pool override.")
    top_k: Optional[int] = Field(default=None, ge=1, description="Optional per-query Top-K result override.")


class ChunkProvenance(BaseModel):
    """Traceability metadata linking a chunk back to source document and location."""

    document_id: str = Field(..., description="Deterministic identifier of the logical source document.")
    chunk_id: str = Field(..., description="Unique identifier of the chunk.")
    chunk_index: int = Field(..., ge=0, description="Ordinal chunk index within the document.")
    content_hash: Optional[str] = Field(default=None, description="SHA-256 hash of chunk content.")
    title: Optional[str] = Field(default=None, description="Source document title.")
    source_url: Optional[str] = Field(default=None, description="Source URL or URI if available.")
    language: Optional[str] = Field(default=None, description="Chunk language code.")
    page_start: Optional[int] = Field(default=None, ge=1, description="Starting page number if applicable.")
    page_end: Optional[int] = Field(default=None, ge=1, description="Ending page number if applicable.")
    section: Optional[str] = Field(default=None, description="Section header if available.")
    version: Optional[str] = Field(default=None, description="Document version string.")
    disaster_type: Optional[str] = Field(default=None, description="Disaster type metadata.")
    location: Optional[str] = Field(default=None, description="Location metadata.")
    document_type: Optional[str] = Field(default=None, description="Document type metadata.")
    organization: Optional[str] = Field(default=None, description="Organization metadata.")
    publication_date: Optional[str] = Field(default=None, description="Publication date metadata.")


class ScoredChunk(BaseModel):
    """Candidate or evidence chunk returned by a retriever, fusion stage, or reranker."""

    chunk_id: str = Field(..., description="Chunk identifier.")
    text: str = Field(..., description="Original chunk text (untranslated).")
    score: float = Field(..., description="Stage score (similarity, BM25, RRF, or reranker score).")
    rank: Optional[int] = Field(default=None, ge=1, description="1-based rank within the current stage.")
    source_stage: Literal["dense", "sparse", "fusion", "reranker"] = Field(
        ..., description="Pipeline stage producing this ranked entry."
    )
    provenance: ChunkProvenance = Field(..., description="Full provenance metadata for traceability.")
    stage_ranks: Dict[str, int] = Field(
        default_factory=dict, description="Optional rank map across retrievers (e.g., {'dense': 1, 'sparse': 4})."
    )
    stage_scores: Dict[str, float] = Field(
        default_factory=dict, description="Optional score map across stages."
    )
    extra: Dict[str, Any] = Field(default_factory=dict, description="Optional non-breaking diagnostics.")


class RetrievalResponse(BaseModel):
    """Structured output of a retrieval run, suitable for downstream context or M7 evaluation."""

    query_text: str = Field(..., description="Original query text.")
    detected_language: Optional[str] = Field(default=None, description="Detected or provided query language.")
    dense_candidates: List[ScoredChunk] = Field(default_factory=list, description="Dense retrieval candidates.")
    sparse_candidates: List[ScoredChunk] = Field(default_factory=list, description="Sparse retrieval candidates.")
    fused_candidates: List[ScoredChunk] = Field(default_factory=list, description="Top-N fused candidates.")
    results: List[ScoredChunk] = Field(default_factory=list, description="Final Top-K evidence chunks.")
    applied_filters: Optional[MetadataFilterSpec] = Field(default=None, description="Filters applied.")
    fallback_used: bool = Field(default=False, description="Whether a fallback path was triggered.")
    latency_ms: Optional[float] = Field(default=None, ge=0.0, description="End-to-end retrieval time in ms.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Config/experiment snapshot metadata.")
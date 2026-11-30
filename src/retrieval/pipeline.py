"""End-to-end hybrid retrieval pipeline for AtlasRAG Milestone 5."""

import logging
import time
from typing import Any, Dict, List, Optional, Sequence

from src.retrieval.config import RetrievalConfig
from src.retrieval.filters import PayloadMetadataFilter, resolve_effective_filters
from src.retrieval.fusion import ReciprocalRankFusion
from src.retrieval.interfaces import DenseRetriever, MetadataFilter, RankFusion, Reranker, SparseRetriever
from src.retrieval.reranker import NoOpReranker
from src.retrieval.schemas import MetadataFilterSpec, RetrievalQuery, RetrievalResponse, ScoredChunk

logger = logging.getLogger(__name__)


class HybridRetrievalPipeline:
    """Orchestrates dense, sparse, RRF fusion, optional metadata filtering, and reranking.

    Baseline defaults (k=60, N=20, K=5) are configurable via RetrievalConfig or per-query
    overrides and are not claimed to be optimal prior to experimental evaluation.
    """

    def __init__(
        self,
        dense_retriever: Optional[DenseRetriever] = None,
        sparse_retriever: Optional[SparseRetriever] = None,
        rank_fusion: Optional[RankFusion] = None,
        reranker: Optional[Reranker] = None,
        metadata_filter: Optional[MetadataFilter] = None,
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rank_fusion = rank_fusion or ReciprocalRankFusion(self.config.fusion)
        self.reranker = reranker or NoOpReranker(self.config.reranker)
        self.metadata_filter = metadata_filter or PayloadMetadataFilter()

    def index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        """Index chunks into configured dense and/or sparse retrievers; return counts."""
        counts: Dict[str, int] = {}
        if self.dense_retriever is not None:
            counts["dense"] = self.dense_retriever.index_chunks(chunks)
        if self.sparse_retriever is not None:
            counts["sparse"] = self.sparse_retriever.index_chunks(chunks)
        return counts

    def _run_retrievers(
        self,
        query: RetrievalQuery,
        fetch_limit: int,
        active_filters: Optional[MetadataFilterSpec],
    ) -> tuple[List[ScoredChunk], List[ScoredChunk]]:
        """Execute dense and/or sparse retrievers and return (dense_hits, sparse_hits)."""
        dense_hits: List[ScoredChunk] = []
        sparse_hits: List[ScoredChunk] = []

        if self.dense_retriever is not None:
            dense_hits = self.dense_retriever.search(
                query=query,
                top_n=fetch_limit,
                filter_spec=active_filters,
            )

        if self.sparse_retriever is not None:
            sparse_hits = self.sparse_retriever.search(
                query=query,
                top_n=fetch_limit,
                filter_spec=active_filters,
            )

        return dense_hits, sparse_hits

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        """Execute hybrid retrieval, RRF fusion, optional reranking, and return RetrievalResponse."""
        start_time = time.perf_counter()

        candidate_pool_size = (
            query.top_n if query.top_n is not None else self.config.fusion.candidate_pool_size
        )
        final_top_k = query.top_k if query.top_k is not None else self.config.reranker.top_k
        rrf_k = self.config.fusion.rrf_k

        if candidate_pool_size < 1:
            raise ValueError("top_n / candidate_pool_size must be >= 1.")
        if final_top_k < 1:
            raise ValueError("top_k must be >= 1.")

        effective_filters = resolve_effective_filters(query)
        fallback_used = False

        dense_hits, sparse_hits = self._run_retrievers(
            query=query,
            fetch_limit=candidate_pool_size,
            active_filters=effective_filters,
        )

        if (
            not dense_hits
            and not sparse_hits
            and self.config.allow_filter_fallback
            and effective_filters is not None
            and effective_filters.has_active_filters()
        ):
            logger.warning(
                "Filtered retrieval returned 0 hits; retrying without metadata filters due to config."
            )
            fallback_used = True
            effective_filters = None
            dense_hits, sparse_hits = self._run_retrievers(
                query=query,
                fetch_limit=candidate_pool_size,
                active_filters=None,
            )

        ranked_lists: List[Sequence[ScoredChunk]] = []
        if dense_hits:
            ranked_lists.append(dense_hits)
        if sparse_hits:
            ranked_lists.append(sparse_hits)

        if len(ranked_lists) > 1:
            fused_candidates = self.rank_fusion.fuse(
                ranked_lists=ranked_lists,
                top_n=candidate_pool_size,
                rrf_k=rrf_k,
            )
        elif len(ranked_lists) == 1:
            single_list = list(ranked_lists[0])[:candidate_pool_size]
            fused_candidates = []
            for idx, item in enumerate(single_list, start=1):
                stage_ranks = dict(item.stage_ranks)
                stage_ranks["fusion"] = idx
                stage_scores = dict(item.stage_scores)
                stage_scores["fusion"] = float(item.score)
                fused_candidates.append(
                    ScoredChunk(
                        chunk_id=item.chunk_id,
                        text=item.text,
                        score=float(item.score),
                        rank=idx,
                        source_stage="fusion",
                        provenance=item.provenance,
                        stage_ranks=stage_ranks,
                        stage_scores=stage_scores,
                        extra=dict(item.extra),
                    )
                )
        else:
            fused_candidates = []

        if self.config.reranker.enabled and fused_candidates:
            final_results = self.reranker.rerank(
                query=query,
                candidates=fused_candidates,
                top_k=final_top_k,
            )
        else:
            passthrough = NoOpReranker(self.config.reranker)
            final_results = passthrough.rerank(
                query=query,
                candidates=fused_candidates,
                top_k=final_top_k,
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "Retrieval completed in %.2f ms | dense=%d sparse=%d fused=%d results=%d",
            elapsed_ms,
            len(dense_hits),
            len(sparse_hits),
            len(fused_candidates),
            len(final_results),
        )

        return RetrievalResponse(
            query_text=query.query_text,
            detected_language=query.query_language,
            dense_candidates=dense_hits,
            sparse_candidates=sparse_hits,
            fused_candidates=fused_candidates,
            results=final_results,
            applied_filters=effective_filters,
            fallback_used=fallback_used,
            latency_ms=elapsed_ms,
            metadata={
                "embedding_model": self.config.embedding.model_name,
                "dense_metric": self.config.dense.distance_metric,
                "rrf_k": rrf_k,
                "candidate_pool_size": candidate_pool_size,
                "top_k": final_top_k,
                "reranker_enabled": self.config.reranker.enabled,
                "reranker_model": self.config.reranker.model_name or "decision_pending",
                "evaluation_ready": True,
            },
        )
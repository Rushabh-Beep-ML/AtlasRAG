"""Candidate reranking module for AtlasRAG Milestone 5."""

import logging
from typing import Any, Callable, List, Optional, Sequence

from src.retrieval.config import RerankerConfig
from src.retrieval.interfaces import Reranker
from src.retrieval.schemas import RetrievalQuery, ScoredChunk

logger = logging.getLogger(__name__)


class NoOpReranker(Reranker):
    """Pass-through reranker that preserves candidate ordering and slices Top-K chunks.

    Used as a baseline when reranking is disabled or while cross-encoder model
    selection remains Decision Pending.
    """

    def __init__(self, config: Optional[RerankerConfig] = None) -> None:
        self.config = config or RerankerConfig(enabled=False)

    def rerank(
        self,
        query: RetrievalQuery,
        candidates: Sequence[ScoredChunk],
        top_k: Optional[int] = None,
    ) -> List[ScoredChunk]:
        """Return up to top_k candidates with updated stage rank and preserved provenance."""
        limit = top_k if top_k is not None else (query.top_k if query.top_k is not None else self.config.top_k)
        if limit < 1:
            raise ValueError("top_k must be >= 1.")

        selected: List[ScoredChunk] = []
        for idx, item in enumerate(list(candidates)[:limit], start=1):
            stage_ranks = dict(item.stage_ranks)
            stage_ranks["reranker"] = idx
            stage_scores = dict(item.stage_scores)
            stage_scores["reranker"] = float(item.score)
            extra = dict(item.extra)
            extra["reranker_mode"] = "passthrough"

            selected.append(
                ScoredChunk(
                    chunk_id=item.chunk_id,
                    text=item.text,
                    score=float(item.score),
                    rank=idx,
                    source_stage="reranker",
                    provenance=item.provenance,
                    stage_ranks=stage_ranks,
                    stage_scores=stage_scores,
                    extra=extra,
                )
            )
        return selected


class CrossEncoderReranker(Reranker):
    """Configurable cross-encoder reranker wrapper (model selection Decision Pending).

    Falls back cleanly to pass-through ordering if disabled or if fallback_on_error
    is enabled when no model/encoder is available.
    """

    def __init__(
        self,
        config: Optional[RerankerConfig] = None,
        model_loader: Optional[Callable[[RerankerConfig], Any]] = None,
        fallback_on_error: bool = True,
    ) -> None:
        self.config = config or RerankerConfig()
        self._model_loader = model_loader or self._default_model_loader
        self.fallback_on_error = fallback_on_error
        self._model: Any = None
        self._passthrough = NoOpReranker(self.config)

        if self.config.enabled and self.config.model_name:
            self._initialize_model()

    @staticmethod
    def _default_model_loader(config: RerankerConfig) -> Any:
        """Load a CrossEncoder model if sentence-transformers is installed."""
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for CrossEncoderReranker "
                f"('{config.model_name}')."
            ) from exc

        return CrossEncoder(config.model_name)

    def _initialize_model(self) -> None:
        """Initialize the cross-encoder model with error handling."""
        try:
            logger.info("Initializing cross-encoder reranker model: %s", self.config.model_name)
            self._model = self._model_loader(self.config)
        except Exception as exc:
            logger.warning("Cross-encoder initialization failed for '%s': %s", self.config.model_name, exc)
            if not self.fallback_on_error:
                raise
            self._model = None

    def rerank(
        self,
        query: RetrievalQuery,
        candidates: Sequence[ScoredChunk],
        top_k: Optional[int] = None,
    ) -> List[ScoredChunk]:
        """Score query-candidate pairs when active, or return top_k baseline candidates."""
        limit = top_k if top_k is not None else (query.top_k if query.top_k is not None else self.config.top_k)
        if limit < 1:
            raise ValueError("top_k must be >= 1.")

        candidate_list = list(candidates)
        if not candidate_list:
            return []

        if not self.config.enabled or self._model is None:
            return self._passthrough.rerank(query=query, candidates=candidate_list, top_k=limit)

        try:
            pairs = [(query.query_text, item.text) for item in candidate_list]
            raw_scores = self._model.predict(pairs, batch_size=self.config.batch_size)
            scores = [float(s) for s in raw_scores]

            rescored = []
            for item, ce_score in zip(candidate_list, scores):
                stage_ranks = dict(item.stage_ranks)
                stage_scores = dict(item.stage_scores)
                stage_scores["reranker"] = ce_score
                extra = dict(item.extra)
                extra["reranker_model"] = self.config.model_name
                extra["reranker_mode"] = "cross_encoder"

                rescored.append(
                    (
                        ce_score,
                        ScoredChunk(
                            chunk_id=item.chunk_id,
                            text=item.text,
                            score=ce_score,
                            rank=None,
                            source_stage="reranker",
                            provenance=item.provenance,
                            stage_ranks=stage_ranks,
                            stage_scores=stage_scores,
                            extra=extra,
                        ),
                    )
                )

            rescored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
            final_items: List[ScoredChunk] = []
            for final_rank, (_, chunk_obj) in enumerate(rescored[:limit], start=1):
                chunk_obj.rank = final_rank
                chunk_obj.stage_ranks["reranker"] = final_rank
                final_items.append(chunk_obj)
            return final_items
        except Exception as exc:
            logger.warning("Cross-encoder reranking failed; falling back to pass-through: %s", exc)
            if not self.fallback_on_error:
                raise
            return self._passthrough.rerank(query=query, candidates=candidate_list, top_k=limit)
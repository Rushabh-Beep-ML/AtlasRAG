"""Reciprocal Rank Fusion (RRF) module for AtlasRAG Milestone 5."""

import logging
from typing import Dict, List, Optional, Sequence

from src.retrieval.config import FusionConfig
from src.retrieval.interfaces import RankFusion
from src.retrieval.schemas import ScoredChunk

logger = logging.getLogger(__name__)


class ReciprocalRankFusion(RankFusion):
    """Combines multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF).

    Formula: RRF(d) = sum_m 1 / (k + r_m(d)), where r_m(d) is the 1-based rank of
    chunk d in retrieval list m and k is the configurable smoothing constant
    (baseline k=60; not claimed to be universally optimal).
    """

    def __init__(self, config: Optional[FusionConfig] = None) -> None:
        self.config = config or FusionConfig()

    def fuse(
        self,
        ranked_lists: Sequence[Sequence[ScoredChunk]],
        top_n: Optional[int] = None,
        rrf_k: Optional[int] = None,
    ) -> List[ScoredChunk]:
        """Merge ranked candidate lists into a deduplicated top_n candidate list."""
        k_val = rrf_k if rrf_k is not None else self.config.rrf_k
        limit = top_n if top_n is not None else self.config.candidate_pool_size

        if k_val < 1:
            raise ValueError("rrf_k must be >= 1.")
        if limit < 1:
            raise ValueError("top_n must be >= 1.")

        rrf_scores: Dict[str, float] = {}
        chunks_by_id: Dict[str, ScoredChunk] = {}
        stage_rank_maps: Dict[str, Dict[str, int]] = {}
        stage_score_maps: Dict[str, Dict[str, float]] = {}

        for list_idx, ranked_list in enumerate(ranked_lists):
            for position, item in enumerate(ranked_list, start=1):
                cid = item.chunk_id
                rank_in_list = item.rank if item.rank is not None and item.rank >= 1 else position
                stage_name = item.source_stage or f"retriever_{list_idx + 1}"

                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k_val + rank_in_list))

                if cid not in chunks_by_id:
                    chunks_by_id[cid] = item
                    stage_rank_maps[cid] = dict(item.stage_ranks)
                    stage_score_maps[cid] = dict(item.stage_scores)
                else:
                    stage_rank_maps[cid].update(item.stage_ranks)
                    stage_score_maps[cid].update(item.stage_scores)

                stage_rank_maps[cid][stage_name] = rank_in_list
                stage_score_maps[cid][stage_name] = float(item.score)

        sorted_ids = sorted(
            rrf_scores.keys(),
            key=lambda cid: (-rrf_scores[cid], cid),
        )

        fused: List[ScoredChunk] = []
        for fused_rank, cid in enumerate(sorted_ids[:limit], start=1):
            base = chunks_by_id[cid]
            merged_ranks = dict(stage_rank_maps[cid])
            merged_ranks["fusion"] = fused_rank
            merged_scores = dict(stage_score_maps[cid])
            merged_scores["fusion"] = float(rrf_scores[cid])

            extra_data = dict(base.extra)
            extra_data["rrf_k"] = k_val

            fused.append(
                ScoredChunk(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    score=float(rrf_scores[cid]),
                    rank=fused_rank,
                    source_stage="fusion",
                    provenance=base.provenance,
                    stage_ranks=merged_ranks,
                    stage_scores=merged_scores,
                    extra=extra_data,
                )
            )

        logger.info(
            "RRF fusion produced %d candidates (k=%d, top_n=%d).",
            len(fused),
            k_val,
            limit,
        )
        return fused
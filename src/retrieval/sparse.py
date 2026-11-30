"""BM25 sparse lexical retrieval module for AtlasRAG Milestone 5."""

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.retrieval.config import SparseRetrieverConfig
from src.retrieval.dense import _extract_provenance, _extract_text
from src.retrieval.interfaces import MetadataFilter, SparseRetriever
from src.retrieval.schemas import ChunkProvenance, MetadataFilterSpec, RetrievalQuery, ScoredChunk

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)


def default_multilingual_tokenizer(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric and Devanagari tokens without translation."""
    if not isinstance(text, str) or not text.strip():
        return []
    return _TOKEN_PATTERN.findall(text.lower())


class BM25SparseRetriever(SparseRetriever):
    """Probabilistic BM25 sparse lexical retriever over ingested disaster knowledge chunks."""

    def __init__(
        self,
        config: Optional[SparseRetrieverConfig] = None,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        metadata_filter: Optional[MetadataFilter] = None,
    ) -> None:
        self.config = config or SparseRetrieverConfig()
        self.tokenizer = tokenizer or default_multilingual_tokenizer
        self.metadata_filter = metadata_filter
        self._records: List[tuple[str, ChunkProvenance, List[str]]] = []
        self._bm25: Any = None

    def _build_bm25(self, tokenized_corpus: List[List[str]]) -> Any:
        """Instantiate BM25Okapi using configured k1 and b parameters."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError(
                "rank-bm25 is required for BM25SparseRetriever. Install 'rank-bm25'."
            ) from exc

        return BM25Okapi(tokenized_corpus, k1=self.config.k1, b=self.config.b)

    def index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        """Tokenize and index chunk records for BM25 retrieval; return count indexed."""
        if not chunks:
            self._records = []
            self._bm25 = None
            logger.info("No chunks provided to BM25SparseRetriever.index_chunks; 0 indexed.")
            return 0

        records: List[tuple[str, ChunkProvenance, List[str]]] = []
        tokenized_corpus: List[List[str]] = []

        for chunk in chunks:
            text = _extract_text(chunk)
            prov = _extract_provenance(chunk)
            tokens = self.tokenizer(text)
            records.append((text, prov, tokens))
            tokenized_corpus.append(tokens)

        self._bm25 = self._build_bm25(tokenized_corpus)
        self._records = records
        logger.info(
            "Indexed %d chunks into BM25SparseRetriever (k1=%.2f, b=%.2f).",
            len(self._records),
            self.config.k1,
            self.config.b,
        )
        return len(self._records)

    def _matches_filter(self, prov: ChunkProvenance, filter_spec: Optional[MetadataFilterSpec]) -> bool:
        """Evaluate whether a chunk's provenance satisfies optional metadata filter criteria."""
        if filter_spec is None or not filter_spec.has_active_filters():
            return True

        payload = prov.model_dump()
        if self.metadata_filter is not None and self.metadata_filter.is_applicable(filter_spec):
            return self.metadata_filter.matches_payload(payload, filter_spec)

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
            expected = getattr(filter_spec, field_name)
            if expected is not None and payload.get(field_name) != expected:
                return False
        return True

    def search(
        self,
        query: RetrievalQuery,
        top_n: Optional[int] = None,
        filter_spec: Optional[MetadataFilterSpec] = None,
    ) -> List[ScoredChunk]:
        """Score indexed chunks with BM25 and return top_n ScoredChunks with provenance."""
        limit = top_n if top_n is not None else (query.top_n if query.top_n is not None else self.config.top_n)
        if limit < 1:
            raise ValueError("top_n must be >= 1.")

        if self._bm25 is None or not self._records:
            logger.warning("BM25 search attempted on an unindexed or empty corpus.")
            return []

        query_tokens = self.tokenizer(query.query_text)
        if not query_tokens:
            return []

        active_filter = filter_spec if filter_spec is not None else query.filters
        scores = self._bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(self._records)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        results: List[ScoredChunk] = []
        for idx in ranked_indices:
            text, prov, _ = self._records[idx]
            if not self._matches_filter(prov, active_filter):
                continue

            score_val = float(scores[idx])
            rank_num = len(results) + 1
            results.append(
                ScoredChunk(
                    chunk_id=prov.chunk_id,
                    text=text,
                    score=score_val,
                    rank=rank_num,
                    source_stage="sparse",
                    provenance=prov,
                    stage_ranks={"sparse": rank_num},
                    stage_scores={"sparse": score_val},
                    extra={"bm25_k1": self.config.k1, "bm25_b": self.config.b},
                )
            )
            if len(results) >= limit:
                break

        return results
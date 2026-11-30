"""Unit and integration tests for AtlasRAG Milestone 5 retrieval components."""

from typing import Any, Dict, List, Sequence

import pytest

from src.retrieval.config import DenseRetrieverConfig, RetrievalConfig
from src.retrieval.dense import QdrantDenseRetriever
from src.retrieval.embeddings import BGEEmbeddingModel
from src.retrieval.filters import PayloadMetadataFilter, resolve_effective_filters
from src.retrieval.fusion import ReciprocalRankFusion
from src.retrieval.pipeline import HybridRetrievalPipeline
from src.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from src.retrieval.schemas import MetadataFilterSpec, RetrievalQuery


class DeterministicKeywordEmbeddingModel(BGEEmbeddingModel):
    """Lightweight deterministic test encoder avoiding external model downloads in CI."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        super().__init__(encoder_loader=lambda cfg: None)

    def _initialize_encoder(self) -> None:
        self._encoder = "deterministic_test_encoder"
        self._dimension = self._dim

    def _vectorize(self, text: str) -> List[float]:
        lowered = text.lower()
        features = [
            float(any(tok in lowered for tok in ("flood", "बाढ़", "पूर"))),
            float(any(tok in lowered for tok in ("earthquake", "भूकंप", "भूकंप"))),
            float(any(tok in lowered for tok in ("evacuation", "निकासी", "स्थलांतर"))),
            float(any(tok in lowered for tok in ("ndma", "sop-04", "shelter"))),
            float(len(text) % 7) / 10.0,
            float(sum(ord(ch) for ch in text) % 11) / 20.0,
            1.0 if "hi" in lowered or any("\u0900" <= ch <= "\u097f" for ch in text) else 0.0,
            1.0 if "en" in lowered else 0.0,
        ]
        norm = sum(v * v for v in features) ** 0.5
        return [v / norm for v in features] if norm > 0 else [1.0 / self._dim] * self._dim

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        validated = self._validate_texts(texts)
        return [self._vectorize(t) for t in validated]


def _sample_chunks() -> List[Dict[str, Any]]:
    return [
        {
            "document_id": "doc_flood_en_001",
            "chunk_id": "doc_flood_en_001_chunk_0000",
            "chunk_index": 0,
            "chunk_text": "SOP-04 Flood Evacuation protocol requires immediate shelter movement.",
            "language": "en",
            "disaster_type": "flood",
            "location": "Assam",
            "document_type": "government_protocol",
            "organization": "NDMA",
            "publication_date": "2025-06-01",
            "version": "v1.0",
            "page_start": 4,
            "page_end": 5,
            "section": "3.2 Immediate Relocation",
            "content_hash": "hash_flood_en_001",
        },
        {
            "document_id": "doc_flood_hi_002",
            "chunk_id": "doc_flood_hi_002_chunk_0000",
            "chunk_index": 0,
            "chunk_text": "बाढ़ आपातकाल में सुरक्षित निकासी और आश्रय स्थल की जानकारी।",
            "language": "hi",
            "disaster_type": "flood",
            "location": "Bihar",
            "document_type": "advisory",
            "organization": "NDMA",
            "publication_date": "2025-07-10",
            "version": "v1.1",
            "page_start": 2,
            "page_end": 2,
            "section": "निकासी निर्देश",
            "content_hash": "hash_flood_hi_002",
        },
        {
            "document_id": "doc_quake_mr_003",
            "chunk_id": "doc_quake_mr_003_chunk_0000",
            "chunk_index": 0,
            "chunk_text": "भूकंप सुरक्षित निवारा आणि तात्काळ मदत मार्गदर्शक तत्त्वे।",
            "language": "mr",
            "disaster_type": "earthquake",
            "location": "Pune",
            "document_type": None,
            "organization": None,
            "publication_date": None,
            "version": None,
            "page_start": 9,
            "page_end": 10,
            "section": None,
            "content_hash": "hash_quake_mr_003",
        },
    ]


def test_default_retrieval_config_baselines() -> None:
    cfg = RetrievalConfig()
    assert cfg.embedding.model_name == "BAAI/bge-m3"
    assert cfg.dense.distance_metric == "cosine"
    assert cfg.fusion.rrf_k == 60
    assert cfg.fusion.candidate_pool_size == 20
    assert cfg.reranker.top_k == 5
    assert cfg.reranker.enabled is False


def test_rrf_fusion_formula_and_top_n() -> None:
    from src.retrieval.schemas import ChunkProvenance, ScoredChunk

    def _make_item(cid: str, rank: int, stage: str) -> ScoredChunk:
        return ScoredChunk(
            chunk_id=cid,
            text=f"text for {cid}",
            score=1.0 / rank,
            rank=rank,
            source_stage=stage,  # type: ignore[arg-type]
            provenance=ChunkProvenance(document_id="doc_1", chunk_id=cid, chunk_index=0),
        )

    fusion = ReciprocalRankFusion()
    dense_list = [_make_item("c1", 1, "dense"), _make_item("c2", 2, "dense")]
    sparse_list = [_make_item("c2", 1, "sparse"), _make_item("c3", 2, "sparse")]

    fused = fusion.fuse([dense_list, sparse_list], top_n=2, rrf_k=60)
    assert len(fused) == 2
    expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
    assert fused[0].chunk_id == "c2"
    assert pytest.approx(fused[0].score, rel=1e-9) == expected_c2
    assert fused[0].provenance.document_id == "doc_1"


def test_metadata_filter_null_safety_and_language_scoping() -> None:
    flt = PayloadMetadataFilter()
    spec = MetadataFilterSpec(language="hi", disaster_type="flood")
    assert flt.is_applicable(spec) is True
    assert flt.matches_payload({"language": "hi", "disaster_type": "flood"}, spec) is True
    assert flt.matches_payload({"language": "hi", "disaster_type": None}, spec) is False
    assert flt.matches_payload({"language": "en", "disaster_type": "flood"}, spec) is False

    q = RetrievalQuery(query_text="flood shelter", target_language="mr")
    resolved = resolve_effective_filters(q)
    assert resolved is not None
    assert resolved.language == "mr"


def test_reranker_top_k_and_provenance_preservation() -> None:
    from src.retrieval.schemas import ChunkProvenance, ScoredChunk

    items = [
        ScoredChunk(
            chunk_id=f"c_{i}",
            text=f"chunk {i}",
            score=float(10 - i),
            rank=i + 1,
            source_stage="fusion",
            provenance=ChunkProvenance(
                document_id="doc_x",
                chunk_id=f"c_{i}",
                chunk_index=i,
                page_start=i + 1,
                section="Sec A",
            ),
        )
        for i in range(6)
    ]

    noop = NoOpReranker()
    top5 = noop.rerank(RetrievalQuery(query_text="test"), items, top_k=5)
    assert len(top5) == 5
    assert top5[0].provenance.page_start == 1
    assert top5[0].provenance.section == "Sec A"

    ce = CrossEncoderReranker()
    fallback_top3 = ce.rerank(RetrievalQuery(query_text="test"), items, top_k=3)
    assert len(fallback_top3) == 3


def test_hybrid_pipeline_end_to_end_and_multilingual_provenance() -> None:
    pytest.importorskip("qdrant_client")
    pytest.importorskip("rank_bm25")

    from src.retrieval.sparse import BM25SparseRetriever

    emb = DeterministicKeywordEmbeddingModel()
    dense = QdrantDenseRetriever(
        embedding_model=emb,
        config=DenseRetrieverConfig(in_memory=True, collection_name="test_atlasrag_chunks"),
    )
    sparse = BM25SparseRetriever()
    pipeline = HybridRetrievalPipeline(dense_retriever=dense, sparse_retriever=sparse)

    counts = pipeline.index_chunks(_sample_chunks())
    assert counts == {"dense": 3, "sparse": 3}

    hi_query_text = "बाढ़ निकासी SOP-04"
    response = pipeline.retrieve(RetrievalQuery(query_text=hi_query_text, query_language="hi", top_k=2))
    assert response.query_text == hi_query_text
    assert len(response.results) <= 2
    assert len(response.results) > 0
    top_chunk = response.results[0]
    assert top_chunk.provenance.document_id
    assert top_chunk.provenance.chunk_id
    assert top_chunk.provenance.page_start is not None
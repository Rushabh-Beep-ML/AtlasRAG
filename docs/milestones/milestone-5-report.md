# Milestone 5 — RAG Backend & Retrieval

## 1. Objective
Milestone 5 implements the modular retrieval backend for AtlasRAG across dense semantic retrieval, sparse lexical retrieval, Reciprocal Rank Fusion (RRF), optional metadata filtering, candidate reranking abstractions, and provenance preservation across English (`en`), Hindi (`hi`), and Marathi (`mr`).

## 2. Implemented Modules (`src/retrieval/`)
* `config.py`: Configurable baseline settings (`BAAI/bge-m3`, Qdrant `cosine` similarity, BM25 `k1=1.5, b=0.75`, RRF baseline `k=60`, candidate pool `top_n=20`, output `top_k=5`, reranker config).
* `schemas.py`: Pydantic data contracts (`RetrievalQuery`, `MetadataFilterSpec`, `ChunkProvenance`, `ScoredChunk`, `RetrievalResponse`).
* `interfaces.py`: Abstract interfaces (`EmbeddingModel`, `DenseRetriever`, `SparseRetriever`, `RankFusion`, `Reranker`, `MetadataFilter`).
* `embeddings.py`: `BGEEmbeddingModel` wrapping `BAAI/bge-m3` while preserving original text without translation.
* `dense.py`: `QdrantDenseRetriever` for dense indexing and cosine similarity retrieval with payload provenance.
* `sparse.py`: `BM25SparseRetriever` with multilingual/Devanagari-aware tokenization and optional metadata filtering.
* `fusion.py`: `ReciprocalRankFusion` implementing $\text{RRF}(d) = \sum_m \frac{1}{k + r_m(d)}$ with deduplication and per-stage rank/score tracking.
* `reranker.py`: `NoOpReranker` pass-through/top-$K$ baseline and `CrossEncoderReranker` wrapper with safe fallback.
* `filters.py`: `PayloadMetadataFilter` and `resolve_effective_filters` with null-safe evaluation and optional metadata scoping.
* `pipeline.py`: `HybridRetrievalPipeline` orchestrating indexing, optional filtering, dense/sparse retrieval, RRF fusion, reranking, optional filter fallback, latency tracking, and response metadata.

## 3. Verification & Smoke Checks
* Unit and integration tests in `tests/test_ingestion.py` (6 tests) and `tests/test_retrieval.py` (5 tests) pass via `pytest -v` (11 passed using deterministic test embeddings and in-memory Qdrant).
* A live smoke check with `BAAI/bge-m3` (1024-dim) and in-memory Qdrant verified embedding loading and search mechanics across `en`, `hi`, and `mr` sample strings without translation.

## 4. Research Integrity & Open Items
* Cross-encoder reranker model selection remains **Decision Pending**.
* Baseline defaults (`k=60`, `top_n=20`, `top_k=5`, `BAAI/bge-m3`) are initial configurations, not experimentally validated optima.
* Formal retrieval metrics (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, latency across languages and ablations) remain future evaluation work (M7).
* Grounded generation, citation mapping, and full API/frontend integration belong to subsequent milestones.
## [0.5.0] - 2026-11-30
### Added
- Milestone 5 retrieval backend (`src/retrieval/`): configuration models, schemas, abstract interfaces, `BGEEmbeddingModel`, `QdrantDenseRetriever`, `BM25SparseRetriever`, `ReciprocalRankFusion`, `NoOpReranker`/`CrossEncoderReranker`, `PayloadMetadataFilter`, and `HybridRetrievalPipeline`.
- Unit and integration tests in `tests/test_retrieval.py` alongside `tests/test_ingestion.py`.
- Milestone 5 report at `docs/milestones/milestone-5-report.md`.
Add a concise, factual entry at the top of your **`CHANGELOG.md`**:

```markdown
## [0.4.0] - 2026-09-20
### Added
- Milestone 4 core ingestion pipeline (`src/ingestion/`): document loader (PDF, TXT, MD, HTML), NFC normalizer, 18-field Pydantic metadata schema with SHA-256 deterministic hashing, language detector (`langdetect`), and configurable word-level chunker.
- Comprehensive unit test suite (`tests/test_ingestion.py`) validating normalization, hashing, language fallback, loading edge cases, and provenance inheritance.
- Root `pyproject.toml` configuration and milestone reporting documentation.
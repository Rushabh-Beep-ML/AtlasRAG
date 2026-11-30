"""Dense embedding model integration (BAAI/bge-m3 baseline) for AtlasRAG Milestone 5."""

import logging
from typing import Any, Callable, List, Optional, Sequence

from src.retrieval.config import EmbeddingConfig
from src.retrieval.interfaces import EmbeddingModel

logger = logging.getLogger(__name__)


class BGEEmbeddingModel(EmbeddingModel):
    """Configurable dense embedding encoder defaulting to the BAAI/bge-m3 baseline.

    Note: BAAI/bge-m3 is used as an initial multilingual retrieval baseline, not an
    experimentally validated optimum. Original text is never translated or mutated.
    """

    def __init__(
        self,
        config: Optional[EmbeddingConfig] = None,
        encoder_loader: Optional[Callable[[EmbeddingConfig], Any]] = None,
    ) -> None:
        self.config = config or EmbeddingConfig()
        self._encoder_loader = encoder_loader or self._default_encoder_loader
        self._encoder: Any = None
        self._dimension: Optional[int] = self.config.vector_size
        self._initialize_encoder()

    @staticmethod
    def _default_encoder_loader(config: EmbeddingConfig) -> Any:
        """Load a SentenceTransformer encoder for the configured embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required to load BGEEmbeddingModel "
                f"('{config.model_name}'). Install 'sentence-transformers' or supply a custom encoder."
            ) from exc

        kwargs: dict[str, Any] = {}
        if config.device:
            kwargs["device"] = config.device
        return SentenceTransformer(config.model_name, **kwargs)

    def _initialize_encoder(self) -> None:
        """Initialize the underlying embedding encoder and log configuration."""
        try:
            logger.info(
                "Initializing embedding encoder | model=%s batch_size=%d normalize=%s device=%s",
                self.config.model_name,
                self.config.batch_size,
                self.config.normalize_embeddings,
                self.config.device or "auto",
            )
            self._encoder = self._encoder_loader(self.config)
            if self._dimension is None and hasattr(self._encoder, "get_sentence_embedding_dimension"):
                dim = self._encoder.get_sentence_embedding_dimension()
                if isinstance(dim, int) and dim > 0:
                    self._dimension = dim
        except Exception as exc:
            logger.error("Failed to initialize embedding model '%s': %s", self.config.model_name, exc)
            raise

    @property
    def embedding_dimension(self) -> int:
        """Return embedding vector dimension if known."""
        if self._dimension is None:
            raise RuntimeError("Embedding dimension is not yet known; encoder not initialized.")
        return self._dimension

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> List[str]:
        """Validate that all input items are strings without mutating or translating them."""
        validated: List[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                raise TypeError(f"Expected string at index {idx}, got {type(item).__name__}.")
            validated.append(item)
        return validated

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Generate dense vector embeddings for a sequence of texts."""
        validated = self._validate_texts(texts)
        if not validated:
            return []
        if self._encoder is None:
            raise RuntimeError("Embedding encoder is not initialized.")

        raw_vectors = self._encoder.encode(
            validated,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )
        vectors = [[float(x) for x in row] for row in raw_vectors]
        if self._dimension is None and vectors:
            self._dimension = len(vectors[0])
        return vectors

    def embed_query(self, query: str) -> List[float]:
        """Generate a dense vector embedding for a single query string."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query string must be a non-empty string.")
        vectors = self.embed_texts([query])
        return vectors[0]
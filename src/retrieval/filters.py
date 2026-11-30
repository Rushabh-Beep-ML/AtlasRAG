"""Metadata filtering and multilingual query helpers for AtlasRAG Milestone 5."""

import logging
from typing import Any, Dict, Optional

from src.retrieval.interfaces import MetadataFilter
from src.retrieval.schemas import MetadataFilterSpec, RetrievalQuery

logger = logging.getLogger(__name__)

FILTERABLE_FIELDS = (
    "language",
    "disaster_type",
    "location",
    "document_type",
    "organization",
    "publication_date",
    "version",
    "document_id",
)


class PayloadMetadataFilter(MetadataFilter):
    """Evaluates optional metadata filter criteria against chunk provenance/payload dicts."""

    def __init__(self, case_insensitive: bool = False) -> None:
        self.case_insensitive = case_insensitive

    def is_applicable(self, filter_spec: Optional[MetadataFilterSpec]) -> bool:
        """Return True when filter_spec is provided and has at least one non-null field."""
        return filter_spec is not None and filter_spec.has_active_filters()

    def matches_payload(self, payload: Dict[str, Any], filter_spec: Optional[MetadataFilterSpec]) -> bool:
        """Return True if payload satisfies all active constraints in filter_spec."""
        if not self.is_applicable(filter_spec):
            return True
        assert filter_spec is not None

        if not isinstance(payload, dict):
            return False

        for field_name in FILTERABLE_FIELDS:
            expected = getattr(filter_spec, field_name)
            if expected is None:
                continue

            actual = payload.get(field_name)
            if actual is None:
                return False

            if self.case_insensitive and isinstance(expected, str) and isinstance(actual, str):
                if actual.strip().lower() != expected.strip().lower():
                    return False
            elif actual != expected:
                return False

        return True


def resolve_effective_filters(query: RetrievalQuery) -> Optional[MetadataFilterSpec]:
    """Combine query.filters with optional target_language if supplied without mutating query."""
    base = query.filters.model_copy(deep=True) if query.filters is not None else MetadataFilterSpec()

    if query.target_language is not None and base.language is None:
        base.language = query.target_language

    return base if base.has_active_filters() else None
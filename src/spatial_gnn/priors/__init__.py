"""Causal prior knowledge base (dataset-independent) and prior-fitting utilities."""
from spatial_gnn.priors.schema import (
    ANY_CELL,
    SCHEMA_VERSION,
    PriorTable,
    PriorValidationError,
    ValidationReport,
    make_interaction_id,
)

__all__ = [
    "ANY_CELL",
    "SCHEMA_VERSION",
    "PriorTable",
    "PriorValidationError",
    "ValidationReport",
    "make_interaction_id",
]

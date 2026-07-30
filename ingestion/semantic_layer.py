"""
ingestion/semantic_layer.py

Loads the static YAML business glossary (semantic/business_glossary.yaml)
and exposes it in two forms:

    1. Structured Python objects (`SemanticLayer`) for programmatic use —
       e.g. the Validator checking whether a column name is valid.
    2. A flattened text block (`as_prompt_context()`) designed to be
       injected directly into the SQL Agent's NL -> SQL prompt, so the
       LLM has real column names, types, business term mappings, and
       metric definitions to ground its SQL generation on.

This module only *loads and formats* the semantic layer — it does not
generate SQL itself. That responsibility belongs to `agents/sql_agent.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from config import BUSINESS_GLOSSARY_PATH
from utils.logger import get_logger

logger = get_logger(__name__)


class SemanticLayerError(Exception):
    """Raised when the business glossary is missing or malformed."""


@dataclass
class ColumnDefinition:
    """Business metadata for a single table column."""

    name: str
    type: str
    description: str
    synonyms: list[str] = field(default_factory=list)
    example_values: list[str] = field(default_factory=list)


@dataclass
class MetricDefinition:
    """A named, reusable business calculation."""

    name: str
    description: str
    sql_expression: str


@dataclass
class SemanticLayer:
    """
    In-memory representation of the business glossary.

    Attributes:
        table_name: Name of the table this glossary describes.
        table_description: Human-readable description of the table.
        columns: Column name -> ColumnDefinition.
        metrics: Metric name -> MetricDefinition.
        business_terms: Free-text business term -> column name or
            explanatory phrase (as authored in the YAML; not all values
            resolve to a single column, e.g. "top customer").
    """

    table_name: str
    table_description: str
    columns: dict[str, ColumnDefinition]
    metrics: dict[str, MetricDefinition]
    business_terms: dict[str, str]

    def get_column(self, name: str) -> ColumnDefinition | None:
        """Return the ColumnDefinition for a column, or None if unknown."""
        return self.columns.get(name)

    def is_valid_column(self, name: str) -> bool:
        """Return True if `name` is a known column on the table."""
        return name in self.columns

    def resolve_business_term(self, term: str) -> str | None:
        """
        Look up a free-text business term (case-insensitive) and return
        its mapped column name or explanatory phrase, if defined.
        """
        return self.business_terms.get(term.strip().lower())

    def as_prompt_context(self) -> str:
        """
        Render the semantic layer as a plain-text block suitable for
        injection into an LLM prompt for NL -> SQL generation.

        Returns:
            A formatted string covering table description, columns
            (with types/descriptions/synonyms), metric definitions, and
            business term mappings.
        """
        lines: list[str] = []

        lines.append(f"Table: {self.table_name}")
        lines.append(f"Description: {self.table_description}")
        lines.append("")
        lines.append("Columns:")
        for col in self.columns.values():
            synonym_str = f" (also called: {', '.join(col.synonyms)})" if col.synonyms else ""
            example_str = f" [example values: {', '.join(col.example_values)}]" if col.example_values else ""
            lines.append(f"  - {col.name} ({col.type}): {col.description}{synonym_str}{example_str}")

        if self.metrics:
            lines.append("")
            lines.append("Standard metrics (use these SQL expressions when the question asks for them):")
            for metric in self.metrics.values():
                lines.append(f"  - {metric.name}: {metric.description} -> `{metric.sql_expression}`")

        if self.business_terms:
            lines.append("")
            lines.append("Business terminology:")
            for term, mapping in self.business_terms.items():
                lines.append(f"  - \"{term}\" means: {mapping}")

        return "\n".join(lines)


def load_semantic_layer(path: Path | str = BUSINESS_GLOSSARY_PATH) -> SemanticLayer:
    """
    Load and parse the YAML business glossary into a `SemanticLayer`.

    Args:
        path: Path to the business_glossary.yaml file.

    Returns:
        A populated `SemanticLayer` instance.

    Raises:
        SemanticLayerError: If the file is missing, malformed, or does
            not contain the expected top-level structure.
    """
    path = Path(path)
    if not path.exists():
        raise SemanticLayerError(f"Business glossary not found at {path}.")

    try:
        with path.open("r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise SemanticLayerError(f"Failed to parse YAML at {path}: {exc}") from exc

    if not raw or "table" not in raw or "columns" not in raw:
        raise SemanticLayerError(
            f"Business glossary at {path} is missing required 'table' or "
            "'columns' sections."
        )

    table_info = raw["table"]
    columns_raw = raw["columns"]
    metrics_raw = raw.get("metrics", {})
    business_terms_raw = raw.get("business_terms", {})

    columns = {
        col_name: ColumnDefinition(
            name=col_name,
            type=col_info.get("type", "UNKNOWN"),
            description=col_info.get("description", ""),
            synonyms=col_info.get("synonyms", []) or [],
            example_values=[str(v) for v in (col_info.get("example_values") or [])],
        )
        for col_name, col_info in columns_raw.items()
    }

    metrics = {
        metric_name: MetricDefinition(
            name=metric_name,
            description=metric_info.get("description", ""),
            sql_expression=metric_info.get("sql_expression", ""),
        )
        for metric_name, metric_info in metrics_raw.items()
    }

    business_terms = {
        str(term).strip().lower(): str(mapping)
        for term, mapping in business_terms_raw.items()
    }

    logger.info(
        "Loaded semantic layer for table '%s': %d columns, %d metrics, "
        "%d business terms.",
        table_info.get("name", "UNKNOWN"),
        len(columns),
        len(metrics),
        len(business_terms),
    )

    return SemanticLayer(
        table_name=table_info.get("name", "UNKNOWN"),
        table_description=table_info.get("description", ""),
        columns=columns,
        metrics=metrics,
        business_terms=business_terms,
    )


if __name__ == "__main__":
    # Quick manual check: load the glossary and print the prompt context
    # that would be injected into the SQL Agent.
    layer = load_semantic_layer()
    print(layer.as_prompt_context())

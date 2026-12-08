"""Domain exceptions for Venus Insight."""

from __future__ import annotations


class InsightError(Exception):
    """Base error for Venus Insight."""


class InvalidRunIdError(InsightError, ValueError):
    """Raised when a run identifier violates safety or syntax rules."""


class UnknownRunIdError(InsightError, KeyError):
    """Raised when a requested run identifier does not exist."""


class SqlValidationError(InsightError, ValueError):
    """Raised when a user SQL query violates read-only execution rules."""

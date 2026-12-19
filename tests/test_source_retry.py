"""Tests for bounded retry behavior used by external source adapters."""

from __future__ import annotations

import pytest

from aicrops.sources import RetryPolicy, SourceError, retry_call


def test_retry_call_retries_retryable_source_error() -> None:
    """Transient source failures are retried the configured number of attempts."""
    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise SourceError("temporary outage")
        return "ok"

    assert retry_call(operation, RetryPolicy(max_attempts=3, initial_delay_seconds=0)) == "ok"
    assert attempts == 3


def test_retry_call_rejects_invalid_policy() -> None:
    """Retry policies fail early rather than silently issuing unbounded calls."""
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0, initial_delay_seconds=0)

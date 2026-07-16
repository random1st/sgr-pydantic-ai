"""Conservative redaction for traces that may be persisted or published."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_TOKEN_PATTERN = re.compile(
    r"(?i)\b(?:sk-[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9]{12,}|xox[baprs]-[a-z0-9-]{12,}|AKIA[0-9A-Z]{16})\b"
)
_BEARER_PATTERN = re.compile(r"(?i)(\bbearer\s+)[a-z0-9._~+/=-]{8,}")
_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)([\"']?(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|secret)[\"']?\s*[:=]\s*[\"']?)"
    r"([^\"'\s,;}]+)"
)
_SENSITIVE_KEYS = {"authorization", "cookie", "password", "secret", "token"}


def _is_sensitive_key(key: object) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
    return normalized in _SENSITIVE_KEYS or normalized.endswith(
        ("password", "secret", "token", "apikey", "accesskey", "privatekey")
    )


def redact_text(value: str) -> str:
    """Redact common credential shapes without claiming full DLP coverage."""

    value = _TOKEN_PATTERN.sub("[REDACTED]", value)
    value = _BEARER_PATTERN.sub(r"\1[REDACTED]", value)
    return _ASSIGNMENT_PATTERN.sub(r"\1[REDACTED]", value)


def redact_value(value: Any) -> Any:
    """Recursively redact strings in JSON-like trace values."""

    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        return {str(key): "[REDACTED]" if _is_sensitive_key(key) else redact_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [redact_value(item) for item in value]
    return value

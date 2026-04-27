"""Centralized security guardrails for input/output validation."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from config import load_config

_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b\+?\d[\d\s\-().]{8,}\d\b")

@dataclass
class GuardrailViolation(RuntimeError):
    stage: str
    code: str
    reason: str
    user_message: str = (
        "Your request was blocked by security checks. "
        "Please rephrase and remove potentially unsafe content."
    )

    def __str__(self) -> str:  # pragma: no cover - trivial formatter
        return f"GUARDRAIL[{self.stage}:{self.code}] {self.reason}"

def _cfg():
    return load_config().security.guardrails

def _compile_patterns() -> list[re.Pattern[str]]:
    return [re.compile(p) for p in _cfg().blocked_patterns]

def sanitize_for_log(text: str, max_chars: int = 500) -> str:
    """Redact sensitive tokens before writing log lines."""
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", text or "")
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = _CTRL_CHARS.sub("", out)
    return out[:max_chars]

def _violate(stage: str, code: str, reason: str) -> None:
    raise GuardrailViolation(stage=stage, code=code, reason=reason)

def _check_blocked_patterns(stage: str, text: str) -> None:
    for pattern in _compile_patterns():
        if pattern.search(text):
            _violate(stage, "blocked_pattern", f"pattern matched: {pattern.pattern}")

def _check_text(stage: str, text: str, max_chars: int, check_patterns: bool = True) -> str:
    value = (text or "").strip()
    if not value:
        _violate(stage, "empty_input", "text is empty")
    if len(value) > max_chars:
        _violate(stage, "too_long", f"length {len(value)} exceeds {max_chars}")
    if _CTRL_CHARS.search(value):
        _violate(stage, "control_chars", "contains control characters")
    if check_patterns:
        _check_blocked_patterns(stage, value)
    return value

def validate_user_input(text: str) -> str:
    if not _cfg().enabled:
        return text
    return _check_text("user_input", text, _cfg().max_user_input_chars)

def validate_llm_output(text: str) -> str:
    if not _cfg().enabled:
        return text
    return _check_text("llm_output", text, _cfg().max_llm_output_chars)

def validate_tool_output(tool_name: str, payload: str) -> str:
    if not _cfg().enabled:
        return payload
    return _check_text(
        f"tool_output:{tool_name}",
        payload,
        _cfg().max_tool_output_chars,
        check_patterns=False,
    )

def validate_json_write(name: str, payload: dict | list) -> None:
    if not _cfg().enabled:
        return
    as_text = json.dumps(payload, ensure_ascii=False, default=str)
    _check_text(
        f"json_write:{name}",
        as_text,
        _cfg().max_json_write_chars,
        check_patterns=False,
    )

def validate_message_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not _cfg().enabled:
        return history
    total_chars = 0
    sanitized: list[dict[str, Any]] = []
    for msg in history:
        clone = dict(msg)
        content = clone.get("content")
        if isinstance(content, str):
            safe = _CTRL_CHARS.sub("", content)
            total_chars += len(safe)
            clone["content"] = safe
        sanitized.append(clone)
    if total_chars > _cfg().max_history_chars:
        _violate("message_history", "too_long", f"history chars {total_chars} exceed cap")
    return sanitized

def validate_url(url: str, stage: str = "url") -> None:
    if not _cfg().enabled:
        return
    parsed = urlparse(url or "")
    if parsed.scheme not in set(_cfg().allowed_url_schemes):
        _violate(stage, "invalid_scheme", f"scheme={parsed.scheme}")
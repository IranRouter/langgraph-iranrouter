"""Validated configuration, diagnostics, and secret redaction for langgraph-iranrouter."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import quote, urlparse

DEFAULT_BASE_URL = "https://iranrouter.com/v1"
DEFAULT_FAST_MODEL_FREE = "deepseek/deepseek-v4-flash:free"
DEFAULT_FAST_MODEL_PAID = "deepseek/deepseek-v4-flash"
DEFAULT_REASONING_MODEL_PAID = "anthropic/claude-sonnet-4.6"
DEFAULT_TIMEOUT_SECONDS = 45.0
MAX_ERROR_MESSAGE_LEN = 420

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_CONTROL_CHAR_GLOBAL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_GENERIC_IR_KEY_RE = re.compile(r"\bir-[A-Za-z0-9_-]{12,}\b")


class IranRouterConfigError(ValueError):
    """Raised when IranRouter or LangGraph helper configuration is invalid."""


class IranRouterError(RuntimeError):
    """Sanitized runtime error raised on API, transport, or graph guard failures."""

    def __init__(self, message: str, status_code: int | None = None, code: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def _is_loopback(hostname: str | None) -> bool:
    if not hostname:
        return False
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def normalize_base_url(raw: str | None = None) -> str:
    """Validate and normalize an OpenAI-compatible IranRouter /v1 base URL."""
    if raw is not None and not isinstance(raw, str):
        raise IranRouterConfigError("IRANROUTER_BASE_URL must be a string.")
    source = DEFAULT_BASE_URL if raw is None else raw
    if _CONTROL_CHAR_RE.search(source):
        raise IranRouterConfigError("IRANROUTER_BASE_URL contains invalid control characters.")
    trimmed = source.strip() or DEFAULT_BASE_URL
    if "\\" in trimmed:
        raise IranRouterConfigError("IRANROUTER_BASE_URL must not contain backslashes.")
    if any(ch.isspace() for ch in trimmed):
        raise IranRouterConfigError("IRANROUTER_BASE_URL must not contain whitespace.")

    parsed = urlparse(trimmed)
    if not parsed.netloc:
        raise IranRouterConfigError("IRANROUTER_BASE_URL must include a host.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise IranRouterConfigError("IRANROUTER_BASE_URL contains an invalid port.") from exc
    if parsed.username or parsed.password:
        raise IranRouterConfigError("IRANROUTER_BASE_URL must not include embedded credentials.")
    if parsed.query or parsed.fragment:
        raise IranRouterConfigError("IRANROUTER_BASE_URL must not include query parameters or fragments.")

    scheme = parsed.scheme.lower()
    if scheme == "http" and not _is_loopback(parsed.hostname):
        raise IranRouterConfigError(
            "IRANROUTER_BASE_URL must use HTTPS (HTTP is only allowed for loopback hosts)."
        )
    if scheme not in {"http", "https"}:
        raise IranRouterConfigError("IRANROUTER_BASE_URL must use HTTPS.")

    path = parsed.path.rstrip("/")
    segments = path.split("/")
    if any(seg in {".", ".."} for seg in segments):
        raise IranRouterConfigError("IRANROUTER_BASE_URL must not contain path traversal segments.")
    if path.endswith(("/chat/completions", "/responses", "/models", "/embeddings")):
        raise IranRouterConfigError("Base URL must stop at /v1 without endpoint suffixes.")
    if path.endswith("/anthropic"):
        raise IranRouterConfigError("LangGraph ChatOpenAI nodes use /v1, not /anthropic.")
    if not path.endswith("/v1"):
        raise IranRouterConfigError("Base URL must end with /v1 (e.g. https://iranrouter.com/v1).")

    return f"{scheme}://{parsed.netloc}{path}"


def validate_api_key(raw: str | None) -> str:
    """Validate that an IranRouter API key is non-empty, safe, and starts with 'ir-'."""
    if not isinstance(raw, str):
        raise IranRouterConfigError("IRANROUTER_API_KEY is required.")
    if _CONTROL_CHAR_RE.search(raw):
        raise IranRouterConfigError("IRANROUTER_API_KEY contains invalid control characters.")
    key = raw.strip()
    if not key:
        raise IranRouterConfigError("IRANROUTER_API_KEY is required.")
    if any(ch.isspace() for ch in key):
        raise IranRouterConfigError("IRANROUTER_API_KEY must not contain whitespace.")
    if not key.startswith("ir-"):
        raise IranRouterConfigError("IRANROUTER_API_KEY must start with 'ir-'.")
    return key


def validate_timeout(timeout: float) -> float:
    """Validate that a request timeout is a positive finite number."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise IranRouterConfigError("timeout must be a positive finite number.")
    value = float(timeout)
    if not math.isfinite(value) or value <= 0:
        raise IranRouterConfigError("timeout must be a positive finite number.")
    return value


def validate_model_id(raw: str, *, field: str = "model") -> str:
    """Validate that a model ID is a safe, non-empty string."""
    if not isinstance(raw, str):
        raise IranRouterConfigError(f"{field} must be a string.")
    if _CONTROL_CHAR_RE.search(raw):
        raise IranRouterConfigError(f"{field} contains invalid control characters.")
    cleaned = raw.strip()
    if not cleaned:
        raise IranRouterConfigError(f"{field} must not be empty.")
    if len(cleaned) > 200:
        raise IranRouterConfigError(f"{field} is unreasonably long.")
    return cleaned


def redact_secret(text: str, secret: str | None = None, *, redact_patterns: bool = False) -> str:
    """Redact raw and URL-encoded forms of a secret (and optionally any ir-* key pattern)."""
    safe = text
    if secret:
        safe = safe.replace(secret, "[REDACTED]")
        encoded = quote(secret, safe="")
        if encoded != secret:
            safe = safe.replace(encoded, "[REDACTED]")
    if redact_patterns:
        safe = _GENERIC_IR_KEY_RE.sub("[REDACTED]", safe)
    return safe


def _sanitize_error_text(text: str, *, limit: int = MAX_ERROR_MESSAGE_LEN) -> str:
    cleaned = _CONTROL_CHAR_GLOBAL_RE.sub(" ", text).strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:limit]}..."


def explain_http_error(status_code: int, body: str | bytes | dict | None, api_key: str | None = None) -> str:
    """Translate HTTP errors into actionable, secret-free diagnostics."""
    parsed: object = body
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="replace")
    if isinstance(body, str):
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = None

    err_obj = parsed.get("error") if isinstance(parsed, dict) else None
    code = ""
    raw_msg = ""
    if isinstance(err_obj, dict):
        if isinstance(err_obj.get("code"), str):
            code = _sanitize_error_text(
                redact_secret(err_obj["code"], api_key, redact_patterns=True),
                limit=64,
            )
        if isinstance(err_obj.get("message"), str):
            raw_msg = _sanitize_error_text(
                redact_secret(err_obj["message"], api_key, redact_patterns=True),
                limit=MAX_ERROR_MESSAGE_LEN,
            )

    if status_code == 401:
        summary = "IranRouter API error (HTTP 401): invalid or revoked API key."
    elif status_code == 403 and code == "model_plan_only":
        summary = (
            "IranRouter API error (HTTP 403, model_plan_only): drop ':free' from model IDs "
            "when using a pay-as-you-go key."
        )
    elif status_code == 403 and code == "model_not_in_free_tier":
        summary = (
            "IranRouter API error (HTTP 403, model_not_in_free_tier): this model is not included "
            "in the free plan."
        )
    elif status_code == 429:
        summary = "IranRouter API error (HTTP 429): rate limit or daily budget cap reached."
    elif raw_msg:
        summary = (
            f"IranRouter API error (HTTP {status_code}, {code}): {raw_msg}"
            if code
            else f"IranRouter API error (HTTP {status_code}): {raw_msg}"
        )
    else:
        summary = f"IranRouter API error (HTTP {status_code})."

    return _CONTROL_CHAR_GLOBAL_RE.sub(
        " ",
        redact_secret(summary, api_key, redact_patterns=True),
    ).strip()


@dataclass(frozen=True)
class IranRouterConfig:
    """Validated IranRouter configuration with redacted repr."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_FAST_MODEL_FREE
    timeout: float = DEFAULT_TIMEOUT_SECONDS

    def __repr__(self) -> str:
        return (
            "IranRouterConfig("
            "api_key='[REDACTED]', "
            f"base_url={self.base_url!r}, "
            f"model={self.model!r}, "
            f"timeout={self.timeout!r})"
        )


def load_config(environ: Mapping[str, str] | None = None) -> IranRouterConfig:
    """Load validated IranRouterConfig from environment variables."""
    env = os.environ if environ is None else environ
    api_key = validate_api_key(env.get("IRANROUTER_API_KEY"))
    base_url = normalize_base_url(env.get("IRANROUTER_BASE_URL"))
    raw_model = env.get("IRANROUTER_MODEL")
    model = (
        DEFAULT_FAST_MODEL_FREE
        if raw_model is None or not raw_model.strip()
        else validate_model_id(raw_model, field="IRANROUTER_MODEL")
    )
    raw_timeout = (env.get("IRANROUTER_TIMEOUT") or "").strip()
    if raw_timeout:
        try:
            timeout = validate_timeout(float(raw_timeout))
        except ValueError as exc:
            raise IranRouterConfigError("IRANROUTER_TIMEOUT must be a positive finite number.") from exc
    else:
        timeout = DEFAULT_TIMEOUT_SECONDS
    return IranRouterConfig(api_key=api_key, base_url=base_url, model=model, timeout=timeout)

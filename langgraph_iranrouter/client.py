"""Zero-dependency read-only helper for listing accessible IranRouter models."""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlparse

from langgraph_iranrouter.config import (
    DEFAULT_TIMEOUT_SECONDS,
    IranRouterError,
    explain_http_error,
    normalize_base_url,
    redact_secret,
    validate_api_key,
    validate_timeout,
)

MAX_RESPONSE_BYTES = 2 << 20  # 2 MiB
_SENSITIVE_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie"})


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block unsafe redirects and strip sensitive headers across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in newurl):
            raise IranRouterError("Refusing redirect URL with control characters.")
        resolved_new = urljoin(req.full_url, newurl)
        old_parsed = urlparse(req.full_url)
        new_parsed = urlparse(resolved_new)
        if new_parsed.scheme.lower() not in {"http", "https"}:
            raise IranRouterError("Refusing redirect to unsupported URL scheme.")
        if old_parsed.scheme.lower() == "https" and new_parsed.scheme.lower() != "https":
            raise IranRouterError("Refusing insecure HTTPS-to-HTTP redirect.")

        redirected = super().redirect_request(req, fp, code, msg, headers, resolved_new)
        if redirected is None:
            return None
        if old_parsed.netloc.lower() != new_parsed.netloc.lower():
            for key in [k for k in redirected.headers if k.lower() in _SENSITIVE_HEADERS]:
                redirected.headers.pop(key, None)
            for key in [k for k in redirected.unredirected_hdrs if k.lower() in _SENSITIVE_HEADERS]:
                redirected.unredirected_hdrs.pop(key, None)
        return redirected


def list_accessible_models(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    opener=None,
) -> list[str]:
    """Call GET /v1/models (zero token cost) and return sorted, unique model IDs."""
    resolved_key = validate_api_key(api_key if api_key is not None else os.environ.get("IRANROUTER_API_KEY"))
    resolved_url = normalize_base_url(
        base_url if base_url is not None else os.environ.get("IRANROUTER_BASE_URL")
    )
    resolved_timeout = validate_timeout(timeout)

    req = urllib.request.Request(
        f"{resolved_url}/models",
        headers={
            "Authorization": f"Bearer {resolved_key}",
            "Accept": "application/json",
        },
        method="GET",
    )

    if opener is None:
        safe_opener = urllib.request.build_opener(SafeRedirectHandler())

        def _default_open(request, req_timeout):
            return safe_opener.open(request, timeout=req_timeout)

        opener = _default_open

    try:
        with opener(req, resolved_timeout) as resp:
            body = resp.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        err_body = exc.read(8192) if exc.fp else b""
        raise IranRouterError(
            explain_http_error(exc.code, err_body, api_key=resolved_key),
            status_code=exc.code,
        ) from exc
    except (OSError, http.client.HTTPException, urllib.error.URLError) as exc:
        raise IranRouterError(
            redact_secret(str(exc), resolved_key, redact_patterns=True)
        ) from exc

    if len(body) > MAX_RESPONSE_BYTES:
        raise IranRouterError("API response exceeded maximum allowed size.")

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IranRouterError("Invalid JSON response from /models.") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise IranRouterError("Unexpected /models response format.")

    ids = {
        item["id"].strip()
        for item in payload["data"]
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
    }
    return sorted(ids)

"""Multi-model role profiles, safe conditional route resolution, and LLM factories for LangGraph."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph_iranrouter.config import (
    DEFAULT_FAST_MODEL_FREE,
    DEFAULT_FAST_MODEL_PAID,
    DEFAULT_REASONING_MODEL_PAID,
    DEFAULT_TIMEOUT_SECONDS,
    IranRouterConfigError,
    normalize_base_url,
    validate_api_key,
    validate_model_id,
    validate_timeout,
)

_PROTECTED_EXTRA_KEYS = frozenset({"api_key", "base_url", "openai_api_key", "openai_api_base"})
_VALID_ROLES = frozenset({"fast", "reasoning", "fallback"})
_ROUTE_CLEAN_RE = re.compile(r"^[\s\"'`*\-:;,.()\[\]{}]+|[\s\"'`*\-:;,.()\[\]{}]+$")


@dataclass(frozen=True)
class ModelProfile:
    """Role-based model mapping for multi-model LangGraph topologies on IranRouter."""

    fast: str = DEFAULT_FAST_MODEL_FREE
    reasoning: str = DEFAULT_FAST_MODEL_FREE
    fallback: str = DEFAULT_FAST_MODEL_FREE

    def __post_init__(self) -> None:
        object.__setattr__(self, "fast", validate_model_id(self.fast, field="fast model"))
        object.__setattr__(self, "reasoning", validate_model_id(self.reasoning, field="reasoning model"))
        object.__setattr__(self, "fallback", validate_model_id(self.fallback, field="fallback model"))

    @classmethod
    def for_plan(
        cls,
        plan: str = "free",
        *,
        fast: str | None = None,
        reasoning: str | None = None,
        fallback: str | None = None,
    ) -> ModelProfile:
        """Build a safe ModelProfile for 'free' or 'paid' (pay-as-you-go) IranRouter keys."""
        if not isinstance(plan, str):
            raise IranRouterConfigError("plan must be 'free' or 'paid'.")
        normalized_plan = plan.strip().lower()
        if normalized_plan == "free":
            return cls(
                fast=fast or DEFAULT_FAST_MODEL_FREE,
                reasoning=reasoning or DEFAULT_FAST_MODEL_FREE,
                fallback=fallback or DEFAULT_FAST_MODEL_FREE,
            )
        if normalized_plan in {"paid", "payg", "pay-as-you-go"}:
            profile = cls(
                fast=fast or DEFAULT_FAST_MODEL_PAID,
                reasoning=reasoning or DEFAULT_REASONING_MODEL_PAID,
                fallback=fallback or DEFAULT_FAST_MODEL_PAID,
            )
            for role_name in ("fast", "reasoning", "fallback"):
                model_id = getattr(profile, role_name)
                if model_id.endswith(":free"):
                    raise IranRouterConfigError(
                        f"{role_name} model '{model_id}' uses ':free' on a pay-as-you-go profile "
                        "(causes HTTP 403 model_plan_only). Drop ':free'."
                    )
            return profile
        raise IranRouterConfigError("plan must be 'free' or 'paid'.")

    def model_for_role(self, role: str) -> str:
        """Resolve model ID for 'fast', 'reasoning', or 'fallback'."""
        if not isinstance(role, str) or role not in _VALID_ROLES:
            allowed = ", ".join(sorted(_VALID_ROLES))
            raise IranRouterConfigError(f"Unknown role {role!r}. Expected one of: {allowed}.")
        return str(getattr(self, role))


class AllowedRoutes:
    """Whitelist guard for LLM-driven conditional edges in LangGraph."""

    def __init__(self, routes: Sequence[str], *, default: str) -> None:
        if not routes:
            raise IranRouterConfigError("routes must contain at least one target node.")
        cleaned_routes: list[str] = []
        for item in routes:
            name = validate_model_id(item, field="route name")
            if name not in cleaned_routes:
                cleaned_routes.append(name)
        if default not in cleaned_routes:
            raise IranRouterConfigError(f"default route {default!r} must be included in routes.")
        self._routes = tuple(cleaned_routes)
        self._lower_map = {r.lower(): r for r in self._routes}
        self._default = default

    @property
    def routes(self) -> tuple[str, ...]:
        return self._routes

    @property
    def default(self) -> str:
        return self._default

    def resolve(self, candidate: str | None) -> str:
        """Safely map raw LLM router text to a whitelisted node name, or return default."""
        if not isinstance(candidate, str):
            return self._default
        first_line = candidate.strip().splitlines()[0] if candidate.strip() else ""
        cleaned = _ROUTE_CLEAN_RE.sub("", first_line).strip()
        if not cleaned:
            return self._default
        if cleaned in self._routes:
            return cleaned
        lowered = cleaned.lower()
        if lowered in self._lower_map:
            return self._lower_map[lowered]
        # Token-level exact match fallback (e.g., "Route: technical")
        for token in re.split(r"[\s:;,/|>]+", lowered):
            tok = _ROUTE_CLEAN_RE.sub("", token)
            if tok in self._lower_map:
                return self._lower_map[tok]
        return self._default


def _check_extra_keys(extra: dict[str, Any]) -> None:
    overlap = _PROTECTED_EXTRA_KEYS.intersection(extra)
    if overlap:
        names = ", ".join(sorted(overlap))
        raise IranRouterConfigError(f"Pass {names} via explicit parameters, not extra kwargs.")


def build_graph_llm_kwargs(
    *,
    role: str = "fast",
    profile: ModelProfile | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    streaming: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    **extra: Any,
) -> dict[str, Any]:
    """Validate and build ChatOpenAI kwargs for a LangGraph node."""
    resolved_key = validate_api_key(api_key if api_key is not None else os.environ.get("IRANROUTER_API_KEY"))
    resolved_url = normalize_base_url(
        base_url if base_url is not None else os.environ.get("IRANROUTER_BASE_URL")
    )

    if model is not None and (not isinstance(model, str) or model.strip()):
        resolved_model = validate_model_id(model, field="model")
    elif profile is not None:
        resolved_model = profile.model_for_role(role)
    else:
        env_model = os.environ.get("IRANROUTER_MODEL")
        if env_model and env_model.strip():
            resolved_model = validate_model_id(env_model, field="IRANROUTER_MODEL")
        else:
            resolved_model = ModelProfile.for_plan("free").model_for_role(role)

    resolved_timeout = validate_timeout(timeout)
    _check_extra_keys(extra)

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": resolved_key,
        "base_url": resolved_url,
        "timeout": resolved_timeout,
        "streaming": bool(streaming),
    }

    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise IranRouterConfigError("temperature must be a number between 0 and 2.")
        if not math.isfinite(temperature) or temperature < 0 or temperature > 2:
            raise IranRouterConfigError("temperature must be a number between 0 and 2.")
        kwargs["temperature"] = float(temperature)

    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise IranRouterConfigError("max_tokens must be a positive integer.")
        kwargs["max_tokens"] = max_tokens

    kwargs.update(extra)
    return kwargs


def create_graph_llm(
    *,
    role: str = "fast",
    profile: ModelProfile | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    streaming: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    model_cls: Callable[..., Any] | None = None,
    **extra: Any,
) -> Any:
    """Create a ChatOpenAI instance configured for a specific LangGraph node role."""
    kwargs = build_graph_llm_kwargs(
        role=role,
        profile=profile,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
        timeout=timeout,
        **extra,
    )
    if model_cls is None:
        from langchain_openai import ChatOpenAI

        model_cls = ChatOpenAI
    return model_cls(**kwargs)


def build_embeddings_kwargs(
    *,
    model: str = "openai/text-embedding-3-small",
    api_key: str | None = None,
    base_url: str | None = None,
    check_embedding_ctx_length: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    **extra: Any,
) -> dict[str, Any]:
    """Validate and construct kwargs for OpenAIEmbeddings on IranRouter."""
    resolved_key = validate_api_key(api_key if api_key is not None else os.environ.get("IRANROUTER_API_KEY"))
    resolved_url = normalize_base_url(
        base_url if base_url is not None else os.environ.get("IRANROUTER_BASE_URL")
    )
    resolved_model = validate_model_id(model, field="embedding model ID")
    resolved_timeout = validate_timeout(timeout)
    _check_extra_keys(extra)

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": resolved_key,
        "base_url": resolved_url,
        "check_embedding_ctx_length": bool(check_embedding_ctx_length),
        "timeout": resolved_timeout,
    }
    kwargs.update(extra)
    return kwargs


def create_graph_embeddings(
    *,
    model: str = "openai/text-embedding-3-small",
    api_key: str | None = None,
    base_url: str | None = None,
    check_embedding_ctx_length: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    embeddings_cls: Callable[..., Any] | None = None,
    **extra: Any,
) -> Any:
    """Create an OpenAIEmbeddings instance pre-configured for IranRouter CRAG graphs."""
    kwargs = build_embeddings_kwargs(
        model=model,
        api_key=api_key,
        base_url=base_url,
        check_embedding_ctx_length=check_embedding_ctx_length,
        timeout=timeout,
        **extra,
    )
    if embeddings_cls is None:
        from langchain_openai import OpenAIEmbeddings

        embeddings_cls = OpenAIEmbeddings
    return embeddings_cls(**kwargs)

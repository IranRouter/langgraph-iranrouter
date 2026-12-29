"""Stateful LangGraph helpers, multi-model routers, loop guards, and CRAG utilities for IranRouter."""

from langgraph_iranrouter.client import SafeRedirectHandler, list_accessible_models
from langgraph_iranrouter.config import (
    DEFAULT_BASE_URL,
    DEFAULT_FAST_MODEL_FREE,
    DEFAULT_FAST_MODEL_PAID,
    DEFAULT_REASONING_MODEL_PAID,
    DEFAULT_TIMEOUT_SECONDS,
    IranRouterConfig,
    IranRouterConfigError,
    IranRouterError,
    explain_http_error,
    load_config,
    normalize_base_url,
    redact_secret,
    validate_api_key,
    validate_model_id,
    validate_timeout,
)
from langgraph_iranrouter.crag import (
    chunk_text,
    cosine_similarity,
    decide_crag_next_step,
    grade_retrieval,
    retrieve_top_k,
)
from langgraph_iranrouter.guards import (
    BudgetExceededError,
    StepBudget,
    sanitize_checkpoint_state,
)
from langgraph_iranrouter.routing import (
    AllowedRoutes,
    ModelProfile,
    build_embeddings_kwargs,
    build_graph_llm_kwargs,
    create_graph_embeddings,
    create_graph_llm,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_FAST_MODEL_FREE",
    "DEFAULT_FAST_MODEL_PAID",
    "DEFAULT_REASONING_MODEL_PAID",
    "DEFAULT_TIMEOUT_SECONDS",
    "AllowedRoutes",
    "BudgetExceededError",
    "IranRouterConfig",
    "IranRouterConfigError",
    "IranRouterError",
    "ModelProfile",
    "SafeRedirectHandler",
    "StepBudget",
    "build_embeddings_kwargs",
    "build_graph_llm_kwargs",
    "chunk_text",
    "cosine_similarity",
    "create_graph_embeddings",
    "create_graph_llm",
    "decide_crag_next_step",
    "explain_http_error",
    "grade_retrieval",
    "list_accessible_models",
    "load_config",
    "normalize_base_url",
    "redact_secret",
    "retrieve_top_k",
    "sanitize_checkpoint_state",
    "validate_api_key",
    "validate_model_id",
    "validate_timeout",
]

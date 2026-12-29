"""Loop/token budget guards and checkpoint secret sanitization for stateful LangGraph agents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph_iranrouter.config import (
    IranRouterConfigError,
    IranRouterError,
    redact_secret,
)

MAX_SANITIZE_DEPTH = 24


class BudgetExceededError(IranRouterError):
    """Raised when a LangGraph execution exceeds its configured step, tool, retry, or token budget."""


def _validate_positive_int(value: int, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IranRouterConfigError(f"{name} must be an integer.")
    if allow_zero and value < 0:
        raise IranRouterConfigError(f"{name} must be >= 0.")
    if not allow_zero and value <= 0:
        raise IranRouterConfigError(f"{name} must be > 0.")
    return value


def _read_counter(state: Mapping[str, Any], key: str) -> int:
    raw = state.get(key, 0)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise IranRouterConfigError(f"State counter {key!r} must be a non-negative integer.")
    return raw


@dataclass(frozen=True)
class StepBudget:
    """Deterministic guard against runaway cyclic loops and token burn in LangGraph."""

    max_steps: int = 8
    max_tool_calls: int = 5
    max_retries: int = 2
    max_total_tokens: int = 12_000

    def __post_init__(self) -> None:
        _validate_positive_int(self.max_steps, "max_steps")
        _validate_positive_int(self.max_tool_calls, "max_tool_calls", allow_zero=True)
        _validate_positive_int(self.max_retries, "max_retries", allow_zero=True)
        _validate_positive_int(self.max_total_tokens, "max_total_tokens")

    def check_state(self, state: Mapping[str, Any]) -> tuple[bool, str]:
        """Inspect a LangGraph state mapping and return (within_budget, status_reason)."""
        if not isinstance(state, Mapping):
            raise IranRouterConfigError("state must be a mapping.")
        steps = _read_counter(state, "step_count")
        tools = _read_counter(state, "tool_calls_count")
        retries = _read_counter(state, "retry_count")
        tokens = _read_counter(state, "total_tokens")

        if steps >= self.max_steps:
            return False, f"max_steps_exceeded ({steps}/{self.max_steps})"
        if tools > self.max_tool_calls:
            return False, f"max_tool_calls_exceeded ({tools}/{self.max_tool_calls})"
        if retries > self.max_retries:
            return False, f"max_retries_exceeded ({retries}/{self.max_retries})"
        if tokens > self.max_total_tokens:
            return False, f"max_total_tokens_exceeded ({tokens}/{self.max_total_tokens})"
        return True, "ok"

    def enforce(self, state: Mapping[str, Any]) -> None:
        """Raise BudgetExceededError if any configured cap has been reached."""
        ok, reason = self.check_state(state)
        if not ok:
            raise BudgetExceededError(f"LangGraph execution halted by StepBudget: {reason}", code=reason.split()[0])

    def route_or_end(
        self,
        state: Mapping[str, Any],
        next_node: str,
        *,
        end_node: str = "__end__",
    ) -> str:
        """Return next_node when within budget, otherwise terminate cleanly to end_node."""
        ok, _reason = self.check_state(state)
        return next_node if ok else end_node


def sanitize_checkpoint_state(
    value: Any,
    *,
    secrets: Sequence[str] = (),
    _depth: int = 0,
) -> Any:
    """Recursively redact ir-* keys and provided secrets before persisting state to SQLite/logs."""
    if _depth > MAX_SANITIZE_DEPTH:
        raise IranRouterConfigError("State nesting exceeded maximum sanitization depth.")

    if isinstance(value, str):
        cleaned = redact_secret(value, None, redact_patterns=True)
        for secret in secrets:
            if secret:
                cleaned = redact_secret(cleaned, secret, redact_patterns=False)
        return cleaned

    if isinstance(value, Mapping):
        return {
            sanitize_checkpoint_state(k, secrets=secrets, _depth=_depth + 1): sanitize_checkpoint_state(
                v, secrets=secrets, _depth=_depth + 1
            )
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [sanitize_checkpoint_state(item, secrets=secrets, _depth=_depth + 1) for item in value]

    if isinstance(value, tuple):
        return tuple(sanitize_checkpoint_state(item, secrets=secrets, _depth=_depth + 1) for item in value)

    return value

"""Blueprint 4: Resilient Bounded Tool-Calling Agent with Model Fallback.

Combines LangChain @tool functions inside a cyclic LangGraph StateGraph protected by
StepBudget (max_steps & max_tool_calls) and automatic fallback model retry.

Run:
    export IRANROUTER_API_KEY="ir-..."
    export IRANROUTER_PLAN="paid"  # or "free" with a tool-capable model
    python examples/04_resilient_tool_agent.py
"""

from __future__ import annotations

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from langgraph_iranrouter import (
    ModelProfile,
    StepBudget,
    create_graph_llm,
)

BUDGET = StepBudget(max_steps=6, max_tool_calls=4, max_retries=1, max_total_tokens=8_000)


@tool
def rial_to_toman(amount_rial: int) -> str:
    """Convert an integer Iranian Rial amount to Toman."""
    if amount_rial < 0:
        return "مبلغ نامعتبر است."
    return f"{amount_rial // 10:,} تومان"


@tool
def estimate_monthly_requests(daily_requests: int) -> str:
    """Calculate 30-day monthly request volume from daily request count."""
    if daily_requests < 0:
        return "تعداد نامعتبر است."
    return f"{daily_requests * 30:,} درخواست در ماه"


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int
    tool_calls_count: int
    used_fallback: bool


def main() -> None:
    plan = os.environ.get("IRANROUTER_PLAN", "free")
    profile = ModelProfile.for_plan(plan)
    tools = [rial_to_toman, estimate_monthly_requests]
    tool_map = {t.name: t for t in tools}

    primary_llm = create_graph_llm(role="reasoning", profile=profile, temperature=0.0, max_tokens=350).bind_tools(
        tools
    )
    fallback_llm = create_graph_llm(role="fallback", profile=profile, temperature=0.0, max_tokens=350).bind_tools(
        tools
    )

    def agent_node(state: AgentState) -> dict:
        used_fb = state.get("used_fallback", False)
        try:
            ai_msg = primary_llm.invoke(state["messages"])
        except Exception:  # noqa: BLE001 — intentional fallback to secondary IranRouter model
            ai_msg = fallback_llm.invoke(state["messages"])
            used_fb = True
        return {
            "messages": [ai_msg],
            "step_count": state.get("step_count", 0) + 1,
            "used_fallback": used_fb,
        }

    def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        outputs: list[ToolMessage] = []
        for call in tool_calls:
            fn = tool_map.get(call["name"])
            obs = f"ابزار ناشناخته: {call['name']}" if fn is None else str(fn.invoke(call["args"]))
            outputs.append(ToolMessage(content=obs, tool_call_id=call["id"]))
        return {
            "messages": outputs,
            "step_count": state["step_count"] + 1,
            "tool_calls_count": state.get("tool_calls_count", 0) + len(outputs),
        }

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        has_calls = bool(getattr(last, "tool_calls", None))
        if not has_calls:
            return END
        return BUDGET.route_or_end(state, "tools", end_node=END)

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    app = builder.compile()
    final = app.invoke(
        {
            "messages": [
                HumanMessage(
                    content="اگر روزانه ۱۵۰۰ درخواست داشته باشیم در ماه چند درخواست می‌شود و ۴٬۵۰۰٬۰۰۰ ریال چند تومان است؟"
                )
            ],
            "step_count": 0,
            "tool_calls_count": 0,
            "used_fallback": False,
        }
    )
    print(f"[Steps={final['step_count']} ToolCalls={final['tool_calls_count']} Fallback={final['used_fallback']}]")
    print(final["messages"][-1].content)


if __name__ == "__main__":
    main()

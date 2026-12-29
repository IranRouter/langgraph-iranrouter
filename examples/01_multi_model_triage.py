"""Blueprint 1: Multi-Model Customer Support Triage Graph on IranRouter.

Routes incoming Persian requests using a fast/cheap classifier node ('fast' role)
to specialized worker nodes ('reasoning' for technical debugging, 'fast' for billing/FAQ)
while enforcing AllowedRoutes and StepBudget.

Run:
    export IRANROUTER_API_KEY="ir-..."
    export IRANROUTER_PLAN="free"   # or "paid" for topped-up wallet keys
    python examples/01_multi_model_triage.py
"""

from __future__ import annotations

import os
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_iranrouter import (
    AllowedRoutes,
    ModelProfile,
    StepBudget,
    create_graph_llm,
    sanitize_checkpoint_state,
)

ROUTE_GUARD = AllowedRoutes(["billing", "technical", "general"], default="general")
BUDGET = StepBudget(max_steps=5, max_tool_calls=0, max_retries=1, max_total_tokens=6_000)


class SupportState(TypedDict):
    question: str
    route: str
    answer: str
    model_used: str
    step_count: int


def build_triage_graph(profile: ModelProfile):
    fast_llm = create_graph_llm(role="fast", profile=profile, temperature=0.0, max_tokens=60)
    tech_llm = create_graph_llm(role="reasoning", profile=profile, temperature=0.2, max_tokens=450)
    general_llm = create_graph_llm(role="fast", profile=profile, temperature=0.2, max_tokens=350)

    def triage_node(state: SupportState) -> dict:
        prompt = (
            "پیام کاربر را فقط در یکی از سه دسته زیر قرار بده و تنها همان یک کلمه انگلیسی را برگردان:\n"
            "billing | technical | general\n\n"
            f"پیام: {state['question']}"
        )
        raw = str(fast_llm.invoke(prompt).content)
        chosen = ROUTE_GUARD.resolve(raw)
        return {"route": chosen, "step_count": state.get("step_count", 0) + 1}

    def billing_node(state: SupportState) -> dict:
        prompt = (
            "تو کارشناس مالی ایران روتر هستی. با لحن محترمانه و دقیق درباره پرداخت ریالی، "
            "شارژ کیف پول یا خطای پسوند :free راهنمایی کن:\n"
            f"{state['question']}"
        )
        msg = general_llm.invoke(prompt)
        return {
            "answer": str(msg.content),
            "model_used": profile.model_for_role("fast"),
            "step_count": state["step_count"] + 1,
        }

    def technical_node(state: SupportState) -> dict:
        prompt = (
            "تو معمار ارشد سیستم در ایران روتر هستی. راه‌حل دقیق فنی و نمونه تنظیمات ارائه بده:\n"
            f"{state['question']}"
        )
        msg = tech_llm.invoke(prompt)
        return {
            "answer": str(msg.content),
            "model_used": profile.model_for_role("reasoning"),
            "step_count": state["step_count"] + 1,
        }

    def general_node(state: SupportState) -> dict:
        msg = general_llm.invoke(f"به فارسی کوتاه و دقیق پاسخ بده:\n{state['question']}")
        return {
            "answer": str(msg.content),
            "model_used": profile.model_for_role("fast"),
            "step_count": state["step_count"] + 1,
        }

    def select_specialist(state: SupportState) -> str:
        target = ROUTE_GUARD.resolve(state.get("route"))
        return BUDGET.route_or_end(state, target, end_node=END)

    graph = StateGraph(SupportState)
    graph.add_node("triage", triage_node)
    graph.add_node("billing", billing_node)
    graph.add_node("technical", technical_node)
    graph.add_node("general", general_node)

    graph.add_edge(START, "triage")
    graph.add_conditional_edges(
        "triage",
        select_specialist,
        {"billing": "billing", "technical": "technical", "general": "general", END: END},
    )
    graph.add_edge("billing", END)
    graph.add_edge("technical", END)
    graph.add_edge("general", END)
    return graph.compile()


def main() -> None:
    plan = os.environ.get("IRANROUTER_PLAN", "free")
    profile = ModelProfile.for_plan(plan)
    app = build_triage_graph(profile)

    result = app.invoke(
        {
            "question": "کیف پولم را ریالی شارژ کردم اما روی مدل deepseek:free خطای 403 می‌گیرم، چطور رفعش کنم؟",
            "route": "",
            "answer": "",
            "model_used": "",
            "step_count": 0,
        }
    )
    safe_result = sanitize_checkpoint_state(result)
    print(f"[Route: {safe_result['route']} | Model: {safe_result['model_used']}]")
    print(safe_result["answer"])


if __name__ == "__main__":
    main()

"""Blueprint 3: Human-in-the-Loop Approval Graph with Checkpointing.

Prepares a sensitive financial/account action with an IranRouter LLM node, pauses execution
at a checkpoint via interrupt_before=['execute_action'], sanitizes state before inspection,
and resumes cleanly only after human confirmation.

Run:
    export IRANROUTER_API_KEY="ir-..."
    python examples/03_human_in_the_loop.py
"""

from __future__ import annotations

import os
import uuid
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langgraph_iranrouter import (
    ModelProfile,
    create_graph_llm,
    sanitize_checkpoint_state,
)


class ApprovalState(TypedDict):
    request: str
    draft_plan: str
    approved: bool
    result: str
    step_count: int


def main() -> None:
    plan = os.environ.get("IRANROUTER_PLAN", "free")
    auto_approve = os.environ.get("AUTO_APPROVE_DEMO", "true").lower() == "true"
    profile = ModelProfile.for_plan(plan)
    llm = create_graph_llm(role="fast", profile=profile, temperature=0.0, max_tokens=220)

    def draft_action_node(state: ApprovalState) -> dict:
        prompt = (
            "برای درخواست حساس زیر یک خلاصه اقدام ۲ خطی به فارسی بنویس تا مدیر قبل از اجرا تأیید کند:\n"
            f"{state['request']}"
        )
        summary = str(llm.invoke(prompt).content)
        return sanitize_checkpoint_state(
            {"draft_plan": summary, "step_count": state.get("step_count", 0) + 1}
        )

    def execute_action_node(state: ApprovalState) -> dict:
        if not state.get("approved"):
            return {"result": "لغو شد: عملیات بدون تأیید مدیر اجرا نمی‌شود.", "step_count": state["step_count"] + 1}
        return {
            "result": "انجام شد: عملیات پس از تأیید انسانی با موفقیت ثبت گردید.",
            "step_count": state["step_count"] + 1,
        }

    builder = StateGraph(ApprovalState)
    builder.add_node("draft_action", draft_action_node)
    builder.add_node("execute_action", execute_action_node)
    builder.add_edge(START, "draft_action")
    builder.add_edge("draft_action", "execute_action")
    builder.add_edge("execute_action", END)

    # Swap InMemorySaver() with SqliteSaver.from_conn_string("checkpoints.sqlite") in production
    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer, interrupt_before=["execute_action"])

    config = {"configurable": {"thread_id": f"hitl-{uuid.uuid4().hex[:8]}"}}
    graph.invoke(
        {
            "request": "افزایش سقف بودجه روزانه پروژه پشتیبانی به ۵٬۰۰۰٬۰۰۰ ریال",
            "draft_plan": "",
            "approved": False,
            "result": "",
            "step_count": 0,
        },
        config=config,
    )

    snapshot = graph.get_state(config)
    safe_values = sanitize_checkpoint_state(dict(snapshot.values))
    print("=== گراف متوقف شد (در انتظار تأیید انسان) ===")
    print("گره بعدی:", snapshot.next)
    print("پیشنهاد ایجنت:\n", safe_values["draft_plan"])

    graph.update_state(config, {"approved": auto_approve})
    final_state = graph.invoke(Command(resume="reviewed"), config=config)
    print("\n=== نتیجه نهایی پس از ادامه از Checkpoint ===")
    print(final_state["result"])


if __name__ == "__main__":
    main()

"""Blueprint 2: Self-Correcting Persian RAG (Corrective RAG / CRAG) with LangGraph.

Retrieves top-k Persian chunks via IranRouter embeddings, grades cosine relevance,
rewrites ambiguous queries up to max_retries=2, and generates a grounded Persian answer.

Run:
    export IRANROUTER_API_KEY="ir-..."
    export IRANROUTER_PLAN="free"
    python examples/02_corrective_rag_persian.py
"""

from __future__ import annotations

import os
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_iranrouter import (
    ModelProfile,
    chunk_text,
    create_graph_embeddings,
    create_graph_llm,
    decide_crag_next_step,
    grade_retrieval,
    retrieve_top_k,
)

PERSIAN_KNOWLEDGE_BASE = """
ایران روتر (iranrouter.com) درگاه یکپارچه API هوش مصنوعی برای توسعه‌دهندگان ایرانی است که با یک کلید ir- و پرداخت ریالی دسترسی به بیش از ۵۷۰ مدل را فراهم می‌کند.
برای اتصال کتابخانه‌های سازگار با OpenAI مانند LangChain و LangGraph، نشانی پایه باید دقیقاً https://iranrouter.com/v1 باشد.
نشانی https://iranrouter.com/anthropic مخصوص ابزارهایی مانند Claude Code است و نباید در ChatOpenAI استفاده شود.
در کلیدهای پلن رایگان از مدل‌های دارای پسوند :free مانند deepseek/deepseek-v4-flash:free استفاده کنید.
در کلیدهای شارژشده (پرداخت به ازای مصرف) حتماً پسوند :free را حذف کنید تا خطای 403 model_plan_only رخ ندهد.
در LangGraph برای جلوگیری از حلقه بی‌نهایت ایجنت، همیشه سقف گام (StepBudget) و سقف بازنویسی پرسش را فعال نگه دارید.
"""

MAX_REWRITES = 2


class CragState(TypedDict):
    original_question: str
    active_query: str
    retrieved_chunks: list[str]
    top_score: float
    is_relevant: bool
    retry_count: int
    step_count: int
    answer: str


def main() -> None:
    plan = os.environ.get("IRANROUTER_PLAN", "free")
    embed_model = os.environ.get("IRANROUTER_EMBED_MODEL", "openai/text-embedding-3-small")
    profile = ModelProfile.for_plan(plan)

    chunks = chunk_text(PERSIAN_KNOWLEDGE_BASE, chunk_size=210, overlap=35)
    embeddings = create_graph_embeddings(model=embed_model)
    doc_vectors = embeddings.embed_documents(chunks)
    llm = create_graph_llm(role="fast", profile=profile, temperature=0.0, max_tokens=350)

    def retrieve_node(state: CragState) -> dict:
        q_vec = embeddings.embed_query(state["active_query"])
        hits = retrieve_top_k(q_vec, chunks, doc_vectors, k=2)
        grade = grade_retrieval(hits, min_top_score=0.38, min_avg_score=0.28)
        return {
            "retrieved_chunks": [doc for doc, _score in hits],
            "top_score": grade["top_score"],
            "is_relevant": grade["is_relevant"],
            "step_count": state.get("step_count", 0) + 1,
        }

    def rewrite_query_node(state: CragState) -> dict:
        prompt = (
            "این پرسش را برای جستجوی معنایی در مستندات فنی ایران روتر دقیق‌تر و واضح‌تر بازنویسی کن. "
            "فقط جمله بازنویسی‌شده فارسی را برگردان:\n"
            f"{state['active_query']}"
        )
        improved = str(llm.invoke(prompt).content).strip() or state["active_query"]
        return {
            "active_query": improved,
            "retry_count": state.get("retry_count", 0) + 1,
            "step_count": state["step_count"] + 1,
        }

    def generate_node(state: CragState) -> dict:
        context = "\n---\n".join(state["retrieved_chunks"])
        prompt = (
            "فقط بر اساس منابع زیر به فارسی پاسخ دقیق بده. اگر در منابع نبود، بگو در مستندات یافت نشد.\n\n"
            f"منابع:\n{context}\n\nپرسش: {state['original_question']}"
        )
        reply = str(llm.invoke(prompt).content)
        return {"answer": reply, "step_count": state["step_count"] + 1}

    def route_after_grade(state: CragState) -> str:
        return decide_crag_next_step(
            is_relevant=state["is_relevant"],
            retry_count=state.get("retry_count", 0),
            max_retries=MAX_REWRITES,
        )

    builder = StateGraph(CragState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("rewrite", rewrite_query_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        route_after_grade,
        {"rewrite": "rewrite", "generate": "generate"},
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", END)

    graph = builder.compile()
    question = "در LangGraph چه آدرسی باید به ایران روتر بدهیم؟"
    out = graph.invoke(
        {
            "original_question": question,
            "active_query": question,
            "retrieved_chunks": [],
            "top_score": 0.0,
            "is_relevant": False,
            "retry_count": 0,
            "step_count": 0,
            "answer": "",
        }
    )
    print(f"[CRAG steps={out['step_count']} rewrites={out['retry_count']} top_score={out['top_score']}]")
    print(out["answer"])


if __name__ == "__main__":
    main()

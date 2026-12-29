<p align="center">
  <img src="./assets/icon.svg" width="60" height="60" alt="IranRouter LangGraph icon">
</p>

<h1 align="center">langgraph-iranrouter</h1>

<p align="center">
  <strong>ایجنت‌های چندمدلی، گارد حلقه و بودجه و RAG خوداصلاح‌گر فارسی با LangGraph روی درگاه ایران روتر (<a href="https://iranrouter.com/fa">iranrouter.com</a>)</strong><br>
  Stateful multi-model routers, loop/budget guards, checkpoint redaction, and Corrective RAG blueprints for <a href="https://iranrouter.com/en">IranRouter</a>.
</p>

<p align="center">
  <img src="./assets/banner.svg" alt="langgraph-iranrouter banner" width="100%">
</p>

---

<div dir="rtl">

## راهنمای فارسی

پکیج **`langgraph-iranrouter`** یک هسته صفر-وابستگی همراه با ۴ الگوی عملی **LangGraph** برای اتصال امن به درگاه **ایران روتر** ([iranrouter.com](https://iranrouter.com/fa)) با یک کلید `ir-` و پرداخت ریالی است:

- **`ModelProfile` و `AllowedRoutes`:** تفکیک نقش‌های `fast`، `reasoning` و `fallback` با تشخیص خودکار پلن رایگان (`:free`) و پرداخت به ازای مصرف + جلوگیری از پرش به گره‌های نامعتبر.
- **`StepBudget` و `sanitize_checkpoint_state`:** مهار حلقه‌های بی‌نهایت (`max_steps`، `max_tool_calls`، `max_retries`، `max_total_tokens`) و سانسور خودکار کلیدهای `ir-` پیش از ذخیره وضعیت در Checkpointer.
- **هسته Corrective RAG فارسی (`crag.py`):** تکه‌بندی، شباهت کسینوسی، ارزیابی ارتباط و بازنویسی محدود پرسش بدون نیاز به دیتابیس برداری خارجی.

### الگوهای آماده در `examples/`

1. [`examples/01_multi_model_triage.py`](./examples/01_multi_model_triage.py) — مسیریاب چندمدلی پشتیبانی
2. [`examples/02_corrective_rag_persian.py`](./examples/02_corrective_rag_persian.py) — گراف RAG خوداصلاح‌گر فارسی (CRAG)
3. [`examples/03_human_in_the_loop.py`](./examples/03_human_in_the_loop.py) — توقف و تأیید انسانی (Human-in-the-Loop) با Checkpointer
4. [`examples/04_resilient_tool_agent.py`](./examples/04_resilient_tool_agent.py) — ایجنت ابزارمحور مقاوم با مدل جایگزین

</div>

---

## Architecture & Flow Diagrams

<p align="center">
  <img src="./assets/state-graph-architecture.svg" alt="Stateful Graph Architecture" width="100%">
</p>

<p align="center">
  <img src="./assets/crag-flow.svg" alt="Corrective RAG Flow" width="100%">
</p>

<p align="center">
  <img src="./assets/hitl-checkpoint.svg" alt="Human in the Loop Checkpoint Flow" width="100%">
</p>

<p align="center">
  <img src="./assets/langchain-vs-langgraph.svg" alt="LangChain vs LangGraph Matrix" width="100%">
</p>

## Quickstart

```bash
pip install -e ".[langgraph]"
export IRANROUTER_API_KEY="ir-..."
python examples/01_multi_model_triage.py
```

## Offline Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](./LICENSE) — © 2026 IranRouter | ایران روتر ([iranrouter.com](https://iranrouter.com))

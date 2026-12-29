<p align="center">
  <img src="./assets/icon.svg" width="60" height="60" alt="IranRouter LangGraph icon">
</p>

<h1 align="center">langgraph-iranrouter</h1>

<p align="center">
  <strong>ایجنت‌های چندمدلی، گارد حلقه و بودجه و RAG خوداصلاح‌گر فارسی با LangGraph روی درگاه ایران روتر (<a href="https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langgraph-iranrouter">iranrouter.com</a>)</strong><br>
  Stateful multi-model routers, loop/budget guards, checkpoint redaction, and Persian Corrective RAG blueprints for <a href="https://iranrouter.com/en?utm_source=github&utm_medium=readme&utm_campaign=langgraph-iranrouter">IranRouter</a>.
</p>

<p align="center">
  <a href="https://iranrouter.github.io/langgraph-iranrouter/"><img alt="Interactive Docs" src="https://img.shields.io/badge/Docs-iranrouter.github.io-27457f?style=flat-square"></a>
  <a href="https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langgraph-iranrouter"><img alt="Official Site" src="https://img.shields.io/badge/Official-iranrouter.com-c7682b?style=flat-square"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-101829?style=flat-square">
  <img alt="Zero Core Dependencies" src="https://img.shields.io/badge/Core_Deps-Zero-176b43?style=flat-square">
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-465268?style=flat-square">
</p>

<p align="center">
  <a href="#فارسی">راهنمای فارسی</a> ·
  <a href="#english">English Guide</a> ·
  <a href="https://iranrouter.github.io/langgraph-iranrouter/">کدساز تعاملی (GitHub Pages)</a>
</p>

<p align="center">
  <img src="./assets/banner.svg" alt="langgraph-iranrouter banner" width="100%">
</p>

---

<div dir="rtl" id="فارسی">

## راهنمای فارسی

پکیج **`langgraph-iranrouter`** یک هسته صفر-وابستگی همراه با ۴ الگوی عملی **LangGraph** برای ساخت ایجنت‌های حالت‌دار (Stateful)، مسیریابی چندمدلی، توقف و تأیید انسانی (Human-in-the-Loop) و **Corrective RAG فارسی** روی درگاه رسمی **ایران روتر** ([iranrouter.com](https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langgraph-iranrouter)) با یک کلید `ir-` و پرداخت ریالی است.

> تنها وب‌سایت رسمی برند ایران روتر [iranrouter.com](https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langgraph-iranrouter) است.

### چرا `langgraph-iranrouter`؟

| ویژگی | توضیح |
| --- | --- |
| **`ModelProfile` آگاه به پلن** | تفکیک نقش‌های `fast`، `reasoning` و `fallback`؛ در پلن پرداخت به ازای مصرف (`paid`) از ارسال اشتباهی پسوند `:free` (خطای `403 model_plan_only`) جلوگیری می‌کند. |
| **`AllowedRoutes` ضد تزریق مسیر** | خروجی متنی مدل روتر را فقط به لیست سفید گره‌های مجاز نگاشت می‌کند تا ایجنت هیچ‌گاه به گره نامعتبر یا تزریق‌شده نپرد. |
| **`StepBudget` مهار حلقه بی‌نهایت** | سقف قطعی `max_steps`، `max_tool_calls`، `max_retries` و `max_total_tokens` برای پایان امن گراف‌های چرخه‌ای و جلوگیری از سوختن توکن. |
| **`sanitize_checkpoint_state`** | سانسور بازگشتی کلیدهای `ir-` (خام و URL-encoded) از دیکشنری‌ها، لیست‌ها و تاپل‌ها پیش از ذخیره در SQLite یا لاگ. |
| **هسته Corrective RAG فارسی (`crag.py`)** | توابع `chunk_text`، `cosine_similarity`، `retrieve_top_k`، `grade_retrieval` و `decide_crag_next_step` بدون نیاز به دیتابیس برداری خارجی. |
| **هسته صفر-وابستگی و تست آفلاین** | بدون وابستگی اجباری در هسته؛ تمام تست‌های CI کاملاً آفلاین و بدون مصرف توکن اجرا می‌شوند. |

### الگوهای آماده در `examples/`

| فایل | سناریو |
| --- | --- |
| [`examples/01_multi_model_triage.py`](./examples/01_multi_model_triage.py) | مسیریاب چندمدلی پشتیبانی (`fast` برای دسته‌بندی و مالی، `reasoning` برای فنی) با `AllowedRoutes` و `StepBudget` |
| [`examples/02_corrective_rag_persian.py`](./examples/02_corrective_rag_persian.py) | گراف RAG خوداصلاح‌گر فارسی (CRAG) با ارزیابی ارتباط و بازنویسی محدود پرسش |
| [`examples/03_human_in_the_loop.py`](./examples/03_human_in_the_loop.py) | توقف در گره حساس (`interrupt_before`)، سانسور وضعیت و ادامه پس از تأیید مدیر با Checkpointer |
| [`examples/04_resilient_tool_agent.py`](./examples/04_resilient_tool_agent.py) | ایجنت ابزارمحور مقاوم با حلقه محدودشده (`StepBudget`) و مدل جایگزین (`fallback`) |

### نصب و شروع سریع

```bash
# نصب هسته + پیش‌نیازهای LangGraph و Checkpointer
pip install -e ".[langgraph]"

# تنظیم کلید از https://iranrouter.com
export IRANROUTER_API_KEY="ir-..."
export IRANROUTER_PLAN="free"   # برای کلید شارژشده روی "paid" بگذارید
python examples/01_multi_model_triage.py
```

```python
from langgraph_iranrouter import AllowedRoutes, ModelProfile, StepBudget, create_graph_llm

profile = ModelProfile.for_plan("free")  # یا "paid" برای کلید پرداخت به ازای مصرف
fast_llm = create_graph_llm(role="fast", profile=profile, temperature=0.0)
reasoning_llm = create_graph_llm(role="reasoning", profile=profile, temperature=0.2)

routes = AllowedRoutes(["billing", "technical", "general"], default="general")
budget = StepBudget(max_steps=6, max_tool_calls=4, max_retries=2, max_total_tokens=8_000)
```

> **نکته کلیدی درباره پلن و آدرس پایه:**
> - نشانی پایه در LangGraph (`ChatOpenAI` و `OpenAIEmbeddings`) همیشه `https://iranrouter.com/v1` است (نه `/anthropic`).
> - روی کلید **پلن رایگان** از `ModelProfile.for_plan("free")` استفاده کنید (`:free`).
> - روی کلید **پرداخت به ازای مصرف** از `ModelProfile.for_plan("paid")` استفاده کنید تا پسوند `:free` حذف شود و خطای `403 model_plan_only` رخ ندهد.

### صفحه تعاملی و کدساز آنلاین

برای ساخت کد آماده هر ۴ الگوی LangGraph، شبیه‌ساز `StepBudget` و مشاهده نمودارهای معماری به صفحه زیر سر بزنید:
**[https://iranrouter.github.io/langgraph-iranrouter/](https://iranrouter.github.io/langgraph-iranrouter/)**

</div>

---

<div id="english">

## English Guide

**`langgraph-iranrouter`** provides zero-core-dependency LangGraph helpers, plan-aware multi-model profiles (`fast` / `reasoning` / `fallback`), whitelist route guards (`AllowedRoutes`), deterministic loop/token caps (`StepBudget`), recursive checkpoint secret sanitization (`sanitize_checkpoint_state`), and pure-Python Corrective RAG utilities for **[IranRouter](https://iranrouter.com/en?utm_source=github&utm_medium=readme&utm_campaign=langgraph-iranrouter)** (`iranrouter.com`).

> `https://iranrouter.com` is the sole official IranRouter website.

### Architecture & Flow Diagrams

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

### Quickstart

```bash
pip install -e ".[langgraph]"
export IRANROUTER_API_KEY="ir-..."
export IRANROUTER_PLAN="free"   # or "paid" for pay-as-you-go keys
python examples/01_multi_model_triage.py
```

### Offline Verification (Zero API Cost)

```bash
python3 -m py_compile langgraph_iranrouter/*.py examples/*.py tests/*.py
python3 -m unittest discover -s tests -v
ruff check langgraph_iranrouter examples tests
```

### Related IranRouter Open-Source Projects

- [IranRouter Portal](https://iranrouter.github.io/) — Browse all open-source repositories
- [IranRouter/langchain-iranrouter](https://iranrouter.github.io/langchain-iranrouter/) — Drop-in LangChain helpers, LCEL & minimal Persian RAG
- [IranRouter/examples](https://github.com/IranRouter/examples) — Python, Node.js, and Go SDK examples
- [IranRouter/ai-coding-setup](https://iranrouter.github.io/ai-coding-setup/) — Cursor, Claude Code, opencode, Codex & Cline configs
- [IranRouter/telegram-ai-bot-template](https://github.com/IranRouter/telegram-ai-bot-template) — Production-ready Telegram AI assistant template
- [IranRouter/awesome-ai-iran](https://iranrouter.github.io/awesome-ai-iran/) — Curated list of Persian & Iranian AI resources
- [IranRouter/n8n-nodes-iranrouter](https://github.com/IranRouter/n8n-nodes-iranrouter) — Community n8n node for IranRouter

### License

[MIT](./LICENSE) — © 2026 IranRouter | ایران روتر ([iranrouter.com](https://iranrouter.com))

</div>

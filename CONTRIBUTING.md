# Contributing to `langgraph-iranrouter`

Thank you for helping improve the open-source LangGraph integration for **IranRouter (ایران روتر)**.

## Rules & Conventions

1. **Test-Driven Changes:** Add offline unit tests in `tests/test_langgraph_iranrouter.py` for every bug fix or feature. Tests must never call paid API endpoints.
2. **Zero Runtime Dependencies:** Keep the core `langgraph_iranrouter` package zero-dependency (standard library only). Optional packages (`langgraph`, `langgraph-checkpoint-sqlite`, `langchain-openai`, `langchain-core`, `pydantic`) belong under `[project.optional-dependencies]`.
3. **Security Hygiene:**
   - Never commit real `ir-` API keys or `.env` files.
   - Always validate URLs (`normalize_base_url`), keys (`validate_api_key`), model IDs (`validate_model_id`), and timeouts (`validate_timeout`).
   - Protect cyclic LangGraph loops with `StepBudget`, whitelist dynamic routing with `AllowedRoutes`, and sanitize checkpoint state with `sanitize_checkpoint_state`.
4. **Persian Spelling:** Always write **«ایران روتر»** with a regular space (never a ZWNJ).
5. **Visual Assets:** Keep all SVGs valid XML with no `<script>` tags and no external `http://` or `https://` URLs, and mirror diagrams into `site/assets/` for GitHub Pages.

## Local Checks

```bash
python3 -m py_compile langgraph_iranrouter/*.py examples/*.py tests/*.py
python3 -m unittest discover -s tests -v
ruff check langgraph_iranrouter examples tests
```

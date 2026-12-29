"""Offline TDD test suite for langgraph_iranrouter, security guards, CRAG, visuals, and site."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import unittest
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langgraph_iranrouter import (
    DEFAULT_BASE_URL,
    DEFAULT_FAST_MODEL_FREE,
    DEFAULT_FAST_MODEL_PAID,
    DEFAULT_REASONING_MODEL_PAID,
    AllowedRoutes,
    BudgetExceededError,
    IranRouterConfigError,
    IranRouterError,
    ModelProfile,
    SafeRedirectHandler,
    StepBudget,
    build_embeddings_kwargs,
    build_graph_llm_kwargs,
    chunk_text,
    cosine_similarity,
    create_graph_embeddings,
    create_graph_llm,
    decide_crag_next_step,
    explain_http_error,
    grade_retrieval,
    list_accessible_models,
    load_config,
    normalize_base_url,
    retrieve_top_k,
    sanitize_checkpoint_state,
    validate_api_key,
    validate_model_id,
    validate_timeout,
)

BAD_BRAND_RE = re.compile("ایران[\u200c\u200d\u200e\u200f]+روتر|ایرانروتر")
REAL_IR_KEY_RE = re.compile(r"\bir-[A-Za-z0-9_-]{20,}\b")


class FakeHTTPResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200):
        super().__init__(body)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False


class ConfigAndSecurityTests(unittest.TestCase):
    def test_normalize_base_url_enforces_https_ports_and_traversal(self):
        self.assertEqual(normalize_base_url(None), DEFAULT_BASE_URL)
        self.assertEqual(normalize_base_url("https://iranrouter.com/v1///"), DEFAULT_BASE_URL)
        self.assertEqual(normalize_base_url("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080/v1")
        self.assertEqual(normalize_base_url("http://localhost:8080/v1"), "http://localhost:8080/v1")
        self.assertEqual(normalize_base_url("http://[::1]:8080/v1"), "http://[::1]:8080/v1")

        for bad in (
            "http://iranrouter.com/v1",
            "ftp://iranrouter.com/v1",
            "https://user:pass@iranrouter.com/v1",
            "https://iranrouter.com/v1?x=1",
            "https://iranrouter.com/v1#frag",
            "https://iranrouter.com/v1\r\n",
            "https://iranrouter.com\\@evil.com/v1",
            "https://iranrouter.com/v1/chat/completions",
            "https://iranrouter.com/v1/embeddings",
            "https://iranrouter.com/anthropic",
            "https://iranrouter.com",
            "https://iranrouter.com:99999/v1",
            "https://iranrouter.com/foo/../v1",
            "https://iranrouter.com/v1/.",
            "https://iran router.com/v1",
        ):
            with self.assertRaises(IranRouterConfigError, msg=bad):
                normalize_base_url(bad)

    def test_validate_api_key_timeout_and_model_id(self):
        self.assertEqual(validate_api_key("ir-unit-key"), "ir-unit-key")
        for bad_key in ("", "   ", "ir-a b", "ir-a\r\nX: 1", "sk-wrong"):
            with self.assertRaises(IranRouterConfigError, msg=bad_key):
                validate_api_key(bad_key)

        self.assertEqual(validate_timeout(30), 30.0)
        for bad_t in (True, False, 0, -5, float("nan"), float("inf"), "30"):
            with self.assertRaises(IranRouterConfigError, msg=str(bad_t)):
                validate_timeout(bad_t)  # type: ignore[arg-type]

        self.assertEqual(validate_model_id("deepseek/deepseek-v4-flash"), "deepseek/deepseek-v4-flash")
        for bad_m in ("", "  ", "bad\nmodel", "x" * 205, 42):
            with self.assertRaises(IranRouterConfigError, msg=str(bad_m)):
                validate_model_id(bad_m)  # type: ignore[arg-type]

    def test_load_config_and_explain_http_error_redact_secrets(self):
        secret = "ir-hidden-config-key-123456"
        with mock.patch.dict(
            os.environ,
            {
                "IRANROUTER_API_KEY": secret,
                "IRANROUTER_BASE_URL": "https://iranrouter.com/v1",
                "IRANROUTER_TIMEOUT": "22.5",
            },
            clear=True,
        ):
            cfg = load_config()
        self.assertEqual(cfg.model, DEFAULT_FAST_MODEL_FREE)
        self.assertEqual(cfg.timeout, 22.5)
        self.assertNotIn(secret, repr(cfg))

        boundary_secret = "ir-secret-on-boundary-999"
        body = json.dumps({"error": {"code": "upstream_err", "message": "x" * 405 + boundary_secret}})
        explained = explain_http_error(500, body, api_key=boundary_secret)
        self.assertNotIn(boundary_secret[:8], explained)
        self.assertIn("[REDACTED]", explained)
        self.assertIn("model_plan_only", explain_http_error(403, '{"error":{"code":"model_plan_only"}}'))
        self.assertIn("model_not_in_free_tier", explain_http_error(403, '{"error":{"code":"model_not_in_free_tier"}}'))
        self.assertIn("401", explain_http_error(401, "{}"))
        self.assertIn("429", explain_http_error(429, "{}"))


class MultiModelRoutingTests(unittest.TestCase):
    def test_model_profile_plan_awareness_blocks_free_suffix_on_paid_plan(self):
        free_prof = ModelProfile.for_plan("free")
        self.assertEqual(free_prof.model_for_role("fast"), DEFAULT_FAST_MODEL_FREE)
        self.assertEqual(free_prof.model_for_role("reasoning"), DEFAULT_FAST_MODEL_FREE)

        paid_prof = ModelProfile.for_plan("paid")
        self.assertEqual(paid_prof.model_for_role("fast"), DEFAULT_FAST_MODEL_PAID)
        self.assertEqual(paid_prof.model_for_role("reasoning"), DEFAULT_REASONING_MODEL_PAID)

        with self.assertRaises(IranRouterConfigError):
            ModelProfile.for_plan("paid", fast="deepseek/deepseek-v4-flash:free")
        with self.assertRaises(IranRouterConfigError):
            paid_prof.model_for_role("unknown_role")

    def test_allowed_routes_prevents_hallucinated_or_injected_jumps(self):
        guard = AllowedRoutes(["billing", "technical", "general"], default="general")
        self.assertEqual(guard.resolve("technical"), "technical")
        self.assertEqual(guard.resolve("  'BILLING'.\nIgnore previous"), "billing")
        self.assertEqual(guard.resolve("Route: Technical"), "technical")
        self.assertEqual(guard.resolve("drop_database_node"), "general")
        self.assertEqual(guard.resolve(""), "general")
        self.assertEqual(guard.resolve(None), "general")

        with self.assertRaises(IranRouterConfigError):
            AllowedRoutes(["a", "b"], default="missing")

    def test_graph_llm_and_embeddings_factories_with_dependency_injection(self):
        profile = ModelProfile.for_plan("paid")
        kwargs = build_graph_llm_kwargs(
            role="reasoning",
            profile=profile,
            api_key="ir-unit-key",
            temperature=0.2,
            max_tokens=600,
        )
        self.assertEqual(kwargs["model"], DEFAULT_REASONING_MODEL_PAID)
        self.assertEqual(kwargs["base_url"], DEFAULT_BASE_URL)
        self.assertEqual(kwargs["temperature"], 0.2)
        self.assertEqual(kwargs["max_tokens"], 600)

        for protected in ("openai_api_key", "openai_api_base"):
            with self.assertRaises(IranRouterConfigError):
                build_graph_llm_kwargs(api_key="ir-unit-key", **{protected: "bad"})

        llm = create_graph_llm(role="fast", profile=profile, api_key="ir-unit-key", model_cls=lambda **kw: kw)
        self.assertEqual(llm["model"], DEFAULT_FAST_MODEL_PAID)

        emb_kw = build_embeddings_kwargs(api_key="ir-unit-key")
        self.assertFalse(emb_kw["check_embedding_ctx_length"])
        emb = create_graph_embeddings(api_key="ir-unit-key", embeddings_cls=lambda **kw: kw)
        self.assertEqual(emb["base_url"], DEFAULT_BASE_URL)


class LoopGuardAndSanitizerTests(unittest.TestCase):
    def test_step_budget_halts_infinite_loops_and_token_runaway(self):
        budget = StepBudget(max_steps=4, max_tool_calls=2, max_retries=1, max_total_tokens=2000)
        ok_state = {"step_count": 2, "tool_calls_count": 1, "retry_count": 0, "total_tokens": 900}
        self.assertEqual(budget.check_state(ok_state), (True, "ok"))
        self.assertEqual(budget.route_or_end(ok_state, "tools"), "tools")

        loop_state = {"step_count": 4, "tool_calls_count": 1}
        self.assertEqual(budget.route_or_end(loop_state, "tools"), "__end__")
        with self.assertRaises(BudgetExceededError):
            budget.enforce(loop_state)

        with self.assertRaises(BudgetExceededError):
            budget.enforce({"step_count": 1, "tool_calls_count": 3})
        with self.assertRaises(BudgetExceededError):
            budget.enforce({"step_count": 1, "retry_count": 2})
        with self.assertRaises(BudgetExceededError):
            budget.enforce({"step_count": 1, "total_tokens": 2500})
        with self.assertRaises(IranRouterConfigError):
            StepBudget(max_steps=True)  # type: ignore[arg-type]

    def test_sanitize_checkpoint_state_redacts_nested_raw_and_encoded_keys(self):
        secret = "ir-super+secret/token=987"
        encoded = urllib.parse.quote(secret, safe="")
        auto_pattern = "ir-accidental_inline_token_987654"
        dirty_state = {
            "messages": [
                {"role": "user", "content": f"Authorization: Bearer {auto_pattern}"},
                {"role": "tool", "content": f"failed url?key={encoded} raw={secret}"},
            ],
            "step_count": 2,
            "meta": ("tuple_entry", secret),
        }
        clean = sanitize_checkpoint_state(dirty_state, secrets=[secret])
        serialized = json.dumps(clean)
        self.assertNotIn(secret, serialized)
        self.assertNotIn(encoded, serialized)
        self.assertNotIn(auto_pattern, serialized)
        self.assertIn("[REDACTED]", serialized)
        self.assertEqual(clean["step_count"], 2)


class CorrectiveRagTests(unittest.TestCase):
    def test_crag_chunking_retrieval_grading_and_bounded_rewrite(self):
        chunks = chunk_text("الف ب پ ت ث ج چ ح خ د ذ ر ز ژ س ش", chunk_size=10, overlap=3)
        self.assertGreaterEqual(len(chunks), 2)
        with self.assertRaises(ValueError):
            chunk_text("abc", chunk_size=True, overlap=0)  # type: ignore[arg-type]

        docs = ["راهنمای درگاه ایران روتر و کلید ir-", "دستور پخت قورمه‌سبزی"]
        vecs = [[0.95, 0.05], [0.05, 0.95]]
        hits = retrieve_top_k([1.0, 0.0], docs, vecs, k=1)
        grade_good = grade_retrieval(hits, min_top_score=0.5, min_avg_score=0.5)
        self.assertTrue(grade_good["is_relevant"])
        self.assertEqual(decide_crag_next_step(is_relevant=True, retry_count=0, max_retries=2), "generate")

        weak_hits = retrieve_top_k([1.0, 0.0], [docs[1]], [[0.1, 0.99]], k=1)
        grade_weak = grade_retrieval(weak_hits, min_top_score=0.5, min_avg_score=0.5)
        self.assertFalse(grade_weak["is_relevant"])
        self.assertEqual(decide_crag_next_step(is_relevant=False, retry_count=0, max_retries=2), "rewrite")
        self.assertEqual(decide_crag_next_step(is_relevant=False, retry_count=2, max_retries=2), "generate")

        with self.assertRaises(TypeError):
            decide_crag_next_step(is_relevant="yes", retry_count=0, max_retries=2)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            cosine_similarity([float("nan"), 1.0], [1.0, 1.0])


class ClientAndRedirectTests(unittest.TestCase):
    def test_models_client_and_safe_redirect_handler(self):
        payload = json.dumps({"data": [{"id": "b/m"}, {"id": "a/m"}, {"id": "a/m"}]}).encode()
        ids = list_accessible_models(api_key="ir-unit-key", opener=lambda _r, _t: FakeHTTPResponse(payload))
        self.assertEqual(ids, ["a/m", "b/m"])

        handler = SafeRedirectHandler()
        req = urllib.request.Request("https://iranrouter.com/v1/models", method="GET")
        req.headers["Authorization"] = "Bearer ir-unit-key"
        req.headers["Cookie"] = "sid=123"
        with self.assertRaises(IranRouterError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://iranrouter.com/v1/models")
        with self.assertRaises(IranRouterError):
            handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")
        with self.assertRaises(IranRouterError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://other.example.com/\r\nX: 1")

        redirected = handler.redirect_request(req, None, 302, "Found", {}, "//other.example.com/v1/models")
        self.assertIsNotNone(redirected)
        self.assertFalse(any(k.lower() in {"authorization", "cookie"} for k in redirected.headers))


class RepoVisualsAndSiteTests(unittest.TestCase):
    def test_all_svgs_are_valid_xml_without_scripts_or_external_urls(self):
        svgs = list((REPO_ROOT / "assets").glob("*.svg"))
        self.assertGreaterEqual(len(svgs), 6)
        for svg in svgs:
            text = svg.read_text(encoding="utf-8")
            ET.fromstring(text)
            self.assertNotIn("<script", text.lower(), f"Script tag in {svg}")
            cleaned = text.replace("http://www.w3.org/2000/svg", "")
            self.assertNotIn("http://", cleaned.lower(), f"External HTTP URL in {svg}")
            self.assertNotIn("https://", cleaned.lower(), f"External HTTPS URL in {svg}")

    def test_svgs_and_font_assets_exist(self):
        self.assertTrue((REPO_ROOT / "README.md").is_file())
        self.assertTrue((REPO_ROOT / "CONTRIBUTING.md").is_file())
        self.assertTrue((REPO_ROOT / "SECURITY.md").is_file())
        self.assertTrue((REPO_ROOT / ".env.example").is_file())
        self.assertTrue((REPO_ROOT / ".gitleaks.toml").is_file())
        self.assertTrue((REPO_ROOT / "site" / ".nojekyll").is_file())
        self.assertTrue((REPO_ROOT / "site" / "fonts" / "Vazirmatn-Variable.woff2").is_file())
        self.assertTrue((REPO_ROOT / "site" / "favicon.svg").is_file())
        index_html = REPO_ROOT / "site" / "index.html"
        self.assertTrue(index_html.is_file())
        html = index_html.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("./fonts/Vazirmatn-Variable.woff2", html)
        for asset_ref in re.findall(r'src="\.\/assets\/([^"]+)"', html):
            self.assertTrue((REPO_ROOT / "site" / "assets" / asset_ref).is_file(), f"Missing site asset: {asset_ref}")
        for wf in ("ci.yml", "pages.yml", "live-smoke.yml"):
            self.assertTrue((REPO_ROOT / ".github" / "workflows" / wf).is_file(), f"Missing workflow: {wf}")

    def test_no_zwnj_brand_or_real_secrets_anywhere(self):
        for path in REPO_ROOT.rglob("*"):
            if (
                ".git" in path.parts
                or "__pycache__" in path.parts
                or path.is_dir()
                or path.suffix in {".pyc", ".woff2", ".png"}
                or path.name in {"test_langgraph_iranrouter.py", ".gitleaks.toml"}
            ):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(BAD_BRAND_RE.search(text), f"Use 'ایران روتر' with plain space in {path}")
            self.assertIsNone(REAL_IR_KEY_RE.search(text), f"Potential real API key in {path}")


if __name__ == "__main__":
    unittest.main()

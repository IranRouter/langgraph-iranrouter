# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `langgraph-iranrouter`, please **do not** open a public GitHub issue with exploit details or real credentials.

Report it responsibly through one of:
- GitHub Private Vulnerability Reporting (Security tab of this repository), or
- The official contact page on [iranrouter.com](https://iranrouter.com/fa/contact).

Please include steps to reproduce and the affected version or commit.

## Security Design Summary

- Enforces HTTPS for non-loopback `IRANROUTER_BASE_URL` values and rejects embedded credentials, query strings, fragments, backslashes, path traversal, and CRLF/control characters.
- Validates `IRANROUTER_API_KEY` (`ir-` prefix, no whitespace/control characters) and redacts both raw and URL-encoded forms before error truncation.
- Guards cyclic LangGraph topologies against infinite loops and runaway token burn with `StepBudget` and whitelists LLM-driven conditional edges with `AllowedRoutes`.
- Recursively strips `ir-*` keys and explicit secrets from checkpoint payloads via `sanitize_checkpoint_state` before SQLite/log persistence.
- Blocks HTTPS-to-HTTP and non-HTTP(S) redirects and strips `Authorization` and `Cookie` headers across origins in `SafeRedirectHandler`.
- Keeps CI completely offline with zero-cost unit tests and SHA256-verified `gitleaks` secret scanning.

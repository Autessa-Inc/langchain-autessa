# Changelog

All notable changes to the Python package are listed here. This project uses semantic versioning.

## 0.1.0 (unreleased)

Initial release.
- `missing_session` option (`"refuse"` by default, or `"per_call"`) on `AutessaFirewallMiddleware` and `AutessaAgent`: with no conversation id the adapter no longer shares one id across conversations. It refuses with a `ValueError` before any firewall call, or with `"per_call"` checks each call as a new conversation.

- `AutessaFirewallMiddleware(on_challenge=...)`: collect the answer to an "Ask to verify" in your own masked input; the middleware verifies it and lets the waiting request (model call or tool call) run, without the answer reaching the model. The duress word passes like the real word, but the waiting request doesn't run: the model gets "That isn't available right now." (as an Autessa agent answers), and for the rest of that session no challenge is asked again and the guarded tool never runs.

- `AutessaFirewallMiddleware`: checks every prompt, tool definition, tool call, tool result and reply; uses the policy's `safe_reply`; monitor mode never rewrites; `fail_open` and `timeout`.
- `AutessaFirewallMiddleware(fail_open=True)` carries on unchecked only when Autessa can't answer: it can't be reached, times out (including a 408), fails on its side (5xx) or is still too busy after the client's retries (429). A missing, wrong or revoked key, a key without permission, an account out of credit or a rejected request is always raised, so a bad key can no longer turn every check off without a word.
- `AutessaRetriever`: search Autessa tables and Drive as LangChain Documents.
- `AutessaToolkit`: Autessa agent tools (search, Drive, SMS, email, approvals and your company's tools) as LangChain tools.
- `AutessaCardTools`: Autessa Agent Cards as LangChain tools (ask to buy, subscribe or pay a bill; check, cancel; cards, balance and vendors). The model sees only short summaries, never a card number.
- `AutessaAgent`: a deployed Autessa agent as a Runnable and, with `as_tool()`, a tool another agent can delegate to.
- `AutessaSynthLoader`: synthetic-data rows as Documents and as eval cases.
- `AutessaGrader` and `AutessaGradingCallback`: grade conversations and runs with Autessa evaluations.
- `AutessaFirewallMiddleware`: a tool withheld at TOOL_DEFINITIONS stays refused for the rest of the session. If the model calls it anyway (for example from the conversation history), the call is removed without asking the server and reported to `on_verdict` as a BLOCK with reason `TOOL_WITHHELD`. A later definitions check that lets the tool through clears it, as on the server.
- `AutessaFirewallMiddleware`: the model's tool calls and reply are checked as the model call returns, before the message joins the conversation. A reply the firewall blocks or masks, or a tool call it stops, no longer shows in `stream_mode="updates"` or `"values"` before being replaced.
- Tested with LangChain v1.4.9 (langchain-core 1.7.6, LangGraph 1.2.20).

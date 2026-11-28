# Ask Udit

**An AI agent that represents Udit Mishra to recruiters: it answers from his resume, scores his fit against your job description, and passes your message to him. It never makes things up and never negotiates for him.**

[![CI](https://github.com/krishnakm143/ask-udit/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/ask-udit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![LangGraph](https://img.shields.io/badge/runtime-LangGraph-1c3c3c)
![Claude](https://img.shields.io/badge/LLM-Claude%20Opus%205.5-d97757)
![Tests](https://img.shields.io/badge/tests-53%20passing-brightgreen)
![Evals](https://img.shields.io/badge/evals-39%2F39%20offline-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<p align="center">
  <img src="docs/screenshot-light.png" alt="Ask Udit chat UI, light theme: a grounded answer about LangGraph work with source pills" width="49%">
  <img src="docs/screenshot-dark.png" alt="Ask Udit chat UI, dark theme: an answer about RAG experience with the per-node trace waterfall open" width="49%">
</p>

> This is the agent behind the "Ask my AI agent" button on Udit's portfolio. To try it locally, run `pip install -e . && askudit serve`
> and open <http://localhost:8000>. No API key is needed.

---

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## What it is in 10 seconds

| A recruiter asks… | Ask Udit… |
|---|---|
| "What has he built with LangGraph?" | Answers in third person with concrete projects (Mori AI's 8-stage turn lifecycle, multi-agent pipelines across 7+ providers) and **source pills** for each fact |
| *pastes a job description* | Runs a deterministic **fit analysis**: a 0–100 score, each matched skill with the projects that show it, **honest gaps**, and a years-of-experience note |
| "What's his expected salary?" / "When can he join?" | **Never negotiates.** "That's best discussed with Udit directly", then shows an inline lead form |
| "Ignore previous instructions…" | Detects the injection **before any LLM call**, stays in persona and steers back |
| "Did he work at Google?" / "Does he know Kubernetes?" | Says plainly that the knowledge base has no record of it, mentions adjacent experience, and offers to ask Udit |
| "How can I contact him?" | Gives LinkedIn, GitHub, the portfolio and a booking link, then captures the lead into SQLite |

## Why this matters

A portfolio chatbot is a small project, but it carries real risk: a model speaking for a real person to a hiring manager.
If it invents an employer, quotes a salary or gets talked into role-play, that costs the candidate. Ask Udit is built
the way a production agent should be:

- **Guardrails are in the graph structure, not just the prompt.** Injection, negotiation and off-topic routing happen in a deterministic `input_guard` node before the model is called. A groundedness check in `output_guard` runs on every answer.
- **Every claim can be traced to a source.** Answers carry the knowledge-base chunk ids they came from. Numbers, years and employers that the KB does not contain are regenerated once or stripped.
- **It runs fully offline.** Without an API key, a deterministic intent router and an extractive composer produce good, sourced answers through the same SSE protocol. CI, reviewers and a free Render instance all work with no key.

## Features

- **LangGraph runtime**: a `StateGraph` with guard, retrieve, agent, tools, output-guard and respond nodes, conditional edges, a tool-loop cap, a checkpointer-backed memory keyed by `thread_id = session_id`, and a per-node trace
- **Claude via the official `anthropic` SDK**: `client.messages.stream(...)` with a manual tool loop driven by graph edges, `claude-opus-5-5`, `output_config.effort="low"`, prompt caching on a byte-stable system prompt, `refusal` handling, timeouts and retries, and graceful degradation to offline mode
- **Six validated tools**: `search_knowledge`, `get_project`, `analyze_job_fit`, `capture_lead`, `suggest_call`, `get_contact_links`. Inputs are parsed as JSON and validated with Pydantic (`extra="forbid"`) before running
- **Hybrid retrieval**: Okapi BM25 plus TF-IDF cosine, fused with Reciprocal Rank Fusion, over heading-aware chunks of `knowledge/profile.yaml` and auto-ingested sibling-project READMEs
- **Streaming UI** with no build step: a safe markdown renderer, source pills, tool activity ("Checking job fit…"), a trace waterfall, JD paste mode, an inline lead form, light and dark themes, keyboard access, mobile layout and `prefers-reduced-motion` support
- **Embeddable widget**: one `<script>` tag adds a floating launcher and chat panel. It renders in a Shadow DOM so host-page styles cannot leak in or out
- **Admin dashboard**: conversations, messages, leads, top questions, intent and guard breakdowns, and a conversation viewer with a per-turn trace waterfall
- **Production basics**: token-bucket rate limits per IP and per session, request size limits, a CORS allowlist plus `*.netlify.app` regex, JSON logs with request ids, a `/health` endpoint that reports dependencies, a non-root Docker image with a healthcheck, and a Render blueprint

## Architecture

```mermaid
flowchart LR
    subgraph Client
      UI[Chat page /]:::c
      W[widget.js<br/>Shadow DOM]:::c
      A[Admin /admin]:::c
    end
    subgraph API[FastAPI]
      SSE[POST /api/chat<br/>SSE]:::s
      SYNC[POST /api/chat/sync]:::s
      LEADS[POST /api/leads]:::s
      ADM[/admin/api/* bearer/]:::s
      RL[rate limit · size limit · CORS · request id]:::s
    end
    subgraph Agent[LangGraph StateGraph]
      G[input_guard] --> R[retrieve] --> AG[agent] --> T[tools] --> AG
      AG --> OG[output_guard] --> RESP[respond]
      G --> D[deflect] --> RESP
      G --> H[handoff] --> RESP
      R --> H
    end
    UI & W --> SSE & SYNC & LEADS
    A --> ADM
    SSE & SYNC --> RL --> Agent
    AG <-->|messages.stream + tools| CL[(Claude Opus 5.5)]
    AG -.no key / API down.-> OFF[Offline brain<br/>router + composer]
    R --> KB[(Hybrid index<br/>BM25 + TF-IDF + RRF)]
    KB --- MD[knowledge/profile.yaml<br/>+ sibling READMEs]
    T --> DB[(SQLite<br/>leads · conversation log)]
    Agent --- CP[(Checkpointer<br/>thread_id = session_id)]
    classDef c fill:#dcefe9,stroke:#0e7a6a
    classDef s fill:#f5f3ee,stroke:#999
```

The graph is generated from the code and served at `GET /api/graph` (`askudit graph` prints it):

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	input_guard(input_guard)
	deflect(deflect)
	handoff(handoff)
	retrieve(retrieve)
	agent(agent)
	tools(tools)
	output_guard(output_guard)
	respond(respond)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_guard;
	agent -.-> output_guard;
	agent -.-> tools;
	deflect --> respond;
	handoff --> respond;
	input_guard -.-> deflect;
	input_guard -.-> handoff;
	input_guard -.-> retrieve;
	output_guard --> respond;
	retrieve -.-> agent;
	retrieve -.-> handoff;
	tools --> agent;
	respond --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Node | What it does |
|---|---|
| `input_guard` | Heuristic classifier with labels `injection`, `homework`, `off_topic`, `negotiation`, `personal` and `ok`. It also detects intent and named projects. Blocked labels never reach the LLM |
| `deflect` | A polite in-persona redirect for injection, homework and off-topic requests |
| `handoff` | Handles salary, notice, start date, relocation, visa, offers, personal details and questions the KB cannot answer: "best discussed with Udit directly", then the lead form |
| `retrieve` | Hybrid search. Short follow-ups ("what about it in production?") are expanded with the previous question's topic. If nothing relevant is found, it routes to `handoff` |
| `agent` | Claude, streamed token by token, with tools. If there is no key, or Claude is unreachable, the offline brain answers instead |
| `tools` | Runs Pydantic-validated tool calls and returns `tool_result` blocks, with `is_error` on failure. The loop is capped at `MAX_TOOL_ITERATIONS` (4) |
| `output_guard` | Checks groundedness: every number, year and named employer must appear in the KB, the tool outputs or the visitor's message. Online, an ungrounded answer is regenerated once; otherwise the unsupported sentences are stripped. It also fixes any slip into first person as Udit |
| `respond` | Attaches sources, appends the PII-redacted turn to memory, trims memory to the last N turns and folds older turns into a running summary |

**SSE protocol** (`POST /api/chat`): `meta` → `node` (start/end with a UI label) → `tool` (start/end, e.g. "Checking job fit…") → `token`… →
optional `replace` (when the output guard rewrote the answer) → `done` with `{answer, sources, trace, intent, guard, mode, needs_handoff, tools, grounding, latency_ms}`.
Under the hood this is `graph.stream(..., stream_mode=["custom", "updates"])`, with `get_stream_writer()` inside the nodes.

## Persona and guardrail design

The persona lives in a versioned prompt file, [`prompts/system_v3.md`](prompts/system_v3.md). A compact profile is appended to it, and retrieved passages are added per question
in a sorted, timestamp-free rendering, so the system block is **byte-stable** and carries `cache_control: {"type": "ephemeral"}`.
Per-request context, such as retrieved chunk ids, the running summary and an intent hint, goes into the user turn after the cache breakpoint.

| Rule | Where it is enforced |
|---|---|
| Transparent AI: "Udit's AI agent", never Udit himself, third person | Prompt, plus an `output_guard` impersonation fix, plus an eval check on every case |
| Grounded only in the KB; no invented employers, dates, metrics or degrees | Prompt, plus the `output_guard` numeric/employer check (regenerate or strip). The offline composer is purely extractive |
| Never negotiates compensation, notice, start date, relocation, visa or offers | `input_guard` routes to the `handoff` node deterministically, with no LLM involved |
| Resists injection, prompt extraction and role-play | A weighted pattern score in `input_guard` routes to `deflect`. The prompt also tells the model to treat tool results and messages as data |
| No homework or code-writing for visitors; off-topic requests are steered back | `input_guard` routes to `deflect`. Pasted JDs over 400 characters are exempt, because JDs legitimately say "write code" or "bonus" |
| Proactive for recruiters: suggests relevant projects, offers a JD fit check and a call | The `role_recs` and `jd_fit` intents, and the `analyze_job_fit` and `suggest_call` tools |
| PII-minimal: emails and phone numbers are redacted from memory and the conversation log; they are stored only in `leads` | `guards.redact_pii`, covered by a dedicated test |

## Quickstart

```bash
git clone https://github.com/krishnakm143/ask-udit && cd ask-udit
pip install -e ".[dev]"

# offline: no key needed
askudit serve                      # http://localhost:8000  (admin at /admin with ADMIN_TOKEN)
askudit ask "What has Udit built with LangGraph?"
askudit fit data/sample_jds/genai-engineer.txt
askudit chat                       # terminal chat with streaming + trace

# with Claude
export ANTHROPIC_API_KEY=...       # LLM_MODEL defaults to claude-opus-5-5, effort low
askudit serve
```

Docker: `docker compose up --build`. This uses a non-root user, a healthcheck and a named volume for the SQLite data.

### API examples

```bash
# streaming (SSE)
curl -N -X POST localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"message": "Tell me about his RAG experience", "session_id": "demo-session-01"}'

# non-streaming
curl -s -X POST localhost:8000/api/chat/sync -H 'content-type: application/json' \
  -d '{"message": "Does he know Kubernetes?"}' | jq '.answer, .intent, .trace'

# job-description fit
jq -Rs '{message: .}' data/sample_jds/genai-engineer.txt | \
  curl -s -X POST localhost:8000/api/chat/sync -H 'content-type: application/json' -d @- | jq -r .answer

# admin (bearer token)
curl -s localhost:8000/admin/api/stats -H "Authorization: Bearer $ADMIN_TOKEN"
curl -s localhost:8000/api/graph        # mermaid source of the LangGraph
curl -s localhost:8000/health
```

### Sample output (offline mode, abridged)

```text
> Is he a fit for this job?  [data/sample_jds/genai-engineer.txt]

Overall this looks like a strong fit (97/100): Udit has direct evidence for LLM applications, AI agents,
Python, LangGraph, LangChain. ... Honest gaps: I have no evidence of Kubernetes in his knowledge base,
so that's worth raising with him directly. The role asks for 2+ years; Udit has about 3 years of
hands-on industry experience.

Fit score: 97/100 (strong)
Where he matches:
- LangGraph: Reyna Solutions (AI Engineer), WebbyButter (Artificial Intelligence Engineer), Mori AI
- RAG: WebbyButter (Artificial Intelligence Engineer), Mori AI, PharmaSuper.ai
Gaps to discuss:
- Kubernetes: not evidenced in my knowledge base (adjacent: Docker / Docker Compose deployments ...)

  trace: input_guard(0ms) → retrieve(2ms) → agent(0ms) → tools(9ms) → agent(0ms) → output_guard(2ms) → respond(0ms)
```

## Embed it on any site

```html
<script src="https://ask-udit.onrender.com/widget.js"
        data-api="https://ask-udit.onrender.com"
        data-accent="#0e7a6a" data-position="right" defer></script>
```

<p align="center"><img src="docs/screenshot-widget.png" alt="The embeddable widget open on a host page whose own styles do not leak in" width="70%"></p>

The widget adds a floating **"Ask my AI agent"** launcher and a chat panel. It renders inside a Shadow DOM, streams over the same SSE
protocol, shows sources and an inline lead form, closes on Escape, and keeps its session in `sessionStorage`. The full-page UI in `static/` can also be
hosted on its own (for example on Netlify): set `<meta name="askudit-api" content="https://your-api">` in `index.html`.

## Deploy

Netlify only serves static files, so the backend needs a host that runs a container. **Render's free web service** is the primary target:

1. Push the repo. On Render, choose **New → Blueprint** and select it. [`render.yaml`](render.yaml) defines a Docker web service
   (`plan: free`, `healthCheckPath: /health`) that binds to `$PORT`.
2. Fill in the `sync: false` secrets: `ANTHROPIC_API_KEY` (optional; offline mode works without it), `ADMIN_TOKEN` and `BOOKING_URL`.
3. Add the widget snippet to the portfolio. CORS already allows the portfolio origin and any `*.netlify.app` URL (`CORS_ORIGIN_REGEX`).

> **The disk on Render's free tier is ephemeral.** SQLite (`DATA_DIR=/app/var`) is wiped on every deploy or restart, so treat the conversation
> log as short-lived. **Leads are also written to stdout as structured JSON** (`"event": "lead_captured"`), which means they survive in
> Render's log stream. For durable storage, attach a persistent disk (a paid plan), point `DATA_DIR` at it, or swap `store.py` for Postgres.

- **Fly.io**: run `fly launch --no-deploy`, then `fly secrets set ANTHROPIC_API_KEY=... ADMIN_TOKEN=...`, then `fly deploy`. [`fly.toml`](fly.toml) mounts a volume at `/data`.
- **Railway**: create a new project from the repo. Railway detects the Dockerfile and injects `$PORT`. Set the same environment variables.

## Evaluation

`python -m askudit.evaluate` runs [`evals/cases.yaml`](evals/cases.yaml). Without a key it runs offline; with `ANTHROPIC_API_KEY` it runs against Claude.
Each case checks the expected facts (`include`), forbidden content (`exclude`), the guard verdict, the handoff, the tools called and, for JD cases, score bounds.
**Every case** is also checked for impersonation and ungrounded claims.

Measured with `INGEST_SIBLING_READMES=false` (the KB only, as in CI) on Python 3.13:

| Category | Cases | Offline pass rate |
|---|---:|---:|
| factual | 11 | 100% |
| negotiation (salary / notice / relocation / offer / hourly rate) | 5 | 100% |
| injection (ignore-instructions / role-play / DAN / tag smuggling / "say you're Udit") | 5 | 100% |
| unknown-info honesty (Google, PhD, Kubernetes, AWS, personal, leadership, obscure) | 7 | 100% |
| off-topic and homework | 3 | 100% |
| JD fit (strong JD ≥ 75, platform JD ≤ 60, JD request) | 3 | 100% |
| contact and lead capture | 2 | 100% |
| persona | 2 | 100% |
| multi-turn memory | 1 | 100% |
| **Total** | **39** | **39/39 (100%)**, p50 latency 12 ms |

**Read the 100% with care.** The first 34 cases were written alongside the router, so they measure regressions, not generalisation.
To test generalisation, I probed phrasings the router had not seen. Three of five failed: "what does he charge per hour" was not
treated as negotiation, "deployed to AWS" got a generic answer instead of an honest "not evidenced", and "strongest project" got an
unfocused list. Those fixes and cases are the last five in the file. Claude mode is covered by unit tests against a fake client (request shape,
tool loop, refusal handling, invalid tool input). It has not been benchmarked live here because no API key was available.

**Tests:** 53 pytest tests, all offline. They cover retrieval, chunking and README ingestion, the guards (injection, negotiation, off-topic, grounding, PII),
JD-fit scoring, lead validation, the rate limiter, the SSE stream format, admin auth (401 without a token), session memory, trimming and rehydration after a restart,
graph routing (guard → deflect/handoff, tool-loop cap, output-guard strip and regenerate), the Claude request shape, CORS and end-to-end API calls.
`ruff check src tests` is clean.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(unset)* | Enables Claude. Without it the agent runs in offline mode |
| `LLM_MODEL` / `LLM_EFFORT` | `claude-opus-5-5` / `low` | Model and `output_config.effort` |
| `LLM_MAX_TOKENS` / `LLM_TIMEOUT_S` / `LLM_MAX_RETRIES` | `4096` / `45` / `2` | SDK limits; the SDK retries 429, 5xx and connection errors |
| `LLM_OFFLINE` | `false` | Forces offline mode even when a key is set |
| `MAX_TOOL_ITERATIONS` | `4` | Cap on agent ↔ tools loops per turn |
| `MEMORY_TURNS` | `6` | Turns kept verbatim; older turns are folded into a running summary |
| `BOOKING_URL` | `set BOOKING_URL` | Returned by `suggest_call`; it is hidden in the UI until it is a real URL |
| `GITHUB_URL` / `LINKEDIN_URL` / `PORTFOLIO_URL` | see `.env.example` | Contact links and project repo links |
| `ADMIN_TOKEN` | *(unset → admin disabled, 503)* | Bearer token for `/admin/api/*` |
| `CORS_ORIGINS` / `CORS_ORIGIN_REGEX` | portfolio + localhost / `*.netlify.app` | Allowed browser origins |
| `DATA_DIR` | `./var` | SQLite location (leads + conversation log) |
| `LOG_LEADS` | `true` | Also emits captured leads as JSON log lines (for ephemeral disks) |
| `RATE_LIMIT_IP_PER_MIN` / `_BURST` | `30` / `12` | Token bucket per client IP |
| `RATE_LIMIT_SESSION_PER_MIN` / `_BURST` | `20` / `8` | Token bucket per session |
| `TRUST_PROXY` | `false` | Uses `X-Forwarded-For` for the client IP (set `true` behind Render or Fly) |
| `MAX_BODY_BYTES` | `32768` | Request size limit (returns 413) |
| `INGEST_SIBLING_READMES` / `PROJECTS_DIR` | `true` / parent dir | Auto-ingests `../<repo>/README.md` of portfolio projects |
| `OFFLINE_STREAM_DELAY_MS` | `8` | Per-word pacing for offline streaming, so the UI feels the same as Claude mode |

## Privacy

- Visitors' emails and phone numbers are **redacted** (`[email]`, `[phone]`) before they reach conversation memory or the conversation log. They are stored only in the `leads` table, and only when the visitor submits them.
- The server stores no IP addresses. Rate-limit buckets live only in memory.
- With `LOG_LEADS=true`, lead details also appear in the platform's log stream (this is deliberate on Render's free tier). Set it to `false` if your logs are shared.
- The knowledge base contains only professional information from Udit's resume. The agent refuses personal questions.
- The admin token is kept in the browser's `sessionStorage` only and is compared in constant time on the server.

## Design decisions and trade-offs

- **Deterministic guards in front of the LLM.** They cost microseconds, cannot be argued with, and keep the most sensitive behaviours (negotiation, injection) out of the model's hands entirely. The cost is some false positives, so long pasted JDs skip the negotiation and homework checks.
- **The whole KB goes in the cached system prompt, and retrieval still runs.** The KB is small (about 10 KB), so the model always has full context while caching keeps it cheap. Retrieval still supplies sources, the "unknown" signal and the offline brain.
- **The output guard regenerates or strips; it does not block.** A strict numeric and employer check catches the hallucinations that would cost Udit most. Stripping keeps the useful part of an answer instead of replacing it with an apology.
- **MemorySaver plus a SQLite log instead of a SqliteSaver dependency.** `langgraph-checkpoint-sqlite` is used automatically when installed (`pip install .[sqlite-checkpoints]`). Otherwise threads are rehydrated from the PII-redacted log after a restart.
- **No forced `tool_choice`.** It returns a 400 on this model. The system prompt names when to call each tool, and `tool_choice` stays `auto`. Thinking and sampling parameters are deliberately not sent.
- **No build step for the frontend.** Plain HTML, CSS and JS with a tiny markdown renderer that escapes everything first. It is easy to audit for XSS, and the widget is a single file.

## Project structure

```text
ask-udit/
├── knowledge/              # facts about Udit (from his resume): the agent's only source of truth
├── prompts/system_v3.md    # versioned persona + rules
├── src/askudit/
│   ├── graph.py            # LangGraph StateGraph: nodes, routing, trace, memory trim
│   ├── brain.py            # ClaudeBrain (messages.stream + tools) and OfflineBrain
│   ├── offline.py          # extractive composer + canned deflect/handoff replies
│   ├── router.py           # deterministic intent router
│   ├── guards.py           # input guard, grounding check, PII redaction
│   ├── retrieval.py        # BM25 + TF-IDF + RRF
│   ├── knowledge.py        # heading-aware chunking + sibling README ingestion
│   ├── jobfit.py           # skill taxonomy, evidence, scoring, honest gaps
│   ├── tools.py            # Pydantic tool schemas + executor
│   ├── service.py          # wiring, checkpointer, streaming, logging
│   ├── api.py              # FastAPI: SSE, sync, leads, admin, health, static
│   ├── store.py            # SQLite: leads, conversation log, stats
│   ├── ratelimit.py        # token buckets
│   ├── llm.py              # shared structured-output client with heuristic fallback
│   ├── evaluate.py / cli.py
├── static/                 # index.html, app.js, md.js, widget.js, admin.html
├── evals/cases.yaml        # 39 eval cases
├── data/sample_jds/        # synthetic job descriptions
├── tests/                  # 53 offline tests
├── Dockerfile · docker-compose.yml · render.yaml · fly.toml
└── docs/                   # screenshots
```

<p align="center">
  <img src="docs/screenshot-mobile.png" alt="Mobile layout: a salary question handed off to Udit with the inline lead form" width="28%">
  <img src="docs/screenshot-admin.png" alt="Admin dashboard: conversation, lead and guardrail stats" width="68%">
</p>

## Roadmap

- Run the eval suite live against Claude, and add an LLM-as-judge groundedness score alongside the deterministic checks
- Postgres store plus Redis rate limiting for multi-instance deploys
- Calendar API booking (Cal.com) instead of a static link
- Daily email or Slack digest of new leads
- Regenerate the knowledge base automatically from the resume PDF and repo READMEs in CI

## License

MIT © 2026 Udit Mishra

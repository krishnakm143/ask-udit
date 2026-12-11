"""FastAPI app: SSE chat, sync chat, leads, suggestions, graph diagram, admin API, static UI, health."""
from __future__ import annotations

import hmac
import json
import logging
import re
import time
import uuid
from collections.abc import Iterator
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import PROMPT_VERSION, __version__
from .config import Settings
from .guards import clean_text
from .logging_setup import request_id_var, setup_logging
from .ratelimit import RateLimiter
from .service import SUGGESTIONS, AgentService
from .tools import CaptureLeadIn

log = logging.getLogger("askudit.api")
SESSION_RE = r"^[A-Za-z0-9_-]{8,64}$"


class ChatIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=12_000)
    session_id: str | None = Field(default=None, pattern=SESSION_RE)
    channel: Literal["web", "widget", "api"] = "web"

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = clean_text(v)
        if not v:
            raise ValueError("Please type a message.")
        return v


def _validation_message(exc: RequestValidationError) -> str:
    """A short, human-readable 422 that never echoes the submitted value back (it can be 12k chars, or someone's PII)."""
    parts = []
    for err in exc.errors()[:3]:
        field = ".".join(str(x) for x in err.get("loc", ()) if x != "body") or "body"
        msg = str(err.get("msg", "invalid value")).removeprefix("Value error, ")
        parts.append(f"{field}: {msg}")
    return "; ".join(parts) or "Invalid request."


class LeadApiIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=5, max_length=254)
    company: str | None = Field(default=None, max_length=120)
    role: str | None = Field(default=None, max_length=120)
    message: str | None = Field(default=None, max_length=2000)
    budget: str | None = Field(default=None, max_length=120)
    session_id: str | None = Field(default=None, pattern=SESSION_RE)
    source: Literal["form", "widget", "chat"] = "form"
    website: str | None = Field(default=None, max_length=200)  # honeypot: humans never fill this


def sse(event: dict) -> str:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, default=str)}\n\n"


def create_app(settings: Settings | None = None, service: AgentService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging(settings.log_level)
    service = service or AgentService(settings)
    ip_limiter = RateLimiter(settings.rate_limit_ip_per_min, settings.rate_limit_ip_burst)
    session_limiter = RateLimiter(settings.rate_limit_session_per_min, settings.rate_limit_session_burst)
    started = time.time()

    app = FastAPI(title="Ask Udit", version=__version__, description="An AI agent that represents Udit Mishra to recruiters.",
                  docs_url="/api/docs", redoc_url=None)
    app.state.settings, app.state.service = settings, service

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        return JSONResponse({"detail": _validation_message(exc)}, status_code=422)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
        max_age=600,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", rid):
            rid = uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > settings.max_body_bytes:
                return JSONResponse({"detail": "Request body too large."}, status_code=413, headers={"X-Request-ID": rid})
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error")
            response = JSONResponse({"detail": "Something went wrong on our side. Please try again."}, status_code=500)
        response.headers["X-Request-ID"] = rid
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.url.path not in {"/health"} and not request.url.path.startswith("/static"):
            log.info("request", extra={"event": "request", "method": request.method, "path": request.url.path,
                                       "status": response.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)})
        request_id_var.reset(token)
        return response

    def client_ip(request: Request) -> str:
        if settings.trust_proxy:
            fwd = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
            if fwd:
                # left-most is whatever the client sent; N-th from the right is what N trusted proxies appended
                return fwd[-min(settings.forwarded_hops, len(fwd))] if settings.forwarded_hops else fwd[0]
        return request.client.host if request.client else "unknown"

    def rate_limit(request: Request, session_id: str | None = None) -> None:
        ok, retry = ip_limiter.check(f"ip:{client_ip(request)}")
        if ok and session_id:
            ok, retry = session_limiter.check(f"s:{session_id}")
        if not ok:
            raise HTTPException(429, "You're sending messages a little too fast. Please wait a moment.",
                                headers={"Retry-After": str(max(1, int(retry + 0.999)))})

    def require_admin(request: Request) -> None:
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else ""
        if not settings.admin_token:
            raise HTTPException(503, "Admin API disabled: set ADMIN_TOKEN.")
        if not token or not hmac.compare_digest(token, settings.admin_token):
            raise HTTPException(401, "Invalid or missing admin token.", headers={"WWW-Authenticate": "Bearer"})

    # ------------------------------------------------------------------ public API
    @app.get("/health")
    def health():
        db_ok = service.store.ping()
        return {
            "status": "ok" if db_ok else "degraded",
            "version": __version__,
            "prompt_version": PROMPT_VERSION,
            "mode": service.mode,
            "model": settings.llm_model if service.mode == "llm" else None,
            "uptime_s": round(time.time() - started, 1),
            "dependencies": {
                "database": "ok" if db_ok else "error",
                "knowledge_chunks": len(service.kb.chunks),
                "checkpointer": service.checkpointer_kind,
                "llm": settings.provider if service.mode == "llm" else "offline (no GROQ_API_KEY / ANTHROPIC_API_KEY)",
            },
        }

    @app.get("/api/suggestions")
    def suggestions():
        return {"suggestions": SUGGESTIONS, "mode": service.mode, "booking_configured": settings.booking_configured}

    @app.get("/api/config")
    def public_config():
        return {"mode": service.mode, "provider": settings.provider, "booking_url": settings.booking_url if settings.booking_configured else None,
                "linkedin_url": settings.linkedin_url, "github_url": settings.github_url, "portfolio_url": settings.portfolio_url,
                "version": __version__}

    @app.post("/api/chat")
    def chat(body: ChatIn, request: Request):
        rate_limit(request, body.session_id)
        rid = request_id_var.get()

        def gen() -> Iterator[str]:
            # Starlette iterates sync generators in a worker thread with its own context: re-bind the request id there.
            request_id_var.set(rid)
            for ev in service.stream_in_thread(body.message, body.session_id, body.channel, timeout_s=settings.llm_timeout_s * 3):
                yield sse(ev)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})

    @app.post("/api/chat/sync")
    def chat_sync(body: ChatIn, request: Request):
        rate_limit(request, body.session_id)
        result = service.run_turn(body.message, body.session_id, channel=body.channel)
        return result.as_dict()

    @app.post("/api/leads", status_code=201)
    def create_lead(body: LeadApiIn, request: Request):
        rate_limit(request, body.session_id)
        if body.website:  # bot filled the honeypot: pretend success, store nothing
            return {"ok": True}
        try:
            lead = CaptureLeadIn(name=body.name, email=body.email, company=body.company, role=body.role, message=body.message,
                                 budget=body.budget)
        except ValidationError as exc:
            fields = sorted({str(e["loc"][0]) for e in exc.errors()})
            raise HTTPException(422, f"Please check: {', '.join(fields)}.") from exc
        lead_id = service.executor.save_lead(lead, source=body.source, session_id=body.session_id)
        return {"ok": True, "lead_id": lead_id, "message": f"Thanks {lead.name.split()[0]}! Udit will get back to you."}

    @app.get("/api/graph", response_class=PlainTextResponse)
    def graph_diagram():
        return service.agent.mermaid()

    # ------------------------------------------------------------------ admin API
    @app.get("/admin/api/stats", dependencies=[Depends(require_admin)])
    def admin_stats():
        return {**service.store.stats(), "mode": service.mode, "model": settings.llm_model, "prompt_version": PROMPT_VERSION}

    @app.get("/admin/api/leads", dependencies=[Depends(require_admin)])
    def admin_leads(limit: int = 200):
        return {"leads": service.store.leads(min(max(limit, 1), 1000))}

    @app.get("/admin/api/conversations", dependencies=[Depends(require_admin)])
    def admin_conversations(limit: int = 50):
        return {"conversations": service.store.conversations(min(max(limit, 1), 200))}

    # ------------------------------------------------------------------ static UI
    static_dir = settings.static_dir
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(static_dir / "index.html")

        @app.get("/admin", include_in_schema=False)
        def admin_page():
            return FileResponse(static_dir / "admin.html")

        @app.get("/widget.js", include_in_schema=False)
        def widget():
            return FileResponse(static_dir / "widget.js", media_type="application/javascript",
                                headers={"Cache-Control": "public, max-age=300"})

    return app


def __getattr__(name: str):
    # `uvicorn askudit.api:app` builds the app lazily so importing this module in tests has no side effects.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)

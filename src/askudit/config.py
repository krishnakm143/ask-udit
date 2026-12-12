"""Runtime settings, parsed once from environment variables.

Plain dataclass + env parsing keeps the dependency surface small (no pydantic-settings needed)
while still giving typed, validated, documented configuration.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ASKUDIT_HOME lets a non-editable install (e.g. the Docker image) point at knowledge/, prompts/ and static/.
PROJECT_ROOT = Path(os.getenv("ASKUDIT_HOME") or Path(__file__).resolve().parents[2])


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, "")
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


DEFAULT_CORS_REGEX = r"https://([a-z0-9-]+\.)*netlify\.app"
DEFAULT_CORS = "https://portfolio-udit-mishra.netlify.app,http://localhost:8000,http://127.0.0.1:8000"


@dataclass(frozen=True)
class Settings:
    # LLM
    anthropic_api_key_set: bool = False
    llm_provider: str = "offline"  # "groq" | "anthropic" | "offline" (see llm.pick_provider)
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "low"
    llm_fallback_models: tuple[str, ...] = ()
    llm_max_wait_s: float = 6.0  # longest rate-limit wait before the offline answer takes over
    lead_webhook_url: str = ""
    llm_max_tokens: int = 4096
    llm_timeout_s: float = 25.0
    llm_max_retries: int = 2
    force_offline: bool = False
    # Agent
    max_tool_iterations: int = 4
    memory_turns: int = 6
    retrieval_top_k: int = 5
    offline_stream_delay_ms: int = 8
    # Paths
    knowledge_dir: Path = PROJECT_ROOT / "knowledge"
    projects_dir: Path = PROJECT_ROOT.parent
    ingest_sibling_readmes: bool = True
    prompt_path: Path = PROJECT_ROOT / "prompts" / "system_v3.md"
    db_path: Path = PROJECT_ROOT / "var" / "askudit.db"
    static_dir: Path = PROJECT_ROOT / "static"
    # Persona / links
    booking_url: str = "set BOOKING_URL"
    github_url: str = "https://github.com/krishnakm143"
    linkedin_url: str = "https://www.linkedin.com/in/udit-mishra-89714818a"
    portfolio_url: str = "https://portfolio-udit-mishra.netlify.app"
    # Production
    admin_token: str = ""
    cors_origins: tuple[str, ...] = field(default_factory=lambda: tuple(DEFAULT_CORS.split(",")))
    cors_origin_regex: str = DEFAULT_CORS_REGEX
    log_leads: bool = True
    rate_limit_ip_per_min: float = 30.0
    rate_limit_ip_burst: int = 12
    rate_limit_session_per_min: float = 20.0
    rate_limit_session_burst: int = 8
    max_body_bytes: int = 32_768
    max_message_chars: int = 12_000
    trust_proxy: bool = False
    # Which X-Forwarded-For entry is the client: 0 = left-most (what the client claims; spoofable), N = N-th from the
    # right (the one your N trusted proxies appended). Only used with trust_proxy.
    forwarded_hops: int = 0
    # Shared budget of LLM calls per minute across all visitors (0 disables). Past it, answers come from the offline brain.
    llm_global_per_min: float = 30.0
    llm_global_burst: int = 10
    log_level: str = "INFO"

    @property
    def provider(self) -> str:
        if self.force_offline:
            return "offline"
        if self.llm_provider != "offline":
            return self.llm_provider
        return "anthropic" if self.anthropic_api_key_set else "offline"

    @property
    def offline(self) -> bool:
        return self.provider == "offline"

    @property
    def mode(self) -> str:
        return "offline" if self.offline else "llm"

    @property
    def booking_configured(self) -> bool:
        return self.booking_url.startswith("http")

    @classmethod
    def from_env(cls) -> Settings:
        from .llm import ANTHROPIC_DEFAULT_MODEL, GROQ_DEFAULT_MODEL, pick_provider

        provider = pick_provider()  # also loads a local .env (never committed)
        cors = _env("CORS_ORIGINS", DEFAULT_CORS)
        data_dir = _env("DATA_DIR", str(PROJECT_ROOT / "var"))
        return cls(
            anthropic_api_key_set=bool(_env("ANTHROPIC_API_KEY")),
            llm_provider=provider,
            llm_model=_env("LLM_MODEL", GROQ_DEFAULT_MODEL if provider == "groq" else ANTHROPIC_DEFAULT_MODEL),
            llm_effort=_env("LLM_EFFORT", "low"),
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", 4096),
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", 25.0),
            llm_fallback_models=tuple(m.strip() for m in _env(
                "LLM_FALLBACK_MODELS", "openai/gpt-oss-20b,qwen/qwen3.8-27b" if provider == "groq" else "").split(",") if m.strip()),
            lead_webhook_url=_env("LEAD_WEBHOOK_URL", ""),
            llm_max_wait_s=_env_float("LLM_MAX_WAIT_S", 6.0),
            llm_max_retries=_env_int("LLM_MAX_RETRIES", 2),
            force_offline=_env_bool("LLM_OFFLINE", False),
            max_tool_iterations=_env_int("MAX_TOOL_ITERATIONS", 4),
            memory_turns=_env_int("MEMORY_TURNS", 6),
            retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 5),
            offline_stream_delay_ms=_env_int("OFFLINE_STREAM_DELAY_MS", 8),
            knowledge_dir=Path(_env("KNOWLEDGE_DIR", str(PROJECT_ROOT / "knowledge"))),
            projects_dir=Path(_env("PROJECTS_DIR", str(PROJECT_ROOT.parent))),
            ingest_sibling_readmes=_env_bool("INGEST_SIBLING_READMES", True),
            prompt_path=Path(_env("SYSTEM_PROMPT_PATH", str(PROJECT_ROOT / "prompts" / "system_v3.md"))),
            db_path=Path(_env("DB_PATH", str(Path(data_dir) / "askudit.db"))),
            booking_url=_env("BOOKING_URL", "set BOOKING_URL") or "set BOOKING_URL",
            github_url=_env("GITHUB_URL", "https://github.com/krishnakm143").rstrip("/"),
            linkedin_url=_env("LINKEDIN_URL", "https://www.linkedin.com/in/udit-mishra-89714818a"),
            portfolio_url=_env("PORTFOLIO_URL", "https://portfolio-udit-mishra.netlify.app"),
            admin_token=_env("ADMIN_TOKEN", ""),
            cors_origins=tuple(o.strip() for o in cors.split(",") if o.strip()),
            cors_origin_regex=_env("CORS_ORIGIN_REGEX", DEFAULT_CORS_REGEX),
            log_leads=_env_bool("LOG_LEADS", True),
            rate_limit_ip_per_min=_env_float("RATE_LIMIT_IP_PER_MIN", 30.0),
            rate_limit_ip_burst=_env_int("RATE_LIMIT_IP_BURST", 12),
            rate_limit_session_per_min=_env_float("RATE_LIMIT_SESSION_PER_MIN", 20.0),
            rate_limit_session_burst=_env_int("RATE_LIMIT_SESSION_BURST", 8),
            max_body_bytes=_env_int("MAX_BODY_BYTES", 32_768),
            max_message_chars=_env_int("MAX_MESSAGE_CHARS", 12_000),
            trust_proxy=_env_bool("TRUST_PROXY", False),
            forwarded_hops=max(0, _env_int("FORWARDED_HOPS", 0)),
            llm_global_per_min=_env_float("LLM_GLOBAL_PER_MIN", 30.0),
            llm_global_burst=max(1, _env_int("LLM_GLOBAL_BURST", 10)),
            log_level=_env("LOG_LEVEL", "INFO"),
        )

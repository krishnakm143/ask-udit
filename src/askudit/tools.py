"""Agent tools: Pydantic-validated inputs, JSON-schema definitions for Claude, and a safe executor."""
from __future__ import annotations

import difflib
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .config import Settings
from .guards import EMAIL_RE
from .jobfit import analyze
from .knowledge import Chunk, KnowledgeBase
from .llm import LLMClient
from .notify import notify_lead
from .retrieval import HybridRetriever
from .store import Store

log = logging.getLogger("askudit.tools")

EMAIL_STRICT = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")


GENERIC_PROJECT_WORDS = {"conversational", "open", "source", "production", "project", "projects", "agent", "memory"}


class SearchKnowledgeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=300)


class GetProjectIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=2, max_length=120)


class AnalyzeJobFitIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_description: str = Field(min_length=20, max_length=12_000)


class CaptureLeadIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=5, max_length=254)
    company: str | None = Field(default=None, max_length=120)
    role: str | None = Field(default=None, max_length=120)
    message: str | None = Field(default=None, max_length=2000)
    budget: str | None = Field(default=None, max_length=120)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip()
        if not EMAIL_STRICT.match(v):
            raise ValueError("invalid email address")
        return v.lower()

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = re.sub(r"\s+", " ", v).strip()
        if not v or EMAIL_RE.search(v) or re.search(r"[<>{}]", v):
            raise ValueError("invalid name")
        return v


class EmptyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class ToolSpec:
    name: str
    description: str
    model: type[BaseModel]
    activity: str  # UI label while running


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec("search_knowledge", "Search Udit's knowledge base (experience, projects, skills, education). Returns chunks with ids to cite.",
             SearchKnowledgeIn, "Searching Udit's knowledge base…"),
    ToolSpec("get_project", "Get the full details of one of Udit's projects by (approximate) name, e.g. 'Mori AI', 'LoopMind', 'TrialMatch'.",
             GetProjectIn, "Looking up the project…"),
    ToolSpec("analyze_job_fit", "Deterministically compare a pasted job description with Udit's evidenced skills. Returns a 0-100 score, "
             "matched skills with evidence projects, honest gaps and a narrative. Use whenever the visitor shares a JD or role requirements.",
             AnalyzeJobFitIn, "Checking job fit…"),
    ToolSpec("capture_lead", "Store a visitor's contact details so Udit can follow up. Only call when the visitor has explicitly given "
             "their name and email and wants to be contacted.", CaptureLeadIn, "Passing your details to Udit…"),
    ToolSpec("suggest_call", "Get the link to book a call with Udit.", EmptyIn, "Finding a time with Udit…"),
    ToolSpec("get_contact_links", "Get Udit's public professional links (LinkedIn, GitHub, portfolio).", EmptyIn, "Fetching contact links…"),
]
SPEC_BY_NAME = {s.name: s for s in TOOL_SPECS}


def anthropic_tool_definitions() -> list[dict]:
    """Deterministic tool list (stable order + schemas) so the prompt-cache prefix never changes."""
    defs = []
    for spec in TOOL_SPECS:
        schema = spec.model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        schema["additionalProperties"] = False
        defs.append({"name": spec.name, "description": spec.description, "input_schema": schema})
    return defs


class ToolExecutor:
    def __init__(self, kb: KnowledgeBase, retriever: HybridRetriever, store: Store, settings: Settings, llm: LLMClient):
        self.kb, self.retriever, self.store, self.settings, self.llm = kb, retriever, store, settings, llm
        self._handlers: dict[str, Callable[[Any, dict], dict]] = {
            "search_knowledge": self._search,
            "get_project": self._get_project,
            "analyze_job_fit": self._job_fit,
            "capture_lead": self._capture_lead,
            "suggest_call": self._suggest_call,
            "get_contact_links": self._contact_links,
        }

    def run(self, name: str, raw_input: Any, ctx: dict | None = None) -> tuple[dict, bool]:
        """Validate and run a tool. Returns (result, is_error). Never raises."""
        ctx = ctx or {}
        spec = SPEC_BY_NAME.get(name)
        if spec is None:
            return {"error": f"unknown tool '{name}'"}, True
        try:
            data = json.loads(raw_input) if isinstance(raw_input, str) else (raw_input or {})
            args = spec.model.model_validate(data)
        except (ValidationError, json.JSONDecodeError, TypeError) as exc:
            msg = exc.errors(include_url=False) if isinstance(exc, ValidationError) else str(exc)
            return {"error": "invalid tool input", "details": json.loads(json.dumps(msg, default=str))}, True
        try:
            return self._handlers[name](args, ctx), False
        except Exception as exc:  # tool bugs must not kill the turn
            log.exception("tool %s failed", name)
            return {"error": f"tool failed: {type(exc).__name__}"}, True

    # ---------------------------------------------------------------- handlers
    def _search(self, args: SearchKnowledgeIn, ctx: dict) -> dict:
        hits = self.retriever.search(args.query, k=5)
        return {"results": [{"id": h.chunk.id, "title": h.chunk.title, "text": h.chunk.text} for h in hits]}

    def project_index(self) -> list[Chunk]:
        return [
            c for c in self.kb.chunks
            if c.id.startswith(("04-work-projects", "project:")) or (c.id.startswith("05-open-source") and c.meta.get("dir"))
        ]

    def find_project(self, name: str) -> list[Chunk]:
        q = re.sub(r"[^a-z0-9 ]", " ", name.lower()).strip()
        q_compact = q.replace(" ", "")
        scored: list[tuple[float, Chunk]] = []
        for c in self.project_index():
            label = (c.meta.get("label") or c.meta.get("section") or c.title).lower()
            label = re.sub(r"[^a-z0-9 ]", " ", label.split(":")[0]).strip()
            keys = {label, label.replace(" ", ""), (c.meta.get("dir") or "").replace("-", " ")}
            best = max(difflib.SequenceMatcher(None, q_compact, k.replace(" ", "")).ratio() for k in keys if k)
            if any(k and (k in q or k.replace(" ", "") in q_compact) for k in keys) or (q and q in label):
                best = max(best, 0.95)
            first = label.split()[0] if label.split() else ""
            if len(first) >= 4 and first not in GENERIC_PROJECT_WORDS and first in q.split():
                best = max(best, 0.9)
            scored.append((best, c))
        scored.sort(key=lambda t: -t[0])
        if not scored or scored[0][0] < 0.8:
            return []
        top = scored[0][1]
        # include sibling chunks about the same project (KB list entry + README summary)
        related = [c for s, c in scored if s >= 0.8 and c is not top and (c.meta.get("dir") and c.meta.get("dir") == top.meta.get("dir"))]
        return [top, *related]

    def _get_project(self, args: GetProjectIn, ctx: dict) -> dict:
        found = self.find_project(args.name)
        if not found:
            names = sorted({(c.meta.get("label") or c.meta.get("section") or c.title).split(":")[0] for c in self.project_index()})
            return {"found": False, "message": f"No project matching '{args.name}'.", "known_projects": names}
        top = found[0]
        out = {
            "found": True,
            "name": (top.meta.get("label") or top.meta.get("section") or top.title).split(":")[0].strip(),
            "details": [c.text for c in found],
            "source_ids": [c.id for c in found],
        }
        repo = next((c.meta.get("dir") for c in found if c.meta.get("dir")), None)
        if repo and self.settings.github_url:
            out["repo_url"] = f"{self.settings.github_url}/{repo}"
        return out

    def _job_fit(self, args: AnalyzeJobFitIn, ctx: dict) -> dict:
        # no model narrative: it contradicted the computed score ("aligns well" next to 47/100)
        return analyze(args.job_description, self.kb.chunks, llm=None).as_dict()

    def _capture_lead(self, args: CaptureLeadIn, ctx: dict) -> dict:
        lead_id = self.save_lead(args, source=ctx.get("source", "chat"), session_id=ctx.get("session_id"))
        return {"ok": True, "lead_id": lead_id, "message": f"Thanks {args.name.split()[0]}, your details are with Udit."}

    def save_lead(self, lead: CaptureLeadIn, source: str, session_id: str | None) -> int:
        lead_id = self.store.add_lead(
            name=lead.name, email=lead.email, company=lead.company, role=lead.role,
            message="\n".join(x for x in (lead.message, f"Budget: {lead.budget}" if lead.budget else None) if x) or None,
            source=source, session_id=session_id,
        )
        notify_lead(self.settings.lead_webhook_url, {"id": lead_id, **lead.model_dump(), "source": source})
        if self.settings.log_leads:
            # Render's free tier has an ephemeral disk: leads are also emitted as a structured log line so they
            # survive a restart in the platform's log stream. Disable with LOG_LEADS=false.
            logging.getLogger("askudit.leads").info(
                "lead_captured",
                extra={"event": "lead_captured", "lead": {"id": lead_id, **lead.model_dump(), "source": source}},
            )
        return lead_id

    def _suggest_call(self, args: EmptyIn, ctx: dict) -> dict:
        return {"booking_url": self.settings.booking_url, "configured": self.settings.booking_configured}

    def _contact_links(self, args: EmptyIn, ctx: dict) -> dict:
        links = {"linkedin": self.settings.linkedin_url, "portfolio": self.settings.portfolio_url}
        if self.settings.github_url:
            links["github"] = self.settings.github_url
        if self.settings.booking_configured:
            links["booking"] = self.settings.booking_url
        return {"links": links}

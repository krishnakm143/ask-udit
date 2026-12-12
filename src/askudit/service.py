"""AgentService: wires knowledge, retrieval, tools, brains, the LangGraph graph and persistence together."""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

from .brain import ClaudeBrain, GroqBrain, OfflineBrain
from .config import Settings
from .graph import AgentGraph, new_turn_input
from .guards import clean_text, redact_pii
from .knowledge import KnowledgeBase
from .llm import LLMClient
from .retrieval import HybridRetriever
from .store import Store
from .tools import ToolExecutor

log = logging.getLogger("askudit.service")

SUGGESTIONS = [
    "What has Udit built with LangGraph?",
    "Is he a fit for this job? (paste JD)",
    "Tell me about his RAG experience",
    "How can I contact him?",
]

JD_PROMPT = "Is he a fit for this job? (paste JD)"
DEFAULT_FOLLOW_UPS = ["What has Udit built with LangGraph?", "Tell me about his RAG experience", JD_PROMPT]
# Next questions to offer under an answer, by intent. Each one is answered well in offline mode too.
FOLLOW_UPS: dict[str, list[str]] = {
    "experience": ["Tell me about Mori AI", "Tell me about his RAG experience", JD_PROMPT],
    "years": ["Tell me about Mori AI", "What has Udit built with LangGraph?", JD_PROMPT],
    "project": ["What has Udit built with LangGraph?", JD_PROMPT, "How can I contact him?"],
    "jd_fit": ["How can I contact him?", "What has Udit built with LangGraph?"],
    "contact": ["What has Udit built with LangGraph?", JD_PROMPT],
    "lead_details": ["What has Udit built with LangGraph?", "Tell me about his RAG experience"],
    "goodbye": [],
}
HANDOFF_FOLLOW_UPS = ["What has Udit built with LangGraph?", JD_PROMPT]


def follow_ups(intent: str, guard: str, asked: str) -> list[str]:
    options = HANDOFF_FOLLOW_UPS if guard in {"negotiation", "personal"} else FOLLOW_UPS.get(intent, DEFAULT_FOLLOW_UPS)
    asked_l = asked.strip().lower()
    return [q for q in options if q.lower() != asked_l][:3]


def make_checkpointer(settings: Settings):
    """SqliteSaver when langgraph-checkpoint-sqlite is installed, else in-process MemorySaver.

    With MemorySaver, memory survives across turns within a process; after a restart the service
    rehydrates a thread from the SQLite conversation log (see AgentService._rehydrate).
    """
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore

        path = settings.db_path.with_name("checkpoints.db")
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False)), "sqlite"
    except Exception:
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver(), "memory"


@dataclass
class TurnResult:
    session_id: str
    answer: str
    sources: list[dict]
    intent: str
    guard: str
    mode: str
    needs_handoff: bool
    trace: list[dict]
    tools: list[str]
    grounding: dict | None
    latency_ms: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class AgentService:
    def __init__(self, settings: Settings, *, store: Store | None = None, brain=None, offline_delay_ms: int | None = None):
        self.settings = settings
        self.kb = KnowledgeBase.load(settings.knowledge_dir, settings.projects_dir, settings.ingest_sibling_readmes, settings.github_url)
        self.retriever = HybridRetriever(self.kb.chunks)
        self.store = store or Store(settings.db_path)
        self.llm = LLMClient(model=settings.llm_model, offline=settings.offline, provider=settings.provider)
        self.executor = ToolExecutor(self.kb, self.retriever, self.store, settings, self.llm)
        self.offline_brain = OfflineBrain(self.kb, settings, delay_ms=offline_delay_ms)
        if brain is None:
            if settings.offline:
                brain = self.offline_brain
            elif settings.provider == "groq":
                brain = GroqBrain(self.kb, settings)
            else:
                brain = ClaudeBrain(self.kb, settings)
        self.brain = brain
        self.checkpointer, self.checkpointer_kind = make_checkpointer(settings)
        self.agent = AgentGraph(retriever=self.retriever, executor=self.executor, settings=settings,
                                brain=brain, offline_brain=self.offline_brain, checkpointer=self.checkpointer)
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @property
    def mode(self) -> str:
        return self.brain.name

    def _lock(self, session_id: str) -> threading.Lock:
        with self._locks_guard:
            if len(self._locks) > 5000:
                # evict idle sessions only: dropping a held lock would let two turns of one session run at once
                self._locks = {k: v for k, v in self._locks.items() if v.locked()}
            return self._locks.setdefault(session_id, threading.Lock())

    def _config(self, session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}, "recursion_limit": 40}

    def _rehydrate(self, session_id: str, payload: dict) -> None:
        snap = self.agent.graph.get_state(self._config(session_id))
        if snap and snap.values.get("messages"):
            return
        history = self.store.history(session_id, limit=self.settings.memory_turns * 2)
        if history:
            payload["messages"] = history
            payload["summary"] = ""

    def stream_turn(self, message: str, session_id: str | None = None, channel: str = "web") -> Iterator[dict]:
        """Yield UI events: meta, node, tool, token, replace, notice, lead_captured, done."""
        session_id = session_id or uuid.uuid4().hex
        message = clean_text(message)  # NFKC, no zero-width or control characters: guards see what the visitor sees
        t0 = time.perf_counter()
        yield {"type": "meta", "session_id": session_id, "mode": self.mode}
        payload = new_turn_input(message, session_id)
        final: dict = {}
        with self._lock(session_id):
            self._rehydrate(session_id, payload)
            for mode, chunk in self.agent.graph.stream(payload, self._config(session_id), stream_mode=["custom", "updates"]):
                if mode == "custom":
                    yield chunk
                elif mode == "updates":
                    for _node, update in chunk.items():
                        if isinstance(update, dict):
                            final.update(update)
            state = self.agent.graph.get_state(self._config(session_id)).values
        latency = round((time.perf_counter() - t0) * 1000, 1)
        result = TurnResult(
            session_id=session_id,
            answer=state.get("answer", ""),
            sources=state.get("sources", []),
            intent=state.get("intent", ""),
            guard=state.get("guard_verdict", {}).get("label", "ok"),
            mode=state.get("mode", self.mode),
            needs_handoff=bool(state.get("needs_handoff")),
            trace=state.get("trace", []),
            tools=[r["name"] for r in state.get("tool_results", [])],
            grounding=state.get("grounding"),
            latency_ms=latency,
        )
        try:
            self.store.log_turn(
                session_id, redact_pii(message)[:4000], redact_pii(result.answer),
                intent=result.intent, guard=result.guard, mode=result.mode, sources=result.sources,
                trace=result.trace, latency_ms=latency, channel=channel,
            )
        except Exception:  # logging must never break a conversation
            log.exception("failed to log turn")
        log.info("turn", extra={"event": "turn", "session": session_id[:8], "intent": result.intent,
                                "guard": result.guard, "mode": result.mode, "latency_ms": latency, "tools": result.tools})
        yield {"type": "done", **result.as_dict(), "follow_ups": follow_ups(result.intent, result.guard, message)}

    def run_turn(self, message: str, session_id: str | None = None, channel: str = "api") -> TurnResult:
        done = None
        for ev in self.stream_turn(message, session_id, channel):
            if ev["type"] == "done":
                done = ev
        assert done is not None
        fields = TurnResult.__dataclass_fields__
        return TurnResult(**{k: v for k, v in done.items() if k in fields})

    def stream_in_thread(self, message: str, session_id: str | None, channel: str, timeout_s: float = 120.0) -> Iterator[dict]:
        """Run the (sync) graph in a worker thread and hand events over a queue - keeps the event loop free."""
        q: queue.Queue = queue.Queue(maxsize=1000)
        sentinel = object()

        def work():
            try:
                for ev in self.stream_turn(message, session_id, channel):
                    q.put(ev)
            except Exception as exc:
                log.exception("turn failed")
                q.put({"type": "error", "message": "Sorry, something went wrong on my side. Please try again.",
                       "detail": type(exc).__name__})
            finally:
                q.put(sentinel)

        threading.Thread(target=work, daemon=True).start()
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                ev = q.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                yield {"type": "error", "message": "That took too long. Please try again."}
                return
            if ev is sentinel:
                return
            yield ev

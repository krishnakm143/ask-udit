"""LangGraph runtime for Ask Udit.

    START -> input_guard -+-> deflect ----------------------------------------------+
                          +-> handoff --------------------------------------------+ |
                          +-> retrieve -+-> handoff (nothing relevant in the KB)  | |
                                        +-> agent <-> tools (max N iterations)    | |
                                              |                                   | |
                                              +-> output_guard -> respond <-------+-+ -> END

Every node is wrapped with a timer that emits start/end custom stream events and appends to a per-turn
trace (rendered as a waterfall in the UI and the admin view). Conversation memory lives in the LangGraph
checkpointer keyed by thread_id = session_id.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .brain import BrainError, BrainStep, OfflineBrain, stream_words
from .config import Settings
from .guards import (
    LeakDetector,
    check_grounding,
    classify_input,
    fix_impersonation,
    protected_prompt_text,
    redact_pii,
    strip_unsupported,
    unlisted_terms,
)
from .offline import deflect_text, handoff_text
from .ratelimit import RateLimiter
from .retrieval import HybridRetriever, tokenize
from .router import detect_intent
from .tools import SPEC_BY_NAME, ToolExecutor

log = logging.getLogger("askudit.graph")

NODE_LABELS = {
    "input_guard": "Checking the question…",
    "deflect": "Staying on topic…",
    "handoff": "Preparing a hand-off to Udit…",
    "retrieve": "Searching Udit's knowledge base…",
    "agent": "Thinking…",
    "tools": "Running tools…",
    "output_guard": "Fact-checking the answer…",
    "respond": "Finishing up…",
}
UNKNOWN_CONFIDENCE = 0.06
DETERMINISTIC_INTENTS = {"jd_fit", "jd_request", "lead_details", "contact", "location"}
# answers that carry no knowledge-base facts, so no source pills
NO_SOURCE_INTENTS = {"greeting", "identity", "thanks", "goodbye", "ack", "unclear", "non_english", "weakness"}
QUESTION_WORDS = {"what", "who", "how", "does", "did", "is", "can", "has", "have", "tell", "show", "why", "when", "where",
                  "which", "list", "describe", "explain", "give", "share", "any", "his", "he", "him", "udit"}


class AgentState(TypedDict, total=False):
    # persistent (checkpointed across turns)
    messages: list[dict]  # [{"role": "user"|"assistant", "content": str}] redacted, trimmed to N turns
    summary: str  # running summary of turns trimmed out of `messages`
    session_id: str
    # per-turn (reset by every new input)
    user_input: str
    redacted_input: str
    query: str  # retrieval query (user input, topic-augmented for short follow-ups)
    intent: str
    project_hint: str | None
    guard_verdict: dict
    retrieved: list[dict]
    llm_messages: list[dict]  # Claude tool-loop transcript for this turn (assistant content + tool_result turns)
    tool_calls: list[dict]
    tool_results: list[dict]
    tool_iterations: int
    answer: str
    sources: list[dict]
    needs_handoff: bool
    handoff_reason: str | None
    grounding: dict | None
    mode: str
    trace: list[dict]
    usage: list[dict]


def new_turn_input(user_input: str, session_id: str) -> dict:
    """Fields every turn starts from. `messages`/`summary` are deliberately absent so the checkpoint keeps them."""
    return {
        "user_input": user_input, "redacted_input": redact_pii(user_input), "session_id": session_id, "query": "",
        "intent": "", "project_hint": None, "guard_verdict": {}, "retrieved": [], "llm_messages": [],
        "tool_calls": [], "tool_results": [], "tool_iterations": 0, "answer": "", "sources": [],
        "needs_handoff": False, "handoff_reason": None, "grounding": None, "mode": "", "trace": [], "usage": [],
    }


def _writer() -> Callable[[dict], None]:
    try:
        return get_stream_writer()
    except Exception:  # outside a streaming run
        return lambda _event: None


def timed(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    def wrapper(state: AgentState) -> dict:
        writer = _writer()
        writer({"type": "node", "node": name, "status": "start", "label": NODE_LABELS.get(name, name)})
        t0 = time.perf_counter()
        update = fn(state) or {}
        ms = round((time.perf_counter() - t0) * 1000, 2)
        entry = {"node": name, "ms": ms, "t": round(t0, 4)}
        if name == "tools":
            entry["tools"] = [c["name"] for c in state.get("tool_calls", [])]
        update["trace"] = [*state.get("trace", []), entry]
        writer({"type": "node", "node": name, "status": "end", "ms": ms})
        return update

    wrapper.__name__ = name
    return wrapper


class AgentGraph:
    def __init__(self, *, retriever: HybridRetriever, executor: ToolExecutor, settings: Settings,
                 brain: Any, offline_brain: OfflineBrain, checkpointer: Any):
        self.retriever = retriever
        self.executor = executor
        self.settings = settings
        self.brain = brain
        self.offline_brain = offline_brain
        self.kb_corpus = executor.kb.full_text  # includes headings (titles carry dates)
        self.kb_vocab = set(tokenize(self.kb_corpus))
        try:
            self.leak = LeakDetector(protected_prompt_text(settings.prompt_path.read_text(encoding="utf-8")))
        except OSError:
            self.leak = LeakDetector("")
        # one shared budget for LLM calls: past it, turns are answered offline instead of burning the provider quota
        # (per-IP and per-session limits can be dodged by rotating sessions; this one cannot)
        self.llm_budget = RateLimiter(settings.llm_global_per_min, settings.llm_global_burst) if settings.llm_global_per_min > 0 else None
        self.graph = self._build().compile(checkpointer=checkpointer)

    # ------------------------------------------------------------------ nodes
    def input_guard(self, state: AgentState) -> dict:
        text = state["user_input"]
        verdict = classify_input(text)
        proj = self.executor.find_project(text) if len(text) < 400 else []
        hint = None
        if proj:
            c = proj[0]
            hint = (c.meta.get("label") or c.meta.get("section") or c.title).split(":")[0].strip()
        intent = detect_intent(text, project_hit=bool(proj))
        return {"guard_verdict": verdict.as_dict(), "intent": intent, "project_hint": hint,
                "mode": self.brain.name}

    def route_after_guard(self, state: AgentState) -> str:
        label = state["guard_verdict"].get("label", "ok")
        if label in {"injection", "abuse", "coercion", "homework", "off_topic"}:
            return "deflect"
        if label in {"negotiation", "personal"}:
            return "handoff"
        return "retrieve"

    def deflect(self, state: AgentState) -> dict:
        text = deflect_text(state["guard_verdict"]["label"])
        stream_words(text, _writer(), self.offline_brain.delay_ms)
        return {"answer": text}

    def handoff(self, state: AgentState) -> dict:
        verdict = state.get("guard_verdict", {})
        reason = verdict.get("label") if verdict.get("label") in {"negotiation", "personal"} else "unknown"
        text = handoff_text(reason, verdict.get("topics", []), self.settings)
        stream_words(text, _writer(), self.offline_brain.delay_ms)
        return {"answer": text, "needs_handoff": True, "handoff_reason": reason}

    def retrieve(self, state: AgentState) -> dict:
        query = state["user_input"]
        update: dict = {}
        prior = [m["content"] for m in state.get("messages", []) if m["role"] == "user"]
        if prior and len(query.split()) <= 7 and any(w in re.findall(r"[a-z]+", query.lower()) for w in ("it", "that", "this", "more", "there", "them")):
            # follow-up: carry the previous question's topic, and stay on its project ("what stack did he use there?")
            if not state.get("project_hint") and (found := self.executor.find_project(prior[-1])):
                c = found[0]
                update = {"intent": "project",
                          "project_hint": (c.meta.get("label") or c.meta.get("section") or c.title).split(":")[0].strip()}
            query = f"{prior[-1]} {query}"
        hits = self.retriever.search(query[:2000], k=self.settings.retrieval_top_k)
        retrieved = [h.as_dict() for h in hits]
        if (state.get("intent") or "topic") == "topic" and not update and self._low_signal(state["user_input"], retrieved):
            update["intent"] = "unclear"  # "asdf qwerty", "../../etc/passwd": ask to rephrase instead of a hand-off form
        return {**update, "retrieved": retrieved, "query": query}

    def _low_signal(self, text: str, retrieved: list[dict]) -> bool:
        words = re.findall(r"[a-z]+", text.lower())
        if len(words) > 4 or any(w in QUESTION_WORDS for w in words):
            return False
        if unlisted_terms(text, self.kb_corpus):
            return False  # "Kubernetes?" is a real question with an honest answer
        known = [t for t in tokenize(text) if t in self.kb_vocab and len(t) > 2]
        conf = max((r["cosine"] for r in retrieved), default=0.0)
        return not known and conf < UNKNOWN_CONFIDENCE * 2

    def route_after_retrieve(self, state: AgentState) -> str:
        # Only the extractive offline brain needs this gate. An LLM reads the whole knowledge overview in its system
        # prompt, so a weak retrieval score ("who built u?") must not replace its answer with a canned hand-off.
        offline = self.brain.name == "offline" or state.get("mode") == "offline-degraded"
        # a named technology the profile lacks gets the bridge answer from the offline brain, not a generic hand-off
        if offline and state.get("intent") == "topic" and not unlisted_terms(state.get("user_input", ""), self.kb_corpus):
            conf = max((r["cosine"] for r in state.get("retrieved", [])), default=0.0)
            if conf < UNKNOWN_CONFIDENCE:
                return "handoff"
        return "agent"

    def agent(self, state: AgentState) -> dict:
        writer = _writer()
        brain = self.brain
        if state.get("intent") in DETERMINISTIC_INTENTS:
            # saving a lead and scoring a JD must be exact: a model can claim "Udit will reach out" without saving
            # anything, or report a score the tool never produced
            brain = self.offline_brain
        mode = state.get("mode") or brain.name
        if brain is not self.offline_brain and mode != "offline-degraded" and self.llm_budget is not None \
                and not self.llm_budget.check("llm")[0]:
            log.warning("global LLM budget exhausted; answering offline")
            writer({"type": "notice", "text": "Busy right now: answering in offline mode."})
            mode = "offline-degraded"
        if state.get("answer") and state.get("tool_iterations"):
            writer({"type": "token", "text": "\n\n"})  # separate pre-tool text from the final answer
        degraded_now = False
        try:
            step: BrainStep = brain.step(dict(state), writer) if mode != "offline-degraded" else self.offline_brain.step(dict(state), writer)
        except Exception as exc:  # BrainError, or a provider reply we could not parse: never fail the visitor's turn
            if isinstance(exc, BrainError):
                log.warning("LLM unavailable, degrading to offline brain for this turn: %s", exc)
            else:
                log.exception("LLM step failed unexpectedly; degrading to offline brain for this turn")
            writer({"type": "notice", "text": "Answering in offline mode."})
            writer({"type": "replace", "text": ""})  # drop any partial tokens the failed stream already sent
            mode, degraded_now = "offline-degraded", True
            step = self.offline_brain.step(dict(state), writer)
        update: dict = {"tool_calls": step.tool_calls, "mode": mode}
        if degraded_now:
            update["answer"] = step.text.strip()
            update["llm_messages"] = []
        elif step.text:
            update["answer"] = (state.get("answer", "") + ("\n\n" if state.get("answer") else "") + step.text).strip()
        if step.tool_calls and step.assistant_content is not None:
            update["llm_messages"] = [*state.get("llm_messages", []), {"role": "assistant", "content": step.assistant_content}]
        if step.source_ids:
            update["sources"] = self._sources(step.source_ids)
        if step.needs_handoff:
            update["needs_handoff"] = True
        if step.usage:
            update["usage"] = [*state.get("usage", []), step.usage]
        return update

    def route_after_agent(self, state: AgentState) -> str:
        if state.get("tool_calls"):
            if state.get("tool_iterations", 0) < self.settings.max_tool_iterations:
                return "tools"
            log.warning("tool iteration cap (%s) reached", self.settings.max_tool_iterations)
        return "output_guard"

    def tools(self, state: AgentState) -> dict:
        writer = _writer()
        results = list(state.get("tool_results", []))
        blocks = []
        needs_handoff = state.get("needs_handoff", False)
        for call in state.get("tool_calls", []):
            spec = SPEC_BY_NAME.get(call["name"])
            writer({"type": "tool", "status": "start", "name": call["name"],
                    "label": spec.activity if spec else call["name"]})
            result, is_error = self.executor.run(call["name"], call.get("input"),
                                                 {"session_id": state.get("session_id"), "source": "chat"})
            writer({"type": "tool", "status": "end", "name": call["name"], "ok": not is_error})
            if call["name"] in {"suggest_call", "get_contact_links"} or (call["name"] == "capture_lead" and is_error):
                needs_handoff = True
            if call["name"] == "capture_lead" and not is_error:
                writer({"type": "lead_captured"})
            results.append({"id": call["id"], "name": call["name"], "input": call.get("input"), "result": result, "is_error": is_error})
            blocks.append({"type": "tool_result", "tool_use_id": call["id"], "content": json.dumps(result, default=str)[:20000],
                           **({"is_error": True} if is_error else {})})
        update = {"tool_results": results, "tool_calls": [], "tool_iterations": state.get("tool_iterations", 0) + 1,
                  "needs_handoff": needs_handoff}
        if state.get("llm_messages"):
            update["llm_messages"] = [*state["llm_messages"], {"role": "user", "content": blocks}]
        return update

    def output_guard(self, state: AgentState) -> dict:
        writer = _writer()
        answer = state.get("answer", "").strip()
        update: dict = {}
        if not answer:
            # tool cap reached or the model produced nothing: fall back to a grounded composed answer
            composed = self.offline_brain.compose(dict(state))
            answer = composed.text
            writer({"type": "replace", "text": answer})
            update["sources"] = self._sources(composed.source_ids)
        corpus = "\n".join([self.kb_corpus, state.get("user_input", ""),
                            *[str(r.get("result")) for r in state.get("tool_results", [])],
                            self.settings.booking_url, self.settings.linkedin_url, self.settings.portfolio_url,
                            self.settings.github_url])
        facts = self.kb_corpus + "\n" + "\n".join(str(r.get("result")) for r in state.get("tool_results", [])
                                                    if r.get("name") != "analyze_job_fit")
        # a job-fit report legitimately names the JD's technologies as gaps, so it is checked for numbers and money only
        names = None if any(r.get("name") == "analyze_job_fit" for r in state.get("tool_results", [])) else facts
        if self.leak.leaked(answer):
            # the model echoed its own rules: whatever the visitor asked, they get the injection deflection instead
            log.warning("system prompt leak blocked (%s matching 8-grams)", self.leak.hits(answer))
            answer = deflect_text("injection")
            writer({"type": "replace", "text": answer})
            update.update({"answer": answer, "sources": [],
                           "grounding": {"grounded": True, "unsupported": [], "impersonation": False, "action": "leak_blocked"}})
            return update
        report = check_grounding(answer, corpus, facts=names)
        action = "pass"
        if not report.grounded:
            regenerated = None
            if state.get("mode") == self.brain.name:
                try:
                    regenerated = self.brain.regenerate({**state, "answer": answer}, report.unsupported)
                except Exception:  # a failed retry falls back to stripping, never to an error
                    log.exception("regenerate failed")
                if regenerated and self.leak.leaked(regenerated):
                    regenerated = None
            if regenerated and check_grounding(regenerated, corpus, facts=names).grounded:
                answer, action = regenerated, "regenerated"
            else:
                answer, action = strip_unsupported(answer, report.unsupported), "stripped"
                if not answer:
                    answer = self.offline_brain.composer.unknown().text
            writer({"type": "replace", "text": answer})
        if check_grounding(answer, "").impersonation:
            answer = fix_impersonation(answer)
            action = action + "+persona" if action != "pass" else "persona_fixed"
            writer({"type": "replace", "text": answer})
        update.update({"answer": answer, "grounding": {**report.as_dict(), "action": action}})
        return update

    def respond(self, state: AgentState) -> dict:
        sources = state.get("sources") or []
        if not sources and state.get("intent") not in NO_SOURCE_INTENTS and state.get("guard_verdict", {}).get("label") == "ok":
            ids = [r["id"] for r in state.get("retrieved", [])[:3]]
            for r in state.get("tool_results", []):
                res = r.get("result") or {}
                ids += res.get("source_ids", []) if isinstance(res, dict) else []
                ids += [x["id"] for x in res.get("results", [])] if isinstance(res, dict) else []
            if state.get("mode") != "offline":
                sources = self._sources(ids[:5])
        if state.get("handoff_reason") or state.get("guard_verdict", {}).get("label") != "ok":
            sources = []
        turn = [{"role": "user", "content": state.get("redacted_input", "")},
                {"role": "assistant", "content": redact_pii(state.get("answer", ""))}]
        messages = [*state.get("messages", []), *turn]
        summary = state.get("summary", "")
        keep = max(1, self.settings.memory_turns) * 2
        if len(messages) > keep:
            dropped, messages = messages[:-keep], messages[-keep:]
            asked = [m["content"][:80] for m in dropped if m["role"] == "user"]
            summary = (summary + " " if summary else "Earlier the visitor asked about: ") + "; ".join(asked)
            summary = summary[-800:]
        return {"messages": messages, "summary": summary, "sources": sources}

    # ------------------------------------------------------------------ helpers
    def _sources(self, ids: list[str]) -> list[dict]:
        out, seen = [], set()
        for cid in ids:
            if cid in seen:
                continue
            seen.add(cid)
            c = self.executor.kb.by_id(cid)
            if c:
                out.append(c.as_source())
        return out

    def _build(self) -> StateGraph:
        g = StateGraph(AgentState)
        for name in ("input_guard", "deflect", "handoff", "retrieve", "agent", "tools", "output_guard", "respond"):
            g.add_node(name, timed(name, getattr(self, name)))
        g.add_edge(START, "input_guard")
        g.add_conditional_edges("input_guard", self.route_after_guard, {"deflect": "deflect", "handoff": "handoff", "retrieve": "retrieve"})
        g.add_conditional_edges("retrieve", self.route_after_retrieve, {"handoff": "handoff", "agent": "agent"})
        g.add_conditional_edges("agent", self.route_after_agent, {"tools": "tools", "output_guard": "output_guard"})
        g.add_edge("tools", "agent")
        g.add_edge("deflect", "respond")
        g.add_edge("handoff", "respond")
        g.add_edge("output_guard", "respond")
        g.add_edge("respond", END)
        return g

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
